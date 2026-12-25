const std = @import("std");
const mem = std.mem;
const builtin = @import("builtin");

/// FastScan inline-quantized graph accelerator:
/// - Orthogonal Fast Walsh-Hadamard Transform (FWHT) rotation (2 rounds)
/// - 4-bit Product Quantization with dsub=2 (K=16 centroids per 2D subspace)
/// - SoA codebook layout [m][2][16] for 16-wide SIMD Query LUT construction
/// - 16-neighbor cache-line-aligned transposed blocks stored inline with neighbor IDs
/// - Unified SIMD FastScan kernel across AVX-512 (64B/iter = 8 subvecs, 2x unrolled),
///   AVX2 (32B/iter = 4 subvecs), and ARM64 NEON (16B/iter = 2 subvecs).
pub const FastScanIndex = struct {
    pub const BLOCK_NB: usize = 16;
    pub const KSUB: usize = 16;
    pub const SENTINEL_ID: u32 = 0xFFFF_FFFF;

    allocator: mem.Allocator,
    dim: usize,
    rot_dim: usize, // power of 2 >= max(dim, 16)
    m: usize, // rot_dim / 2 (number of 2D subvectors; always multiple of 8)
    bytes_per_block: usize, // 64 (16 u32 IDs) + 8 * m (transposed 4-bit codes)
    node_count: usize,

    // Two-round FWHT signs (+/- 1.0), length rot_dim each
    signs1: []f32,
    signs2: []f32,
    inv_sqrt_rot: f32,

    // SoA Codebook: m * 2 * 16 floats: for sub m, [m*32 .. m*32+16] = cx[0..16], [m*32+16 .. m*32+32] = cy[0..16]
    codebook: []align(64) f32,

    // Per-node flat PQ4 codes: node_count * (m / 2) bytes (for scoring entry point)
    node_codes: []u8,

    // CSR-style index into inline 64-byte-aligned arena
    node_block_offsets: []u32, // offset in blocks (multiply by bytes_per_block for byte offset)
    node_block_counts: []u8, // number of 16-neighbor blocks for this node
    arena: []align(64) u8,
    /// When true, all slice fields point into an external read-only mmap buffer
    /// owned by VectorDB; deinit() must not free them.
    borrowed: bool = false,

    pub fn initEmpty(allocator: mem.Allocator) FastScanIndex {
        return .{
            .allocator = allocator,
            .dim = 0,
            .rot_dim = 0,
            .m = 0,
            .bytes_per_block = 0,
            .node_count = 0,
            .signs1 = &[_]f32{},
            .signs2 = &[_]f32{},
            .inv_sqrt_rot = 1.0,
            .codebook = &[_]f32{},
            .node_codes = &[_]u8{},
            .node_block_offsets = &[_]u32{},
            .node_block_counts = &[_]u8{},
            .arena = &[_]u8{},
            .borrowed = false,
        };
    }

    pub fn deinit(self: *FastScanIndex) void {
        if (!self.borrowed) {
            if (self.signs1.len > 0) self.allocator.free(self.signs1);
            if (self.signs2.len > 0) self.allocator.free(self.signs2);
            if (self.codebook.len > 0) self.allocator.free(self.codebook);
            if (self.node_codes.len > 0) self.allocator.free(self.node_codes);
            if (self.node_block_offsets.len > 0) self.allocator.free(self.node_block_offsets);
            if (self.node_block_counts.len > 0) self.allocator.free(self.node_block_counts);
            if (self.arena.len > 0) self.allocator.free(self.arena);
        }
        self.* = initEmpty(self.allocator);
    }

    pub inline fn isReady(self: *const FastScanIndex) bool {
        return self.arena.len > 0 and self.node_count > 0 and self.m > 0;
    }

    pub fn nextPow2Min16(dim: usize) usize {
        var p: usize = 16;
        while (p < dim) p <<= 1;
        return p;
    }

    /// Compute rotated dimension for FastScan.
    /// For dim <= 512 or powers of 2, uses exact single-block FWHT (`nextPow2Min16`).
    /// For non-power-of-2 high dims (> 512, e.g. 768 = 3*256, 1536 = 3*512, 3072 = 3*1024),
    /// rounds up to a multiple of 256/512 to eliminate 25% zero-padding waste while keeping
    /// exact orthogonality via block-diagonal FWHT with cross-block mixing.
    pub fn computeRotDim(dim: usize) usize {
        if (dim <= 512) return nextPow2Min16(dim);
        if ((dim & (dim - 1)) == 0) return dim;
        if (dim % 512 == 0) return dim;
        if (dim % 256 == 0) return dim;
        return ((dim + 255) / 256) * 256;
    }

    /// Largest power-of-2 block size dividing `rot_dim` (equals `rot_dim` when power of 2).
    pub inline fn fwhtBlockSize(rot_dim: usize) usize {
        std.debug.assert(rot_dim >= 16);
        return @as(usize, 1) << @as(u6, @intCast(@ctz(rot_dim)));
    }

    /// Two-round orthogonal Fast Walsh-Hadamard Transform.
    /// When `rot_dim` is a multiple of a power-of-2 block (e.g. 768=3x256, 1536=3x512),
    /// applies an exact orthogonal cross-block cyclic permutation between rounds so all
    /// blocks mix globally while eliminating zero-padding overhead.
    pub fn rotateVector(self: *const FastScanIndex, src: []const f32, dst: []f32) void {
        const rd = self.rot_dim;
        @memcpy(dst[0..self.dim], src[0..self.dim]);
        if (rd > self.dim) @memset(dst[self.dim..rd], 0.0);

        const bs = fwhtBlockSize(rd);
        if (bs == rd) {
            fwhtRound(dst[0..rd], self.signs1, self.inv_sqrt_rot);
            fwhtRound(dst[0..rd], self.signs2, self.inv_sqrt_rot);
            return;
        }

        const num_blocks = rd / bs;
        for (0..num_blocks) |b| {
            fwhtRound(dst[b * bs ..][0..bs], self.signs1[b * bs ..][0..bs], self.inv_sqrt_rot);
        }

        // Exact orthogonal cross-block cyclic permutation mixing every block into every block.
        var col: [16]f32 = undefined;
        std.debug.assert(num_blocks <= col.len);
        for (0..bs) |off| {
            const shift = off % num_blocks;
            if (shift == 0) continue;
            for (0..num_blocks) |b| col[b] = dst[b * bs + off];
            for (0..num_blocks) |b| {
                const dst_b = (b + shift) % num_blocks;
                dst[dst_b * bs + off] = col[b];
            }
        }

        for (0..num_blocks) |b| {
            fwhtRound(dst[b * bs ..][0..bs], self.signs2[b * bs ..][0..bs], self.inv_sqrt_rot);
        }
    }

    fn fwhtRound(buf: []f32, signs: []const f32, norm_scale: f32) void {
        const n = buf.len;
        var i: usize = 0;
        while (i + 16 <= n) : (i += 16) {
            const v: @Vector(16, f32) = buf[i..][0..16].*;
            const s: @Vector(16, f32) = signs[i..][0..16].*;
            buf[i..][0..16].* = v * s;
        }
        while (i < n) : (i += 1) buf[i] *= signs[i];

        i = 0;
        while (i < n) : (i += 2) {
            const a = buf[i];
            const b = buf[i + 1];
            buf[i] = a + b;
            buf[i + 1] = a - b;
        }
        i = 0;
        while (i < n) : (i += 4) {
            const a0 = buf[i];
            const a1 = buf[i + 1];
            const b0 = buf[i + 2];
            const b1 = buf[i + 3];
            buf[i] = a0 + b0;
            buf[i + 1] = a1 + b1;
            buf[i + 2] = a0 - b0;
            buf[i + 3] = a1 - b1;
        }
        i = 0;
        while (i < n) : (i += 8) {
            const va: @Vector(4, f32) = buf[i..][0..4].*;
            const vb: @Vector(4, f32) = buf[i + 4 ..][0..4].*;
            buf[i..][0..4].* = va + vb;
            buf[i + 4 ..][0..4].* = va - vb;
        }
        var step: usize = 8;
        while (step < n) : (step <<= 1) {
            const stride = step << 1;
            var base: usize = 0;
            while (base < n) : (base += stride) {
                var j: usize = 0;
                while (j < step) : (j += 8) {
                    const va: @Vector(8, f32) = buf[base + j ..][0..8].*;
                    const vb: @Vector(8, f32) = buf[base + step + j ..][0..8].*;
                    buf[base + j ..][0..8].* = va + vb;
                    buf[base + step + j ..][0..8].* = va - vb;
                }
            }
        }

        const sc: @Vector(16, f32) = @splat(norm_scale);
        i = 0;
        while (i + 16 <= n) : (i += 16) {
            const v: @Vector(16, f32) = buf[i..][0..16].*;
            buf[i..][0..16].* = v * sc;
        }
        while (i < n) : (i += 1) buf[i] *= norm_scale;
    }

    pub const QueryLUT = struct {
        lut_lo: []align(64) u8,
        lut_hi: []align(64) u8,
        m: usize,
        offset: f32,
        inv_scale: f32,
    };

    /// SIMD-accelerated Query LUT builder using SoA codebook [m][2][16].
    /// Computes squared L2 distance per 2D subspace (matching k-means L2 training and
    /// eliminating centroid-norm bias on unit vectors), with outlier-clamped global
    /// scaling into full 8-bit [0..255] LUT entries.
    pub fn buildQueryLUT(
        self: *const FastScanIndex,
        query: []const f32,
        lut_lo_buf: []align(64) u8,
        lut_hi_buf: []align(64) u8,
    ) QueryLUT {
        const rd = self.rot_dim;
        const m = self.m;

        var q_rot_stack: [4096]f32 = undefined;
        const q_rot = q_rot_stack[0..rd];
        self.rotateVector(query, q_rot);

        var max_span: f32 = 1e-9;
        var sum_spans: f32 = 0.0;
        var sum_mins: f32 = 0.0;

        const half_m = m / 2;

        if (m <= 1024) {
            var raw_dists_stack: [1024]@Vector(16, f32) = undefined;

            for (0..m) |sub| {
                const q0: @Vector(16, f32) = @splat(q_rot[sub * 2]);
                const q1: @Vector(16, f32) = @splat(q_rot[sub * 2 + 1]);
                const cb_base = sub * 32;
                const cbx: @Vector(16, f32) = self.codebook[cb_base..][0..16].*;
                const cby: @Vector(16, f32) = self.codebook[cb_base + 16 ..][0..16].*;
                const dx = q0 - cbx;
                const dy = q1 - cby;
                const d = @mulAdd(@Vector(16, f32), dx, dx, dy * dy);
                const lo_val = @reduce(.Min, d);
                const hi_val = @reduce(.Max, d);
                raw_dists_stack[sub] = d - @as(@Vector(16, f32), @splat(lo_val));
                sum_mins += lo_val;
                const span = hi_val - lo_val;
                sum_spans += span;
                if (span > max_span) max_span = span;
            }

            // Clamp global scale to 2.2 * mean_span so 1-2 outlier subvectors don't crush
            // quantization resolution for the other m-2 subvectors. Only far-away centroids
            // in outlier subvectors saturate at lut_max.
            const mean_span = sum_spans / @as(f32, @floatFromInt(m));
            const quant_span = @max(@min(max_span, mean_span * 2.2), 1e-9);
            const lut_max: f32 = @min(255.0, @floor(65000.0 / @as(f32, @floatFromInt(m))));
            const scale_vec: @Vector(16, f32) = @splat(lut_max / quant_span);
            const zero_vec: @Vector(16, f32) = @splat(0.0);
            const max_vec: @Vector(16, f32) = @splat(lut_max);
            const inv_scale = quant_span / lut_max;

            for (0..half_m) |p| {
                const s_lo = p * 2;
                const s_hi = p * 2 + 1;

                const q_lo_f = @round(@min(@max(raw_dists_stack[s_lo] * scale_vec, zero_vec), max_vec));
                const q_lo_i: @Vector(16, u32) = @intFromFloat(q_lo_f);
                const q_lo_u8: @Vector(16, u8) = @truncate(q_lo_i);
                lut_lo_buf[p * 16 ..][0..16].* = q_lo_u8;

                const q_hi_f = @round(@min(@max(raw_dists_stack[s_hi] * scale_vec, zero_vec), max_vec));
                const q_hi_i: @Vector(16, u32) = @intFromFloat(q_hi_f);
                const q_hi_u8: @Vector(16, u8) = @truncate(q_hi_i);
                lut_hi_buf[p * 16 ..][0..16].* = q_hi_u8;
            }

            return .{
                .lut_lo = lut_lo_buf[0 .. half_m * 16],
                .lut_hi = lut_hi_buf[0 .. half_m * 16],
                .m = m,
                .offset = sum_mins,
                .inv_scale = inv_scale,
            };
        }

        // High-dim 2-pass path (m > 1024, i.e. dim > 2048 up to 4096): avoids large stack arrays.
        for (0..m) |sub| {
            const q0: @Vector(16, f32) = @splat(q_rot[sub * 2]);
            const q1: @Vector(16, f32) = @splat(q_rot[sub * 2 + 1]);
            const cb_base = sub * 32;
            const cbx: @Vector(16, f32) = self.codebook[cb_base..][0..16].*;
            const cby: @Vector(16, f32) = self.codebook[cb_base + 16 ..][0..16].*;
            const dx = q0 - cbx;
            const dy = q1 - cby;
            const d = @mulAdd(@Vector(16, f32), dx, dx, dy * dy);
            const lo_val = @reduce(.Min, d);
            const hi_val = @reduce(.Max, d);
            sum_mins += lo_val;
            const span = hi_val - lo_val;
            sum_spans += span;
            if (span > max_span) max_span = span;
        }

        const mean_span = sum_spans / @as(f32, @floatFromInt(m));
        const quant_span = @max(@min(max_span, mean_span * 2.2), 1e-9);
        const lut_max: f32 = @min(255.0, @floor(65000.0 / @as(f32, @floatFromInt(m))));
        const scale_vec: @Vector(16, f32) = @splat(lut_max / quant_span);
        const zero_vec: @Vector(16, f32) = @splat(0.0);
        const max_vec: @Vector(16, f32) = @splat(lut_max);
        const inv_scale = quant_span / lut_max;

        for (0..half_m) |p| {
            const s_lo = p * 2;
            const q0_lo: @Vector(16, f32) = @splat(q_rot[s_lo * 2]);
            const q1_lo: @Vector(16, f32) = @splat(q_rot[s_lo * 2 + 1]);
            const cb_lo = s_lo * 32;
            const dx_lo = q0_lo - @as(@Vector(16, f32), self.codebook[cb_lo..][0..16].*);
            const dy_lo = q1_lo - @as(@Vector(16, f32), self.codebook[cb_lo + 16 ..][0..16].*);
            const d_lo = @mulAdd(@Vector(16, f32), dx_lo, dx_lo, dy_lo * dy_lo);
            const raw_lo = d_lo - @as(@Vector(16, f32), @splat(@reduce(.Min, d_lo)));
            const q_lo_f = @round(@min(@max(raw_lo * scale_vec, zero_vec), max_vec));
            lut_lo_buf[p * 16 ..][0..16].* = @as(@Vector(16, u8), @truncate(@as(@Vector(16, u32), @intFromFloat(q_lo_f))));

            const s_hi = p * 2 + 1;
            const q0_hi: @Vector(16, f32) = @splat(q_rot[s_hi * 2]);
            const q1_hi: @Vector(16, f32) = @splat(q_rot[s_hi * 2 + 1]);
            const cb_hi = s_hi * 32;
            const dx_hi = q0_hi - @as(@Vector(16, f32), self.codebook[cb_hi..][0..16].*);
            const dy_hi = q1_hi - @as(@Vector(16, f32), self.codebook[cb_hi + 16 ..][0..16].*);
            const d_hi = @mulAdd(@Vector(16, f32), dx_hi, dx_hi, dy_hi * dy_hi);
            const raw_hi = d_hi - @as(@Vector(16, f32), @splat(@reduce(.Min, d_hi)));
            const q_hi_f = @round(@min(@max(raw_hi * scale_vec, zero_vec), max_vec));
            lut_hi_buf[p * 16 ..][0..16].* = @as(@Vector(16, u8), @truncate(@as(@Vector(16, u32), @intFromFloat(q_hi_f))));
        }

        return .{
            .lut_lo = lut_lo_buf[0 .. half_m * 16],
            .lut_hi = lut_hi_buf[0 .. half_m * 16],
            .m = m,
            .offset = sum_mins,
            .inv_scale = inv_scale,
        };
    }

    /// Score a single node using flat `node_codes` (used once per query for entry point).
    pub fn scoreSingleNode(self: *const FastScanIndex, lut: *const QueryLUT, node_id: usize) u16 {
        const half_m = self.m / 2;
        const codes = self.node_codes[node_id * half_m ..][0..half_m];
        var sum: u32 = 0;
        for (0..half_m) |p| {
            const b = codes[p];
            sum += lut.lut_lo[p * 16 + (b & 0x0F)];
            sum += lut.lut_hi[p * 16 + (b >> 4)];
        }
        return @intCast(@min(sum, 65535));
    }

    /// Score a 16-neighbor inline transposed code block using AVX-512 / AVX2 / NEON FastScan.
    /// Expects LUT values in [0..127] so v_lo + v_hi <= 254 fits in u8 without overflow.
    pub inline fn scoreBlock16(
        lut_lo: []const u8,
        lut_hi: []const u8,
        codes_ptr: [*]const u8,
        m: usize,
        out_scores: *[16]u16,
    ) void {
        if (comptime builtin.cpu.arch == .x86_64 and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx512bw))
        {
            scoreBlock16Avx512(lut_lo, lut_hi, codes_ptr, m, out_scores);
        } else if (comptime builtin.cpu.arch == .x86_64 and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx2))
        {
            scoreBlock16Avx2(lut_lo, lut_hi, codes_ptr, m, out_scores);
        } else if (comptime builtin.cpu.arch == .aarch64) {
            scoreBlock16Neon(lut_lo, lut_hi, codes_ptr, m, out_scores);
        } else {
            scoreBlock16Scalar(lut_lo, lut_hi, codes_ptr, m, out_scores);
        }
    }

    /// AVX-512BW FastScan (2x unrolled = 128B / 16 subvectors per iteration).
    /// Supports full 8-bit [0..255] LUT values without u8 overflow.
    fn scoreBlock16Avx512(
        lut_lo: []const u8,
        lut_hi: []const u8,
        codes_ptr: [*]const u8,
        m: usize,
        out_scores: *[16]u16,
    ) void {
        const total_bytes = (m / 2) * 16; // multiple of 64 since m is multiple of 8
        const mask_nibble: @Vector(64, u8) = @splat(0x0F);
        const mask_lo16: @Vector(32, u16) = @splat(0x00FF);

        var acc_even1: @Vector(32, u16) = @splat(0);
        var acc_odd1: @Vector(32, u16) = @splat(0);
        var acc_even2: @Vector(32, u16) = @splat(0);
        var acc_odd2: @Vector(32, u16) = @splat(0);

        var off: usize = 0;
        const aligned128 = total_bytes - (total_bytes % 128);
        while (off < aligned128) : (off += 128) {
            const c1: @Vector(64, u8) = codes_ptr[off..][0..64].*;
            const lo1 = c1 & mask_nibble;
            const hi1 = (c1 >> @as(@Vector(64, u3), @splat(4))) & mask_nibble;
            const tl1: @Vector(64, u8) = lut_lo[off..][0..64].*;
            const th1: @Vector(64, u8) = lut_hi[off..][0..64].*;
            const vl1 = asm ("vpshufb %[idx], %[lut], %[dst]" : [dst] "=v" (-> @Vector(64, u8)) : [lut] "v" (tl1), [idx] "v" (lo1));
            const vh1 = asm ("vpshufb %[idx], %[lut], %[dst]" : [dst] "=v" (-> @Vector(64, u8)) : [lut] "v" (th1), [idx] "v" (hi1));
            const vl1_16: @Vector(32, u16) = @bitCast(vl1);
            const vh1_16: @Vector(32, u16) = @bitCast(vh1);
            acc_even1 +%= (vl1_16 & mask_lo16) +% (vh1_16 & mask_lo16);
            acc_odd1 +%= (vl1_16 >> @as(@Vector(32, u4), @splat(8))) +% (vh1_16 >> @as(@Vector(32, u4), @splat(8)));

            const c2: @Vector(64, u8) = codes_ptr[off + 64 ..][0..64].*;
            const lo2 = c2 & mask_nibble;
            const hi2 = (c2 >> @as(@Vector(64, u3), @splat(4))) & mask_nibble;
            const tl2: @Vector(64, u8) = lut_lo[off + 64 ..][0..64].*;
            const th2: @Vector(64, u8) = lut_hi[off + 64 ..][0..64].*;
            const vl2 = asm ("vpshufb %[idx], %[lut], %[dst]" : [dst] "=v" (-> @Vector(64, u8)) : [lut] "v" (tl2), [idx] "v" (lo2));
            const vh2 = asm ("vpshufb %[idx], %[lut], %[dst]" : [dst] "=v" (-> @Vector(64, u8)) : [lut] "v" (th2), [idx] "v" (hi2));
            const vl2_16: @Vector(32, u16) = @bitCast(vl2);
            const vh2_16: @Vector(32, u16) = @bitCast(vh2);
            acc_even2 +%= (vl2_16 & mask_lo16) +% (vh2_16 & mask_lo16);
            acc_odd2 +%= (vl2_16 >> @as(@Vector(32, u4), @splat(8))) +% (vh2_16 >> @as(@Vector(32, u4), @splat(8)));
        }

        while (off < total_bytes) : (off += 64) {
            const c1: @Vector(64, u8) = codes_ptr[off..][0..64].*;
            const lo1 = c1 & mask_nibble;
            const hi1 = (c1 >> @as(@Vector(64, u3), @splat(4))) & mask_nibble;
            const tl1: @Vector(64, u8) = lut_lo[off..][0..64].*;
            const th1: @Vector(64, u8) = lut_hi[off..][0..64].*;
            const vl1 = asm ("vpshufb %[idx], %[lut], %[dst]" : [dst] "=v" (-> @Vector(64, u8)) : [lut] "v" (tl1), [idx] "v" (lo1));
            const vh1 = asm ("vpshufb %[idx], %[lut], %[dst]" : [dst] "=v" (-> @Vector(64, u8)) : [lut] "v" (th1), [idx] "v" (hi1));
            const vl1_16: @Vector(32, u16) = @bitCast(vl1);
            const vh1_16: @Vector(32, u16) = @bitCast(vh1);
            acc_even1 +%= (vl1_16 & mask_lo16) +% (vh1_16 & mask_lo16);
            acc_odd1 +%= (vl1_16 >> @as(@Vector(32, u4), @splat(8))) +% (vh1_16 >> @as(@Vector(32, u4), @splat(8)));
        }

        const even_arr: [32]u16 = acc_even1 +% acc_even2;
        const odd_arr: [32]u16 = acc_odd1 +% acc_odd2;
        inline for (0..8) |j| {
            out_scores[j * 2] = even_arr[j] +% even_arr[j + 8] +% even_arr[j + 16] +% even_arr[j + 24];
            out_scores[j * 2 + 1] = odd_arr[j] +% odd_arr[j + 8] +% odd_arr[j + 16] +% odd_arr[j + 24];
        }
    }

    /// AVX2 FastScan: processes 4 subvectors x 16 neighbors per 32-byte load.
    fn scoreBlock16Avx2(
        lut_lo: []const u8,
        lut_hi: []const u8,
        codes_ptr: [*]const u8,
        m: usize,
        out_scores: *[16]u16,
    ) void {
        const total_bytes = (m / 2) * 16;
        const mask_nibble: @Vector(32, u8) = @splat(0x0F);
        const mask_lo16: @Vector(16, u16) = @splat(0x00FF);

        var acc_even: @Vector(16, u16) = @splat(0);
        var acc_odd: @Vector(16, u16) = @splat(0);

        var off: usize = 0;
        while (off < total_bytes) : (off += 32) {
            const code: @Vector(32, u8) = codes_ptr[off..][0..32].*;
            const lo_idx = code & mask_nibble;
            const hi_idx = (code >> @as(@Vector(32, u3), @splat(4))) & mask_nibble;

            const t_lo: @Vector(32, u8) = lut_lo[off..][0..32].*;
            const t_hi: @Vector(32, u8) = lut_hi[off..][0..32].*;

            const v_lo = asm ("vpshufb %[idx], %[lut], %[dst]" : [dst] "=x" (-> @Vector(32, u8)) : [lut] "x" (t_lo), [idx] "x" (lo_idx));
            const v_hi = asm ("vpshufb %[idx], %[lut], %[dst]" : [dst] "=x" (-> @Vector(32, u8)) : [lut] "x" (t_hi), [idx] "x" (hi_idx));

            const vl_16: @Vector(16, u16) = @bitCast(v_lo);
            const vh_16: @Vector(16, u16) = @bitCast(v_hi);
            acc_even +%= (vl_16 & mask_lo16) +% (vh_16 & mask_lo16);
            acc_odd +%= (vl_16 >> @as(@Vector(16, u4), @splat(8))) +% (vh_16 >> @as(@Vector(16, u4), @splat(8)));
        }

        const even_arr: [16]u16 = acc_even;
        const odd_arr: [16]u16 = acc_odd;
        inline for (0..8) |j| {
            out_scores[j * 2] = even_arr[j] +% even_arr[j + 8];
            out_scores[j * 2 + 1] = odd_arr[j] +% odd_arr[j + 8];
        }
    }

    /// ARM64 NEON FastScan: processes 2 subvectors x 16 neighbors per 16-byte load using `tbl`.
    fn scoreBlock16Neon(
        lut_lo: []const u8,
        lut_hi: []const u8,
        codes_ptr: [*]const u8,
        m: usize,
        out_scores: *[16]u16,
    ) void {
        const total_bytes = (m / 2) * 16;
        const mask_nibble: @Vector(16, u8) = @splat(0x0F);
        var acc: @Vector(16, u16) = @splat(0);

        var off: usize = 0;
        while (off < total_bytes) : (off += 16) {
            const code: @Vector(16, u8) = codes_ptr[off..][0..16].*;
            const lo_idx = code & mask_nibble;
            const hi_idx = code >> @as(@Vector(16, u3), @splat(4));
            const t_lo: @Vector(16, u8) = lut_lo[off..][0..16].*;
            const t_hi: @Vector(16, u8) = lut_hi[off..][0..16].*;

            const v_lo = asm ("tbl %[d].16b, {%[n].16b}, %[m].16b"
                : [d] "=w" (-> @Vector(16, u8)),
                : [n] "w" (t_lo), [m] "w" (lo_idx),
            );
            const v_hi = asm ("tbl %[d].16b, {%[n].16b}, %[m].16b"
                : [d] "=w" (-> @Vector(16, u8)),
                : [n] "w" (t_hi), [m] "w" (hi_idx),
            );
            acc +%= @as(@Vector(16, u16), v_lo) +% @as(@Vector(16, u16), v_hi);
        }

        out_scores.* = acc;
    }

    pub fn scoreBlock16Scalar(
        lut_lo: []const u8,
        lut_hi: []const u8,
        codes_ptr: [*]const u8,
        m: usize,
        out_scores: *[16]u16,
    ) void {
        @memset(out_scores, 0);
        const half_m = m / 2;
        for (0..half_m) |p| {
            const row = codes_ptr[p * 16 ..][0..16];
            const t_lo = lut_lo[p * 16 ..][0..16];
            const t_hi = lut_hi[p * 16 ..][0..16];
            inline for (0..16) |nb| {
                const b = row[nb];
                out_scores[nb] +%= t_lo[b & 0x0F];
                out_scores[nb] +%= t_hi[b >> 4];
            }
        }
    }

    /// Build the complete FastScan index.
    pub fn build(
        self: *FastScanIndex,
        dim: usize,
        node_count: usize,
        flat0_edges: []const u32,
        flat0_lens: []const u32,
        flat0_stride: usize,
        get_vec_ctx: anytype,
        num_threads: usize,
        filter_zero_norms: bool,
    ) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        self.deinit();
        if (node_count == 0 or dim == 0) return;

        const rot_dim = computeRotDim(dim);
        if (rot_dim > 4096) return error.DimensionTooLarge;
        const block_size = fwhtBlockSize(rot_dim);
        const m = rot_dim / 2;
        const half_m = m / 2;
        const bytes_per_block = 64 + half_m * 16;
        std.debug.assert(bytes_per_block % 64 == 0);

        self.dim = dim;
        self.rot_dim = rot_dim;
        self.m = m;
        self.bytes_per_block = bytes_per_block;
        self.node_count = node_count;
        self.inv_sqrt_rot = 1.0 / @sqrt(@as(f32, @floatFromInt(block_size)));

        self.signs1 = try self.allocator.alloc(f32, rot_dim);
        self.signs2 = try self.allocator.alloc(f32, rot_dim);
        var rng = std.Random.DefaultPrng.init(0x5A454354_524F5431);
        for (0..rot_dim) |i| {
            self.signs1[i] = if (rng.random().boolean()) 1.0 else -1.0;
            self.signs2[i] = if (rng.random().boolean()) 1.0 else -1.0;
        }

        self.codebook = try self.allocator.alignedAlloc(f32, 64, m * KSUB * 2);
        self.node_codes = try self.allocator.alloc(u8, node_count * half_m);

        // Step 1: Sample & rotate training vectors (for cosine/unit vectors, skip
        // zero-norm rows so they never pollute 2D PQ4 centroids or create fake d2=1.0 attractors;
        // for L2, zero vectors are valid points in Euclidean space).
        const max_samples = @min(node_count, 32_768);
        const samples = try self.allocator.alloc(f32, max_samples * rot_dim);
        defer self.allocator.free(samples);
        var sample_count: usize = 0;

        const threads_eff = @max(1, @min(num_threads, 16));
        {
            const tmp_f32 = try self.allocator.alloc(f32, dim);
            defer self.allocator.free(tmp_f32);
            const stride_step = @max(1, node_count / max_samples);
            for (0..max_samples) |si| {
                const vid = @min(si * stride_step, node_count - 1);
                get_vec_ctx.readF32(vid, tmp_f32);
                if (filter_zero_norms) {
                    var nsq: f32 = 0.0;
                    for (tmp_f32) |v| nsq += v * v;
                    if (nsq < 1e-12) continue;
                }
                self.rotateVector(tmp_f32, samples[sample_count * rot_dim ..][0..rot_dim]);
                sample_count += 1;
            }
            if (sample_count == 0) {
                for (0..max_samples) |si| {
                    const vid = @min(si * stride_step, node_count - 1);
                    get_vec_ctx.readF32(vid, tmp_f32);
                    self.rotateVector(tmp_f32, samples[sample_count * rot_dim ..][0..rot_dim]);
                    sample_count += 1;
                }
            }
        }

        // Step 2: Train M independent 2D k-means (K=16) in parallel
        {
            const TrainCtx = struct {
                fs: *FastScanIndex,
                samples: []const f32,
                sample_count: usize,
                sub_start: usize,
                sub_end: usize,

                fn run(ctx: @This()) void {
                    const rd = ctx.fs.rot_dim;
                    const n_s = ctx.sample_count;
                    var sub_rng = std.Random.DefaultPrng.init(0x9E3779B97F4A7C15 ^ @as(u64, ctx.sub_start));

                    for (ctx.sub_start..ctx.sub_end) |sub| {
                        var cx: [KSUB]f32 = undefined;
                        var cy: [KSUB]f32 = undefined;

                        const first_idx = sub_rng.random().uintLessThan(usize, n_s);
                        cx[0] = ctx.samples[first_idx * rd + sub * 2];
                        cy[0] = ctx.samples[first_idx * rd + sub * 2 + 1];

                        for (1..KSUB) |k| {
                            var best_d: f32 = -1.0;
                            var best_x: f32 = cx[0];
                            var best_y: f32 = cy[0];
                            for (0..64) |_| {
                                const ci = sub_rng.random().uintLessThan(usize, n_s);
                                const px = ctx.samples[ci * rd + sub * 2];
                                const py = ctx.samples[ci * rd + sub * 2 + 1];
                                var min_d: f32 = std.math.inf(f32);
                                for (0..k) |j| {
                                    const dx = px - cx[j];
                                    const dy = py - cy[j];
                                    const d = dx * dx + dy * dy;
                                    if (d < min_d) min_d = d;
                                }
                                if (min_d > best_d) {
                                    best_d = min_d;
                                    best_x = px;
                                    best_y = py;
                                }
                            }
                            cx[k] = best_x;
                            cy[k] = best_y;
                        }

                        for (0..15) |_| {
                            var sum_x = [_]f32{0.0} ** KSUB;
                            var sum_y = [_]f32{0.0} ** KSUB;
                            var cnt = [_]u32{0} ** KSUB;

                            for (0..n_s) |si| {
                                const px = ctx.samples[si * rd + sub * 2];
                                const py = ctx.samples[si * rd + sub * 2 + 1];
                                var best_c: usize = 0;
                                var best_dist: f32 = std.math.inf(f32);
                                inline for (0..KSUB) |c| {
                                    const dx = px - cx[c];
                                    const dy = py - cy[c];
                                    const d = dx * dx + dy * dy;
                                    if (d < best_dist) {
                                        best_dist = d;
                                        best_c = c;
                                    }
                                }
                                sum_x[best_c] += px;
                                sum_y[best_c] += py;
                                cnt[best_c] += 1;
                            }

                            for (0..KSUB) |c| {
                                if (cnt[c] > 0) {
                                    const inv = 1.0 / @as(f32, @floatFromInt(cnt[c]));
                                    cx[c] = sum_x[c] * inv;
                                    cy[c] = sum_y[c] * inv;
                                }
                            }
                        }

                        // Store in SoA layout: [sub*32 .. sub*32+16] = cx, [sub*32+16 .. sub*32+32] = cy
                        const cb_base = sub * 32;
                        @memcpy(ctx.fs.codebook[cb_base..][0..16], &cx);
                        @memcpy(ctx.fs.codebook[cb_base + 16 ..][0..16], &cy);
                    }
                }
            };

            const n_t = @min(threads_eff, m);
            if (n_t > 1) {
                const threads = try self.allocator.alloc(std.Thread, n_t);
                defer self.allocator.free(threads);
                const chunk = (m + n_t - 1) / n_t;
                for (0..n_t) |ti| {
                    const s = ti * chunk;
                    const e = @min(s + chunk, m);
                    threads[ti] = try std.Thread.spawn(.{}, TrainCtx.run, .{TrainCtx{
                        .fs = self,
                        .samples = samples,
                        .sample_count = sample_count,
                        .sub_start = s,
                        .sub_end = e,
                    }});
                }
                for (threads) |t| t.join();
            } else {
                TrainCtx.run(.{
                    .fs = self,
                    .samples = samples,
                    .sample_count = sample_count,
                    .sub_start = 0,
                    .sub_end = m,
                });
            }
        }

        // Step 3: Encode all N vectors in parallel (SIMD 16-centroid nearest search)
        // and record zero-norm vectors (for unit vectors, ||q - 0||^2 = 1.0 looks like
        // cosine +0.5 under L2 LUTs instead of cosine 0.0, which poisons adaptive stop).
        const zero_mask = try self.allocator.alloc(u8, node_count);
        defer self.allocator.free(zero_mask);
        @memset(zero_mask, 0);
        {
            const VecCtxT = @TypeOf(get_vec_ctx);
            const EncCtx = struct {
                fs: *FastScanIndex,
                vec_ctx: VecCtxT,
                zero_mask: []u8,
                filter_zero_norms: bool,
                start: usize,
                end: usize,

                fn run(ctx: @This()) void {
                    const fs = ctx.fs;
                    const rd = fs.rot_dim;
                    const lm = fs.m;
                    const lhalf_m = lm / 2;
                    var f32_buf: [4096]f32 = undefined;
                    var rot_buf: [4096]f32 = undefined;
                    const tmp_f32 = f32_buf[0..fs.dim];
                    const rot = rot_buf[0..rd];

                    for (ctx.start..ctx.end) |vid| {
                        ctx.vec_ctx.readF32(vid, tmp_f32);
                        if (ctx.filter_zero_norms) {
                            var nsq: f32 = 0.0;
                            for (tmp_f32) |v| nsq += v * v;
                            if (nsq < 1e-12) ctx.zero_mask[vid] = 1;
                        }
                        fs.rotateVector(tmp_f32, rot);
                        const dst = fs.node_codes[vid * lhalf_m ..][0..lhalf_m];

                        for (0..lhalf_m) |p| {
                            const s0 = p * 2;
                            const s1 = p * 2 + 1;
                            const c0 = findNearest2DSoA(fs.codebook[s0 * 32 ..][0..32], rot[s0 * 2], rot[s0 * 2 + 1]);
                            const c1 = findNearest2DSoA(fs.codebook[s1 * 32 ..][0..32], rot[s1 * 2], rot[s1 * 2 + 1]);
                            dst[p] = c0 | (c1 << 4);
                        }
                    }
                }
            };

            const n_t = @min(threads_eff, @max(1, node_count / 1024));
            if (n_t > 1) {
                const threads = try self.allocator.alloc(std.Thread, n_t);
                defer self.allocator.free(threads);
                const chunk = (node_count + n_t - 1) / n_t;
                for (0..n_t) |ti| {
                    const s = ti * chunk;
                    const e = @min(s + chunk, node_count);
                    threads[ti] = try std.Thread.spawn(.{}, EncCtx.run, .{EncCtx{
                        .fs = self,
                        .vec_ctx = get_vec_ctx,
                        .zero_mask = zero_mask,
                        .filter_zero_norms = filter_zero_norms,
                        .start = s,
                        .end = e,
                    }});
                }
                for (threads) |t| t.join();
            } else {
                EncCtx.run(.{
                    .fs = self,
                    .vec_ctx = get_vec_ctx,
                    .zero_mask = zero_mask,
                    .filter_zero_norms = filter_zero_norms,
                    .start = 0,
                    .end = node_count,
                });
            }
        }

        var filter_mask: ?[]const u8 = null;
        if (filter_zero_norms) {
            var has_zero = false;
            var has_nonzero = false;
            for (zero_mask) |z| {
                if (z != 0) has_zero = true else has_nonzero = true;
                if (has_zero and has_nonzero) break;
            }
            if (has_zero and has_nonzero) filter_mask = zero_mask;
        }

        // Step 4: Pack inline 16-neighbor transposed blocks into 64-byte-aligned arena
        try self.packGraph(node_count, flat0_edges, flat0_lens, flat0_stride, filter_mask, threads_eff);
    }

    inline fn findNearest2DSoA(cb: []const f32, px: f32, py: f32) u8 {
        const vx: @Vector(16, f32) = @splat(px);
        const vy: @Vector(16, f32) = @splat(py);
        const cx: @Vector(16, f32) = cb[0..16].*;
        const cy: @Vector(16, f32) = cb[16..32].*;
        const dx = vx - cx;
        const dy = vy - cy;
        const dists: [16]f32 = dx * dx + dy * dy;
        var best_c: u8 = 0;
        var best_d: f32 = dists[0];
        inline for (1..16) |c| {
            if (dists[c] < best_d) {
                best_d = dists[c];
                best_c = @intCast(c);
            }
        }
        return best_c;
    }

    pub fn packGraph(
        self: *FastScanIndex,
        node_count: usize,
        flat0_edges: []const u32,
        flat0_lens: []const u32,
        flat0_stride: usize,
        zero_mask: ?[]const u8,
        num_threads: usize,
    ) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        if (self.node_block_offsets.len > 0) self.allocator.free(self.node_block_offsets);
        if (self.node_block_counts.len > 0) self.allocator.free(self.node_block_counts);
        if (self.arena.len > 0) self.allocator.free(self.arena);

        self.node_block_offsets = try self.allocator.alloc(u32, node_count);
        self.node_block_counts = try self.allocator.alloc(u8, node_count);

        var total_blocks: usize = 0;
        for (0..node_count) |u| {
            var deg: usize = flat0_lens[u];
            if (zero_mask) |zm| {
                const edge_row = flat0_edges[u * flat0_stride ..][0..deg];
                var kept: usize = 0;
                for (edge_row) |nb_id| {
                    if (zm[nb_id] == 0) kept += 1;
                }
                deg = kept;
            }
            const nb: usize = if (deg == 0) 0 else (deg + BLOCK_NB - 1) / BLOCK_NB;
            self.node_block_offsets[u] = @intCast(total_blocks);
            self.node_block_counts[u] = @intCast(@min(nb, 255));
            total_blocks += nb;
        }

        self.arena = try self.allocator.alignedAlloc(u8, 64, total_blocks * self.bytes_per_block);
        if (comptime builtin.os.tag == .linux) {
            if (self.arena.len >= 2 * 1024 * 1024) {
                const page = std.heap.page_size_min;
                const addr = @intFromPtr(self.arena.ptr);
                const start = (addr + page - 1) & ~(page - 1);
                const end = (addr + self.arena.len) & ~(page - 1);
                if (end > start) {
                    std.posix.madvise(@ptrFromInt(start), end - start, std.os.linux.MADV.HUGEPAGE) catch {};
                }
            }
        }

        const PackCtx = struct {
            fs: *FastScanIndex,
            edges: []const u32,
            lens: []const u32,
            stride: usize,
            zero_mask: ?[]const u8,
            start: usize,
            end: usize,

            fn run(ctx: @This()) void {
                const fs = ctx.fs;
                const half_m = fs.m / 2;
                const bpb = fs.bytes_per_block;
                var filtered_buf: [512]u32 = undefined;

                for (ctx.start..ctx.end) |u| {
                    const raw_deg = ctx.lens[u];
                    if (raw_deg == 0) continue;
                    const nb_blocks = fs.node_block_counts[u];
                    if (nb_blocks == 0) continue;
                    const first_blk: usize = fs.node_block_offsets[u];
                    const raw_row = ctx.edges[u * ctx.stride ..][0..raw_deg];
                    const edge_row: []const u32 = if (ctx.zero_mask) |zm| blk: {
                        var k: usize = 0;
                        for (raw_row) |nb_id| {
                            if (zm[nb_id] == 0 and k < filtered_buf.len) {
                                filtered_buf[k] = nb_id;
                                k += 1;
                            }
                        }
                        break :blk filtered_buf[0..k];
                    } else raw_row;
                    const deg = edge_row.len;

                    for (0..nb_blocks) |bi| {
                        const blk_ptr = fs.arena.ptr + (first_blk + bi) * bpb;
                        const id_dst: [*]u32 = @ptrCast(@alignCast(blk_ptr));
                        const code_dst = blk_ptr + 64;

                        const nb_start = bi * BLOCK_NB;
                        const nb_valid = @min(BLOCK_NB, deg - nb_start);

                        for (0..BLOCK_NB) |j| {
                            id_dst[j] = if (j < nb_valid) edge_row[nb_start + j] else SENTINEL_ID;
                        }

                        for (0..half_m) |p| {
                            const row_dst = code_dst + p * 16;
                            for (0..nb_valid) |j| {
                                const nb_id: usize = edge_row[nb_start + j];
                                row_dst[j] = fs.node_codes[nb_id * half_m + p];
                            }
                            for (nb_valid..BLOCK_NB) |j| {
                                row_dst[j] = 0;
                            }
                        }
                    }
                }
            }
        };

        const n_t = @min(@max(1, num_threads), @max(1, node_count / 2048));
        if (n_t > 1) {
            const threads = try self.allocator.alloc(std.Thread, n_t);
            defer self.allocator.free(threads);
            const chunk = (node_count + n_t - 1) / n_t;
            for (0..n_t) |ti| {
                const s = ti * chunk;
                const e = @min(s + chunk, node_count);
                threads[ti] = try std.Thread.spawn(.{}, PackCtx.run, .{PackCtx{
                    .fs = self,
                    .edges = flat0_edges,
                    .lens = flat0_lens,
                    .stride = flat0_stride,
                    .zero_mask = zero_mask,
                    .start = s,
                    .end = e,
                }});
            }
            for (threads) |t| t.join();
        } else {
            PackCtx.run(.{
                .fs = self,
                .edges = flat0_edges,
                .lens = flat0_lens,
                .stride = flat0_stride,
                .zero_mask = zero_mask,
                .start = 0,
                .end = node_count,
            });
        }
    }
};

test "FastScan16 SIMD matches scalar exactly" {
    const allocator = std.testing.allocator;
    const m: usize = 128;
    const half_m = m / 2;
    const lut_lo = try allocator.alignedAlloc(u8, 64, half_m * 16);
    defer allocator.free(lut_lo);
    const lut_hi = try allocator.alignedAlloc(u8, 64, half_m * 16);
    defer allocator.free(lut_hi);
    const codes = try allocator.alignedAlloc(u8, 64, half_m * 16);
    defer allocator.free(codes);

    var rng = std.Random.DefaultPrng.init(0x12345678);
    for (0..half_m * 16) |i| {
        lut_lo[i] = rng.random().int(u8);
        lut_hi[i] = rng.random().int(u8);
        codes[i] = rng.random().int(u8);
    }

    var simd_out: [16]u16 = undefined;
    var scalar_out: [16]u16 = undefined;
    FastScanIndex.scoreBlock16(lut_lo, lut_hi, codes.ptr, m, &simd_out);
    FastScanIndex.scoreBlock16Scalar(lut_lo, lut_hi, codes.ptr, m, &scalar_out);

    try std.testing.expectEqualSlices(u16, &scalar_out, &simd_out);
}

test "FWHT rotation preserves inner product exactly" {
    const allocator = std.testing.allocator;
    var fs = FastScanIndex.initEmpty(allocator);
    defer fs.deinit();

    const dim: usize = 100;
    const rd = FastScanIndex.nextPow2Min16(dim);
    fs.dim = dim;
    fs.rot_dim = rd;
    fs.inv_sqrt_rot = 1.0 / @sqrt(@as(f32, @floatFromInt(rd)));
    fs.signs1 = try allocator.alloc(f32, rd);
    fs.signs2 = try allocator.alloc(f32, rd);

    var rng = std.Random.DefaultPrng.init(42);
    for (0..rd) |i| {
        fs.signs1[i] = if (rng.random().boolean()) 1.0 else -1.0;
        fs.signs2[i] = if (rng.random().boolean()) 1.0 else -1.0;
    }

    var a: [dim]f32 = undefined;
    var b: [dim]f32 = undefined;
    for (0..dim) |i| {
        a[i] = rng.random().float(f32) * 2.0 - 1.0;
        b[i] = rng.random().float(f32) * 2.0 - 1.0;
    }
    var ra: [128]f32 = undefined;
    var rb: [128]f32 = undefined;
    fs.rotateVector(&a, &ra);
    fs.rotateVector(&b, &rb);

    var dot_orig: f32 = 0.0;
    for (0..dim) |i| dot_orig += a[i] * b[i];
    var dot_rot: f32 = 0.0;
    for (0..rd) |i| dot_rot += ra[i] * rb[i];

    try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-4);
}

test "Block-diagonal FWHT rotation preserves inner product and L2^2 for 768d, 1536d, 3072d with zero padding" {
    const allocator = std.testing.allocator;
    const dims = [_]usize{ 768, 1536, 3072 };

    for (dims) |dim| {
        const rd = FastScanIndex.computeRotDim(dim);
        try std.testing.expectEqual(dim, rd); // zero padding!
        const bs = FastScanIndex.fwhtBlockSize(rd);

        var fs = FastScanIndex.initEmpty(allocator);
        defer fs.deinit();
        fs.dim = dim;
        fs.rot_dim = rd;
        fs.inv_sqrt_rot = 1.0 / @sqrt(@as(f32, @floatFromInt(bs)));
        fs.signs1 = try allocator.alloc(f32, rd);
        fs.signs2 = try allocator.alloc(f32, rd);

        var rng = std.Random.DefaultPrng.init(0xBEEF_0000 ^ @as(u64, dim));
        for (0..rd) |i| {
            fs.signs1[i] = if (rng.random().boolean()) 1.0 else -1.0;
            fs.signs2[i] = if (rng.random().boolean()) 1.0 else -1.0;
        }

        const a = try allocator.alloc(f32, dim);
        defer allocator.free(a);
        const b = try allocator.alloc(f32, dim);
        defer allocator.free(b);
        const ra = try allocator.alloc(f32, rd);
        defer allocator.free(ra);
        const rb = try allocator.alloc(f32, rd);
        defer allocator.free(rb);

        for (0..dim) |i| {
            a[i] = rng.random().float(f32) * 10.0 - 5.0;
            b[i] = rng.random().float(f32) * 10.0 - 5.0;
        }
        fs.rotateVector(a, ra);
        fs.rotateVector(b, rb);

        var dot_orig: f32 = 0.0;
        var l2_orig: f32 = 0.0;
        for (0..dim) |i| {
            dot_orig += a[i] * b[i];
            const d = a[i] - b[i];
            l2_orig += d * d;
        }
        var dot_rot: f32 = 0.0;
        var l2_rot: f32 = 0.0;
        for (0..rd) |i| {
            dot_rot += ra[i] * rb[i];
            const d = ra[i] - rb[i];
            l2_rot += d * d;
        }

        try std.testing.expectApproxEqRel(dot_orig, dot_rot, 1e-4);
        try std.testing.expectApproxEqRel(l2_orig, l2_rot, 1e-4);
    }
}
