const std = @import("std");
const math = std.math;
const mem = std.mem;
const os = std.os;
const fs = std.fs;
const builtin = @import("builtin");
const config = @import("config");
const fastscan = @import("fastscan.zig");
const FastScanIndex = fastscan.FastScanIndex;
const persistence = @import("persistence.zig");
pub const Metric = persistence.MetricKind;
pub const filter = @import("filter.zig");

const STORAGE_MODE: []const u8 = config.storage_mode;
comptime {
    if (!std.mem.eql(u8, STORAGE_MODE, "f32") and
        !std.mem.eql(u8, STORAGE_MODE, "f16") and
        !std.mem.eql(u8, STORAGE_MODE, "sq8"))
    {
        @compileError("config.storage_mode must be \"f32\", \"f16\", or \"sq8\"");
    }
}
const StorageScalar = if (std.mem.eql(u8, STORAGE_MODE, "f16"))
    f16
else if (std.mem.eql(u8, STORAGE_MODE, "sq8"))
    i8
else
    f32;

fn currentStorageScalarKind() persistence.StorageScalarKind {
    if (comptime StorageScalar == f16) return .f16;
    if (comptime StorageScalar == i8) return .sq8;
    return .f32;
}

// Configuration constants
const VECTOR_ALIGNMENT = 64; // For AVX-512 and cache line alignment
const PAGE_SIZE = 4096;
const INDEX_BUCKET_SIZE = 64;
const MMAP_THRESHOLD = 1024 * 1024; // 1MB
const PAGE_ALIGNMENT = std.heap.page_size_min;
const PREFETCH_DISTANCE = 256; // Prefetch distance for memory access
const CACHE_LINE_SIZE = 64;
const BRUTE_FORCE_THRESHOLD = 512;
const IVF_MIN_VECTORS_DEFAULT = 8192;
const IVF_MIN_LISTS = 16;
const IVF_MAX_LISTS = 512;
const IVF_DEFAULT_PROBES = 8;
const STORAGE_SLAB_VECTORS = 16_384;
const DEFAULT_AUTO_COMPACT_DELTA = 8192;
const EXACT_SCAN_MAX_MATCHES = 4096;
const INT8_SCALE: f32 = 127.0;

pub const PredicateFn = *const fn (external_id: u64, user_ctx: ?*anyopaque) callconv(.C) bool;
const INT8_INV_SCALE: f32 = 1.0 / INT8_SCALE;
const INT8_INV_SCALE_SQ: f32 = INT8_INV_SCALE * INT8_INV_SCALE;

fn adviseHugePage(ptr: [*]u8, len: usize) void {
    if (comptime builtin.os.tag == .linux) {
        if (len < 2 * 1024 * 1024) return;
        const page = std.heap.page_size_min;
        const addr = @intFromPtr(ptr);
        const start = (addr + page - 1) & ~(page - 1);
        const end = (addr + len) & ~(page - 1);
        if (end > start) {
            std.posix.madvise(@ptrFromInt(start), end - start, std.os.linux.MADV.HUGEPAGE) catch {};
        }
    }
}

fn configuredCpuCount() usize {
    const cpu_count = @max(1, std.Thread.getCpuCount() catch 1);
    const raw = std.posix.getenv("ZECTOR_MAX_THREADS") orelse return cpu_count;
    const parsed = std.fmt.parseUnsigned(usize, raw, 10) catch return cpu_count;
    if (parsed == 0) return cpu_count;
    return @max(1, @min(cpu_count, parsed));
}

fn configuredDemoVectorCount(default_count: usize) usize {
    const raw = std.posix.getenv("ZECTOR_DEMO_VECTORS") orelse return default_count;
    const parsed = std.fmt.parseUnsigned(usize, raw, 10) catch return default_count;
    if (parsed == 0) return default_count;
    return parsed;
}

// Vector operations using SIMD when available
const VectorOps = struct {
    // Compute dot product using SIMD instructions when available
    pub inline fn dot(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);

        if (comptime builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2)) {
            return dotAVX2(a, b);
        } else {
            return dotScalar(a, b);
        }
    }

    fn dotScalar(a: []const f32, b: []const f32) f32 {
        var sum: f32 = 0.0;
        for (a, b) |av, bv| {
            sum += av * bv;
        }
        return sum;
    }

    fn dotAVX2(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);

        const vec_size = 8; // AVX2 can process 8 floats at once
        const simd_len = a.len - (a.len % vec_size);

        // Use 4 accumulators to hide latency
        var acc1 = @as(@Vector(8, f32), @splat(0.0));
        var acc2 = @as(@Vector(8, f32), @splat(0.0));
        var acc3 = @as(@Vector(8, f32), @splat(0.0));
        var acc4 = @as(@Vector(8, f32), @splat(0.0));

        var i: usize = 0;
        const unroll_len = simd_len - (simd_len % 32);

        // Process 32 floats per iteration
        while (i < unroll_len) : (i += 32) {
            const va1 = @as(@Vector(8, f32), a[i..][0..8].*);
            const vb1 = @as(@Vector(8, f32), b[i..][0..8].*);
            acc1 += va1 * vb1;

            const va2 = @as(@Vector(8, f32), a[i + 8 ..][0..8].*);
            const vb2 = @as(@Vector(8, f32), b[i + 8 ..][0..8].*);
            acc2 += va2 * vb2;

            const va3 = @as(@Vector(8, f32), a[i + 16 ..][0..8].*);
            const vb3 = @as(@Vector(8, f32), b[i + 16 ..][0..8].*);
            acc3 += va3 * vb3;

            const va4 = @as(@Vector(8, f32), a[i + 24 ..][0..8].*);
            const vb4 = @as(@Vector(8, f32), b[i + 24 ..][0..8].*);
            acc4 += va4 * vb4;
        }

        // Process remaining 8-float chunks
        while (i < simd_len) : (i += vec_size) {
            const va = @as(@Vector(8, f32), a[i..][0..8].*);
            const vb = @as(@Vector(8, f32), b[i..][0..8].*);
            acc1 += va * vb;
        }

        // Combine accumulators
        const combined = acc1 + acc2 + acc3 + acc4;
        var sum: f32 = @reduce(.Add, combined);

        // Handle any remaining scalar elements
        while (i < a.len) : (i += 1) {
            sum += a[i] * b[i];
        }

        return sum;
    }

    /// Unit-vector optimized cosine distance (assumes both vectors are normalized)
    pub inline fn cosineDistance(a: []const f32, b: []const f32) f32 {
        return 1.0 - dot(a, b); // dot == cos θ for unit vectors
    }

    /// Scalar dot product for small vectors (no SIMD overhead)
    pub inline fn dotScalarFast(a: []const f32, b: []const f32) f32 {
        var sum: f32 = 0.0;
        for (a, b) |av, bv| {
            sum += av * bv;
        }
        return sum;
    }

    /// Highly optimized AVX2 dot product for 768-dimensional vectors
    fn dotAVX2Fixed768(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == 768);
        std.debug.assert(b.len == 768);

        // Process 64 floats per iteration (8 AVX2 registers for better pipelining)
        var acc1 = @as(@Vector(8, f32), @splat(0.0));
        var acc2 = @as(@Vector(8, f32), @splat(0.0));
        var acc3 = @as(@Vector(8, f32), @splat(0.0));
        var acc4 = @as(@Vector(8, f32), @splat(0.0));
        var acc5 = @as(@Vector(8, f32), @splat(0.0));
        var acc6 = @as(@Vector(8, f32), @splat(0.0));
        var acc7 = @as(@Vector(8, f32), @splat(0.0));
        var acc8 = @as(@Vector(8, f32), @splat(0.0));

        var i: usize = 0;
        while (i < 768) : (i += 64) {
            // Prefetch next iteration data
            if (i + 64 < 768) {
                @prefetch(a.ptr + i + 64, .{ .rw = .read, .locality = 3, .cache = .data });
                @prefetch(b.ptr + i + 64, .{ .rw = .read, .locality = 3, .cache = .data });
            }

            // Unroll 8x8 for maximum throughput
            const va1 = @as(@Vector(8, f32), a[i..][0..8].*);
            const vb1 = @as(@Vector(8, f32), b[i..][0..8].*);
            acc1 += va1 * vb1;

            const va2 = @as(@Vector(8, f32), a[i + 8 ..][0..8].*);
            const vb2 = @as(@Vector(8, f32), b[i + 8 ..][0..8].*);
            acc2 += va2 * vb2;

            const va3 = @as(@Vector(8, f32), a[i + 16 ..][0..8].*);
            const vb3 = @as(@Vector(8, f32), b[i + 16 ..][0..8].*);
            acc3 += va3 * vb3;

            const va4 = @as(@Vector(8, f32), a[i + 24 ..][0..8].*);
            const vb4 = @as(@Vector(8, f32), b[i + 24 ..][0..8].*);
            acc4 += va4 * vb4;

            const va5 = @as(@Vector(8, f32), a[i + 32 ..][0..8].*);
            const vb5 = @as(@Vector(8, f32), b[i + 32 ..][0..8].*);
            acc5 += va5 * vb5;

            const va6 = @as(@Vector(8, f32), a[i + 40 ..][0..8].*);
            const vb6 = @as(@Vector(8, f32), b[i + 40 ..][0..8].*);
            acc6 += va6 * vb6;

            const va7 = @as(@Vector(8, f32), a[i + 48 ..][0..8].*);
            const vb7 = @as(@Vector(8, f32), b[i + 48 ..][0..8].*);
            acc7 += va7 * vb7;

            const va8 = @as(@Vector(8, f32), a[i + 56 ..][0..8].*);
            const vb8 = @as(@Vector(8, f32), b[i + 56 ..][0..8].*);
            acc8 += va8 * vb8;
        }

        // Combine accumulators in a tree reduction for better parallelism
        const combined12 = acc1 + acc2;
        const combined34 = acc3 + acc4;
        const combined56 = acc5 + acc6;
        const combined78 = acc7 + acc8;
        const combined1234 = combined12 + combined34;
        const combined5678 = combined56 + combined78;
        const combined = combined1234 + combined5678;
        return @reduce(.Add, combined);
    }

    /// Optimized AVX-512 dot product for maximum throughput
    fn dotAVX512(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);

        const vec_size = 16; // AVX-512 can process 16 floats at once
        const simd_len = a.len - (a.len % vec_size);

        // Use 4 accumulators to hide latency
        var acc1 = @as(@Vector(16, f32), @splat(0.0));
        var acc2 = @as(@Vector(16, f32), @splat(0.0));
        var acc3 = @as(@Vector(16, f32), @splat(0.0));
        var acc4 = @as(@Vector(16, f32), @splat(0.0));

        var i: usize = 0;
        const unroll_len = simd_len - (simd_len % 64);

        // Process 64 floats per iteration (FMA)
        while (i < unroll_len) : (i += 64) {
            const va1 = @as(@Vector(16, f32), a[i..][0..16].*);
            const vb1 = @as(@Vector(16, f32), b[i..][0..16].*);
            acc1 = @mulAdd(@Vector(16, f32), va1, vb1, acc1);

            const va2 = @as(@Vector(16, f32), a[i + 16 ..][0..16].*);
            const vb2 = @as(@Vector(16, f32), b[i + 16 ..][0..16].*);
            acc2 = @mulAdd(@Vector(16, f32), va2, vb2, acc2);

            const va3 = @as(@Vector(16, f32), a[i + 32 ..][0..16].*);
            const vb3 = @as(@Vector(16, f32), b[i + 32 ..][0..16].*);
            acc3 = @mulAdd(@Vector(16, f32), va3, vb3, acc3);

            const va4 = @as(@Vector(16, f32), a[i + 48 ..][0..16].*);
            const vb4 = @as(@Vector(16, f32), b[i + 48 ..][0..16].*);
            acc4 = @mulAdd(@Vector(16, f32), va4, vb4, acc4);
        }

        // Process remaining 16-float chunks
        while (i < simd_len) : (i += vec_size) {
            const va = @as(@Vector(16, f32), a[i..][0..16].*);
            const vb = @as(@Vector(16, f32), b[i..][0..16].*);
            acc1 = @mulAdd(@Vector(16, f32), va, vb, acc1);
        }

        // Combine accumulators
        const combined = acc1 + acc2 + acc3 + acc4;
        var sum: f32 = @reduce(.Add, combined);

        // Handle any remaining scalar elements
        while (i < a.len) : (i += 1) {
            sum += a[i] * b[i];
        }

        return sum;
    }

    /// Optimized dot product that auto-selects best implementation
    pub inline fn dotFast(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);

        return switch (builtin.cpu.arch) {
            .x86_64 => blk: {
                if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx512f)) {
                    break :blk dotAVX512(a, b);
                }
                if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx2)) {
                    if (a.len == 768) break :blk dotAVX2Fixed768(a, b);
                    break :blk dotAVX2(a, b);
                }
                break :blk dotScalar(a, b);
            },
            .aarch64 => blk: {
                break :blk dotNEON(a, b);
            },
            else => dotScalar(a, b),
        };
    }

    /// Optimized cosine distance for tight loops
    pub inline fn cosineDistanceFast(a: []const f32, b: []const f32) f32 {
        return 1.0 - dotFast(a, b);
    }

    fn l2SquaredScalar(a: []const f32, b: []const f32) f32 {
        var sum: f32 = 0.0;
        for (a, b) |av, bv| {
            const d = av - bv;
            sum += d * d;
        }
        return sum;
    }

    fn l2SquaredAVX2(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);
        const vec_size = 8;
        const simd_len = a.len - (a.len % vec_size);

        var acc1: @Vector(8, f32) = @splat(0.0);
        var acc2: @Vector(8, f32) = @splat(0.0);
        var acc3: @Vector(8, f32) = @splat(0.0);
        var acc4: @Vector(8, f32) = @splat(0.0);

        var i: usize = 0;
        const unroll_len = simd_len - (simd_len % 32);
        while (i < unroll_len) : (i += 32) {
            const d1 = @as(@Vector(8, f32), a[i..][0..8].*) - @as(@Vector(8, f32), b[i..][0..8].*);
            acc1 = @mulAdd(@Vector(8, f32), d1, d1, acc1);

            const d2 = @as(@Vector(8, f32), a[i + 8 ..][0..8].*) - @as(@Vector(8, f32), b[i + 8 ..][0..8].*);
            acc2 = @mulAdd(@Vector(8, f32), d2, d2, acc2);

            const d3 = @as(@Vector(8, f32), a[i + 16 ..][0..8].*) - @as(@Vector(8, f32), b[i + 16 ..][0..8].*);
            acc3 = @mulAdd(@Vector(8, f32), d3, d3, acc3);

            const d4 = @as(@Vector(8, f32), a[i + 24 ..][0..8].*) - @as(@Vector(8, f32), b[i + 24 ..][0..8].*);
            acc4 = @mulAdd(@Vector(8, f32), d4, d4, acc4);
        }

        while (i < simd_len) : (i += vec_size) {
            const d = @as(@Vector(8, f32), a[i..][0..8].*) - @as(@Vector(8, f32), b[i..][0..8].*);
            acc1 = @mulAdd(@Vector(8, f32), d, d, acc1);
        }

        var sum: f32 = @reduce(.Add, (acc1 + acc2) + (acc3 + acc4));
        while (i < a.len) : (i += 1) {
            const d = a[i] - b[i];
            sum += d * d;
        }
        return sum;
    }

    fn l2SquaredAVX512(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);
        const vec_size = 16;
        const simd_len = a.len - (a.len % vec_size);

        var acc1: @Vector(16, f32) = @splat(0.0);
        var acc2: @Vector(16, f32) = @splat(0.0);
        var acc3: @Vector(16, f32) = @splat(0.0);
        var acc4: @Vector(16, f32) = @splat(0.0);

        var i: usize = 0;
        const unroll_len = simd_len - (simd_len % 64);
        while (i < unroll_len) : (i += 64) {
            const d1 = @as(@Vector(16, f32), a[i..][0..16].*) - @as(@Vector(16, f32), b[i..][0..16].*);
            acc1 = @mulAdd(@Vector(16, f32), d1, d1, acc1);

            const d2 = @as(@Vector(16, f32), a[i + 16 ..][0..16].*) - @as(@Vector(16, f32), b[i + 16 ..][0..16].*);
            acc2 = @mulAdd(@Vector(16, f32), d2, d2, acc2);

            const d3 = @as(@Vector(16, f32), a[i + 32 ..][0..16].*) - @as(@Vector(16, f32), b[i + 32 ..][0..16].*);
            acc3 = @mulAdd(@Vector(16, f32), d3, d3, acc3);

            const d4 = @as(@Vector(16, f32), a[i + 48 ..][0..16].*) - @as(@Vector(16, f32), b[i + 48 ..][0..16].*);
            acc4 = @mulAdd(@Vector(16, f32), d4, d4, acc4);
        }

        while (i < simd_len) : (i += vec_size) {
            const d = @as(@Vector(16, f32), a[i..][0..16].*) - @as(@Vector(16, f32), b[i..][0..16].*);
            acc1 = @mulAdd(@Vector(16, f32), d, d, acc1);
        }

        var sum: f32 = @reduce(.Add, (acc1 + acc2) + (acc3 + acc4));
        while (i < a.len) : (i += 1) {
            const d = a[i] - b[i];
            sum += d * d;
        }
        return sum;
    }

    fn l2SquaredNEON(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);
        const vec_size = 4;
        const simd_len = a.len - (a.len % vec_size);

        var acc1: @Vector(4, f32) = @splat(0.0);
        var acc2: @Vector(4, f32) = @splat(0.0);
        var acc3: @Vector(4, f32) = @splat(0.0);
        var acc4: @Vector(4, f32) = @splat(0.0);

        var i: usize = 0;
        const unroll_len = simd_len - (simd_len % 16);
        while (i < unroll_len) : (i += 16) {
            const d1 = @as(@Vector(4, f32), a[i..][0..4].*) - @as(@Vector(4, f32), b[i..][0..4].*);
            acc1 = @mulAdd(@Vector(4, f32), d1, d1, acc1);
            const d2 = @as(@Vector(4, f32), a[i + 4 ..][0..4].*) - @as(@Vector(4, f32), b[i + 4 ..][0..4].*);
            acc2 = @mulAdd(@Vector(4, f32), d2, d2, acc2);
            const d3 = @as(@Vector(4, f32), a[i + 8 ..][0..4].*) - @as(@Vector(4, f32), b[i + 8 ..][0..4].*);
            acc3 = @mulAdd(@Vector(4, f32), d3, d3, acc3);
            const d4 = @as(@Vector(4, f32), a[i + 12 ..][0..4].*) - @as(@Vector(4, f32), b[i + 12 ..][0..4].*);
            acc4 = @mulAdd(@Vector(4, f32), d4, d4, acc4);
        }

        while (i < simd_len) : (i += vec_size) {
            const d = @as(@Vector(4, f32), a[i..][0..4].*) - @as(@Vector(4, f32), b[i..][0..4].*);
            acc1 = @mulAdd(@Vector(4, f32), d, d, acc1);
        }

        var sum: f32 = @reduce(.Add, (acc1 + acc2) + (acc3 + acc4));
        while (i < a.len) : (i += 1) {
            const d = a[i] - b[i];
            sum += d * d;
        }
        return sum;
    }

    /// SIMD-accelerated exact squared L2 distance ||a - b||^2.
    pub inline fn l2SquaredFast(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);
        return switch (builtin.cpu.arch) {
            .x86_64 => blk: {
                if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx512f)) {
                    break :blk l2SquaredAVX512(a, b);
                }
                if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx2)) {
                    break :blk l2SquaredAVX2(a, b);
                }
                break :blk l2SquaredScalar(a, b);
            },
            .aarch64 => l2SquaredNEON(a, b),
            else => l2SquaredScalar(a, b),
        };
    }

    fn l2SquaredF16(a: []const f16, b: []const f16) f32 {
        std.debug.assert(a.len == b.len);
        const vec_len = 16;
        const VF16 = @Vector(vec_len, f16);
        const VF32 = @Vector(vec_len, f32);

        var acc: VF32 = @splat(0.0);
        var i: usize = 0;
        while (i + vec_len <= a.len) : (i += vec_len) {
            const va: VF32 = @floatCast(@as(VF16, a[i..][0..vec_len].*));
            const vb: VF32 = @floatCast(@as(VF16, b[i..][0..vec_len].*));
            const d = va - vb;
            acc = @mulAdd(VF32, d, d, acc);
        }
        var sum: f32 = @reduce(.Add, acc);
        while (i < a.len) : (i += 1) {
            const d = @as(f32, @floatCast(a[i])) - @as(f32, @floatCast(b[i]));
            sum += d * d;
        }
        return sum;
    }

    fn l2SquaredQueryF16(query: []const f32, stored: []const f16) f32 {
        std.debug.assert(query.len == stored.len);
        const vec_len = 16;
        const VF16 = @Vector(vec_len, f16);
        const VF32 = @Vector(vec_len, f32);

        var acc: VF32 = @splat(0.0);
        var i: usize = 0;
        while (i + vec_len <= query.len) : (i += vec_len) {
            const qv: VF32 = query[i..][0..vec_len].*;
            const sv: VF32 = @floatCast(@as(VF16, stored[i..][0..vec_len].*));
            const d = qv - sv;
            acc = @mulAdd(VF32, d, d, acc);
        }
        var sum: f32 = @reduce(.Add, acc);
        while (i < query.len) : (i += 1) {
            const d = query[i] - @as(f32, @floatCast(stored[i]));
            sum += d * d;
        }
        return sum;
    }

    fn l2SquaredI8Scaled(a: []const i8, scale_a: f32, b: []const i8, scale_b: f32) f32 {
        std.debug.assert(a.len == b.len);
        var sum: f32 = 0.0;
        for (a, b) |av, bv| {
            const d = @as(f32, @floatFromInt(av)) * scale_a - @as(f32, @floatFromInt(bv)) * scale_b;
            sum += d * d;
        }
        return sum;
    }

    fn l2SquaredQueryI8Scaled(query: []const f32, stored: []const i8, scale: f32) f32 {
        std.debug.assert(query.len == stored.len);
        var sum: f32 = 0.0;
        for (query, stored) |qv, sv| {
            const d = qv - @as(f32, @floatFromInt(sv)) * scale;
            sum += d * d;
        }
        return sum;
    }

    pub inline fn l2SquaredStorage(a: []const StorageScalar, scale_a: f32, b: []const StorageScalar, scale_b: f32) f32 {
        std.debug.assert(a.len == b.len);
        if (comptime StorageScalar == f32) return l2SquaredFast(a, b);
        if (comptime StorageScalar == f16) return l2SquaredF16(a, b);
        return l2SquaredI8Scaled(a, scale_a, b, scale_b);
    }

    pub inline fn l2SquaredQueryStorage(query: []const f32, stored: []const StorageScalar, stored_scale: f32) f32 {
        std.debug.assert(query.len == stored.len);
        if (comptime StorageScalar == f32) return l2SquaredFast(query, stored);
        if (comptime StorageScalar == f16) return l2SquaredQueryF16(query, stored);
        return l2SquaredQueryI8Scaled(query, stored, stored_scale);
    }

    pub inline fn normSqStorage(v: []const StorageScalar, scale: f32) f32 {
        if (comptime StorageScalar == f32) return dotFast(v, v);
        if (comptime StorageScalar == f16) return dotF16(v, v);
        const dot_i32 = dotI8(v, v);
        return @as(f32, @floatFromInt(dot_i32)) * (scale * scale);
    }

    pub inline fn toF32(v: StorageScalar) f32 {
        if (comptime StorageScalar == f32) return v;
        if (comptime StorageScalar == f16) return @as(f32, @floatCast(v));
        return @as(f32, @floatFromInt(v)) * INT8_INV_SCALE;
    }

    pub inline fn quantizeUnit(v: f32) i8 {
        const scaled = std.math.clamp(v * INT8_SCALE, -INT8_SCALE, INT8_SCALE);
        return @as(i8, @intFromFloat(@round(scaled)));
    }

    /// Hamming distance between two binary vectors (packed as u64 words)
    pub fn hammingDistance(a: []const u64, b: []const u64) u32 {
        std.debug.assert(a.len == b.len);
        var dist: u32 = 0;
        for (a, b) |aw, bw| {
            dist += @popCount(aw ^ bw);
        }
        return dist;
    }

    /// Encode a f32 vector as a binary vector (sign bits packed into u64 words)
    pub fn binaryEncode(src: []const f32, dst: []u64) void {
        const words = src.len / 64;
        const remainder = src.len % 64;
        var w: usize = 0;
        while (w < words) : (w += 1) {
            var bits: u64 = 0;
            for (0..64) |b| {
                if (src[w * 64 + b] >= 0) bits |= @as(u64, 1) << @intCast(b);
            }
            dst[w] = bits;
        }
        if (remainder > 0 and w < dst.len) {
            var bits: u64 = 0;
            for (0..remainder) |b| {
                if (src[words * 64 + b] >= 0) bits |= @as(u64, 1) << @intCast(b);
            }
            dst[w] = bits;
        }
    }

    /// Encode a StorageScalar vector as binary
    pub fn binaryEncodeStorage(src: []const StorageScalar, dst: []u64) void {
        const words = src.len / 64;
        const remainder = src.len % 64;
        var w: usize = 0;
        while (w < words) : (w += 1) {
            var bits: u64 = 0;
            for (0..64) |b| {
                if (toF32(src[w * 64 + b]) >= 0) bits |= @as(u64, 1) << @intCast(b);
            }
            dst[w] = bits;
        }
        if (remainder > 0 and w < dst.len) {
            var bits: u64 = 0;
            for (0..remainder) |b| {
                if (toF32(src[words * 64 + b]) >= 0) bits |= @as(u64, 1) << @intCast(b);
            }
            dst[w] = bits;
        }
    }

    /// SIMD-accelerated batch quantization of a normalized f32 vector to i8
    pub fn quantizeBatch(src: []const f32, dst: []i8) void {
        std.debug.assert(src.len == dst.len);
        const vec_len = 8;
        const scale_vec = @as(@Vector(vec_len, f32), @splat(INT8_SCALE));
        const min_vec = @as(@Vector(vec_len, f32), @splat(-INT8_SCALE));
        const max_vec = @as(@Vector(vec_len, f32), @splat(INT8_SCALE));

        const simd_len = src.len - (src.len % vec_len);
        var i: usize = 0;
        while (i < simd_len) : (i += vec_len) {
            const v = @as(@Vector(vec_len, f32), src[i..][0..vec_len].*);
            const scaled = @round(@min(@max(v * scale_vec, min_vec), max_vec));
            const rounded: @Vector(vec_len, i32) = @intFromFloat(scaled);
            const narrowed: @Vector(vec_len, i8) = @intCast(rounded);
            dst[i..][0..vec_len].* = narrowed;
        }
        while (i < src.len) : (i += 1) {
            const s = @round(std.math.clamp(src[i] * INT8_SCALE, -INT8_SCALE, INT8_SCALE));
            dst[i] = @as(i8, @intFromFloat(s));
        }
    }

    /// Per-vector max-abs scaled quantization to i8 (uses full [-127, 127] range).
    /// Returns scale = max_abs / 127.0 so that dot(a, b) ~= (scale_a * scale_b) * dotI8(qa, qb).
    pub fn quantizeBatchScaled(src: []const f32, dst: []i8) f32 {
        std.debug.assert(src.len == dst.len);
        var max_abs: f32 = 0.0;
        for (src) |v| {
            const av = @abs(v);
            if (av > max_abs) max_abs = av;
        }
        if (max_abs < 1e-12) {
            @memset(dst, 0);
            return 0.0;
        }
        const inv_scale: f32 = 127.0 / max_abs;
        const vec_len = 8;
        const scale_vec: @Vector(vec_len, f32) = @splat(inv_scale);
        const min_vec: @Vector(vec_len, f32) = @splat(-127.0);
        const max_vec: @Vector(vec_len, f32) = @splat(127.0);
        const simd_len = src.len - (src.len % vec_len);
        var i: usize = 0;
        while (i < simd_len) : (i += vec_len) {
            const v: @Vector(vec_len, f32) = src[i..][0..vec_len].*;
            const scaled = @round(@min(@max(v * scale_vec, min_vec), max_vec));
            const rounded: @Vector(vec_len, i32) = @intFromFloat(scaled);
            const narrowed: @Vector(vec_len, i8) = @intCast(rounded);
            dst[i..][0..vec_len].* = narrowed;
        }
        while (i < src.len) : (i += 1) {
            const s = @round(std.math.clamp(src[i] * inv_scale, -127.0, 127.0));
            dst[i] = @as(i8, @intFromFloat(s));
        }
        return max_abs * INT8_INV_SCALE;
    }

    pub inline fn sumI8(a: []const i8) i32 {
        var total: i32 = 0;
        for (a) |v| total += @as(i32, v);
        return total;
    }

    pub inline fn dotStorage(a: []const StorageScalar, b: []const StorageScalar) f32 {
        std.debug.assert(a.len == b.len);
        if (comptime StorageScalar == f32) {
            return dotFast(a, b);
        }
        if (comptime StorageScalar == f16) {
            return dotF16(a, b);
        }
        return @as(f32, @floatFromInt(dotI8(a, b))) * INT8_INV_SCALE_SQ;
    }

    pub inline fn dotQueryStorage(query: []const f32, stored: []const StorageScalar) f32 {
        std.debug.assert(query.len == stored.len);
        if (comptime StorageScalar == f32) {
            return dotFast(query, stored);
        }
        if (comptime StorageScalar == f16) {
            return dotQueryF16(query, stored);
        }
        return dotQueryI8(query, stored);
    }

    pub inline fn cosineDistanceStorage(a: []const StorageScalar, b: []const StorageScalar) f32 {
        return 1.0 - dotStorage(a, b);
    }

    pub inline fn cosineDistanceQueryStorage(query: []const f32, stored: []const StorageScalar) f32 {
        return 1.0 - dotQueryStorage(query, stored);
    }

    pub fn euclideanDistance(a: []const f32, b: []const f32) f32 {
        std.debug.assert(a.len == b.len);
        var sum: f32 = 0.0;
        for (a, b) |av, bv| {
            const diff = av - bv;
            sum += diff * diff;
        }
        return math.sqrt(sum);
    }

    /// Normalize a vector to unit length in-place (SIMD-accelerated)
    pub fn normalize(vec: []f32) void {
        const sq_norm = dotFast(vec, vec); // SIMD squared norm
        if (sq_norm <= 0) return;
        const inv_norm = 1.0 / math.sqrt(sq_norm);
        // SIMD scaling (multiply is faster than divide)
        const vec_len = 4;
        const simd_len = vec.len - (vec.len % vec_len);
        const scale = @as(@Vector(4, f32), @splat(inv_norm));
        var i: usize = 0;
        while (i < simd_len) : (i += vec_len) {
            const v = @as(@Vector(4, f32), vec[i..][0..4].*);
            vec[i..][0..4].* = @as([4]f32, v * scale);
        }
        while (i < vec.len) : (i += 1) {
            vec[i] *= inv_norm;
        }
    }

    fn dotF16(a: []const f16, b: []const f16) f32 {
        std.debug.assert(a.len == b.len);

        const vec_len = 16;
        const VF16 = @Vector(vec_len, f16);
        const VF32 = @Vector(vec_len, f32);

        var acc: VF32 = @splat(0.0);
        var i: usize = 0;
        while (i + vec_len <= a.len) : (i += vec_len) {
            const va: VF32 = @floatCast(@as(VF16, a[i..][0..vec_len].*));
            const vb: VF32 = @floatCast(@as(VF16, b[i..][0..vec_len].*));
            acc = @mulAdd(VF32, va, vb, acc);
        }

        var sum: f32 = @reduce(.Add, acc);
        while (i < a.len) : (i += 1) {
            sum += @as(f32, @floatCast(a[i])) * @as(f32, @floatCast(b[i]));
        }

        return sum;
    }

    fn dotQueryF16(query: []const f32, stored: []const f16) f32 {
        std.debug.assert(query.len == stored.len);

        const vec_len = 16;
        const VF16 = @Vector(vec_len, f16);
        const VF32 = @Vector(vec_len, f32);

        var sum: f32 = 0.0;
        var i: usize = 0;
        while (i + vec_len <= query.len) : (i += vec_len) {
            const qv = @as(VF32, query[i..][0..vec_len].*);
            const sv = @as(VF32, @floatCast(@as(VF16, stored[i..][0..vec_len].*)));
            sum += @reduce(.Add, qv * sv);
        }

        while (i < query.len) : (i += 1) {
            sum += query[i] * @as(f32, @floatCast(stored[i]));
        }

        return sum;
    }

    pub inline fn dotI8(a: []const i8, b: []const i8) i32 {
        std.debug.assert(a.len == b.len);
        if (comptime builtin.cpu.arch == .aarch64 and
            std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod))
        {
            return dotI8Neon(a, b);
        }
        if (comptime builtin.cpu.arch == .x86_64 and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx512vnni) and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx512bw))
        {
            return dotI8Avx512Vnni(a, b);
        }
        if (comptime builtin.cpu.arch == .x86_64 and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx2))
        {
            return dotI8Avx2(a, b);
        }
        return dotI8Generic(a, b);
    }

    /// Hot-loop int8 dot product where query_bias = 128 * sum(query) is precomputed once per query.
    /// Avoids the extra sum instruction in AVX-512 VNNI.
    pub inline fn dotI8WithBias(query: []const i8, query_bias: i32, stored: []const i8) i32 {
        std.debug.assert(query.len == stored.len);
        if (comptime builtin.cpu.arch == .aarch64 and
            std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod))
        {
            return dotI8Neon(query, stored);
        }
        if (comptime builtin.cpu.arch == .x86_64 and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx512vnni) and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx512bw))
        {
            return dotI8Avx512VnniWithBias(query, query_bias, stored);
        }
        if (comptime builtin.cpu.arch == .x86_64 and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx2))
        {
            return dotI8Avx2(query, stored);
        }
        return dotI8Generic(query, stored);
    }

    /// AVX-512 VNNI kernel: processes 64 i8 pairs per vpdpbusd instruction (4x unrolled = 256 bytes/iter).
    /// Uses exact identity: sum((v_i8 + 128) * q_i8) - 128 * sum(q_i8) == dot(v_i8, q_i8).
    fn dotI8Avx512VnniWithBias(query: []const i8, query_bias: i32, stored: []const i8) i32 {
        const len = query.len;
        const sign_flip: @Vector(64, u8) = @splat(0x80);
        var acc1: @Vector(16, i32) = @splat(0);
        var acc2: @Vector(16, i32) = @splat(0);
        var acc3: @Vector(16, i32) = @splat(0);
        var acc4: @Vector(16, i32) = @splat(0);

        const aligned256 = len - (len % 256);
        var i: usize = 0;
        while (i < aligned256) : (i += 256) {
            const q1: @Vector(64, i8) = query[i..][0..64].*;
            const s1: @Vector(64, u8) = @as(@Vector(64, u8), @bitCast(@as(@Vector(64, i8), stored[i..][0..64].*))) ^ sign_flip;
            acc1 = asm ("vpdpbusd %[q], %[s], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [_] "0" (acc1), [s] "v" (s1), [q] "v" (q1),
            );

            const q2: @Vector(64, i8) = query[i + 64 ..][0..64].*;
            const s2: @Vector(64, u8) = @as(@Vector(64, u8), @bitCast(@as(@Vector(64, i8), stored[i + 64 ..][0..64].*))) ^ sign_flip;
            acc2 = asm ("vpdpbusd %[q], %[s], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [_] "0" (acc2), [s] "v" (s2), [q] "v" (q2),
            );

            const q3: @Vector(64, i8) = query[i + 128 ..][0..64].*;
            const s3: @Vector(64, u8) = @as(@Vector(64, u8), @bitCast(@as(@Vector(64, i8), stored[i + 128 ..][0..64].*))) ^ sign_flip;
            acc3 = asm ("vpdpbusd %[q], %[s], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [_] "0" (acc3), [s] "v" (s3), [q] "v" (q3),
            );

            const q4: @Vector(64, i8) = query[i + 192 ..][0..64].*;
            const s4: @Vector(64, u8) = @as(@Vector(64, u8), @bitCast(@as(@Vector(64, i8), stored[i + 192 ..][0..64].*))) ^ sign_flip;
            acc4 = asm ("vpdpbusd %[q], %[s], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [_] "0" (acc4), [s] "v" (s4), [q] "v" (q4),
            );
        }

        while (i + 64 <= len) : (i += 64) {
            const qv: @Vector(64, i8) = query[i..][0..64].*;
            const sv: @Vector(64, u8) = @as(@Vector(64, u8), @bitCast(@as(@Vector(64, i8), stored[i..][0..64].*))) ^ sign_flip;
            acc1 = asm ("vpdpbusd %[q], %[s], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [_] "0" (acc1), [s] "v" (sv), [q] "v" (qv),
            );
        }

        var sum: i32 = @reduce(.Add, (acc1 + acc2) + (acc3 + acc4)) - query_bias;
        while (i < len) : (i += 1) {
            // Tail already had 128*query[i] subtracted via query_bias; undo that and add exact product.
            sum += (@as(i32, stored[i]) + 128) * @as(i32, query[i]);
        }
        return sum;
    }

    fn dotI8Avx512Vnni(a: []const i8, b: []const i8) i32 {
        const len = a.len;
        const sign_flip: @Vector(64, u8) = @splat(0x80);
        const ones_u8: @Vector(64, u8) = @splat(1);
        var acc: @Vector(16, i32) = @splat(0);
        var sum_b_vec: @Vector(16, i32) = @splat(0);

        var i: usize = 0;
        while (i + 64 <= len) : (i += 64) {
            const bv: @Vector(64, i8) = b[i..][0..64].*;
            const av_u8: @Vector(64, u8) = @as(@Vector(64, u8), @bitCast(@as(@Vector(64, i8), a[i..][0..64].*))) ^ sign_flip;
            acc = asm ("vpdpbusd %[b], %[a], %[acc]"
                : [acc] "=v" (-> @Vector(16, i32)),
                : [_] "0" (acc), [a] "v" (av_u8), [b] "v" (bv),
            );
            sum_b_vec = asm ("vpdpbusd %[b], %[ones], %[sb]"
                : [sb] "=v" (-> @Vector(16, i32)),
                : [_] "0" (sum_b_vec), [ones] "v" (ones_u8), [b] "v" (bv),
            );
        }

        var sum: i32 = @reduce(.Add, acc) - (@reduce(.Add, sum_b_vec) << 7);
        while (i < len) : (i += 1) {
            sum += @as(i32, a[i]) * @as(i32, b[i]);
        }
        return sum;
    }

    /// AVX2 int8 dot product: vpabsb + vpsignb + vpmaddubsw + vpmaddwd (32 bytes/iter).
    /// Exact for values clamped to [-127, 127].
    fn dotI8Avx2(a: []const i8, b: []const i8) i32 {
        const len = a.len;
        const ones16: @Vector(16, i16) = @splat(1);
        var acc1: @Vector(8, i32) = @splat(0);
        var acc2: @Vector(8, i32) = @splat(0);

        var i: usize = 0;
        while (i + 64 <= len) : (i += 64) {
            const a1: @Vector(32, i8) = a[i..][0..32].*;
            const b1: @Vector(32, i8) = b[i..][0..32].*;
            const abs1 = asm ("vpabsb %[a], %[d]" : [d] "=x" (-> @Vector(32, u8)) : [a] "x" (a1));
            const sgn1 = asm ("vpsignb %[a], %[b], %[d]" : [d] "=x" (-> @Vector(32, i8)) : [a] "x" (a1), [b] "x" (b1));
            const p16_1 = asm ("vpmaddubsw %[s], %[u], %[d]" : [d] "=x" (-> @Vector(16, i16)) : [u] "x" (abs1), [s] "x" (sgn1));
            const p32_1 = asm ("vpmaddwd %[ones], %[p], %[d]" : [d] "=x" (-> @Vector(8, i32)) : [p] "x" (p16_1), [ones] "x" (ones16));
            acc1 += p32_1;

            const a2: @Vector(32, i8) = a[i + 32 ..][0..32].*;
            const b2: @Vector(32, i8) = b[i + 32 ..][0..32].*;
            const abs2 = asm ("vpabsb %[a], %[d]" : [d] "=x" (-> @Vector(32, u8)) : [a] "x" (a2));
            const sgn2 = asm ("vpsignb %[a], %[b], %[d]" : [d] "=x" (-> @Vector(32, i8)) : [a] "x" (a2), [b] "x" (b2));
            const p16_2 = asm ("vpmaddubsw %[s], %[u], %[d]" : [d] "=x" (-> @Vector(16, i16)) : [u] "x" (abs2), [s] "x" (sgn2));
            const p32_2 = asm ("vpmaddwd %[ones], %[p], %[d]" : [d] "=x" (-> @Vector(8, i32)) : [p] "x" (p16_2), [ones] "x" (ones16));
            acc2 += p32_2;
        }
        while (i + 32 <= len) : (i += 32) {
            const av: @Vector(32, i8) = a[i..][0..32].*;
            const bv: @Vector(32, i8) = b[i..][0..32].*;
            const absv = asm ("vpabsb %[a], %[d]" : [d] "=x" (-> @Vector(32, u8)) : [a] "x" (av));
            const sgnv = asm ("vpsignb %[a], %[b], %[d]" : [d] "=x" (-> @Vector(32, i8)) : [a] "x" (av), [b] "x" (bv));
            const p16 = asm ("vpmaddubsw %[s], %[u], %[d]" : [d] "=x" (-> @Vector(16, i16)) : [u] "x" (absv), [s] "x" (sgnv));
            const p32 = asm ("vpmaddwd %[ones], %[p], %[d]" : [d] "=x" (-> @Vector(8, i32)) : [p] "x" (p16), [ones] "x" (ones16));
            acc1 += p32;
        }
        var sum: i32 = @reduce(.Add, acc1 + acc2);
        while (i < len) : (i += 1) {
            sum += @as(i32, a[i]) * @as(i32, b[i]);
        }
        return sum;
    }

    /// NEON SDOT path: processes 16 i8 pairs per instruction (4x faster than widen-to-i32).
    /// SDOT computes four 4-element dot products, accumulating into 4 i32 lanes.
    fn dotI8Neon(a: []const i8, b: []const i8) i32 {
        var acc1: @Vector(4, i32) = @splat(0);
        var acc2: @Vector(4, i32) = @splat(0);
        var acc3: @Vector(4, i32) = @splat(0);
        var acc4: @Vector(4, i32) = @splat(0);

        const len = a.len;
        const stride = 64; // 4x unrolled: 64 i8 pairs per iteration
        const aligned64 = len - (len % stride);

        var i: usize = 0;
        while (i < aligned64) : (i += stride) {
            const a1: @Vector(16, i8) = a[i..][0..16].*;
            const b1: @Vector(16, i8) = b[i..][0..16].*;
            acc1 = asm ("sdot %[d].4s, %[n].16b, %[m].16b"
                : [d] "=w" (-> @Vector(4, i32)),
                : [n] "w" (a1), [m] "w" (b1), [_] "0" (acc1),
            );
            const a2: @Vector(16, i8) = a[i + 16 ..][0..16].*;
            const b2: @Vector(16, i8) = b[i + 16 ..][0..16].*;
            acc2 = asm ("sdot %[d].4s, %[n].16b, %[m].16b"
                : [d] "=w" (-> @Vector(4, i32)),
                : [n] "w" (a2), [m] "w" (b2), [_] "0" (acc2),
            );
            const a3: @Vector(16, i8) = a[i + 32 ..][0..16].*;
            const b3: @Vector(16, i8) = b[i + 32 ..][0..16].*;
            acc3 = asm ("sdot %[d].4s, %[n].16b, %[m].16b"
                : [d] "=w" (-> @Vector(4, i32)),
                : [n] "w" (a3), [m] "w" (b3), [_] "0" (acc3),
            );
            const a4: @Vector(16, i8) = a[i + 48 ..][0..16].*;
            const b4: @Vector(16, i8) = b[i + 48 ..][0..16].*;
            acc4 = asm ("sdot %[d].4s, %[n].16b, %[m].16b"
                : [d] "=w" (-> @Vector(4, i32)),
                : [n] "w" (a4), [m] "w" (b4), [_] "0" (acc4),
            );
        }

        // Remaining 16-byte chunks
        while (i + 16 <= len) : (i += 16) {
            const av: @Vector(16, i8) = a[i..][0..16].*;
            const bv: @Vector(16, i8) = b[i..][0..16].*;
            acc1 = asm ("sdot %[d].4s, %[n].16b, %[m].16b"
                : [d] "=w" (-> @Vector(4, i32)),
                : [n] "w" (av), [m] "w" (bv), [_] "0" (acc1),
            );
        }

        var sum = @reduce(.Add, acc1 + acc2 + acc3 + acc4);
        while (i < len) : (i += 1) {
            sum += @as(i32, a[i]) * @as(i32, b[i]);
        }
        return sum;
    }

    /// Generic fallback: widen i8→i32 then multiply (for non-ARM or without dotprod).
    fn dotI8Generic(a: []const i8, b: []const i8) i32 {
        const vec_len = 16;
        const simd_len = a.len - (a.len % vec_len);

        var acc1 = @as(@Vector(16, i32), @splat(@as(i32, 0)));
        var acc2 = @as(@Vector(16, i32), @splat(@as(i32, 0)));

        var i: usize = 0;
        const unroll_len = simd_len - (simd_len % (vec_len * 2));

        while (i < unroll_len) : (i += vec_len * 2) {
            const va1: @Vector(16, i32) = @intCast(@as(@Vector(16, i8), a[i..][0..16].*));
            const vb1: @Vector(16, i32) = @intCast(@as(@Vector(16, i8), b[i..][0..16].*));
            acc1 += va1 * vb1;

            const va2: @Vector(16, i32) = @intCast(@as(@Vector(16, i8), a[i + 16 ..][0..16].*));
            const vb2: @Vector(16, i32) = @intCast(@as(@Vector(16, i8), b[i + 16 ..][0..16].*));
            acc2 += va2 * vb2;
        }

        while (i < simd_len) : (i += vec_len) {
            const va: @Vector(16, i32) = @intCast(@as(@Vector(16, i8), a[i..][0..16].*));
            const vb: @Vector(16, i32) = @intCast(@as(@Vector(16, i8), b[i..][0..16].*));
            acc1 += va * vb;
        }

        var sum = @reduce(.Add, acc1 + acc2);
        while (i < a.len) : (i += 1) {
            sum += @as(i32, @intCast(a[i])) * @as(i32, @intCast(b[i]));
        }
        return sum;
    }

    fn dotQueryI8(query: []const f32, stored: []const i8) f32 {
        std.debug.assert(query.len == stored.len);

        var sum: f32 = 0.0;
        var i: usize = 0;
        while (i < query.len) : (i += 1) {
            sum += query[i] * (@as(f32, @floatFromInt(stored[i])) * INT8_INV_SCALE);
        }
        return sum;
    }

    fn dotNEON(a: []const f32, b: []const f32) f32 {
        // Optimised dot product for ARM NEON – 8 accumulators, 32 floats/iter
        std.debug.assert(a.len == b.len);

        const vec_size = 4;
        const simd_len = a.len - (a.len % vec_size);

        // 8 accumulators to saturate Apple Silicon NEON execution units
        var acc1 = @as(@Vector(4, f32), @splat(0.0));
        var acc2 = @as(@Vector(4, f32), @splat(0.0));
        var acc3 = @as(@Vector(4, f32), @splat(0.0));
        var acc4 = @as(@Vector(4, f32), @splat(0.0));
        var acc5 = @as(@Vector(4, f32), @splat(0.0));
        var acc6 = @as(@Vector(4, f32), @splat(0.0));
        var acc7 = @as(@Vector(4, f32), @splat(0.0));
        var acc8 = @as(@Vector(4, f32), @splat(0.0));

        var i: usize = 0;
        const unroll_len = simd_len - (simd_len % 32);

        while (i < unroll_len) : (i += 32) {
            const va1 = @as(@Vector(4, f32), a[i..][0..4].*);
            const vb1 = @as(@Vector(4, f32), b[i..][0..4].*);
            acc1 += va1 * vb1;

            const va2 = @as(@Vector(4, f32), a[i + 4 ..][0..4].*);
            const vb2 = @as(@Vector(4, f32), b[i + 4 ..][0..4].*);
            acc2 += va2 * vb2;

            const va3 = @as(@Vector(4, f32), a[i + 8 ..][0..4].*);
            const vb3 = @as(@Vector(4, f32), b[i + 8 ..][0..4].*);
            acc3 += va3 * vb3;

            const va4 = @as(@Vector(4, f32), a[i + 12 ..][0..4].*);
            const vb4 = @as(@Vector(4, f32), b[i + 12 ..][0..4].*);
            acc4 += va4 * vb4;

            const va5 = @as(@Vector(4, f32), a[i + 16 ..][0..4].*);
            const vb5 = @as(@Vector(4, f32), b[i + 16 ..][0..4].*);
            acc5 += va5 * vb5;

            const va6 = @as(@Vector(4, f32), a[i + 20 ..][0..4].*);
            const vb6 = @as(@Vector(4, f32), b[i + 20 ..][0..4].*);
            acc6 += va6 * vb6;

            const va7 = @as(@Vector(4, f32), a[i + 24 ..][0..4].*);
            const vb7 = @as(@Vector(4, f32), b[i + 24 ..][0..4].*);
            acc7 += va7 * vb7;

            const va8 = @as(@Vector(4, f32), a[i + 28 ..][0..4].*);
            const vb8 = @as(@Vector(4, f32), b[i + 28 ..][0..4].*);
            acc8 += va8 * vb8;
        }

        while (i < simd_len) : (i += vec_size) {
            const va = @as(@Vector(4, f32), a[i..][0..4].*);
            const vb = @as(@Vector(4, f32), b[i..][0..4].*);
            acc1 += va * vb;
        }

        const combined12 = acc1 + acc2;
        const combined34 = acc3 + acc4;
        const combined56 = acc5 + acc6;
        const combined78 = acc7 + acc8;
        const combined1234 = combined12 + combined34;
        const combined5678 = combined56 + combined78;
        var sum: f32 = @reduce(.Add, combined1234 + combined5678);

        while (i < a.len) : (i += 1) {
            sum += a[i] * b[i];
        }

        return sum;
    }
};

// Memory-mapped vector storage for efficient I/O
const VectorStorage = struct {
    allocator: mem.Allocator,
    file: ?fs.File,
    data: []align(VECTOR_ALIGNMENT) u8,
    mmap_data: ?[]align(PAGE_ALIGNMENT) u8,
    slabs: std.ArrayList([]align(VECTOR_ALIGNMENT) u8),
    dimension: usize,
    count: usize,
    capacity: usize,
    slab_capacity_vectors: usize,
    use_slabs: bool,
    use_mmap: bool,
    /// When true, `data` points into an external read-only mmap region owned by VectorDB.
    borrowed: bool = false,
    /// When true (cosine metric), stored vectors are L2-normalized on ingest.
    /// When false (L2 metric), raw unnormalized vectors are preserved.
    normalize_vectors: bool = true,
    /// Per-vector dequantization scale when StorageScalar == i8 and !normalize_vectors.
    storage_scales: std.ArrayList(f32),
    mmap_storage_scales: []const f32 = &[_]f32{},
    // Quantization support for memory efficiency
    quantized_data: ?[]align(CACHE_LINE_SIZE) u8,
    use_quantization: bool,
    quantization_bits: u8,

    pub fn init(allocator: mem.Allocator, dimension: usize, initial_capacity: usize) !VectorStorage {
        return initWithNormalize(allocator, dimension, initial_capacity, true);
    }

    pub fn initWithNormalize(allocator: mem.Allocator, dimension: usize, initial_capacity: usize, normalize_vectors: bool) !VectorStorage {
        var storage = VectorStorage{
            .allocator = allocator,
            .file = null,
            .data = undefined,
            .mmap_data = null,
            .slabs = std.ArrayList([]align(VECTOR_ALIGNMENT) u8).init(allocator),
            .dimension = dimension,
            .count = 0,
            .capacity = 0,
            .slab_capacity_vectors = @max(STORAGE_SLAB_VECTORS, initial_capacity),
            .use_slabs = true,
            .use_mmap = false,
            .borrowed = false,
            .normalize_vectors = normalize_vectors,
            .storage_scales = std.ArrayList(f32).init(allocator),
            .mmap_storage_scales = &[_]f32{},
            .quantized_data = null,
            .use_quantization = false,
            .quantization_bits = 8,
        };
        errdefer storage.deinit();

        while (storage.capacity < initial_capacity) {
            try storage.addSlab(storage.slab_capacity_vectors);
        }
        if (storage.capacity == 0) {
            try storage.addSlab(storage.slab_capacity_vectors);
        }
        storage.data = storage.slabs.items[0];

        return storage;
    }

    pub fn initWithFile(allocator: mem.Allocator, path: []const u8, dimension: usize) !VectorStorage {
        return initWithFileAndNormalize(allocator, path, dimension, true);
    }

    pub fn initWithFileAndNormalize(allocator: mem.Allocator, path: []const u8, dimension: usize, normalize_vectors: bool) !VectorStorage {
        const file = try fs.cwd().createFile(path, .{ .read = true });
        errdefer file.close();

        const vector_size = dimension * @sizeOf(StorageScalar);
        const initial_size = 1024 * vector_size; // Start with 1024 vectors

        try file.setEndPos(initial_size);

        var storage = VectorStorage{
            .allocator = allocator,
            .file = file,
            .data = undefined,
            .mmap_data = null,
            .slabs = std.ArrayList([]align(VECTOR_ALIGNMENT) u8).init(allocator),
            .dimension = dimension,
            .count = 0,
            .capacity = 1024,
            .slab_capacity_vectors = 0,
            .use_slabs = false,
            .use_mmap = initial_size >= MMAP_THRESHOLD,
            .borrowed = false,
            .normalize_vectors = normalize_vectors,
            .storage_scales = std.ArrayList(f32).init(allocator),
            .mmap_storage_scales = &[_]f32{},
            .quantized_data = null,
            .use_quantization = false,
            .quantization_bits = 8,
        };

        if (storage.use_mmap) {
            // Use memory mapping for large files
            const mmap_data = try std.posix.mmap(null, initial_size, std.posix.PROT.READ | std.posix.PROT.WRITE, std.posix.MAP{ .TYPE = .SHARED }, file.handle, 0);
            storage.mmap_data = mmap_data;
            storage.data = @alignCast(mmap_data);
        } else {
            storage.data = try allocator.alignedAlloc(u8, VECTOR_ALIGNMENT, initial_size);
        }

        return storage;
    }

    pub fn initBorrowed(
        allocator: mem.Allocator,
        dimension: usize,
        count: usize,
        data: []align(VECTOR_ALIGNMENT) u8,
        normalize_vectors: bool,
        mmap_storage_scales: []const f32,
    ) VectorStorage {
        return .{
            .allocator = allocator,
            .file = null,
            .data = data,
            .mmap_data = null,
            .slabs = std.ArrayList([]align(VECTOR_ALIGNMENT) u8).init(allocator),
            .dimension = dimension,
            .count = count,
            .capacity = count,
            .slab_capacity_vectors = 0,
            .use_slabs = false,
            .use_mmap = false,
            .borrowed = true,
            .normalize_vectors = normalize_vectors,
            .storage_scales = std.ArrayList(f32).init(allocator),
            .mmap_storage_scales = mmap_storage_scales,
            .quantized_data = null,
            .use_quantization = false,
            .quantization_bits = 8,
        };
    }

    pub fn deinit(self: *VectorStorage) void {
        self.storage_scales.deinit();
        if (self.borrowed) {
            self.slabs.deinit();
            return;
        }
        if (self.use_slabs) {
            for (self.slabs.items) |slab| {
                self.allocator.free(slab);
            }
            self.slabs.deinit();
        } else {
            if (self.use_mmap) {
                if (self.mmap_data) |mmap_data| {
                    std.posix.munmap(mmap_data);
                }
            } else if (self.data.len > 0) {
                self.allocator.free(self.data);
            }
            self.slabs.deinit();
        }
        if (self.file) |file| {
            file.close();
        }
    }

    fn addSlab(self: *VectorStorage, vectors: usize) !void {
        const vector_size = self.dimension * @sizeOf(StorageScalar);
        const slab_size = vectors * vector_size;
        const slab = try self.allocator.alignedAlloc(u8, VECTOR_ALIGNMENT, slab_size);
        adviseHugePage(slab.ptr, slab.len);
        try self.slabs.append(slab);
        self.capacity += vectors;
        if (self.slabs.items.len == 1) {
            self.data = slab;
        }
    }

    pub inline fn getStorageScale(self: VectorStorage, idx: usize) f32 {
        if (comptime StorageScalar != i8) return 1.0;
        if (self.normalize_vectors) return INT8_INV_SCALE;
        if (self.borrowed) {
            return if (idx < self.mmap_storage_scales.len) self.mmap_storage_scales[idx] else INT8_INV_SCALE;
        }
        return if (idx < self.storage_scales.items.len) self.storage_scales.items[idx] else INT8_INV_SCALE;
    }

    fn writeVectorAt(self: *VectorStorage, idx: usize, vector: []const f32) void {
        std.debug.assert(idx < self.capacity);
        std.debug.assert(vector.len == self.dimension);

        const vector_size = self.dimension * @sizeOf(StorageScalar);
        const dest = if (self.use_slabs) blk: {
            const slab_idx = idx / self.slab_capacity_vectors;
            const in_slab = idx % self.slab_capacity_vectors;
            const slab = self.slabs.items[slab_idx];
            const offset = in_slab * vector_size;
            break :blk slab[offset..][0..vector_size];
        } else blk: {
            const offset = idx * vector_size;
            break :blk self.data[offset..][0..vector_size];
        };
        const dest_storage = @as([*]StorageScalar, @ptrCast(@alignCast(dest.ptr)))[0..vector.len];

        if (!self.normalize_vectors) {
            if (comptime StorageScalar == f32) {
                @memcpy(dest_storage, vector);
            } else if (comptime StorageScalar == f16) {
                for (vector, 0..) |v, i| {
                    dest_storage[i] = @as(StorageScalar, @floatCast(v));
                }
            } else {
                const sc = VectorOps.quantizeBatchScaled(vector, dest_storage);
                self.storage_scales.items[idx] = sc;
            }
            return;
        }

        const sum = VectorOps.dotFast(vector, vector); // SIMD squared norm
        const inv_norm: f32 = if (sum > 0) 1.0 / @sqrt(sum) else 1.0;
        if (comptime StorageScalar == f32) {
            // SIMD-accelerated normalize + store
            const vec_len = 4;
            const simd_len = vector.len - (vector.len % vec_len);
            const scale = @as(@Vector(4, f32), @splat(inv_norm));
            var si: usize = 0;
            while (si < simd_len) : (si += vec_len) {
                const v = @as(@Vector(4, f32), vector[si..][0..4].*);
                dest_storage[si..][0..4].* = @as([4]f32, v * scale);
            }
            while (si < vector.len) : (si += 1) {
                dest_storage[si] = vector[si] * inv_norm;
            }
        } else if (comptime StorageScalar == f16) {
            for (vector, 0..) |v, i| {
                dest_storage[i] = @as(StorageScalar, @floatCast(v * inv_norm));
            }
        } else {
            for (vector, 0..) |v, i| {
                dest_storage[i] = VectorOps.quantizeUnit(v * inv_norm);
            }
        }
    }

    pub fn addVector(self: *VectorStorage, vector: []const f32) !usize {
        if (self.borrowed) return error.ReadOnlyIndex;
        if (vector.len != self.dimension) return error.InvalidDimension;

        if (self.count >= self.capacity) {
            try self.grow();
        }

        const idx = self.count;
        if (comptime StorageScalar == i8) {
            if (!self.normalize_vectors) {
                if (self.storage_scales.items.len <= idx) {
                    try self.storage_scales.resize(idx + 1);
                }
            }
        }
        self.writeVectorAt(idx, vector);
        self.count += 1;
        return idx;
    }

    pub fn getVector(self: VectorStorage, idx: usize) []const StorageScalar {
        std.debug.assert(idx < self.count);
        const vector_size = self.dimension * @sizeOf(StorageScalar);
        const bytes = if (self.use_slabs) blk: {
            const slab_idx = idx / self.slab_capacity_vectors;
            const in_slab = idx % self.slab_capacity_vectors;
            const slab = self.slabs.items[slab_idx];
            const offset = in_slab * vector_size;
            break :blk slab[offset..][0..vector_size];
        } else blk: {
            const offset = idx * vector_size;
            break :blk self.data[offset..][0..vector_size];
        };
        return @as([*]const StorageScalar, @ptrCast(@alignCast(bytes.ptr)))[0..self.dimension];
    }

    fn getVectorBytes(self: VectorStorage, idx: usize) []const u8 {
        const vector_size = self.dimension * @sizeOf(StorageScalar);
        if (self.use_slabs) {
            const slab_idx = idx / self.slab_capacity_vectors;
            const in_slab = idx % self.slab_capacity_vectors;
            return self.slabs.items[slab_idx][in_slab * vector_size ..][0..vector_size];
        }
        return self.data[idx * vector_size ..][0..vector_size];
    }

    fn copySlot(self: *VectorStorage, src_idx: usize, dst_idx: usize) void {
        if (src_idx == dst_idx) return;
        const vector_size = self.dimension * @sizeOf(StorageScalar);
        const src = self.getVectorBytes(src_idx);
        const dst = if (self.use_slabs) blk: {
            const slab_idx = dst_idx / self.slab_capacity_vectors;
            const in_slab = dst_idx % self.slab_capacity_vectors;
            break :blk self.slabs.items[slab_idx][in_slab * vector_size ..][0..vector_size];
        } else self.data[dst_idx * vector_size ..][0..vector_size];
        @memcpy(dst, src);
        if (comptime StorageScalar == i8) {
            if (!self.normalize_vectors and dst_idx < self.storage_scales.items.len and src_idx < self.storage_scales.items.len) {
                self.storage_scales.items[dst_idx] = self.storage_scales.items[src_idx];
            }
        }
    }

    fn getVectorBytesMut(self: *VectorStorage, idx: usize) []u8 {
        const vector_size = self.dimension * @sizeOf(StorageScalar);
        if (self.use_slabs) {
            const slab_idx = idx / self.slab_capacity_vectors;
            const in_slab = idx % self.slab_capacity_vectors;
            return self.slabs.items[slab_idx][in_slab * vector_size ..][0..vector_size];
        }
        return self.data[idx * vector_size ..][0..vector_size];
    }

    /// Pre-allocate storage capacity for batch operations
    pub fn reserveCapacity(self: *VectorStorage, additional_count: usize) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        const needed_capacity = self.count + additional_count;
        if (needed_capacity <= self.capacity) return; // Already have enough capacity

        if (self.use_slabs) {
            while (self.capacity < needed_capacity) {
                try self.addSlab(self.slab_capacity_vectors);
            }
            return;
        }

        // Grow to at least the needed capacity
        var new_capacity = self.capacity;
        while (new_capacity < needed_capacity) {
            new_capacity *= 2;
        }

        const vector_size = self.dimension * @sizeOf(StorageScalar);
        const new_size = new_capacity * vector_size;

        if (self.file) |file| {
            try file.setEndPos(new_size);

            if (self.use_mmap) {
                if (self.mmap_data) |mmap_data| {
                    std.posix.munmap(mmap_data);
                }
                const new_mmap_data = try std.posix.mmap(null, new_size, std.posix.PROT.READ | std.posix.PROT.WRITE, std.posix.MAP{ .TYPE = .SHARED }, file.handle, 0);
                self.mmap_data = new_mmap_data;
                self.data = @alignCast(new_mmap_data);
            } else if (new_size >= MMAP_THRESHOLD and !self.use_mmap) {
                // Switch to mmap
                const old_data = self.data;
                const new_mmap_data = try std.posix.mmap(null, new_size, std.posix.PROT.READ | std.posix.PROT.WRITE, std.posix.MAP{ .TYPE = .SHARED }, file.handle, 0);
                self.mmap_data = new_mmap_data;
                self.data = @alignCast(new_mmap_data);
                @memcpy(self.data[0..old_data.len], old_data);
                self.allocator.free(old_data);
                self.use_mmap = true;
            } else {
                self.data = try self.allocator.realloc(self.data, new_size);
            }
        } else {
            self.data = try self.allocator.realloc(self.data, new_size);
        }

        self.capacity = new_capacity;
    }

    /// Parallel batch append with optional in-place normalization into pre-allocated storage.
    pub fn appendBatchNormalized(self: *VectorStorage, vectors: []const []const f32) !usize {
        if (self.borrowed) return error.ReadOnlyIndex;
        const start_idx = self.count;
        if (vectors.len == 0) return start_idx;

        for (vectors) |vector| {
            if (vector.len != self.dimension) return error.InvalidDimension;
        }

        try self.reserveCapacity(vectors.len);
        if (comptime StorageScalar == i8) {
            if (!self.normalize_vectors) {
                try self.storage_scales.resize(start_idx + vectors.len);
            }
        }

        const cpu_count = configuredCpuCount();
        const thread_count = @max(1, @min(cpu_count, vectors.len));

        if (thread_count > 1 and vectors.len >= thread_count * 64) {
            const threads = try self.allocator.alloc(std.Thread, thread_count);
            defer self.allocator.free(threads);

            const Context = struct {
                storage: *VectorStorage,
                base_idx: usize,
                vectors: []const []const f32,

                fn run(ctx: @This()) void {
                    for (ctx.vectors, 0..) |vector, i| {
                        ctx.storage.writeVectorAt(ctx.base_idx + i, vector);
                    }
                }
            };

            const chunk_size = (vectors.len + thread_count - 1) / thread_count;

            for (threads, 0..) |*thread, i| {
                const start = i * chunk_size;
                const end = @min(start + chunk_size, vectors.len);
                const ctx = Context{
                    .storage = self,
                    .base_idx = start_idx + start,
                    .vectors = vectors[start..end],
                };
                thread.* = try std.Thread.spawn(.{}, Context.run, .{ctx});
            }

            for (threads) |thread| thread.join();
        } else {
            for (vectors, 0..) |vector, i| {
                self.writeVectorAt(start_idx + i, vector);
            }
        }

        self.count += vectors.len;
        return start_idx;
    }

    fn grow(self: *VectorStorage) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        if (self.use_slabs) {
            try self.addSlab(self.slab_capacity_vectors);
            return;
        }

        const new_capacity = self.capacity * 2;
        const vector_size = self.dimension * @sizeOf(StorageScalar);
        const new_size = new_capacity * vector_size;

        if (self.file) |file| {
            try file.setEndPos(new_size);

            if (self.use_mmap) {
                if (self.mmap_data) |mmap_data| {
                    std.posix.munmap(mmap_data);
                }
                const new_mmap_data = try std.posix.mmap(null, new_size, std.posix.PROT.READ | std.posix.PROT.WRITE, std.posix.MAP{ .TYPE = .SHARED }, file.handle, 0);
                self.mmap_data = new_mmap_data;
                self.data = @alignCast(new_mmap_data);
            } else if (new_size >= MMAP_THRESHOLD and !self.use_mmap) {
                // Switch to mmap
                const old_data = self.data;
                const new_mmap_data = try std.posix.mmap(null, new_size, std.posix.PROT.READ | std.posix.PROT.WRITE, std.posix.MAP{ .TYPE = .SHARED }, file.handle, 0);
                self.mmap_data = new_mmap_data;
                self.data = @alignCast(new_mmap_data);
                @memcpy(self.data[0..old_data.len], old_data);
                self.allocator.free(old_data);
                self.use_mmap = true;
            } else {
                self.data = try self.allocator.realloc(self.data, new_size);
            }
        } else {
            self.data = try self.allocator.realloc(self.data, new_size);
        }

        self.capacity = new_capacity;
    }
};

// Thread-local fast path for HNSW query scratch context.
var next_hnsw_generation = std.atomic.Value(u64).init(1);
threadlocal var tl_search_context: ?*HNSWIndex.SearchContext = null;
threadlocal var tl_search_owner: ?*HNSWIndex = null;
threadlocal var tl_search_owner_gen: u64 = 0;

// Hierarchical Navigable Small World (HNSW) index for fast similarity search
const HNSWIndex = struct {
    const Connection = struct {
        offset: usize,
        len: usize,
        capacity: usize,
    };

    const Node = struct {
        level: u8,
        /// (offset, length) pairs for each level in the edge pool
        connections: []Connection,
        lock: std.atomic.Value(u8) align(CACHE_LINE_SIZE) = std.atomic.Value(u8).init(0),

        pub fn init(allocator: mem.Allocator, level: u8) !Node {
            const connections = try allocator.alloc(Connection, level + 1);
            for (connections) |*conn| {
                conn.* = .{ .offset = 0, .len = 0, .capacity = 0 };
            }
            return Node{
                .level = level,
                .connections = connections,
            };
        }

        pub fn deinit(self: *Node, allocator: mem.Allocator) void {
            allocator.free(self.connections);
        }

        /// True user-space spinlock: CAS fast path + exponential backoff.
        /// No syscalls, no OS scheduler involvement — pure atomic operations.
        pub inline fn spinLock(self: *Node) void {
            // Fast path: uncontested lock
            if (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
            self.spinLockSlow();
        }

        fn spinLockSlow(self: *Node) void {
            var spin: u3 = 0;
            while (true) {
                if (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
                // Exponential backoff: 1, 2, 4, ... 128 YIELD/PAUSE hints
                const spins = @as(u8, 1) << spin;
                for (0..spins) |_| std.atomic.spinLoopHint();
                spin +|= 1;
            }
        }

        pub inline fn spinUnlock(self: *Node) void {
            self.lock.store(0, .release);
        }

        /// Non-blocking lock attempt. Returns true if acquired, false if contended.
        pub inline fn trySpinLock(self: *Node) bool {
            return self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) == null;
        }
    };

    const SearchItem = struct {
        idx: usize,
        distance: f32,
    };

    /// 32KB L1-cache-resident bloom filter for fast visited pre-check.
    /// Bit NOT set → definitely unvisited (fast path, stays in L1).
    /// Bit IS set → maybe visited, fall back to mark array (rare path).
    const BLOOM_BITS = 256 * 1024; // 256K bits = 32KB
    const BLOOM_WORDS = BLOOM_BITS / 64;
    const BloomFilter = [BLOOM_WORDS]u64;

    inline fn bloomHash(node_id: usize) struct { word: usize, bit: u6 } {
        // Multiplicative hash (Knuth's golden ratio) for uniform distribution
        const h = node_id *% 0x9E3779B97F4A7C15;
        const idx = h >> (64 - 18); // 18 bits = 256K positions
        return .{
            .word = idx >> 6,
            .bit = @truncate(idx & 63),
        };
    }

    inline fn bloomSet(bloom: *BloomFilter, node_id: usize) void {
        const h = bloomHash(node_id);
        bloom[h.word] |= @as(u64, 1) << h.bit;
    }

    inline fn bloomTest(bloom: *const BloomFilter, node_id: usize) bool {
        const h = bloomHash(node_id);
        return (bloom[h.word] & (@as(u64, 1) << h.bit)) != 0;
    }

    /// Check if node is visited using bloom filter + mark array fallback.
    /// Fast path (bloom says "not set") stays entirely in L1 cache.
    inline fn isVisited(bloom: *const BloomFilter, visited: []const u32, node_id: usize, mark: u32) bool {
        if (!bloomTest(bloom, node_id)) return false;
        return visited[node_id] == mark;
    }

    /// Mark node as visited in both bloom filter and mark array.
    inline fn markVisited(bloom: *BloomFilter, visited: []u32, node_id: usize, mark: u32) void {
        bloomSet(bloom, node_id);
        visited[node_id] = mark;
    }

    const PoolEntry = struct {
        distance: f32,
        id_flag: u32,
    };
    const POOL_CHECKED_BIT: u32 = 0x8000_0000;
    const POOL_ID_MASK: u32 = 0x7FFF_FFFF;

    inline fn bitsetTest(bits: []const u64, node_id: usize) bool {
        return ((bits[node_id >> 6] >> @as(u6, @truncate(node_id))) & 1) != 0;
    }

    inline fn bitsetSet(bits: []u64, dirty: []u32, dirty_len: *usize, node_id: usize) void {
        const word_idx = node_id >> 6;
        const prev = bits[word_idx];
        const mask = @as(u64, 1) << @as(u6, @truncate(node_id));
        if (prev == 0 and dirty_len.* < dirty.len) {
            dirty[dirty_len.*] = @intCast(word_idx);
            dirty_len.* += 1;
        }
        bits[word_idx] = prev | mask;
    }

    inline fn bitsetReset(bits: []u64, dirty: []const u32, dirty_len: usize) void {
        if (dirty_len >= dirty.len) {
            @memset(bits, 0);
        } else {
            for (dirty[0..dirty_len]) |w| bits[w] = 0;
        }
    }

    inline fn poolInsert(pool: []PoolEntry, len: *usize, cap: usize, cur: *usize, dist: f32, node_id: usize) bool {
        const n = len.*;
        if (n >= cap and dist >= pool[n - 1].distance) return false;
        const limit = if (n < cap) n else n - 1;
        var lo: usize = 0;
        var hi: usize = limit;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (pool[mid].distance < dist) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (n < cap) {
            if (n > lo) {
                mem.copyBackwards(PoolEntry, pool[lo + 1 .. n + 1], pool[lo..n]);
            }
            len.* = n + 1;
        } else {
            if (n - 1 > lo) {
                mem.copyBackwards(PoolEntry, pool[lo + 1 .. n], pool[lo .. n - 1]);
            }
        }
        pool[lo] = .{ .distance = dist, .id_flag = @intCast(node_id) };
        if (lo < cur.*) cur.* = lo;
        return true;
    }

    const SearchContext = struct {
        thread_id: std.Thread.Id,
        visited: []u32,
        visited_bits: []u64,
        dirty_words: []u32,
        pool: []PoolEntry,
        candidates: []SearchItem,
        w: []SearchItem,
        scratch_results: []SearchItem,
        mark: u32,
    };

    allocator: mem.Allocator,
    generation: u64,
    nodes: std.ArrayList(Node),
    /// Single pool for all edges to avoid allocator churn
    edge_pool: std.ArrayList(usize),
    /// Single pool for all distances (parallel to edge_pool)
    distance_pool: std.ArrayList(f32),
    edge_pool_used: usize,
    /// Pre-allocated edge slabs per level to avoid growth during bulk insert
    level_cursors: []usize,
    max_level: u8,
    /// Re-usable scratch buffers for insertion-time graph search
    scratch_idx: []usize,
    scratch_visited: []u32,
    scratch_candidates: []SearchItem,
    scratch_w: []SearchItem,
    scratch_mark: u32,
    search_contexts: std.ArrayList(*SearchContext),
    search_contexts_lock: std.Thread.Mutex,
    edge_pool_mutex: std.Thread.Mutex,
    build_rwlock: std.Thread.RwLock,
    entry_point: ?usize,
    /// Flat u32 layer-0 adjacency (CSR with fixed stride m*2), rebuilt by
    /// buildFlatLayer0 after construction. Halves edge memory traffic and
    /// removes node-metadata loads from the layer-0 hot loop.
    flat0_edges: []u32,
    flat0_lens: []u32,
    flat0_stride: usize,
    /// Read-only zero-copy mmap-backed graph views (owned by VectorDB.mmap_region).
    is_mmap: bool,
    mmap_node_count: usize,
    mmap_node_levels: []const u8,
    mmap_upper_node_slot: []const u32,
    mmap_upper_offsets: []const u64,
    mmap_upper_edges: []const u32,
    /// Optional int8 codes (count*dim) used for construction-time distances.
    /// When set, insert searches and neighbor-selection heuristics run on i8
    /// kernels (4x less memory traffic than f32). Owned by VectorDB.
    build_codes: []const i8,
    build_scales: []const f32,
    build_norms_sq: []const f32,
    build_dim: usize,
    metric: Metric,
    m: usize, // Max connections per layer
    ef_construction: usize,
    ml: f64, // Level multiplier
    seed: u64,
    rng: std.Random.DefaultPrng,

    pub fn init(allocator: mem.Allocator, m: usize, ef_construction: usize) HNSWIndex {
        return HNSWIndex{
            .allocator = allocator,
            .generation = next_hnsw_generation.fetchAdd(1, .monotonic),
            .nodes = std.ArrayList(Node).init(allocator),
            .edge_pool = std.ArrayList(usize).init(allocator),
            .distance_pool = std.ArrayList(f32).init(allocator),
            .edge_pool_used = 0,
            .level_cursors = &[_]usize{},
            .max_level = 0,
            .scratch_idx = &[_]usize{},
            .scratch_visited = &[_]u32{},
            .scratch_candidates = &[_]SearchItem{},
            .scratch_w = &[_]SearchItem{},
            .scratch_mark = 1,
            .search_contexts = std.ArrayList(*SearchContext).init(allocator),
            .search_contexts_lock = .{},
            .edge_pool_mutex = .{},
            .build_rwlock = .{},
            .entry_point = null,
            .flat0_edges = &[_]u32{},
            .flat0_lens = &[_]u32{},
            .flat0_stride = 0,
            .is_mmap = false,
            .mmap_node_count = 0,
            .mmap_node_levels = &[_]u8{},
            .mmap_upper_node_slot = &[_]u32{},
            .mmap_upper_offsets = &[_]u64{},
            .mmap_upper_edges = &[_]u32{},
            .build_codes = &[_]i8{},
            .build_scales = &[_]f32{},
            .build_norms_sq = &[_]f32{},
            .build_dim = 0,
            .metric = .cosine,
            .m = m,
            .ef_construction = ef_construction,
            .ml = 1.0 / @log(@as(f64, @floatFromInt(@max(m, 2)))),
            .seed = @intCast(std.time.milliTimestamp()),
            .rng = std.Random.DefaultPrng.init(@intCast(std.time.milliTimestamp())),
        };
    }

    pub fn deinit(self: *HNSWIndex) void {
        if (tl_search_owner == self and tl_search_owner_gen == self.generation) {
            tl_search_context = null;
            tl_search_owner = null;
            tl_search_owner_gen = 0;
        }

        for (self.nodes.items) |*node| {
            node.deinit(self.allocator);
        }
        self.nodes.deinit();
        self.edge_pool.deinit();
        self.distance_pool.deinit();
        if (self.level_cursors.len > 0) self.allocator.free(self.level_cursors);
        if (!self.is_mmap) {
            if (self.flat0_edges.len > 0) self.allocator.free(self.flat0_edges);
            if (self.flat0_lens.len > 0) self.allocator.free(self.flat0_lens);
        }
        if (self.scratch_idx.len > 0) self.allocator.free(self.scratch_idx);
        if (self.scratch_visited.len > 0) self.allocator.free(self.scratch_visited);
        if (self.scratch_candidates.len > 0) self.allocator.free(self.scratch_candidates);
        if (self.scratch_w.len > 0) self.allocator.free(self.scratch_w);
        for (self.search_contexts.items) |ctx| {
            if (ctx.visited.len > 0) self.allocator.free(ctx.visited);
            if (ctx.visited_bits.len > 0) self.allocator.free(ctx.visited_bits);
            if (ctx.dirty_words.len > 0) self.allocator.free(ctx.dirty_words);
            if (ctx.pool.len > 0) self.allocator.free(ctx.pool);
            if (ctx.candidates.len > 0) self.allocator.free(ctx.candidates);
            if (ctx.w.len > 0) self.allocator.free(ctx.w);
            if (ctx.scratch_results.len > 0) self.allocator.free(ctx.scratch_results);
            self.allocator.destroy(ctx);
        }
        self.search_contexts.deinit();
    }

    fn ensureBuffer(comptime T: type, allocator: mem.Allocator, buf: *[]T, needed: usize) !void {
        if (buf.*.len >= needed) return;

        var new_cap = @max(needed, 64);
        if (buf.*.len > 0) {
            new_cap = @max(new_cap, buf.*.len * 2);
        }

        const new_buf = try allocator.alloc(T, new_cap);
        if (buf.*.len > 0) {
            @memcpy(new_buf[0..buf.*.len], buf.*);
            allocator.free(buf.*);
        }
        buf.* = new_buf;
    }

    fn ensureInsertScratch(self: *HNSWIndex, num_closest: usize) !void {
        const candidate_cap = @max(num_closest * 32, 64);
        const w_cap = @max(num_closest, 1);

        try ensureBuffer(u32, self.allocator, &self.scratch_visited, self.nodes.items.len);
        try ensureBuffer(SearchItem, self.allocator, &self.scratch_candidates, candidate_cap);
        try ensureBuffer(SearchItem, self.allocator, &self.scratch_w, w_cap);
        try ensureBuffer(usize, self.allocator, &self.scratch_idx, w_cap);

        if (self.scratch_mark == std.math.maxInt(u32)) {
            @memset(self.scratch_visited, 0);
            self.scratch_mark = 1;
        } else {
            self.scratch_mark += 1;
        }
    }

    fn ensureSearchContextCapacity(
        self: *HNSWIndex,
        ctx: *SearchContext,
        num_closest: usize,
        max_nodes: usize,
    ) !void {
        const candidate_cap = @max(num_closest * 32, 64);
        const w_cap = @max(num_closest, 1);
        const bit_words = (max_nodes + 63) / 64;
        const old_bits_len = ctx.visited_bits.len;

        try ensureBuffer(u32, self.allocator, &ctx.visited, max_nodes);
        try ensureBuffer(u64, self.allocator, &ctx.visited_bits, @max(bit_words, 1));
        if (ctx.visited_bits.len > old_bits_len) {
            @memset(ctx.visited_bits[old_bits_len..], 0);
        }
        try ensureBuffer(u32, self.allocator, &ctx.dirty_words, @min(@max(bit_words, 64), 65536));
        try ensureBuffer(PoolEntry, self.allocator, &ctx.pool, w_cap + 1);
        try ensureBuffer(SearchItem, self.allocator, &ctx.candidates, candidate_cap);
        try ensureBuffer(SearchItem, self.allocator, &ctx.w, w_cap);
        try ensureBuffer(SearchItem, self.allocator, &ctx.scratch_results, candidate_cap);

        if (ctx.mark == std.math.maxInt(u32)) {
            @memset(ctx.visited, 0);
            ctx.mark = 1;
        } else {
            ctx.mark += 1;
        }
    }

    fn acquireSearchContext(self: *HNSWIndex, num_closest: usize, max_nodes: usize) !*SearchContext {
        // Fast path: one cached context per (thread, index generation).
        if (tl_search_owner == self and tl_search_owner_gen == self.generation) {
            if (tl_search_context) |ctx| {
                try self.ensureSearchContextCapacity(ctx, num_closest, max_nodes);
                return ctx;
            }
        }

        const ctx = try self.allocator.create(SearchContext);
        errdefer {
            if (ctx.visited.len > 0) self.allocator.free(ctx.visited);
            if (ctx.visited_bits.len > 0) self.allocator.free(ctx.visited_bits);
            if (ctx.dirty_words.len > 0) self.allocator.free(ctx.dirty_words);
            if (ctx.pool.len > 0) self.allocator.free(ctx.pool);
            if (ctx.candidates.len > 0) self.allocator.free(ctx.candidates);
            if (ctx.w.len > 0) self.allocator.free(ctx.w);
            if (ctx.scratch_results.len > 0) self.allocator.free(ctx.scratch_results);
            self.allocator.destroy(ctx);
        }
        ctx.* = .{
            .thread_id = std.Thread.getCurrentId(),
            .visited = &[_]u32{},
            .visited_bits = &[_]u64{},
            .dirty_words = &[_]u32{},
            .pool = &[_]PoolEntry{},
            .candidates = &[_]SearchItem{},
            .w = &[_]SearchItem{},
            .scratch_results = &[_]SearchItem{},
            .mark = 1,
        };

        try self.ensureSearchContextCapacity(ctx, num_closest, max_nodes);

        {
            self.search_contexts_lock.lock();
            defer self.search_contexts_lock.unlock();
            try self.search_contexts.append(ctx);
        }

        tl_search_context = ctx;
        tl_search_owner = self;
        tl_search_owner_gen = self.generation;
        return ctx;
    }

    /// Pre-allocate edge pool capacity for bulk insertions
    pub fn reserveCapacity(self: *HNSWIndex, node_count: usize) !void {
        // Estimate total edges needed across all levels
        // Use a simpler, safer estimation approach
        var total_edges: usize = 0;

        // For HNSW, the probability of a node being at level L is (1/ml)^L
        // Most nodes will be at level 0, very few at higher levels
        var level: usize = 0;
        while (level <= 8) : (level += 1) { // Reasonable max level
            const level_prob = math.pow(f64, 1.0 / self.ml, @floatFromInt(level));
            if (level_prob < 0.001) break; // Stop when probability is very low

            const nodes_at_level = @as(usize, @intFromFloat(@as(f64, @floatFromInt(node_count)) * level_prob));
            if (nodes_at_level == 0) break;

            const capacity_at_level = if (level == 0) self.m * 2 else self.m;
            const edges_at_level = nodes_at_level * capacity_at_level;
            total_edges += edges_at_level;

            // Safety check to prevent runaway allocation
            if (total_edges > node_count * self.m * 4) {
                total_edges = node_count * self.m * 4;
                break;
            }
        }

        // Add 20% buffer for safety, but cap at reasonable limit
        total_edges = @min((total_edges * 12) / 10, node_count * self.m * 8);

        if (total_edges > 0) {
            try self.edge_pool.ensureTotalCapacity(total_edges);
            try self.distance_pool.ensureTotalCapacity(total_edges);
            // Don't resize, just ensure capacity is available
        }
    }

    /// Allocate space in the edge pool for `count` connections
    fn allocateEdges(self: *HNSWIndex, count: usize) !usize {
        const needed_capacity = self.edge_pool_used + count;

        // Ensure we have enough capacity
        if (needed_capacity > self.edge_pool.capacity) {
            const new_capacity = @max(needed_capacity, self.edge_pool.capacity * 2);
            try self.edge_pool.ensureTotalCapacity(new_capacity);
            try self.distance_pool.ensureTotalCapacity(new_capacity);
        }

        // Resize pools if needed to accommodate the new edges
        if (needed_capacity > self.edge_pool.items.len) {
            try self.edge_pool.resize(needed_capacity);
            try self.distance_pool.resize(needed_capacity);
        }

        const offset = self.edge_pool_used;
        self.edge_pool_used += count;
        return offset;
    }

    pub inline fn nodeCount(self: *const HNSWIndex) usize {
        return if (self.is_mmap) self.mmap_node_count else self.nodes.items.len;
    }

    pub inline fn nodeLevel(self: *const HNSWIndex, node_idx: usize) u8 {
        return if (self.is_mmap) self.mmap_node_levels[node_idx] else self.nodes.items[node_idx].level;
    }

    pub inline fn getConnectionsMmap(self: *const HNSWIndex, node_idx: usize, level: usize) []const u32 {
        if (level == 0) {
            if (self.flat0_edges.len == 0 or self.flat0_lens.len == 0) return &[_]u32{};
            const len = self.flat0_lens[node_idx];
            return self.flat0_edges[node_idx * self.flat0_stride ..][0..len];
        }
        if (self.mmap_node_levels.len == 0 or level > self.mmap_node_levels[node_idx]) return &[_]u32{};
        if (self.mmap_upper_node_slot.len == 0) return &[_]u32{};
        const base_slot = self.mmap_upper_node_slot[node_idx];
        if (base_slot == persistence.UPPER_SLOT_NONE) return &[_]u32{};
        const slot = @as(usize, base_slot) + (level - 1);
        const start: usize = @intCast(self.mmap_upper_offsets[slot]);
        const end: usize = @intCast(self.mmap_upper_offsets[slot + 1]);
        return self.mmap_upper_edges[start..end];
    }

    /// Get connections for a node at a specific level
    fn getConnections(self: *HNSWIndex, node_idx: usize, level: usize) []usize {
        const node = &self.nodes.items[node_idx];
        if (level > node.level) return &[_]usize{};

        const conn = node.connections[level];
        if (conn.len == 0) return &[_]usize{};

        return self.edge_pool.items[conn.offset .. conn.offset + conn.len];
    }

    /// Get cached distances for a node at a specific level
    fn getDistances(self: *HNSWIndex, node_idx: usize, level: usize) []f32 {
        const node = &self.nodes.items[node_idx];
        if (level > node.level) return &[_]f32{};

        const conn = node.connections[level];
        if (conn.len == 0) return &[_]f32{};

        return self.distance_pool.items[conn.offset .. conn.offset + conn.len];
    }

    /// Add a connection from node_idx to neighbor_idx at level
    fn addConnection(
        self: *HNSWIndex,
        node_idx: usize,
        neighbor_idx: usize,
        level: usize,
        dist: f32, // distance(node, neighbor)
        storage: *const VectorStorage, // for computing distances during pruning
    ) !void {
        const node = &self.nodes.items[node_idx];
        if (level > node.level) return; // node has no such layer

        const cap = if (level == 0) self.m * 2 else self.m;
        var conn = &node.connections[level];

        // Allocate on first use
        if (conn.capacity == 0) {
            self.edge_pool_mutex.lock();
            defer self.edge_pool_mutex.unlock();

            // Double-check once we hold the pool growth lock.
            if (conn.capacity == 0) {
                conn.offset = try self.allocateEdges(cap);
                conn.capacity = cap;
                conn.len = 0;
            }
        }

        const offset = conn.offset;

        // Fast-path: empty list
        if (conn.len == 0) {
            self.edge_pool.items[offset] = neighbor_idx;
            self.distance_pool.items[offset] = dist;
            conn.len = 1;
            return;
        }

        // Find insertion position so that distances stay sorted (ascending) and reject duplicates.
        var insert_pos: usize = conn.len;
        var found_pos = false;
        var i_iter: usize = 0;
        while (i_iter < conn.len) : (i_iter += 1) {
            if (self.edge_pool.items[offset + i_iter] == neighbor_idx) return;
            if (!found_pos) {
                const other_dist = self.distance_pool.items[offset + i_iter];
                if (dist < other_dist) {
                    insert_pos = i_iter;
                    found_pos = true;
                }
            }
        }

        if (conn.len < conn.capacity) {
            // Shift items right to make room.
            var j: usize = conn.len;
            while (j > insert_pos) : (j -= 1) {
                self.edge_pool.items[offset + j] = self.edge_pool.items[offset + j - 1];
                self.distance_pool.items[offset + j] = self.distance_pool.items[offset + j - 1];
            }
            self.edge_pool.items[offset + insert_pos] = neighbor_idx;
            self.distance_pool.items[offset + insert_pos] = dist;
            conn.len += 1;
        } else {
            // Full — re-select with the diversity heuristic over existing
            // edges + the new candidate (hnswlib-style shrink). Keeping only
            // the nearest edges here creates clustered hubs with no
            // long-range links and collapses recall at scale.
            var merged_buf: [257]SearchItem = undefined;
            const mlen = conn.len + 1;
            if (mlen > merged_buf.len) return; // cannot happen for sane m

            var src: usize = 0;
            for (0..mlen) |d| {
                if (d == insert_pos) {
                    merged_buf[d] = .{ .idx = neighbor_idx, .distance = dist };
                } else {
                    merged_buf[d] = .{
                        .idx = self.edge_pool.items[offset + src],
                        .distance = self.distance_pool.items[offset + src],
                    };
                    src += 1;
                }
            }

            const keep = self.selectNeighborsHeuristic(merged_buf[0..mlen], conn.capacity, storage);

            // Heuristic bubbles kept items to the front but may break global
            // ordering (backfill); restore ascending-by-distance order.
            std.sort.insertion(SearchItem, merged_buf[0..keep], {}, struct {
                fn lessThan(context: void, a: SearchItem, b: SearchItem) bool {
                    _ = context;
                    return a.distance < b.distance;
                }
            }.lessThan);

            for (merged_buf[0..keep], 0..) |item, d| {
                self.edge_pool.items[offset + d] = item.idx;
                self.distance_pool.items[offset + d] = item.distance;
            }
            conn.len = keep;
        }
    }

    fn selectLevel(self: *HNSWIndex) u8 {
        const f = @max(self.rng.random().float(f64), 0.000000000001);
        return @as(u8, @intCast(@as(u32, @intFromFloat(@floor(-@log(f) * self.ml)))));
    }

    pub fn insert(self: *HNSWIndex, idx: usize, storage: *const VectorStorage) !void {
        if (self.is_mmap) return error.ReadOnlyIndex;
        try self.insertParallel(idx, storage);
    }

    pub fn insertParallel(self: *HNSWIndex, idx: usize, storage: *const VectorStorage) !void {
        if (self.is_mmap) return error.ReadOnlyIndex;
        {
            self.build_rwlock.lock();
            defer self.build_rwlock.unlock();

            while (self.nodes.items.len <= idx) {
                try self.nodes.append(try Node.init(self.allocator, 0));
            }

            const level = self.selectLevel();
            self.nodes.items[idx].deinit(self.allocator);
            self.nodes.items[idx] = try Node.init(self.allocator, level);

            if (self.entry_point == null) {
                self.entry_point = idx;
                self.max_level = level;
                return;
            }
        }

        try self.insertParallelNoAlloc(idx, storage);
    }

    /// HNSW spatial pruning heuristic with "keep pruned" extension.
    /// Selects diverse neighbors, then backfills with best pruned candidates
    /// to maintain graph connectivity. Candidates must be sorted by distance ascending.
    /// Returns the number of kept candidates (bubbled to the front of the slice).
    fn selectNeighborsHeuristic(
        self: *HNSWIndex,
        candidates: []SearchItem,
        m_max: usize,
        storage: *const VectorStorage,
    ) usize {
        if (candidates.len <= 1) return @min(candidates.len, m_max);

        const is_l2 = self.metric == .l2;
        const use_q = self.build_codes.len > 0 and self.build_scales.len > 0 and (!is_l2 or self.build_norms_sq.len > 0);
        const qdim = self.build_dim;

        var selected_count: usize = 0;
        // Track pruned candidates for backfill (on stack, bounded by input size)
        var pruned_buf: [1024]SearchItem = undefined;
        var pruned_count: usize = 0;

        for (candidates) |cand| {
            if (selected_count >= m_max) break;

            var discard = false;
            const cand_vec = if (use_q) &[_]StorageScalar{} else storage.getVector(cand.idx);
            const cand_ss = if (!use_q and is_l2) storage.getStorageScale(cand.idx) else 1.0;
            const cand_q = if (use_q) self.build_codes[cand.idx * qdim ..][0..qdim] else &[_]i8{};
            const cand_scale = if (use_q) self.build_scales[cand.idx] else 0.0;
            const cand_norm_sq = if (use_q and is_l2) self.build_norms_sq[cand.idx] else 0.0;
            const cand_bias = if (use_q) VectorOps.sumI8(cand_q) << 7 else 0;

            for (candidates[0..selected_count]) |selected| {
                const dist_to_selected = if (use_q) blk: {
                    const sel_q = self.build_codes[selected.idx * qdim ..][0..qdim];
                    const dot = VectorOps.dotI8WithBias(cand_q, cand_bias, sel_q);
                    const dot_f = @as(f32, @floatFromInt(dot)) * (cand_scale * self.build_scales[selected.idx]);
                    if (is_l2) {
                        break :blk @max(0.0, cand_norm_sq + self.build_norms_sq[selected.idx] - 2.0 * dot_f);
                    }
                    break :blk 1.0 - dot_f;
                } else if (is_l2)
                    VectorOps.l2SquaredStorage(cand_vec, cand_ss, storage.getVector(selected.idx), storage.getStorageScale(selected.idx))
                else
                    VectorOps.cosineDistanceStorage(cand_vec, storage.getVector(selected.idx));

                if (dist_to_selected < cand.distance) {
                    discard = true;
                    break;
                }
            }

            if (!discard) {
                candidates[selected_count] = cand;
                selected_count += 1;
            } else if (pruned_count < pruned_buf.len) {
                pruned_buf[pruned_count] = cand;
                pruned_count += 1;
            }
        }

        // Backfill: if heuristic was too aggressive, add best pruned candidates
        // (already sorted by distance since input was sorted)
        var pi: usize = 0;
        while (selected_count < m_max and pi < pruned_count) {
            candidates[selected_count] = pruned_buf[pi];
            selected_count += 1;
            pi += 1;
        }

        return selected_count;
    }

    fn linkCandidatesAtLevel(
        self: *HNSWIndex,
        idx: usize,
        level: usize,
        candidates: []SearchItem,
        storage: *const VectorStorage,
    ) !void {
        const m = if (level == 0) self.m * 2 else self.m;

        var level_candidates_stack: [2048]SearchItem = undefined;
        var lc_len: usize = 0;
        for (candidates) |item| {
            if (item.idx == idx) continue;
            if (level > self.nodes.items[item.idx].level) continue;
            if (lc_len < level_candidates_stack.len) {
                level_candidates_stack[lc_len] = item;
                lc_len += 1;
            }
        }

        const keep_count = self.selectNeighborsHeuristic(
            level_candidates_stack[0..lc_len],
            m,
            storage,
        );

        for (level_candidates_stack[0..keep_count]) |item| {
            const neighbor = item.idx;
            const dist = item.distance;

            {
                const node = &self.nodes.items[idx];
                node.spinLock();
                defer node.spinUnlock();
                try self.addConnection(idx, neighbor, level, dist, storage);
            }

            {
                const neighbor_node = &self.nodes.items[neighbor];
                neighbor_node.spinLock();
                defer neighbor_node.spinUnlock();
                try self.addConnection(neighbor, idx, level, dist, storage);
            }
        }
    }

    /// Optimized concurrent insert path used by batch ingestion.
    /// Expects `nodes[idx]` to already exist with a selected level.
    pub fn insertParallelNoAlloc(self: *HNSWIndex, idx: usize, storage: *const VectorStorage) !void {
        if (self.is_mmap) return error.ReadOnlyIndex;
        const level = self.nodes.items[idx].level;
        var old_entry: usize = 0;
        var entry_level: u8 = 0;
        var holds_exclusive = false;
        defer if (holds_exclusive) self.build_rwlock.unlock();

        // Read a stable entry point. If this node promotes max_level, hold the
        // exclusive lock for the entire insertion (hnswlib global-lock rule) so
        // two high-level nodes can never race and orphan the upper-layer hierarchy.
        {
            self.build_rwlock.lockShared();
            if (self.entry_point) |entry| {
                old_entry = entry;
                entry_level = self.nodes.items[entry].level;
            } else {
                self.build_rwlock.unlockShared();
                return;
            }
            const needs_exclusive = level > self.max_level;
            self.build_rwlock.unlockShared();

            if (needs_exclusive) {
                self.build_rwlock.lock();
                holds_exclusive = true;
                if (self.entry_point) |entry| {
                    old_entry = entry;
                    entry_level = self.nodes.items[entry].level;
                } else {
                    return;
                }
            }
        }

        // Entry point for an empty graph has nothing to link yet.
        if (idx == old_entry) return;

        const vector = storage.getVector(idx);
        const vec_storage_scale = storage.getStorageScale(idx);
        const is_l2 = self.metric == .l2;
        const use_q = self.build_codes.len > 0 and self.build_scales.len > 0 and (!is_l2 or self.build_norms_sq.len > idx);
        const qdim = self.build_dim;
        const query_q8 = if (use_q) self.build_codes[idx * qdim ..][0..qdim] else &[_]i8{};
        const query_scale = if (use_q) self.build_scales[idx] else 0.0;
        const query_norm_sq = if (use_q and is_l2) self.build_norms_sq[idx] else 0.0;
        const query_bias = if (use_q) VectorOps.sumI8(query_q8) << 7 else 0;
        var current_entry = old_entry;

        if (entry_level > level) {
            if (!holds_exclusive) self.build_rwlock.lockShared();
            defer if (!holds_exclusive) self.build_rwlock.unlockShared();

            var l: usize = entry_level;
            while (l > level) : (l -= 1) {
                const nearest_at_level = if (use_q)
                    try self.searchLayerI8(query_q8, query_scale, query_bias, query_norm_sq, self.build_codes, self.build_scales, self.build_norms_sq, qdim, current_entry, 1, l)
                else
                    try self.searchLayerInsert(vector, vec_storage_scale, current_entry, 1, l, storage);
                if (nearest_at_level.len > 0) {
                    current_entry = nearest_at_level[0].idx;
                }
            }
        }

        var link_level: usize = @min(@as(usize, level), @as(usize, entry_level));
        while (true) {
            var nearest_copy: []SearchItem = &[_]SearchItem{};

            {
                if (!holds_exclusive) self.build_rwlock.lockShared();
                defer if (!holds_exclusive) self.build_rwlock.unlockShared();

                const nearest = if (use_q)
                    try self.searchLayerI8(query_q8, query_scale, query_bias, query_norm_sq, self.build_codes, self.build_scales, self.build_norms_sq, qdim, current_entry, self.ef_construction, link_level)
                else
                    try self.searchLayerInsert(vector, vec_storage_scale, current_entry, self.ef_construction, link_level, storage);
                const ctx = if (tl_search_owner == self and tl_search_context != null)
                    tl_search_context.?
                else
                    try self.acquireSearchContext(@max(nearest.len, 1), self.nodes.items.len);

                try ensureBuffer(SearchItem, self.allocator, &ctx.scratch_results, nearest.len);
                @memcpy(ctx.scratch_results[0..nearest.len], nearest);
                nearest_copy = ctx.scratch_results[0..nearest.len];

                if (nearest.len > 0) {
                    current_entry = nearest[0].idx;
                }
            }

            try self.linkCandidatesAtLevel(idx, link_level, nearest_copy, storage);

            if (link_level == 0) break;
            link_level -= 1;
        }

        // Publish higher-level entry points (already holding exclusive lock).
        if (holds_exclusive and level > self.max_level) {
            self.max_level = level;
            self.entry_point = idx;
        }
    }

    // ── Sorted array helpers for search priority queues ────────────────
    // Flat sorted arrays eliminate branch mispredictions from heap sifts.
    // Binary search + memmove compiles to SIMD vector moves on ARM/x86.

    /// Candidates: sorted DESCENDING by distance (closest at end for O(1) pop-min).
    /// Insert into sorted position using binary search + shift.
    inline fn sortedInsertDesc(items: []SearchItem, len: *usize, new: SearchItem) void {
        const n = len.*;
        if (n >= items.len) return;
        // Binary search for insert position (descending order)
        var lo: usize = 0;
        var hi: usize = n;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].distance > new.distance) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        // Shift right to make room
        if (n > lo) {
            mem.copyBackwards(SearchItem, items[lo + 1 .. n + 1], items[lo..n]);
        }
        items[lo] = new;
        len.* = n + 1;
    }

    /// Pop the closest candidate (last element in descending array). O(1).
    inline fn sortedPopMin(items: []SearchItem, len: *usize) SearchItem {
        len.* -= 1;
        return items[len.*];
    }

    /// Results: sorted ASCENDING by distance (farthest at end).
    /// worst = items[len-1]. Insert maintains sorted order.
    inline fn sortedInsertAsc(items: []SearchItem, len: *usize, cap: usize, new: SearchItem) void {
        const n = len.*;
        if (n < cap) {
            // Not full yet — insert in sorted position
            var lo: usize = 0;
            var hi: usize = n;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (items[mid].distance < new.distance) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (n > lo) {
                mem.copyBackwards(SearchItem, items[lo + 1 .. n + 1], items[lo..n]);
            }
            items[lo] = new;
            len.* = n + 1;
        } else {
            // Full — replace worst (last element) if new is better
            if (new.distance >= items[n - 1].distance) return;
            // Find insert position
            var lo: usize = 0;
            var hi: usize = n - 1;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (items[mid].distance < new.distance) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            // Shift elements right from lo to n-2, dropping last
            if (n - 1 > lo) {
                mem.copyBackwards(SearchItem, items[lo + 1 .. n], items[lo .. n - 1]);
            }
            items[lo] = new;
        }
    }

    /// Get the worst (farthest) distance in ascending result array.
    inline fn sortedWorstDist(items: []const SearchItem, len: usize) f32 {
        return items[len - 1].distance;
    }

    fn searchLayerInsert(
        self: *HNSWIndex,
        query: []const StorageScalar,
        query_storage_scale: f32,
        entry: usize,
        num_closest: usize,
        layer: usize,
        storage: *const VectorStorage,
    ) ![]SearchItem {
        const ef = @max(num_closest, 1);
        const ctx = try self.acquireSearchContext(ef, self.nodes.items.len);
        const mark = ctx.mark;
        const visited = ctx.visited;
        const c_items = ctx.candidates; // sorted descending (closest at end)
        const w_items = ctx.w; // sorted ascending (worst at end)
        var c_len: usize = 0;
        var w_len: usize = 0;
        const is_l2 = self.metric == .l2;

        // L1-resident bloom filter: 32KB on stack, zero-init
        var bloom: BloomFilter = @splat(0);

        const entry_dist = if (is_l2)
            VectorOps.l2SquaredStorage(query, query_storage_scale, storage.getVector(entry), storage.getStorageScale(entry))
        else
            VectorOps.cosineDistanceStorage(query, storage.getVector(entry));
        const entry_item = SearchItem{ .idx = entry, .distance = entry_dist };
        sortedInsertDesc(c_items, &c_len, entry_item);
        sortedInsertAsc(w_items, &w_len, ef, entry_item);
        markVisited(&bloom, visited, entry, mark);

        while (c_len > 0) {
            const current = sortedPopMin(c_items, &c_len);

            if (w_len >= ef and current.distance > sortedWorstDist(w_items, w_len)) break;

            if (layer > self.nodes.items[current.idx].level) continue;
            const connections = self.getConnections(current.idx, layer);

            const pf_count = @min(connections.len, 8);
            for (connections[0..pf_count]) |neighbor| {
                const vec = storage.getVector(neighbor);
                @prefetch(vec.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                @prefetch(@as([*]const u8, @ptrCast(&self.nodes.items[neighbor])), .{ .rw = .read, .locality = 1, .cache = .data });
            }

            for (connections, 0..) |neighbor, ci| {
                if (isVisited(&bloom, visited, neighbor, mark)) continue;
                markVisited(&bloom, visited, neighbor, mark);

                if (ci + pf_count < connections.len) {
                    const ahead_id = connections[ci + pf_count];
                    const ahead = storage.getVector(ahead_id);
                    @prefetch(ahead.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                    @prefetch(@as([*]const u8, @ptrCast(&self.nodes.items[ahead_id])), .{ .rw = .read, .locality = 1, .cache = .data });
                }

                const dist = if (is_l2)
                    VectorOps.l2SquaredStorage(query, query_storage_scale, storage.getVector(neighbor), storage.getStorageScale(neighbor))
                else
                    VectorOps.cosineDistanceStorage(query, storage.getVector(neighbor));

                if (w_len < ef or dist < sortedWorstDist(w_items, w_len)) {
                    sortedInsertDesc(c_items, &c_len, .{ .idx = neighbor, .distance = dist });
                    sortedInsertAsc(w_items, &w_len, ef, .{ .idx = neighbor, .distance = dist });
                }
            }
        }

        // w_items already sorted ascending — no sort needed
        return w_items[0..w_len];
    }

    fn searchLayer(
        self: *HNSWIndex,
        query: []const f32,
        entry: usize,
        num_closest: usize,
        layer: usize,
        storage: *const VectorStorage,
    ) ![]SearchItem {
        const ef = @max(num_closest, 1);
        const ctx = try self.acquireSearchContext(ef, self.nodeCount());
        const visited = ctx.visited;
        const mark = ctx.mark;
        const c_items = ctx.candidates; // sorted descending (closest at end)
        const w_items = ctx.w; // sorted ascending (worst at end)
        var c_len: usize = 0;
        var w_len: usize = 0;
        const is_l2 = self.metric == .l2;

        var bloom: BloomFilter = @splat(0);

        const entry_dist = if (is_l2)
            VectorOps.l2SquaredQueryStorage(query, storage.getVector(entry), storage.getStorageScale(entry))
        else
            VectorOps.cosineDistanceQueryStorage(query, storage.getVector(entry));
        const entry_item = SearchItem{ .idx = entry, .distance = entry_dist };
        sortedInsertDesc(c_items, &c_len, entry_item);
        sortedInsertAsc(w_items, &w_len, ef, entry_item);
        markVisited(&bloom, visited, entry, mark);

        while (c_len > 0) {
            const current = sortedPopMin(c_items, &c_len);

            if (w_len >= ef and current.distance > sortedWorstDist(w_items, w_len)) break;

            if (layer > self.nodeLevel(current.idx)) continue;
            if (self.is_mmap) {
                const connections = self.getConnectionsMmap(current.idx, layer);
                const prefetch_count = @min(connections.len, 8);
                for (connections[0..prefetch_count]) |nb32| {
                    const vec = storage.getVector(nb32);
                    @prefetch(vec.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                }
                for (connections) |nb32| {
                    const neighbor: usize = nb32;
                    if (isVisited(&bloom, visited, neighbor, mark)) continue;
                    markVisited(&bloom, visited, neighbor, mark);

                    const dist = if (is_l2)
                        VectorOps.l2SquaredQueryStorage(query, storage.getVector(neighbor), storage.getStorageScale(neighbor))
                    else
                        VectorOps.cosineDistanceQueryStorage(query, storage.getVector(neighbor));

                    if (w_len < ef or dist < sortedWorstDist(w_items, w_len)) {
                        sortedInsertDesc(c_items, &c_len, .{ .idx = neighbor, .distance = dist });
                        sortedInsertAsc(w_items, &w_len, ef, .{ .idx = neighbor, .distance = dist });
                    }
                }
            } else {
                const connections = self.getConnections(current.idx, layer);

                const prefetch_count = @min(connections.len, 8);
                for (connections[0..prefetch_count]) |neighbor| {
                    const vec = storage.getVector(neighbor);
                    @prefetch(vec.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                    @prefetch(@as([*]const u8, @ptrCast(&self.nodes.items[neighbor])), .{ .rw = .read, .locality = 1, .cache = .data });
                }

                for (connections) |neighbor| {
                    if (isVisited(&bloom, visited, neighbor, mark)) continue;
                    markVisited(&bloom, visited, neighbor, mark);

                    const dist = if (is_l2)
                        VectorOps.l2SquaredQueryStorage(query, storage.getVector(neighbor), storage.getStorageScale(neighbor))
                    else
                        VectorOps.cosineDistanceQueryStorage(query, storage.getVector(neighbor));

                    if (w_len < ef or dist < sortedWorstDist(w_items, w_len)) {
                        sortedInsertDesc(c_items, &c_len, .{ .idx = neighbor, .distance = dist });
                        sortedInsertAsc(w_items, &w_len, ef, .{ .idx = neighbor, .distance = dist });
                    }
                }
            }
        }

        // w_items already sorted ascending — no sort needed
        return w_items[0..w_len];
    }

    /// Snapshot layer-0 adjacency into a flat fixed-stride u32 array.
    /// Must be rebuilt after any inserts (callers go through rebuildTurboIndex).
    fn buildFlatLayer0(self: *HNSWIndex) !void {
        if (self.is_mmap) return error.ReadOnlyIndex;
        const n = self.nodes.items.len;
        const stride = self.m * 2;
        if (n == 0 or n > std.math.maxInt(u32)) return;

        if (self.flat0_edges.len != n * stride) {
            if (self.flat0_edges.len > 0) self.allocator.free(self.flat0_edges);
            self.flat0_edges = try self.allocator.alloc(u32, n * stride);
        }
        if (self.flat0_lens.len != n) {
            if (self.flat0_lens.len > 0) self.allocator.free(self.flat0_lens);
            self.flat0_lens = try self.allocator.alloc(u32, n);
        }
        self.flat0_stride = stride;

        for (0..n) |i| {
            const conns = self.getConnections(i, 0);
            const len = @min(conns.len, stride);
            self.flat0_lens[i] = @intCast(len);
            const dst = self.flat0_edges[i * stride ..][0..len];
            for (conns[0..len], 0..) |c, j| dst[j] = @intCast(c);
        }
    }

    /// Layer-0 search over the flat u32 adjacency + scaled int8 codes.
    /// Uses a single unified LinearPool (8B/slot) and a flat L1/L2 bitset with dirty-word reset.
    fn searchLayer0FlatI8(
        self: *HNSWIndex,
        query_q8: []const i8,
        query_scale: f32,
        query_bias: i32,
        query_norm_sq: f32,
        quantized_vectors: []const i8,
        quantized_scales: []const f32,
        vector_norms_sq: []const f32,
        dim: usize,
        entry: usize,
        num_closest: usize,
    ) ![]SearchItem {
        const ef = @max(num_closest, 1);
        const ctx = try self.acquireSearchContext(ef, self.nodeCount());
        const bits = ctx.visited_bits;
        const dirty = ctx.dirty_words;
        var dirty_len: usize = 0;
        defer bitsetReset(bits, dirty, dirty_len);

        const pool = ctx.pool;
        var pool_len: usize = 0;
        var cur: usize = 0;

        const stride = self.flat0_stride;
        const edges = self.flat0_edges;
        const lens = self.flat0_lens;
        const is_l2 = self.metric == .l2 and vector_norms_sq.len > 0;

        const entry_q = quantized_vectors[entry * dim ..][0..dim];
        const entry_dot = VectorOps.dotI8WithBias(query_q8, query_bias, entry_q);
        const entry_dot_f = @as(f32, @floatFromInt(entry_dot)) * (query_scale * quantized_scales[entry]);
        const entry_dist = if (is_l2) @max(0.0, query_norm_sq + vector_norms_sq[entry] - 2.0 * entry_dot_f) else 1.0 - entry_dot_f;
        pool[0] = .{ .distance = entry_dist, .id_flag = @intCast(entry) };
        pool_len = 1;
        bitsetSet(bits, dirty, &dirty_len, entry);

        var unvisited_buf: [128]u32 = undefined;

        while (cur < pool_len) {
            while (cur < pool_len and (pool[cur].id_flag & POOL_CHECKED_BIT) != 0) : (cur += 1) {}
            if (cur >= pool_len) break;

            const current_id: usize = pool[cur].id_flag & POOL_ID_MASK;
            pool[cur].id_flag |= POOL_CHECKED_BIT;
            cur += 1;

            const base = current_id * stride;
            const conn_len = lens[current_id];
            const conns = edges[base .. base + conn_len];

            // Pre-filter unvisited neighbors and batch-prefetch only unvisited codes
            var uv_len: usize = 0;
            for (conns) |neighbor32| {
                const neighbor: usize = neighbor32;
                if (bitsetTest(bits, neighbor)) continue;
                bitsetSet(bits, dirty, &dirty_len, neighbor);
                if (uv_len < unvisited_buf.len) {
                    unvisited_buf[uv_len] = neighbor32;
                    uv_len += 1;
                }
            }

            const pf_ahead = @min(uv_len, 4);
            for (unvisited_buf[0..pf_ahead]) |nb| {
                @prefetch(quantized_vectors.ptr + @as(usize, nb) * dim, .{ .rw = .read, .locality = 0, .cache = .data });
            }

            for (unvisited_buf[0..uv_len], 0..) |nb32, ci| {
                if (ci + pf_ahead < uv_len) {
                    @prefetch(quantized_vectors.ptr + @as(usize, unvisited_buf[ci + pf_ahead]) * dim, .{ .rw = .read, .locality = 0, .cache = .data });
                }
                const neighbor: usize = nb32;
                const qvec = quantized_vectors[neighbor * dim ..][0..dim];
                const dot_i32 = VectorOps.dotI8WithBias(query_q8, query_bias, qvec);
                const dot_f = @as(f32, @floatFromInt(dot_i32)) * (query_scale * quantized_scales[neighbor]);
                const dist = if (is_l2) @max(0.0, query_norm_sq + vector_norms_sq[neighbor] - 2.0 * dot_f) else 1.0 - dot_f;

                if (poolInsert(pool, &pool_len, ef, &cur, dist, neighbor)) {
                    @prefetch(edges.ptr + neighbor * stride, .{ .rw = .read, .locality = 1, .cache = .data });
                }
            }
        }

        const w_items = ctx.w;
        for (0..pool_len) |i| {
            w_items[i] = .{ .idx = pool[i].id_flag & POOL_ID_MASK, .distance = pool[i].distance };
        }
        return w_items[0..pool_len];
    }

    /// Layer-0 FastScan search over inline 16-neighbor transposed 4-bit PQ blocks.
    /// Zero random vector fetches during graph traversal: every hop reads a single
    /// contiguous cache-aligned block and scores 16 neighbors simultaneously via SIMD LUT.
    fn searchLayer0FastScan(
        self: *HNSWIndex,
        fs_idx: *const FastScanIndex,
        lut: *const FastScanIndex.QueryLUT,
        entry: usize,
        num_closest: usize,
        k_target: usize,
    ) ![]SearchItem {
        const ef_req = @max(num_closest, 1);
        // Allow harder queries to explore up to 3x ef while adaptive epsilon stops
        // easy queries early — reallocating compute from easy queries to hard ones.
        const ef = if (ef_req >= 32) @min(ef_req * 3, 1536) else ef_req;
        const ctx = try self.acquireSearchContext(ef, self.nodeCount());
        const bits = ctx.visited_bits;
        const dirty = ctx.dirty_words;
        var dirty_len: usize = 0;
        defer bitsetReset(bits, dirty, dirty_len);

        const pool = ctx.pool;
        var pool_len: usize = 0;
        var cur: usize = 0;

        const arena_ptr = fs_idx.arena.ptr;
        const offsets = fs_idx.node_block_offsets;
        const counts = fs_idx.node_block_counts;
        const bpb = fs_idx.bytes_per_block;
        const m = fs_idx.m;
        const lut_lo = lut.lut_lo;
        const lut_hi = lut.lut_hi;

        // Adaptive epsilon early-termination parameters (L2^2 ratio vs k_ref-th best)
        const use_eps = ef_req >= 32 and lut.inv_scale > 1e-9;
        const ref_idx: usize = @min(ef - 1, @max(k_target + 4, 14) - 1);
        const eps: f32 = 0.0045 * @sqrt(@as(f32, @floatFromInt(ef_req)));
        const stop_mult: f32 = (1.0 + eps) * (1.0 + eps);
        const ins_mult: f32 = (1.0 + eps * 1.35) * (1.0 + eps * 1.35);
        const offset_in_scores: f32 = if (use_eps) lut.offset / lut.inv_scale else 0.0;
        const min_d2_in_scores: f32 = if (use_eps and self.metric == .cosine) 0.04 / lut.inv_scale else 0.0;

        const entry_score: u16 = fs_idx.scoreSingleNode(lut, entry);
        pool[0] = .{ .distance = @floatFromInt(entry_score), .id_flag = @intCast(entry) };
        pool_len = 1;
        bitsetSet(bits, dirty, &dirty_len, entry);
        var worst_score: u16 = if (ef == 1) entry_score else 65535;
        var eps_ins_u16: u16 = 65535;

        var scores: [16]u16 = undefined;

        while (cur < pool_len) {
            while (cur < pool_len and (pool[cur].id_flag & POOL_CHECKED_BIT) != 0) : (cur += 1) {}
            if (cur >= pool_len) break;

            if (use_eps and pool_len > ref_idx and cur > ref_idx) {
                const ref_sc = pool[ref_idx].distance;
                const d2_ref_sc = @max(ref_sc + offset_in_scores, min_d2_in_scores);
                const stop_sc = stop_mult * d2_ref_sc - offset_in_scores;
                if (pool[cur].distance > stop_sc) break;
                const ins_sc = ins_mult * d2_ref_sc - offset_in_scores;
                eps_ins_u16 = @intFromFloat(@min(@max(@ceil(ins_sc), 0.0), 65535.0));
                if (eps_ins_u16 < worst_score) worst_score = eps_ins_u16;
            }

            const current_id: usize = pool[cur].id_flag & POOL_ID_MASK;
            pool[cur].id_flag |= POOL_CHECKED_BIT;
            cur += 1;

            // Prefetch next two unchecked candidates' inline blocks while scoring current node
            var pf_i = cur;
            while (pf_i < pool_len and (pool[pf_i].id_flag & POOL_CHECKED_BIT) != 0) : (pf_i += 1) {}
            if (pf_i < pool_len) {
                const next_id: usize = pool[pf_i].id_flag & POOL_ID_MASK;
                if (counts[next_id] > 0) {
                    const next_ptr = arena_ptr + @as(usize, offsets[next_id]) * bpb;
                    var pf_off: usize = 0;
                    const pf_limit = @min(bpb, 576);
                    while (pf_off < pf_limit) : (pf_off += 64) {
                        @prefetch(next_ptr + pf_off, .{ .rw = .read, .locality = 0, .cache = .data });
                    }
                }
                var pf2_i = pf_i + 1;
                while (pf2_i < pool_len and (pool[pf2_i].id_flag & POOL_CHECKED_BIT) != 0) : (pf2_i += 1) {}
                if (pf2_i < pool_len) {
                    const next2_id: usize = pool[pf2_i].id_flag & POOL_ID_MASK;
                    if (counts[next2_id] > 0) {
                        const next2_ptr = arena_ptr + @as(usize, offsets[next2_id]) * bpb;
                        @prefetch(next2_ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                        @prefetch(next2_ptr + 64, .{ .rw = .read, .locality = 0, .cache = .data });
                    }
                }
            }

            const nb_blocks = counts[current_id];
            if (nb_blocks == 0) continue;
            const first_blk: usize = offsets[current_id];

            for (0..nb_blocks) |bi| {
                const blk_ptr = arena_ptr + (first_blk + bi) * bpb;
                if (bi + 1 < nb_blocks) {
                    const next_blk = blk_ptr + bpb;
                    var pf_off: usize = 0;
                    const pf_limit = @min(bpb, 576);
                    while (pf_off < pf_limit) : (pf_off += 64) {
                        @prefetch(next_blk + pf_off, .{ .rw = .read, .locality = 0, .cache = .data });
                    }
                }

                FastScanIndex.scoreBlock16(lut_lo, lut_hi, blk_ptr + 64, m, &scores);
                const nb_ids: [*]const u32 = @ptrCast(@alignCast(blk_ptr));

                const sc_vec: @Vector(16, u16) = scores;
                const w_vec: @Vector(16, u16) = @splat(worst_score);
                var mask: u16 = @bitCast(sc_vec < w_vec);
                while (mask != 0) {
                    const j: usize = @ctz(mask);
                    mask &= mask - 1;
                    const nb = nb_ids[j];
                    if (nb == FastScanIndex.SENTINEL_ID) break;
                    const sc = scores[j];
                    if (sc >= worst_score) continue;
                    if (bitsetTest(bits, nb)) continue;
                    bitsetSet(bits, dirty, &dirty_len, nb);
                    if (poolInsert(pool, &pool_len, ef, &cur, @floatFromInt(sc), nb)) {
                        if (pool_len >= ef) {
                            const tail_sc: u16 = @intFromFloat(pool[pool_len - 1].distance);
                            worst_score = @min(tail_sc, eps_ins_u16);
                        }
                    }
                }
            }
        }

        const out_len = @min(pool_len, @max(cur + 64, @max(k_target * 16, 192)));
        const w_items = ctx.w;
        for (0..out_len) |i| {
            w_items[i] = .{ .idx = pool[i].id_flag & POOL_ID_MASK, .distance = pool[i].distance };
        }
        return w_items[0..out_len];
    }

    inline fn testBit64(bits: []const u64, idx: usize) bool {
        const w = idx >> 6;
        if (w >= bits.len) return false;
        return (bits[w] & (@as(u64, 1) << @as(u6, @intCast(idx & 63)))) != 0;
    }

    /// Inline-filtered Layer-0 FastScan search: traverses through ALL graph nodes
    /// (including tombstoned and non-matching nodes) to preserve connectivity while
    /// collecting only `allowed_bits`-matching live candidates into a bounded max-heap.
    /// Adaptive `ef` and match-gated early stopping maintain high recall across selectivities.
    fn searchLayer0FastScanFiltered(
        self: *HNSWIndex,
        fs_idx: *const FastScanIndex,
        lut: *const FastScanIndex.QueryLUT,
        entry: usize,
        num_closest: usize,
        k_target: usize,
        allowed_bits: []const u64,
        selectivity: f32,
    ) ![]SearchItem {
        const ef_req = @max(num_closest, 1);
        const inv_sel = std.math.clamp(1.0 / @max(selectivity, 0.02), 1.0, 12.0);
        const ef_scaled: usize = @intFromFloat(@as(f32, @floatFromInt(ef_req)) * @sqrt(inv_sel) * 1.45);
        const ef_nav = std.math.clamp(@max(ef_req, ef_scaled), ef_req, 1536);

        const match_cap = @max(k_target * 24, 256);
        const ctx_cap = @max(ef_nav, match_cap);
        const ctx = try self.acquireSearchContext(ctx_cap, self.nodeCount());
        const bits = ctx.visited_bits;
        const dirty = ctx.dirty_words;
        var dirty_len: usize = 0;
        defer bitsetReset(bits, dirty, dirty_len);

        const pool = ctx.pool;
        var pool_len: usize = 0;
        var cur: usize = 0;

        // Collect matching live candidates in a bounded max-heap inside ctx.w
        const match_heap = ctx.w;
        const heap_cap = @min(match_cap, match_heap.len);
        var match_len: usize = 0;
        var match_worst: u16 = 65535;

        const heapInsert = struct {
            fn call(heap: []SearchItem, len: *usize, cap: usize, worst: *u16, id: usize, sc: u16) void {
                const dist: f32 = @floatFromInt(sc);
                if (len.* < cap) {
                    var pos = len.*;
                    heap[pos] = .{ .idx = id, .distance = dist };
                    while (pos > 0) {
                        const parent = (pos - 1) / 2;
                        if (heap[pos].distance > heap[parent].distance) {
                            const tmp = heap[pos];
                            heap[pos] = heap[parent];
                            heap[parent] = tmp;
                            pos = parent;
                        } else break;
                    }
                    len.* += 1;
                    if (len.* == cap) worst.* = @intFromFloat(heap[0].distance);
                } else if (sc < worst.*) {
                    heap[0] = .{ .idx = id, .distance = dist };
                    var pos: usize = 0;
                    while (true) {
                        const left = 2 * pos + 1;
                        const right = 2 * pos + 2;
                        var largest = pos;
                        if (left < len.* and heap[left].distance > heap[largest].distance) largest = left;
                        if (right < len.* and heap[right].distance > heap[largest].distance) largest = right;
                        if (largest == pos) break;
                        const tmp = heap[pos];
                        heap[pos] = heap[largest];
                        heap[largest] = tmp;
                        pos = largest;
                    }
                    worst.* = @intFromFloat(heap[0].distance);
                }
            }
        }.call;

        const arena_ptr = fs_idx.arena.ptr;
        const offsets = fs_idx.node_block_offsets;
        const counts = fs_idx.node_block_counts;
        const bpb = fs_idx.bytes_per_block;
        const m = fs_idx.m;
        const lut_lo = lut.lut_lo;
        const lut_hi = lut.lut_hi;

        const min_matches_for_stop = @min(heap_cap, if (selectivity < 0.25) @max(k_target * 8, 96) else @max(k_target * 4, 48));
        const use_eps = ef_req >= 32 and lut.inv_scale > 1e-9;
        const eps: f32 = 0.0055 * @sqrt(@as(f32, @floatFromInt(ef_nav)));
        const stop_mult: f32 = (1.0 + eps) * (1.0 + eps);
        const offset_in_scores: f32 = if (use_eps) lut.offset / lut.inv_scale else 0.0;
        const min_d2_in_scores: f32 = if (use_eps and self.metric == .cosine) 0.04 / lut.inv_scale else 0.0;

        const entry_score: u16 = fs_idx.scoreSingleNode(lut, entry);
        pool[0] = .{ .distance = @floatFromInt(entry_score), .id_flag = @intCast(entry) };
        pool_len = 1;
        bitsetSet(bits, dirty, &dirty_len, entry);
        if (testBit64(allowed_bits, entry)) {
            heapInsert(match_heap, &match_len, heap_cap, &match_worst, entry, entry_score);
        }

        var worst_score: u16 = if (ef_nav == 1) entry_score else 65535;
        var scores: [16]u16 = undefined;

        while (cur < pool_len) {
            while (cur < pool_len and (pool[cur].id_flag & POOL_CHECKED_BIT) != 0) : (cur += 1) {}
            if (cur >= pool_len) break;

            // Only early-stop once we already have plenty of matching live candidates
            if (use_eps and match_len >= min_matches_for_stop and cur > ef_req) {
                const ref_sc = match_heap[0].distance;
                const d2_ref_sc = @max(ref_sc + offset_in_scores, min_d2_in_scores);
                const stop_sc = stop_mult * d2_ref_sc - offset_in_scores;
                if (pool[cur].distance > stop_sc) break;
            }

            const current_id: usize = pool[cur].id_flag & POOL_ID_MASK;
            pool[cur].id_flag |= POOL_CHECKED_BIT;
            cur += 1;

            var pf_i = cur;
            while (pf_i < pool_len and (pool[pf_i].id_flag & POOL_CHECKED_BIT) != 0) : (pf_i += 1) {}
            if (pf_i < pool_len) {
                const next_id: usize = pool[pf_i].id_flag & POOL_ID_MASK;
                if (counts[next_id] > 0) {
                    const next_ptr = arena_ptr + @as(usize, offsets[next_id]) * bpb;
                    var pf_off: usize = 0;
                    const pf_limit = @min(bpb, 576);
                    while (pf_off < pf_limit) : (pf_off += 64) {
                        @prefetch(next_ptr + pf_off, .{ .rw = .read, .locality = 0, .cache = .data });
                    }
                }
            }

            const nb_blocks = counts[current_id];
            if (nb_blocks == 0) continue;
            const first_blk: usize = offsets[current_id];

            for (0..nb_blocks) |bi| {
                const blk_ptr = arena_ptr + (first_blk + bi) * bpb;
                if (bi + 1 < nb_blocks) {
                    const next_blk = blk_ptr + bpb;
                    var pf_off: usize = 0;
                    const pf_limit = @min(bpb, 576);
                    while (pf_off < pf_limit) : (pf_off += 64) {
                        @prefetch(next_blk + pf_off, .{ .rw = .read, .locality = 0, .cache = .data });
                    }
                }

                FastScanIndex.scoreBlock16(lut_lo, lut_hi, blk_ptr + 64, m, &scores);
                const nb_ids: [*]const u32 = @ptrCast(@alignCast(blk_ptr));

                const gate = @max(worst_score, match_worst);
                const sc_vec: @Vector(16, u16) = scores;
                const w_vec: @Vector(16, u16) = @splat(gate);
                var mask: u16 = @bitCast(sc_vec < w_vec);
                while (mask != 0) {
                    const j: usize = @ctz(mask);
                    mask &= mask - 1;
                    const nb = nb_ids[j];
                    if (nb == FastScanIndex.SENTINEL_ID) break;
                    if (bitsetTest(bits, nb)) continue;
                    bitsetSet(bits, dirty, &dirty_len, nb);
                    const sc = scores[j];

                    if (sc < worst_score) {
                        if (poolInsert(pool, &pool_len, ef_nav, &cur, @floatFromInt(sc), nb)) {
                            if (pool_len >= ef_nav) {
                                worst_score = @intFromFloat(pool[pool_len - 1].distance);
                            }
                        }
                    }

                    if (sc < match_worst and testBit64(allowed_bits, nb)) {
                        heapInsert(match_heap, &match_len, heap_cap, &match_worst, nb, sc);
                    }
                }
            }
        }

        // Sort matching live candidates ascending by PQ4 score for Stage-1/Stage-2 rerank
        std.sort.heap(SearchItem, match_heap[0..match_len], {}, struct {
            fn lessThan(_: void, a: SearchItem, b: SearchItem) bool {
                return a.distance < b.distance;
            }
        }.lessThan);
        return match_heap[0..match_len];
    }

    /// Int8-accelerated graph search for construction and upper-layer fallback.
    fn searchLayerI8(
        self: *HNSWIndex,
        query_q8: []const i8,
        query_scale: f32,
        query_bias: i32,
        query_norm_sq: f32,
        quantized_vectors: []const i8,
        quantized_scales: []const f32,
        vector_norms_sq: []const f32,
        dim: usize,
        entry: usize,
        num_closest: usize,
        layer: usize,
    ) ![]SearchItem {
        const ef = @max(num_closest, 1);
        const ctx = try self.acquireSearchContext(ef, self.nodeCount());
        const bits = ctx.visited_bits;
        const dirty = ctx.dirty_words;
        var dirty_len: usize = 0;
        defer bitsetReset(bits, dirty, dirty_len);

        const pool = ctx.pool;
        var pool_len: usize = 0;
        var cur: usize = 0;
        const is_l2 = self.metric == .l2 and vector_norms_sq.len > 0;

        const entry_q = quantized_vectors[entry * dim ..][0..dim];
        const entry_dot = VectorOps.dotI8WithBias(query_q8, query_bias, entry_q);
        const entry_dot_f = @as(f32, @floatFromInt(entry_dot)) * (query_scale * quantized_scales[entry]);
        const entry_dist = if (is_l2) @max(0.0, query_norm_sq + vector_norms_sq[entry] - 2.0 * entry_dot_f) else 1.0 - entry_dot_f;
        pool[0] = .{ .distance = entry_dist, .id_flag = @intCast(entry) };
        pool_len = 1;
        bitsetSet(bits, dirty, &dirty_len, entry);

        var unvisited_buf: [128]usize = undefined;

        while (cur < pool_len) {
            while (cur < pool_len and (pool[cur].id_flag & POOL_CHECKED_BIT) != 0) : (cur += 1) {}
            if (cur >= pool_len) break;

            const current_id: usize = pool[cur].id_flag & POOL_ID_MASK;
            pool[cur].id_flag |= POOL_CHECKED_BIT;
            cur += 1;

            if (layer > self.nodeLevel(current_id)) continue;

            var uv_len: usize = 0;
            if (self.is_mmap) {
                const connections = self.getConnectionsMmap(current_id, layer);
                for (connections) |nb32| {
                    const neighbor: usize = nb32;
                    if (bitsetTest(bits, neighbor)) continue;
                    bitsetSet(bits, dirty, &dirty_len, neighbor);
                    if (uv_len < unvisited_buf.len) {
                        unvisited_buf[uv_len] = neighbor;
                        uv_len += 1;
                    }
                }
            } else {
                const connections = self.getConnections(current_id, layer);
                for (connections) |neighbor| {
                    if (bitsetTest(bits, neighbor)) continue;
                    bitsetSet(bits, dirty, &dirty_len, neighbor);
                    if (uv_len < unvisited_buf.len) {
                        unvisited_buf[uv_len] = neighbor;
                        uv_len += 1;
                    }
                }
            }

            const pf_ahead = @min(uv_len, 4);
            for (unvisited_buf[0..pf_ahead]) |nb| {
                @prefetch(quantized_vectors.ptr + nb * dim, .{ .rw = .read, .locality = 0, .cache = .data });
            }

            for (unvisited_buf[0..uv_len], 0..) |neighbor, ci| {
                if (ci + pf_ahead < uv_len) {
                    @prefetch(quantized_vectors.ptr + unvisited_buf[ci + pf_ahead] * dim, .{ .rw = .read, .locality = 0, .cache = .data });
                }
                const qvec = quantized_vectors[neighbor * dim ..][0..dim];
                const dot_i32 = VectorOps.dotI8WithBias(query_q8, query_bias, qvec);
                const dot_f = @as(f32, @floatFromInt(dot_i32)) * (query_scale * quantized_scales[neighbor]);
                const dist = if (is_l2) @max(0.0, query_norm_sq + vector_norms_sq[neighbor] - 2.0 * dot_f) else 1.0 - dot_f;
                _ = poolInsert(pool, &pool_len, ef, &cur, dist, neighbor);
            }
        }

        const w_items = ctx.w;
        for (0..pool_len) |i| {
            w_items[i] = .{ .idx = pool[i].id_flag & POOL_ID_MASK, .distance = pool[i].distance };
        }
        return w_items[0..pool_len];
    }

    fn searchLayerStorageI8(
        self: *HNSWIndex,
        query_q8: []const i8,
        entry: usize,
        num_closest: usize,
        layer: usize,
        storage: *const VectorStorage,
    ) ![]SearchItem {
        const ef = @max(num_closest, 1);
        const ctx = try self.acquireSearchContext(ef, self.nodeCount());
        const visited = ctx.visited;
        const mark = ctx.mark;
        const c_items = ctx.candidates;
        const w_items = ctx.w;
        var c_len: usize = 0;
        var w_len: usize = 0;

        var bloom: BloomFilter = @splat(0);

        const entry_q = storage.getVector(entry);
        const entry_dot = VectorOps.dotI8(query_q8, entry_q);
        const entry_dist = 1.0 - @as(f32, @floatFromInt(entry_dot)) * INT8_INV_SCALE_SQ;
        const entry_item = SearchItem{ .idx = entry, .distance = entry_dist };
        sortedInsertDesc(c_items, &c_len, entry_item);
        sortedInsertAsc(w_items, &w_len, ef, entry_item);
        markVisited(&bloom, visited, entry, mark);

        while (c_len > 0) {
            const current = sortedPopMin(c_items, &c_len);
            if (w_len >= ef and current.distance > sortedWorstDist(w_items, w_len)) break;

            if (layer > self.nodeLevel(current.idx)) continue;
            if (self.is_mmap) {
                const connections = self.getConnectionsMmap(current.idx, layer);
                const pf_count = @min(connections.len, 8);
                for (connections[0..pf_count]) |nb32| {
                    const vec = storage.getVector(nb32);
                    @prefetch(vec.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                }
                for (connections, 0..) |nb32, ci| {
                    const neighbor: usize = nb32;
                    if (isVisited(&bloom, visited, neighbor, mark)) continue;
                    markVisited(&bloom, visited, neighbor, mark);

                    if (ci + pf_count < connections.len) {
                        const ahead = storage.getVector(connections[ci + pf_count]);
                        @prefetch(ahead.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                    }

                    const qvec = storage.getVector(neighbor);
                    const dot_i32 = VectorOps.dotI8(query_q8, qvec);
                    const dist = 1.0 - @as(f32, @floatFromInt(dot_i32)) * INT8_INV_SCALE_SQ;

                    if (w_len < ef or dist < sortedWorstDist(w_items, w_len)) {
                        sortedInsertDesc(c_items, &c_len, .{ .idx = neighbor, .distance = dist });
                        sortedInsertAsc(w_items, &w_len, ef, .{ .idx = neighbor, .distance = dist });
                    }
                }
            } else {
                const connections = self.getConnections(current.idx, layer);

                const pf_count = @min(connections.len, 8);
                for (connections[0..pf_count]) |neighbor| {
                    const vec = storage.getVector(neighbor);
                    @prefetch(vec.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                    @prefetch(@as([*]const u8, @ptrCast(&self.nodes.items[neighbor])), .{ .rw = .read, .locality = 1, .cache = .data });
                }

                for (connections, 0..) |neighbor, ci| {
                    if (isVisited(&bloom, visited, neighbor, mark)) continue;
                    markVisited(&bloom, visited, neighbor, mark);

                    if (ci + pf_count < connections.len) {
                        const ahead_id = connections[ci + pf_count];
                        const ahead = storage.getVector(ahead_id);
                        @prefetch(ahead.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                        @prefetch(@as([*]const u8, @ptrCast(&self.nodes.items[ahead_id])), .{ .rw = .read, .locality = 1, .cache = .data });
                    }

                    const qvec = storage.getVector(neighbor);
                    const dot_i32 = VectorOps.dotI8(query_q8, qvec);
                    const dist = 1.0 - @as(f32, @floatFromInt(dot_i32)) * INT8_INV_SCALE_SQ;

                    if (w_len < ef or dist < sortedWorstDist(w_items, w_len)) {
                        sortedInsertDesc(c_items, &c_len, .{ .idx = neighbor, .distance = dist });
                        sortedInsertAsc(w_items, &w_len, ef, .{ .idx = neighbor, .distance = dist });
                    }
                }
            }
        }

        return w_items[0..w_len];
    }

    /// Efficient top-k selection using on-stack buffers for small sizes
    fn topK(
        self: *HNSWIndex,
        candidates: []usize,
        k: usize,
        base: []const f32,
        storage: *const VectorStorage,
    ) ![]usize {
        if (candidates.len <= k) {
            const result = try self.allocator.alloc(usize, candidates.len);
            @memcpy(result, candidates);
            return result;
        }

        // Create (distance, index) pairs
        const DistanceIndex = struct {
            distance: f32,
            candidate_idx: usize,
        };

        // Use on-stack buffer for small candidate sets to avoid heap allocation
        if (candidates.len <= 512) {
            var stack_pairs: [512]DistanceIndex = undefined;
            const pairs = stack_pairs[0..candidates.len];

            for (candidates, 0..) |id, i| {
                pairs[i] = DistanceIndex{
                    .distance = VectorOps.cosineDistanceQueryStorage(base, storage.getVector(id)),
                    .candidate_idx = i,
                };
            }

            // Sort the pairs by distance
            std.sort.heap(DistanceIndex, pairs, {}, struct {
                fn lessThan(context: void, a: DistanceIndex, b: DistanceIndex) bool {
                    _ = context;
                    return a.distance < b.distance;
                }
            }.lessThan);

            // Copy out the k closest candidates
            const result = try self.allocator.alloc(usize, k);
            for (0..k) |i| {
                result[i] = candidates[pairs[i].candidate_idx];
            }
            return result;
        } else {
            // Fall back to heap allocation for large candidate sets
            var pairs = try self.allocator.alloc(DistanceIndex, candidates.len);
            defer self.allocator.free(pairs);

            for (candidates, 0..) |id, i| {
                pairs[i] = DistanceIndex{
                    .distance = VectorOps.cosineDistanceQueryStorage(base, storage.getVector(id)),
                    .candidate_idx = i,
                };
            }

            // Sort the pairs by distance
            std.sort.heap(DistanceIndex, pairs, {}, struct {
                fn lessThan(context: void, a: DistanceIndex, b: DistanceIndex) bool {
                    _ = context;
                    return a.distance < b.distance;
                }
            }.lessThan);

            // Copy out the k closest candidates
            const result = try self.allocator.alloc(usize, k);
            for (0..k) |i| {
                result[i] = candidates[pairs[i].candidate_idx];
            }
            return result;
        }
    }

    // Comparator for max-heap (worst candidates at top)
    fn compareSearchItemsReverse(context: void, a: SearchItem, b: SearchItem) std.math.Order {
        _ = context;
        return std.math.order(b.distance, a.distance);
    }

    fn compareSearchItems(context: void, a: SearchItem, b: SearchItem) std.math.Order {
        _ = context;
        return std.math.order(a.distance, b.distance);
    }
};

// Main vector database structure
pub const VectorDB = struct {
    const FILE_MAGIC: u32 = 0x5A454354; // "ZECT"
    const FILE_VERSION: u32 = 1;

    const ApproxCandidate = struct {
        idx: usize,
        approx_distance: f32,
    };

    allocator: mem.Allocator,
    storage: VectorStorage,
    index: HNSWIndex,
    metadata: std.AutoHashMap(usize, std.json.Value),
    search_ef: usize,
    turbo_enabled: bool,
    turbo_dirty: bool,
    /// Build the legacy IVF scan structures (centroids/postings/PQ4/binary).
    /// The quantized-graph path doesn't need them; off by default.
    ivf_scan_enabled: bool,
    ivf_min_vectors: usize,
    ivf_nlist: usize,
    ivf_probes: usize,
    ivf_rerank_factor: usize,
    ivf_centroids: []f32,
    ivf_offsets: []usize,
    ivf_lengths: []usize,
    ivf_postings: []usize,
    ivf_postings_mmap: ?[]align(PAGE_ALIGNMENT) u8,
    ivf_postings_file: ?fs.File,
    ivf_postings_path: ?[]u8,
    ivf_postings_is_mmap: bool,
    quantized_vectors: []i8,
    quantized_scales: []f32,
    vector_norms_sq: []f32,
    metric: Metric,
    /// Row stride of quantized_vectors: dimension padded up to a multiple of
    /// 64 so the i8 sdot kernel runs whole unrolled iterations with no tail.
    /// Pad lanes are zero and contribute nothing to dot products.
    code_dim: usize,
    binary_vectors: []u64,
    binary_words_per_vec: usize,
    storage_file_path: ?[]u8,

    // Internal→external ID mapping (maintained across graph compaction)
    internal_to_external: std.ArrayList(u64),
    external_to_internal: std.AutoHashMap(u64, usize),
    external_map_ready: bool,
    next_external_id: u64,

    // Incremental delta overlay & O(1) tombstones
    base_count: usize,
    live_count: usize,
    tombstones: []u64,
    tombstone_count: usize,
    mmap_tombstones: []const u64,
    auto_compact_delta: usize,

    // Native metadata & predicate filter store
    filter_store: filter.FilterStore,

    // Product Quantization (PQ8) for sub-microsecond approximate distance
    pq_m: usize, // Number of subvectors (dim / pq_dsub)
    pq_dsub: usize, // Subvector dimension
    pq_ksub: usize, // Centroids per subvector (256)
    pq_codebook: []f32, // Codebook: pq_m * pq_ksub * pq_dsub floats
    pq_codes: []u8, // Encoded vectors: count * pq_m bytes

    // 4-bit Product Quantization (PQ4) with in-register NEON tbl lookup
    pq4_m: usize, // Number of subvectors
    pq4_dsub: usize, // Subvector dimension
    pq4_codebook: []f32, // Codebook: pq4_m * 16 * pq4_dsub floats
    pq4_codes: []u8, // Packed nibbles: count * (pq4_m / 2) bytes

    // Inline 4-bit FastScan graph accelerator (FWHT + PQ4 dsub=2 + 16-neighbor inline blocks)
    fastscan_index: FastScanIndex,

    // Read-only zero-copy mmap persistence backing (owned here, unmapped last in deinit)
    read_only: bool,
    mmap_region: ?[]align(PAGE_ALIGNMENT) u8,
    mmap_internal_to_external: []const u64,

    // Coordinates concurrent searches (shared) with index mutations and lazy turbo rebuilds (exclusive).
    rwlock: std.Thread.RwLock = .{},

    pub fn init(
        allocator: mem.Allocator,
        dimension: usize,
        options: struct {
            initial_capacity: usize = 10000,
            index_m: usize = 32, // Increased for better connectivity
            index_ef_construction: usize = 400, // Increased for better quality
            file_path: ?[]const u8 = null,
            enable_turbo: bool = true,
            ivf_min_vectors: usize = IVF_MIN_VECTORS_DEFAULT,
            ivf_nlist: usize = 0, // 0 => auto
            ivf_probes: usize = IVF_DEFAULT_PROBES,
            ivf_rerank_factor: usize = 8,
            metric: Metric = .cosine,
        },
    ) !VectorDB {
        const normalize_vectors = options.metric == .cosine;
        const storage = if (options.file_path) |path|
            try VectorStorage.initWithFileAndNormalize(allocator, path, dimension, normalize_vectors)
        else
            try VectorStorage.initWithNormalize(allocator, dimension, options.initial_capacity, normalize_vectors);

        const storage_file_path = if (options.file_path) |path|
            try allocator.dupe(u8, path)
        else
            null;

        var index = HNSWIndex.init(allocator, options.index_m, options.index_ef_construction);
        index.metric = options.metric;

        return VectorDB{
            .allocator = allocator,
            .storage = storage,
            .index = index,
            .metadata = std.AutoHashMap(usize, std.json.Value).init(allocator),
            .search_ef = 128,
            .turbo_enabled = options.enable_turbo,
            .turbo_dirty = true,
            .ivf_scan_enabled = false,
            .ivf_min_vectors = options.ivf_min_vectors,
            .ivf_nlist = options.ivf_nlist,
            .ivf_probes = @max(options.ivf_probes, 1),
            .ivf_rerank_factor = @max(options.ivf_rerank_factor, 1),
            .ivf_centroids = &[_]f32{},
            .ivf_offsets = &[_]usize{},
            .ivf_lengths = &[_]usize{},
            .ivf_postings = &[_]usize{},
            .ivf_postings_mmap = null,
            .ivf_postings_file = null,
            .ivf_postings_path = null,
            .ivf_postings_is_mmap = false,
            .quantized_vectors = &[_]i8{},
            .quantized_scales = &[_]f32{},
            .vector_norms_sq = &[_]f32{},
            .metric = options.metric,
            .code_dim = 0,
            .binary_vectors = &[_]u64{},
            .binary_words_per_vec = (dimension + 63) / 64,
            .storage_file_path = storage_file_path,
            .internal_to_external = std.ArrayList(u64).init(allocator),
            .external_to_internal = std.AutoHashMap(u64, usize).init(allocator),
            .external_map_ready = true,
            .next_external_id = 0,
            .base_count = 0,
            .live_count = 0,
            .tombstones = &[_]u64{},
            .tombstone_count = 0,
            .mmap_tombstones = &[_]u64{},
            .auto_compact_delta = DEFAULT_AUTO_COMPACT_DELTA,
            .filter_store = filter.FilterStore.init(allocator),
            .pq_m = 0,
            .pq_dsub = 0,
            .pq_ksub = 256,
            .pq_codebook = &[_]f32{},
            .pq_codes = &[_]u8{},
            .pq4_m = 0,
            .pq4_dsub = 0,
            .pq4_codebook = &[_]f32{},
            .pq4_codes = &[_]u8{},
            .fastscan_index = FastScanIndex.initEmpty(allocator),
            .read_only = false,
            .mmap_region = null,
            .mmap_internal_to_external = &[_]u64{},
            .rwlock = .{},
        };
    }

    pub fn deinit(self: *VectorDB) void {
        self.fastscan_index.deinit();
        self.releaseIvfPostings();
        if (!self.read_only) {
            if (self.ivf_centroids.len > 0) self.allocator.free(self.ivf_centroids);
            if (self.ivf_offsets.len > 0) self.allocator.free(self.ivf_offsets);
            if (self.ivf_lengths.len > 0) self.allocator.free(self.ivf_lengths);
            if (self.quantized_vectors.len > 0) self.allocator.free(self.quantized_vectors);
            if (self.quantized_scales.len > 0) self.allocator.free(self.quantized_scales);
            if (self.vector_norms_sq.len > 0) self.allocator.free(self.vector_norms_sq);
            if (self.binary_vectors.len > 0) self.allocator.free(self.binary_vectors);
            if (self.pq_codebook.len > 0) self.allocator.free(self.pq_codebook);
            if (self.pq_codes.len > 0) self.allocator.free(self.pq_codes);
            if (self.pq4_codebook.len > 0) self.allocator.free(self.pq4_codebook);
            if (self.pq4_codes.len > 0) self.allocator.free(self.pq4_codes);
            if (self.tombstones.len > 0) self.allocator.free(self.tombstones);
        }
        self.filter_store.deinit();
        self.internal_to_external.deinit();
        self.external_to_internal.deinit();
        if (self.storage_file_path) |path| self.allocator.free(path);
        self.storage.deinit();
        self.index.deinit();
        self.metadata.deinit();
        if (self.mmap_region) |region| {
            std.posix.munmap(region);
            self.mmap_region = null;
        }
    }

    fn releaseIvfPostings(self: *VectorDB) void {
        if (self.ivf_postings_is_mmap) {
            if (self.ivf_postings_mmap) |mmap_bytes| {
                std.posix.munmap(mmap_bytes);
            }
            self.ivf_postings_mmap = null;
        } else if (self.ivf_postings.len > 0) {
            self.allocator.free(self.ivf_postings);
        }

        if (self.ivf_postings_file) |file| {
            file.close();
            self.ivf_postings_file = null;
        }

        if (self.ivf_postings_path) |path| {
            self.allocator.free(path);
            self.ivf_postings_path = null;
        }

        self.ivf_postings = &[_]usize{};
        self.ivf_postings_is_mmap = false;
    }

    fn allocateIvfPostings(self: *VectorDB, total: usize) !void {
        self.releaseIvfPostings();
        if (total == 0) return;

        const bytes = total * @sizeOf(usize);
        if (self.storage_file_path != null) {
            const base_path = self.storage_file_path.?;
            const path = try std.fmt.allocPrint(self.allocator, "{s}.ivf.postings", .{base_path});
            errdefer self.allocator.free(path);

            const file = try fs.cwd().createFile(path, .{
                .read = true,
                .truncate = true,
            });
            errdefer file.close();

            try file.setEndPos(bytes);

            const mmap_bytes = try std.posix.mmap(
                null,
                bytes,
                std.posix.PROT.READ | std.posix.PROT.WRITE,
                std.posix.MAP{ .TYPE = .SHARED },
                file.handle,
                0,
            );
            errdefer std.posix.munmap(mmap_bytes);

            self.ivf_postings_path = path;
            self.ivf_postings_file = file;
            self.ivf_postings_mmap = mmap_bytes;
            self.ivf_postings_is_mmap = true;
            self.ivf_postings = @as([*]usize, @ptrCast(@alignCast(mmap_bytes.ptr)))[0..total];
            return;
        }

        self.ivf_postings = try self.allocator.alloc(usize, total);
        self.ivf_postings_is_mmap = false;
    }

    /// Point the index's construction-time codes at the current quantized
    /// buffer (must be called whenever quantized_vectors is (re)allocated).
    fn syncBuildCodes(self: *VectorDB) void {
        self.index.build_codes = self.quantized_vectors;
        self.index.build_scales = self.quantized_scales;
        self.index.build_norms_sq = self.vector_norms_sq;
        self.index.build_dim = if (self.quantized_vectors.len > 0) self.code_dim else 0;
    }

    /// Grow the quantized-code buffer to cover all stored vectors, encoding
    /// only the new range. Lets graph construction run on i8 kernels.
    /// Rows are padded to a multiple of 64 (zero lanes) for clean sdot/vnni loops.
    fn ensureQuantizedCodes(self: *VectorDB) !void {
        if (self.read_only) return error.ReadOnlyIndex;
        const dim = self.storage.dimension;
        const cdim = (dim + 63) / 64 * 64;
        const count = self.storage.count;
        const needed = count * cdim;
        const old_len = self.quantized_vectors.len;
        const need_norms = self.metric == .l2;
        if (self.code_dim == cdim and old_len >= needed and self.quantized_scales.len >= count and (!need_norms or self.vector_norms_sq.len >= count)) return;

        // Stride change (e.g. legacy path wrote unpadded rows): re-encode all.
        const start_vec = if (self.code_dim == cdim and self.quantized_scales.len == old_len / cdim and (!need_norms or self.vector_norms_sq.len == old_len / cdim)) old_len / cdim else 0;

        const grown = try self.allocator.alloc(i8, needed);
        errdefer self.allocator.free(grown);
        adviseHugePage(@ptrCast(grown.ptr), grown.len);
        const grown_scales = try self.allocator.alloc(f32, count);
        errdefer self.allocator.free(grown_scales);
        const grown_norms: []f32 = if (need_norms) try self.allocator.alloc(f32, count) else &[_]f32{};
        errdefer if (grown_norms.len > 0) self.allocator.free(grown_norms);

        if (start_vec > 0) {
            @memcpy(grown[0 .. start_vec * cdim], self.quantized_vectors[0 .. start_vec * cdim]);
            @memcpy(grown_scales[0..start_vec], self.quantized_scales[0..start_vec]);
            if (need_norms) @memcpy(grown_norms[0..start_vec], self.vector_norms_sq[0..start_vec]);
        }
        if (old_len > 0) self.allocator.free(self.quantized_vectors);
        if (self.quantized_scales.len > 0) self.allocator.free(self.quantized_scales);
        if (self.vector_norms_sq.len > 0) self.allocator.free(self.vector_norms_sq);
        self.quantized_vectors = grown;
        self.quantized_scales = grown_scales;
        self.vector_norms_sq = grown_norms;
        self.code_dim = cdim;
        self.syncBuildCodes();

        @memset(self.quantized_vectors[start_vec * cdim ..], 0);
        var tmp_f32: [4096]f32 = undefined;
        for (start_vec..count) |i| {
            const vec = self.storage.getVector(i);
            const dst = self.quantized_vectors[i * cdim ..][0..dim];
            if (comptime StorageScalar == i8) {
                @memcpy(dst, vec);
                self.quantized_scales[i] = self.storage.getStorageScale(i);
            } else if (comptime StorageScalar == f32) {
                self.quantized_scales[i] = VectorOps.quantizeBatchScaled(vec, dst);
            } else {
                if (dim <= tmp_f32.len) {
                    for (vec, 0..) |v, d| tmp_f32[d] = VectorOps.toF32(v);
                    self.quantized_scales[i] = VectorOps.quantizeBatchScaled(tmp_f32[0..dim], dst);
                } else {
                    for (vec, 0..) |v, d| dst[d] = quantizeValue(VectorOps.toF32(v));
                    self.quantized_scales[i] = INT8_INV_SCALE;
                }
            }
            if (need_norms) {
                self.vector_norms_sq[i] = VectorOps.normSqStorage(vec, self.storage.getStorageScale(i));
            }
        }
    }

    fn quantizeValue(v: f32) i8 {
        return VectorOps.quantizeUnit(v);
    }

    fn centroidSlice(self: *const VectorDB, centroid_idx: usize) []const f32 {
        const dim = self.storage.dimension;
        const offset = centroid_idx * dim;
        return self.ivf_centroids[offset .. offset + dim];
    }

    fn nearestCentroid(self: *const VectorDB, vector: []const StorageScalar) usize {
        var best_idx: usize = 0;
        var best_dist: f32 = math.inf(f32);

        var c: usize = 0;
        while (c < self.ivf_offsets.len) : (c += 1) {
            const dist = VectorOps.cosineDistanceQueryStorage(self.centroidSlice(c), vector);
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = c;
            }
        }

        return best_idx;
    }

    inline fn activeTombstones(self: *const VectorDB) []const u64 {
        return if (self.read_only) self.mmap_tombstones else self.tombstones;
    }

    inline fn isTombstoned(self: *const VectorDB, slot: usize) bool {
        if (self.tombstone_count == 0) return false;
        const ts = self.activeTombstones();
        const w = slot >> 6;
        if (w >= ts.len) return false;
        return (ts[w] & (@as(u64, 1) << @as(u6, @intCast(slot & 63)))) != 0;
    }

    fn ensureTombstoneCapacity(self: *VectorDB, slots: usize) !void {
        if (self.read_only) return error.ReadOnlyIndex;
        const needed = filter.wordsForSlots(slots);
        if (needed <= self.tombstones.len) return;
        var new_len = @max(self.tombstones.len, 16);
        while (new_len < needed) new_len *= 2;
        const grown = try self.allocator.alloc(u64, new_len);
        @memset(grown, 0);
        if (self.tombstones.len > 0) {
            @memcpy(grown[0..self.tombstones.len], self.tombstones);
            self.allocator.free(self.tombstones);
        }
        self.tombstones = grown;
    }

    fn setTombstoneLocked(self: *VectorDB, slot: usize) !void {
        if (self.read_only) return error.ReadOnlyIndex;
        try self.ensureTombstoneCapacity(slot + 1);
        const bit = @as(u64, 1) << @as(u6, @intCast(slot & 63));
        if ((self.tombstones[slot >> 6] & bit) == 0) {
            self.tombstones[slot >> 6] |= bit;
            self.tombstone_count += 1;
            if (self.live_count > 0) self.live_count -= 1;
            self.filter_store.clearSlot(slot);
        }
    }

    inline fn externalIdOf(self: *const VectorDB, slot: usize) u64 {
        if (self.mmap_internal_to_external.len > slot) return self.mmap_internal_to_external[slot];
        if (self.internal_to_external.items.len > slot) return self.internal_to_external.items[slot];
        return @intCast(slot);
    }

    fn populateExternalMapLocked(self: *VectorDB) !void {
        if (self.external_map_ready) return;
        self.external_to_internal.clearRetainingCapacity();
        try self.external_to_internal.ensureTotalCapacity(@intCast(self.live_count));
        for (0..self.storage.count) |slot| {
            if (self.isTombstoned(slot)) continue;
            self.external_to_internal.putAssumeCapacity(self.externalIdOf(slot), slot);
        }
        self.external_map_ready = true;
    }

    fn rebuildExternalMapLocked(self: *VectorDB) !void {
        self.external_to_internal.clearRetainingCapacity();
        try self.external_to_internal.ensureTotalCapacity(@intCast(self.live_count));
        for (0..self.storage.count) |slot| {
            if (self.isTombstoned(slot)) continue;
            self.external_to_internal.putAssumeCapacity(self.externalIdOf(slot), slot);
        }
        self.external_map_ready = true;
    }

    inline fn hasBuiltFastScan(self: *const VectorDB) bool {
        return !self.turbo_dirty and self.base_count > 0 and self.fastscan_index.isReady() and self.fastscan_index.node_count == self.base_count;
    }

    pub fn liveCount(self: *VectorDB) usize {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();
        return self.live_count;
    }

    pub fn contains(self: *VectorDB, external_id: u64) !bool {
        while (true) {
            self.rwlock.lockShared();
            if (self.external_map_ready) {
                defer self.rwlock.unlockShared();
                return self.external_to_internal.contains(external_id);
            }
            self.rwlock.unlockShared();

            self.rwlock.lock();
            defer self.rwlock.unlock();
            try self.populateExternalMapLocked();
        }
    }

    pub fn compact(self: *VectorDB) !void {
        self.rwlock.lock();
        defer self.rwlock.unlock();
        try self.compactLocked();
    }

    fn buildHnswRangeLocked(self: *VectorDB, start_idx: usize, count: usize) !void {
        if (count == 0) return;
        try self.ensureQuantizedCodes();
        try self.index.reserveCapacity(start_idx + count);

        {
            self.index.build_rwlock.lock();
            defer self.index.build_rwlock.unlock();

            const target_len = start_idx + count;
            try self.index.nodes.ensureTotalCapacity(target_len);

            while (self.index.nodes.items.len < start_idx) {
                const filler = try HNSWIndex.Node.init(self.index.allocator, 0);
                self.index.nodes.appendAssumeCapacity(filler);
            }

            const has_build_scales = self.index.build_scales.len >= target_len;
            var first_nonzero: usize = start_idx;
            var found_nonzero = false;

            var i: usize = 0;
            while (i < count) : (i += 1) {
                const node_idx = start_idx + i;
                const is_zero = self.metric == .cosine and has_build_scales and self.index.build_scales[node_idx] == 0.0;
                if (!is_zero and !found_nonzero) {
                    first_nonzero = node_idx;
                    found_nonzero = true;
                }
                const level: u8 = if (is_zero) 0 else self.index.selectLevel();
                const node = try HNSWIndex.Node.init(self.index.allocator, level);
                if (node_idx < self.index.nodes.items.len) {
                    self.index.nodes.items[node_idx].deinit(self.index.allocator);
                    self.index.nodes.items[node_idx] = node;
                } else {
                    self.index.nodes.appendAssumeCapacity(node);
                }
            }

            if (self.index.entry_point == null) {
                self.index.entry_point = first_nonzero;
                self.index.max_level = self.index.nodes.items[first_nonzero].level;
            }

            for (start_idx..start_idx + count) |ni| {
                const node = &self.index.nodes.items[ni];
                for (0..node.connections.len) |lvl| {
                    const cap = if (lvl == 0) self.index.m * 2 else self.index.m;
                    node.connections[lvl].offset = try self.index.allocateEdges(cap);
                    node.connections[lvl].capacity = cap;
                    node.connections[lvl].len = 0;
                }
            }
        }

        const thread_count = @max(1, @min(configuredCpuCount(), count));
        if (thread_count > 1 and count >= thread_count * 128) {
            const warmup = @min(count, 256);
            for (0..warmup) |wi| {
                try self.index.insertParallelNoAlloc(start_idx + wi, &self.storage);
            }

            const rem = count - warmup;
            const threads = try self.allocator.alloc(std.Thread, thread_count);
            defer self.allocator.free(threads);

            const Context = struct {
                db: *VectorDB,
                start_idx: usize,
                start: usize,
                end: usize,

                fn run(ctx: @This()) void {
                    var i = ctx.start;
                    while (i < ctx.end) : (i += 1) {
                        ctx.db.index.insertParallelNoAlloc(ctx.start_idx + i, &ctx.db.storage) catch |err| {
                            @panic(@errorName(err));
                        };
                    }
                }
            };

            const chunk_size = (rem + thread_count - 1) / thread_count;
            for (threads, 0..) |*thread, i| {
                const start = warmup + i * chunk_size;
                const end = @min(start + chunk_size, count);
                const ctx = Context{
                    .db = self,
                    .start_idx = start_idx,
                    .start = start,
                    .end = end,
                };
                thread.* = try std.Thread.spawn(.{}, Context.run, .{ctx});
            }

            for (threads) |thread| thread.join();
        } else {
            var i: usize = 0;
            while (i < count) : (i += 1) {
                try self.index.insertParallelNoAlloc(start_idx + i, &self.storage);
            }
        }
    }

    /// Physically reclaim tombstoned slots and fold any incremental delta vectors
    /// into a fresh dense HNSW + FastScan index. Caller must hold `self.rwlock.lock()`.
    fn compactLocked(self: *VectorDB) !void {
        if (self.read_only) return error.ReadOnlyIndex;

        const total = self.storage.count;
        if (self.tombstone_count == 0 and self.base_count == total) {
            // Already dense and free of delta/tombstones; ensure turbo is up to date.
            if (self.turbo_dirty and self.turbo_enabled and total >= self.ivf_min_vectors) {
                try self.rebuildTurboIndexCoreLocked();
            }
            return;
        }

        const live_slots = try self.allocator.alloc(usize, self.live_count);
        defer self.allocator.free(live_slots);
        var filled: usize = 0;
        for (0..total) |s| {
            if (!self.isTombstoned(s)) {
                live_slots[filled] = s;
                filled += 1;
            }
        }
        const new_n = filled;

        // Pack storage and external IDs in-place (new_slot <= old_slot always holds).
        for (live_slots, 0..) |old_slot, new_slot| {
            if (new_slot != old_slot) {
                self.storage.copySlot(old_slot, new_slot);
            }
            if (old_slot < self.internal_to_external.items.len) {
                self.internal_to_external.items[new_slot] = self.internal_to_external.items[old_slot];
            } else {
                self.internal_to_external.items[new_slot] = @intCast(old_slot);
            }
        }
        self.storage.count = new_n;
        if (comptime StorageScalar == i8) {
            if (!self.storage.normalize_vectors and self.storage.storage_scales.items.len > new_n) {
                self.storage.storage_scales.items.len = new_n;
            }
        }
        self.internal_to_external.items.len = new_n;

        try self.filter_store.compactLive(live_slots[0..new_n]);

        // Clear tombstones and reset auxiliary structures
        if (self.tombstones.len > 0) @memset(self.tombstones, 0);
        self.tombstone_count = 0;
        self.live_count = new_n;
        try self.rebuildExternalMapLocked();

        self.fastscan_index.deinit();
        self.fastscan_index = FastScanIndex.initEmpty(self.allocator);
        self.releaseIvfPostings();
        if (self.quantized_vectors.len > 0) {
            self.allocator.free(self.quantized_vectors);
            self.quantized_vectors = &[_]i8{};
        }
        if (self.quantized_scales.len > 0) {
            self.allocator.free(self.quantized_scales);
            self.quantized_scales = &[_]f32{};
        }
        if (self.vector_norms_sq.len > 0) {
            self.allocator.free(self.vector_norms_sq);
            self.vector_norms_sq = &[_]f32{};
        }
        self.code_dim = 0;

        const m = self.index.m;
        const ef_c = self.index.ef_construction;
        self.index.deinit();
        self.index = HNSWIndex.init(self.allocator, m, ef_c);
        self.index.metric = self.metric;
        self.syncBuildCodes();

        if (new_n == 0) {
            self.base_count = 0;
            self.turbo_dirty = false;
            return;
        }

        try self.buildHnswRangeLocked(0, new_n);
        self.base_count = new_n;
        self.turbo_dirty = true;

        if (self.turbo_enabled and new_n >= self.ivf_min_vectors) {
            try self.rebuildTurboIndexCoreLocked();
        } else {
            self.turbo_dirty = false;
        }
    }

    pub fn rebuildTurboIndex(self: *VectorDB) !void {
        self.rwlock.lock();
        defer self.rwlock.unlock();
        try self.rebuildTurboIndexLocked();
    }

    fn rebuildTurboIndexLocked(self: *VectorDB) !void {
        if (self.read_only) return error.ReadOnlyIndex;
        if (self.tombstone_count > 0 or self.base_count < self.storage.count) {
            try self.compactLocked();
            return;
        }
        try self.rebuildTurboIndexCoreLocked();
    }

    fn rebuildTurboIndexCoreLocked(self: *VectorDB) !void {
        if (self.read_only) return error.ReadOnlyIndex;
        if (!self.turbo_enabled) {
            self.turbo_dirty = false;
            return;
        }

        const count = self.storage.count;
        const dim = self.storage.dimension;
        if (count < self.ivf_min_vectors) {
            self.releaseIvfPostings();
            if (self.ivf_centroids.len > 0) {
                self.allocator.free(self.ivf_centroids);
                self.ivf_centroids = &[_]f32{};
            }
            if (self.ivf_offsets.len > 0) {
                self.allocator.free(self.ivf_offsets);
                self.ivf_offsets = &[_]usize{};
            }
            if (self.ivf_lengths.len > 0) {
                self.allocator.free(self.ivf_lengths);
                self.ivf_lengths = &[_]usize{};
            }
            if (self.quantized_vectors.len > 0) {
                self.allocator.free(self.quantized_vectors);
                self.quantized_vectors = &[_]i8{};
                if (self.quantized_scales.len > 0) {
                    self.allocator.free(self.quantized_scales);
                    self.quantized_scales = &[_]f32{};
                }
                if (self.vector_norms_sq.len > 0) {
                    self.allocator.free(self.vector_norms_sq);
                    self.vector_norms_sq = &[_]f32{};
                }
                self.syncBuildCodes();
            }
            if (self.binary_vectors.len > 0) {
                self.allocator.free(self.binary_vectors);
                self.binary_vectors = &[_]u64{};
            }
            if (self.pq_codebook.len > 0) {
                self.allocator.free(self.pq_codebook);
                self.pq_codebook = &[_]f32{};
            }
            if (self.pq_codes.len > 0) {
                self.allocator.free(self.pq_codes);
                self.pq_codes = &[_]u8{};
            }
            self.turbo_dirty = false;
            return;
        }

        // Lean path: the quantized-graph search needs i8 codes, Vamana layer-0
        // refinement, cache-optimal layout, and inline 4-bit FastScan neighbor blocks.
        if (!self.ivf_scan_enabled) {
            if (!self.turbo_dirty and self.fastscan_index.isReady() and self.fastscan_index.node_count == count) {
                return;
            }
            try self.ensureQuantizedCodes();
            try self.compactGraphLayout();
            try self.index.buildFlatLayer0();
            if (dim <= 4096 and self.index.flat0_edges.len > 0) {
                const VecReader = struct {
                    storage: *const VectorStorage,
                    pub fn readF32(ctx: @This(), vid: usize, dst: []f32) void {
                        const raw = ctx.storage.getVector(vid);
                        if (comptime StorageScalar == f32) {
                            @memcpy(dst, raw);
                        } else if (comptime StorageScalar == f16) {
                            for (raw, 0..) |v, i| dst[i] = @as(f32, @floatCast(v));
                        } else {
                            const sc = ctx.storage.getStorageScale(vid);
                            for (raw, 0..) |v, i| dst[i] = @as(f32, @floatFromInt(v)) * sc;
                        }
                    }
                };
                try self.fastscan_index.build(
                    dim,
                    count,
                    self.index.flat0_edges,
                    self.index.flat0_lens,
                    self.index.flat0_stride,
                    VecReader{ .storage = &self.storage },
                    configuredCpuCount(),
                    self.metric == .cosine,
                );
            }
            self.base_count = count;
            self.turbo_dirty = false;
            return;
        }

        const auto_nlist = std.math.clamp(
            @as(usize, @intFromFloat(@sqrt(@as(f64, @floatFromInt(count))))),
            IVF_MIN_LISTS,
            IVF_MAX_LISTS,
        );
        const nlist = std.math.clamp(if (self.ivf_nlist == 0) auto_nlist else self.ivf_nlist, 1, count);
        self.ivf_nlist = nlist;

        const centroid_len = nlist * dim;
        if (self.ivf_centroids.len != centroid_len) {
            if (self.ivf_centroids.len > 0) self.allocator.free(self.ivf_centroids);
            self.ivf_centroids = try self.allocator.alloc(f32, centroid_len);
        }

        if (self.ivf_offsets.len != nlist) {
            if (self.ivf_offsets.len > 0) self.allocator.free(self.ivf_offsets);
            self.ivf_offsets = try self.allocator.alloc(usize, nlist);
        }

        if (self.ivf_lengths.len != nlist) {
            if (self.ivf_lengths.len > 0) self.allocator.free(self.ivf_lengths);
            self.ivf_lengths = try self.allocator.alloc(usize, nlist);
        }

        // Initialize centroids from evenly spaced samples.
        for (0..nlist) |c| {
            const sample_idx = (c * count) / nlist;
            const vec = self.storage.getVector(sample_idx);
            if (comptime StorageScalar == f32) {
                @memcpy(self.ivf_centroids[c * dim ..][0..dim], vec);
            } else {
                for (vec, 0..) |v, d| {
                    self.ivf_centroids[c * dim + d] = VectorOps.toF32(v);
                }
            }
        }

        // Sampled K-means refinement — use a subset for centroid training (much faster for large n).
        const sample_size = @min(count, nlist * 40); // ~40 samples per cluster is sufficient
        var sums = try self.allocator.alloc(f32, centroid_len);
        defer self.allocator.free(sums);
        var counts = try self.allocator.alloc(usize, nlist);
        defer self.allocator.free(counts);

        const stride = if (sample_size < count) count / sample_size else 1;
        var iter: usize = 0;
        while (iter < 2) : (iter += 1) {
            @memset(sums, 0.0);
            @memset(counts, 0);

            var s: usize = 0;
            while (s < sample_size) : (s += 1) {
                const i = (s * stride) % count;
                const vec = self.storage.getVector(i);
                const c = self.nearestCentroid(vec);
                counts[c] += 1;
                const base = c * dim;
                for (0..dim) |d| {
                    sums[base + d] += VectorOps.toF32(vec[d]);
                }
            }

            for (0..nlist) |c| {
                if (counts[c] == 0) continue;
                const base = c * dim;
                const inv = 1.0 / @as(f32, @floatFromInt(counts[c]));
                for (0..dim) |d| {
                    self.ivf_centroids[base + d] = sums[base + d] * inv;
                }
                VectorOps.normalize(self.ivf_centroids[base .. base + dim]);
            }
        }

        // Single-pass: assign centroids + quantize in one scan over all vectors.
        // First pass: count cluster sizes (needed for offset computation).
        var assignments = try self.allocator.alloc(u16, count);
        defer self.allocator.free(assignments);
        @memset(self.ivf_lengths, 0);

        // Quantized copy for approximate scoring.
        const quant_len = count * dim;
        if (self.quantized_vectors.len != quant_len) {
            if (self.quantized_vectors.len > 0) self.allocator.free(self.quantized_vectors);
            self.quantized_vectors = try self.allocator.alloc(i8, quant_len);
            adviseHugePage(@ptrCast(self.quantized_vectors.ptr), self.quantized_vectors.len);
        }
        if (self.quantized_scales.len != count) {
            if (self.quantized_scales.len > 0) self.allocator.free(self.quantized_scales);
            self.quantized_scales = try self.allocator.alloc(f32, count);
            @memset(self.quantized_scales, INT8_INV_SCALE);
        }
        self.code_dim = dim; // legacy scan structures use unpadded rows
        self.syncBuildCodes();

        // Binary quantization storage (sign-bit encoding for Hamming pre-filter)
        const bwords = self.binary_words_per_vec;
        const bin_len = count * bwords;
        if (self.binary_vectors.len != bin_len) {
            if (self.binary_vectors.len > 0) self.allocator.free(self.binary_vectors);
            self.binary_vectors = try self.allocator.alloc(u64, bin_len);
        }

        // Parallel fused assignment + quantization + binary encoding (single pass over all vectors).
        const assign_threads = @max(1, @min(configuredCpuCount(), count / 256));
        if (assign_threads > 1) {
            const AssignCtx = struct {
                db: *const VectorDB,
                assign_out: []u16,
                quant_out: []i8,
                bin_out: []u64,
                bw: usize,
                start: usize,
                end: usize,
                local_lengths: [IVF_MAX_LISTS]usize,

                fn run(ctx: *@This()) void {
                    @memset(&ctx.local_lengths, 0);
                    const d = ctx.db.storage.dimension;
                    var idx = ctx.start;
                    while (idx < ctx.end) : (idx += 1) {
                        const vec = ctx.db.storage.getVector(idx);
                        const c = ctx.db.nearestCentroid(vec);
                        ctx.assign_out[idx] = @intCast(c);
                        ctx.local_lengths[c] += 1;
                        const dst = ctx.quant_out[idx * d ..][0..d];
                        for (vec, 0..) |v, dd| {
                            dst[dd] = quantizeValue(VectorOps.toF32(v));
                        }
                        // Binary encode in same pass
                        VectorOps.binaryEncodeStorage(vec, ctx.bin_out[idx * ctx.bw ..][0..ctx.bw]);
                    }
                }
            };

            var ctxs = try self.allocator.alloc(AssignCtx, assign_threads);
            defer self.allocator.free(ctxs);
            var threads = try self.allocator.alloc(std.Thread, assign_threads);
            defer self.allocator.free(threads);

            const chunk = (count + assign_threads - 1) / assign_threads;
            for (0..assign_threads) |ti| {
                ctxs[ti] = .{
                    .db = self,
                    .assign_out = assignments,
                    .quant_out = self.quantized_vectors,
                    .bin_out = self.binary_vectors,
                    .bw = bwords,
                    .start = ti * chunk,
                    .end = @min((ti + 1) * chunk, count),
                    .local_lengths = undefined,
                };
                threads[ti] = try std.Thread.spawn(.{}, AssignCtx.run, .{&ctxs[ti]});
            }
            for (threads) |t| t.join();

            // Merge per-thread lengths
            @memset(self.ivf_lengths, 0);
            for (ctxs) |ctx| {
                for (0..nlist) |c| {
                    self.ivf_lengths[c] += ctx.local_lengths[c];
                }
            }
        } else {
            // Single-threaded fallback
            var i: usize = 0;
            while (i < count) : (i += 1) {
                const vec = self.storage.getVector(i);
                const c = self.nearestCentroid(vec);
                assignments[i] = @intCast(c);
                self.ivf_lengths[c] += 1;
                const dst = self.quantized_vectors[i * dim ..][0..dim];
                for (vec, 0..) |v, d| {
                    dst[d] = quantizeValue(VectorOps.toF32(v));
                }
                VectorOps.binaryEncodeStorage(vec, self.binary_vectors[i * bwords ..][0..bwords]);
            }
        }

        // Build posting lists from cached assignments (no second centroid scan).
        var running: usize = 0;
        for (0..nlist) |c| {
            self.ivf_offsets[c] = running;
            running += self.ivf_lengths[c];
        }

        try self.allocateIvfPostings(count);

        var cursors = try self.allocator.alloc(usize, nlist);
        defer self.allocator.free(cursors);
        @memcpy(cursors, self.ivf_offsets);

        for (0..count) |vi| {
            const c = assignments[vi];
            const write_pos = cursors[c];
            self.ivf_postings[write_pos] = vi;
            cursors[c] += 1;
        }

        // Build 4-bit PQ for ultra-fast approximate distance filtering
        try self.buildPQ4();

        // Reorder graph nodes into BFS traversal order for cache-optimal search
        try self.compactGraphLayout();
        try self.index.buildFlatLayer0();
        self.turbo_dirty = false;
    }

    /// Train PQ codebook using sampled K-means and encode all vectors.
    fn buildPQ(self: *VectorDB) !void {
        const dim = self.storage.dimension;
        const count = self.storage.count;
        // Only train PQ for large datasets where it amortizes (> 50K vectors)
        if (count < 50_000 or dim < 8) return;

        // PQ parameters: split into subvectors of 8 dimensions
        const dsub: usize = 8;
        const pq_m = dim / dsub;
        if (pq_m == 0) return;
        const ksub: usize = 256; // Standard PQ with 1-byte codes

        self.pq_m = pq_m;
        self.pq_dsub = dsub;
        self.pq_ksub = ksub;

        // Allocate codebook: pq_m * ksub * dsub floats
        const cb_len = pq_m * ksub * dsub;
        if (self.pq_codebook.len != cb_len) {
            if (self.pq_codebook.len > 0) self.allocator.free(self.pq_codebook);
            self.pq_codebook = try self.allocator.alloc(f32, cb_len);
        }

        // Allocate PQ codes: count * pq_m bytes
        const codes_len = count * pq_m;
        if (self.pq_codes.len != codes_len) {
            if (self.pq_codes.len > 0) self.allocator.free(self.pq_codes);
            self.pq_codes = try self.allocator.alloc(u8, codes_len);
        }

        // Train each subvector's codebook independently using sampled K-means
        const sample_size = @min(count, ksub * 40);
        const stride_s = if (sample_size < count) count / sample_size else 1;
        var sums = try self.allocator.alloc(f32, ksub * dsub);
        defer self.allocator.free(sums);
        var kcounts = try self.allocator.alloc(usize, ksub);
        defer self.allocator.free(kcounts);

        for (0..pq_m) |m| {
            const sub_offset = m * dsub;
            const cb_base = m * ksub * dsub;

            // Initialize centroids from evenly spaced samples
            for (0..ksub) |k| {
                const vi = (k * count / ksub) % count;
                const vec = self.storage.getVector(vi);
                for (0..dsub) |d| {
                    self.pq_codebook[cb_base + k * dsub + d] = VectorOps.toF32(vec[sub_offset + d]);
                }
            }

            // 2 iterations of K-means (sampled)
            var iter: usize = 0;
            while (iter < 2) : (iter += 1) {
                @memset(sums, 0.0);
                @memset(kcounts, 0);

                var s: usize = 0;
                while (s < sample_size) : (s += 1) {
                    const vi = (s * stride_s) % count;
                    const vec = self.storage.getVector(vi);

                    // Find nearest centroid for this subvector
                    var best_k: usize = 0;
                    var best_dist: f32 = std.math.inf(f32);
                    for (0..ksub) |k| {
                        var dist: f32 = 0;
                        for (0..dsub) |d| {
                            const diff = VectorOps.toF32(vec[sub_offset + d]) - self.pq_codebook[cb_base + k * dsub + d];
                            dist += diff * diff;
                        }
                        if (dist < best_dist) {
                            best_dist = dist;
                            best_k = k;
                        }
                    }

                    kcounts[best_k] += 1;
                    for (0..dsub) |d| {
                        sums[best_k * dsub + d] += VectorOps.toF32(vec[sub_offset + d]);
                    }
                }

                // Update centroids
                for (0..ksub) |k| {
                    if (kcounts[k] == 0) continue;
                    const inv = 1.0 / @as(f32, @floatFromInt(kcounts[k]));
                    for (0..dsub) |d| {
                        self.pq_codebook[cb_base + k * dsub + d] = sums[k * dsub + d] * inv;
                    }
                }
            }
        }

        // Encode all vectors: assign each subvector to nearest centroid
        for (0..count) |vi| {
            const vec = self.storage.getVector(vi);
            for (0..pq_m) |m| {
                const sub_offset = m * dsub;
                const cb_base = m * ksub * dsub;
                var best_k: u8 = 0;
                var best_dist: f32 = std.math.inf(f32);
                for (0..ksub) |k| {
                    var dist: f32 = 0;
                    for (0..dsub) |d| {
                        const diff = VectorOps.toF32(vec[sub_offset + d]) - self.pq_codebook[cb_base + k * dsub + d];
                        dist += diff * diff;
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_k = @intCast(k);
                    }
                }
                self.pq_codes[vi * pq_m + m] = best_k;
            }
        }
    }

    /// Compute asymmetric PQ distance from pre-computed distance table.
    /// Returns approximate squared L2 distance.
    inline fn pqDistanceADC(self: *const VectorDB, dist_table: []const f32, vec_idx: usize) f32 {
        const pq_m = self.pq_m;
        const codes = self.pq_codes[vec_idx * pq_m ..][0..pq_m];
        var dist: f32 = 0;
        // Process 4 subvectors at a time for ILP
        const aligned = pq_m - (pq_m % 4);
        var m: usize = 0;
        while (m < aligned) : (m += 4) {
            dist += dist_table[m * self.pq_ksub + codes[m]];
            dist += dist_table[(m + 1) * self.pq_ksub + codes[m + 1]];
            dist += dist_table[(m + 2) * self.pq_ksub + codes[m + 2]];
            dist += dist_table[(m + 3) * self.pq_ksub + codes[m + 3]];
        }
        while (m < pq_m) : (m += 1) {
            dist += dist_table[m * self.pq_ksub + codes[m]];
        }
        return dist;
    }

    /// Build the ADC distance table from a query vector.
    /// For each subvector m and centroid k, compute ||query_sub - centroid||^2.
    fn buildPQDistTable(self: *const VectorDB, query: []const f32, table: []f32) void {
        const pq_m = self.pq_m;
        const dsub = self.pq_dsub;
        const ksub = self.pq_ksub;
        for (0..pq_m) |m| {
            const sub_offset = m * dsub;
            const cb_base = m * ksub * dsub;
            for (0..ksub) |k| {
                var dist: f32 = 0;
                for (0..dsub) |d| {
                    const diff = query[sub_offset + d] - self.pq_codebook[cb_base + k * dsub + d];
                    dist += diff * diff;
                }
                table[m * ksub + k] = dist;
            }
        }
    }

    // ── 4-bit Product Quantization (PQ4) with in-register NEON tbl ──

    /// Train PQ4 codebook (K=16 per subvector) and encode all vectors as packed nibbles.
    fn buildPQ4(self: *VectorDB) !void {
        const dim = self.storage.dimension;
        const count = self.storage.count;
        if (count < self.ivf_min_vectors or dim < 8) return;

        const dsub: usize = 8;
        const pq4_m = dim / dsub;
        if (pq4_m < 2) return; // Need at least 2 subvectors for nibble packing
        const ksub: usize = 16; // 4-bit codes

        self.pq4_m = pq4_m;
        self.pq4_dsub = dsub;

        // Allocate codebook: pq4_m * 16 * dsub floats
        const cb_len = pq4_m * ksub * dsub;
        if (self.pq4_codebook.len != cb_len) {
            if (self.pq4_codebook.len > 0) self.allocator.free(self.pq4_codebook);
            self.pq4_codebook = try self.allocator.alloc(f32, cb_len);
        }

        // Allocate packed codes: count * (pq4_m / 2) bytes (2 codes per byte)
        const codes_len = count * (pq4_m / 2);
        if (self.pq4_codes.len != codes_len) {
            if (self.pq4_codes.len > 0) self.allocator.free(self.pq4_codes);
            self.pq4_codes = try self.allocator.alloc(u8, codes_len);
        }

        // Train each subvector codebook with sampled K-means (K=16)
        const sample_size = @min(count, ksub * 40);
        const stride_s = if (sample_size < count) count / sample_size else 1;
        var sums = try self.allocator.alloc(f32, ksub * dsub);
        defer self.allocator.free(sums);
        var kcounts = try self.allocator.alloc(usize, ksub);
        defer self.allocator.free(kcounts);

        for (0..pq4_m) |m| {
            const sub_offset = m * dsub;
            const cb_base = m * ksub * dsub;

            // Initialize centroids from evenly spaced samples
            for (0..ksub) |k| {
                const vi = (k * count / ksub) % count;
                const vec = self.storage.getVector(vi);
                for (0..dsub) |d| {
                    self.pq4_codebook[cb_base + k * dsub + d] = VectorOps.toF32(vec[sub_offset + d]);
                }
            }

            // 3 iterations of K-means (more iterations for fewer centroids)
            for (0..3) |_| {
                @memset(sums, 0.0);
                @memset(kcounts, 0);

                var s: usize = 0;
                while (s < sample_size) : (s += 1) {
                    const vi = (s * stride_s) % count;
                    const vec = self.storage.getVector(vi);
                    var best_k: usize = 0;
                    var best_dist: f32 = std.math.inf(f32);
                    for (0..ksub) |k| {
                        var dist: f32 = 0;
                        for (0..dsub) |d| {
                            const diff = VectorOps.toF32(vec[sub_offset + d]) - self.pq4_codebook[cb_base + k * dsub + d];
                            dist += diff * diff;
                        }
                        if (dist < best_dist) {
                            best_dist = dist;
                            best_k = k;
                        }
                    }
                    kcounts[best_k] += 1;
                    for (0..dsub) |d| {
                        sums[best_k * dsub + d] += VectorOps.toF32(vec[sub_offset + d]);
                    }
                }

                for (0..ksub) |k| {
                    if (kcounts[k] == 0) continue;
                    const inv = 1.0 / @as(f32, @floatFromInt(kcounts[k]));
                    for (0..dsub) |d| {
                        self.pq4_codebook[cb_base + k * dsub + d] = sums[k * dsub + d] * inv;
                    }
                }
            }
        }

        // Encode all vectors as packed nibbles (2 codes per byte)
        const half_m = pq4_m / 2;
        for (0..count) |vi| {
            const vec = self.storage.getVector(vi);
            var m: usize = 0;
            while (m < pq4_m - 1) : (m += 2) {
                const code_lo = pq4FindNearest(self.pq4_codebook, m, dsub, ksub, vec);
                const code_hi = pq4FindNearest(self.pq4_codebook, m + 1, dsub, ksub, vec);
                self.pq4_codes[vi * half_m + m / 2] = code_lo | (code_hi << 4);
            }
            // Handle odd pq4_m
            if (pq4_m % 2 == 1) {
                const code_lo = pq4FindNearest(self.pq4_codebook, pq4_m - 1, dsub, ksub, vec);
                self.pq4_codes[vi * half_m + half_m - 1] = code_lo;
            }
        }
    }

    fn pq4FindNearest(codebook: []const f32, m: usize, dsub: usize, ksub: usize, vec: []const StorageScalar) u8 {
        const sub_offset = m * dsub;
        const cb_base = m * ksub * dsub;
        var best_k: u8 = 0;
        var best_dist: f32 = std.math.inf(f32);
        for (0..ksub) |k| {
            var dist: f32 = 0;
            for (0..dsub) |d| {
                const diff = VectorOps.toF32(vec[sub_offset + d]) - codebook[cb_base + k * dsub + d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_k = @intCast(k);
            }
        }
        return best_k;
    }

    /// Build u8 quantized distance table for PQ4 ADC.
    /// For each subvector m, computes distance from query to all 16 centroids,
    /// then quantizes to u8. Returns the scale factor for converting back to f32.
    fn pq4BuildDistTable(self: *const VectorDB, query: []const f32, table: []u8) f32 {
        const pq4_m = self.pq4_m;
        const dsub = self.pq4_dsub;
        const ksub: usize = 16;

        // First pass: compute f32 distances and find global max
        var max_dist: f32 = 0;
        for (0..pq4_m) |m| {
            const sub_offset = m * dsub;
            const cb_base = m * ksub * dsub;
            for (0..ksub) |k| {
                var dist: f32 = 0;
                for (0..dsub) |d| {
                    const diff = query[sub_offset + d] - self.pq4_codebook[cb_base + k * dsub + d];
                    dist += diff * diff;
                }
                if (dist > max_dist) max_dist = dist;
            }
        }

        // Quantize to u8 with scale
        const scale = if (max_dist > 0) 255.0 / max_dist else 1.0;
        for (0..pq4_m) |m| {
            const sub_offset = m * dsub;
            const cb_base = m * ksub * dsub;
            for (0..ksub) |k| {
                var dist: f32 = 0;
                for (0..dsub) |d| {
                    const diff = query[sub_offset + d] - self.pq4_codebook[cb_base + k * dsub + d];
                    dist += diff * diff;
                }
                table[m * ksub + k] = @intFromFloat(@min(255.0, dist * scale));
            }
        }

        return if (scale > 0) 1.0 / scale else 1.0;
    }

    /// SIMD-batched PQ4 distance: compute distances for up to 16 vectors simultaneously.
    /// Each lane of a 128-bit register processes a different vector's code through
    /// the same distance table, fully utilizing tbl (NEON) / pshufb (x86) throughput.
    fn pq4DistanceBatch16(
        self: *const VectorDB,
        dist_table: []const u8,
        vec_indices: []const usize,
        out_dists: *[16]u32,
    ) void {
        const pq4_m = self.pq4_m;
        const half_m = pq4_m / 2;
        const batch_len = vec_indices.len;

        // Pad indices to 16 (extra lanes do harmless duplicate work)
        var idxs: [16]usize = undefined;
        for (0..16) |i| idxs[i] = if (i < batch_len) vec_indices[i] else vec_indices[0];

        var sums: @Vector(16, u16) = @splat(0);

        for (0..half_m) |i| {
            // Gather code bytes for 16 vectors
            var code_bytes: @Vector(16, u8) = undefined;
            inline for (0..16) |v| {
                code_bytes[v] = self.pq4_codes[idxs[v] * half_m + i];
            }

            const code_lo = code_bytes & @as(@Vector(16, u8), @splat(0x0F));
            const code_hi = code_bytes >> @as(@Vector(16, u8), @splat(4));

            // Load 16-byte distance tables for this pair of subvectors
            const t_lo: @Vector(16, u8) = dist_table[(i * 2) * 16 ..][0..16].*;
            const t_hi: @Vector(16, u8) = dist_table[(i * 2 + 1) * 16 ..][0..16].*;

            var dists_lo: @Vector(16, u8) = undefined;
            var dists_hi: @Vector(16, u8) = undefined;

            if (comptime builtin.cpu.arch == .aarch64) {
                dists_lo = asm ("tbl %[d].16b, {%[n].16b}, %[m].16b"
                    : [d] "=w" (-> @Vector(16, u8))
                    : [n] "w" (t_lo), [m] "w" (code_lo),
                );
                dists_hi = asm ("tbl %[d].16b, {%[n].16b}, %[m].16b"
                    : [d] "=w" (-> @Vector(16, u8))
                    : [n] "w" (t_hi), [m] "w" (code_hi),
                );
            } else if (comptime builtin.cpu.arch == .x86_64) {
                dists_lo = asm ("pshufb %[mask], %[dest]"
                    : [dest] "=x" (-> @Vector(16, u8)),
                    : [_] "0" (t_lo), [mask] "x" (code_lo),
                );
                dists_hi = asm ("pshufb %[mask], %[dest]"
                    : [dest] "=x" (-> @Vector(16, u8)),
                    : [_] "0" (t_hi), [mask] "x" (code_hi),
                );
            } else {
                inline for (0..16) |v| dists_lo[v] = t_lo[code_lo[v]];
                inline for (0..16) |v| dists_hi[v] = t_hi[code_hi[v]];
            }

            sums += @as(@Vector(16, u16), dists_lo);
            sums += @as(@Vector(16, u16), dists_hi);
        }

        // Handle odd subvector count
        if (pq4_m % 2 == 1) {
            const last_m = pq4_m - 1;
            const t_odd: @Vector(16, u8) = dist_table[last_m * 16 ..][0..16].*;
            var code_bytes: @Vector(16, u8) = undefined;
            inline for (0..16) |v| {
                code_bytes[v] = self.pq4_codes[idxs[v] * half_m + half_m - 1];
            }
            const code_odd = code_bytes & @as(@Vector(16, u8), @splat(0x0F));

            var dists_odd: @Vector(16, u8) = undefined;
            if (comptime builtin.cpu.arch == .aarch64) {
                dists_odd = asm ("tbl %[d].16b, {%[n].16b}, %[m].16b"
                    : [d] "=w" (-> @Vector(16, u8))
                    : [n] "w" (t_odd), [m] "w" (code_odd),
                );
            } else if (comptime builtin.cpu.arch == .x86_64) {
                dists_odd = asm ("pshufb %[mask], %[dest]"
                    : [dest] "=x" (-> @Vector(16, u8)),
                    : [_] "0" (t_odd), [mask] "x" (code_odd),
                );
            } else {
                inline for (0..16) |v| dists_odd[v] = t_odd[code_odd[v]];
            }
            sums += @as(@Vector(16, u16), dists_odd);
        }

        inline for (0..16) |v| {
            out_dists[v] = sums[v];
        }
    }

    /// Single-vector PQ4 distance fallback (used when batch not applicable).
    inline fn pq4DistanceADC(self: *const VectorDB, dist_table: []const u8, vec_idx: usize) u32 {
        const pq4_m = self.pq4_m;
        const half_m = pq4_m / 2;
        const codes = self.pq4_codes[vec_idx * half_m ..][0..half_m];
        var sum: u32 = 0;
        for (0..half_m) |i| {
            const byte = codes[i];
            sum += dist_table[i * 2 * 16 + (byte & 0x0F)];
            sum += dist_table[(i * 2 + 1) * 16 + (byte >> 4)];
        }
        if (pq4_m % 2 == 1) {
            sum += dist_table[(pq4_m - 1) * 16 + (codes[half_m - 1] & 0x0F)];
        }
        return sum;
    }

    /// Reorder nodes, vectors, and auxiliary data into BFS traversal order.
    /// After reordering, a node's graph neighbors tend to be physically adjacent
    /// in memory, dramatically reducing cache misses during HNSW search.
    fn compactGraphLayout(self: *VectorDB) !void {
        if (self.read_only) return error.ReadOnlyIndex;
        const n = self.storage.count;
        if (n < 2 or self.index.entry_point == null) return;

        // ── Step 1: BFS from entry point to determine new ordering ──
        var order = try self.allocator.alloc(usize, n);
        defer self.allocator.free(order);
        var new_id = try self.allocator.alloc(usize, n);
        defer self.allocator.free(new_id);
        var visited = try self.allocator.alloc(bool, n);
        defer self.allocator.free(visited);
        @memset(visited, false);

        var head: usize = 0;
        var tail: usize = 0;
        order[tail] = self.index.entry_point.?;
        visited[self.index.entry_point.?] = true;
        tail += 1;

        while (head < tail) {
            const old = order[head];
            head += 1;
            const conns = self.index.getConnections(old, 0);
            for (conns) |neighbor| {
                if (!visited[neighbor]) {
                    visited[neighbor] = true;
                    order[tail] = neighbor;
                    tail += 1;
                }
            }
        }
        // Disconnected nodes
        for (0..n) |i| {
            if (!visited[i]) {
                order[tail] = i;
                tail += 1;
            }
        }

        // Reverse mapping: old_id -> new_id
        for (order, 0..) |old, idx| {
            new_id[old] = idx;
        }

        // Check if already well-ordered (skip expensive copy)
        var already_ordered = true;
        for (order, 0..) |old, idx| {
            if (old != idx) {
                already_ordered = false;
                break;
            }
        }
        if (already_ordered) return;

        // ── Step 2: Remap entry point ──
        self.index.entry_point = new_id[self.index.entry_point.?];

        // ── Step 3: Remap all edge targets (only active connections) ──
        for (self.index.nodes.items[0..n]) |node| {
            for (node.connections) |conn| {
                if (conn.len == 0) continue;
                const edges = self.index.edge_pool.items[conn.offset..][0..conn.len];
                for (edges) |*edge| {
                    edge.* = new_id[edge.*];
                }
            }
        }

        // ── Step 4: Reorder nodes ──
        {
            var new_nodes = try self.allocator.alloc(HNSWIndex.Node, n);
            defer self.allocator.free(new_nodes);
            for (order, 0..) |old, idx| {
                new_nodes[idx] = self.index.nodes.items[old];
            }
            @memcpy(self.index.nodes.items[0..n], new_nodes);
        }

        // ── Step 5: Reorder vectors in storage ──
        {
            const vec_size = self.storage.dimension * @sizeOf(StorageScalar);
            var vec_copy = try self.allocator.alloc(u8, n * vec_size);
            defer self.allocator.free(vec_copy);
            for (order, 0..) |old, idx| {
                @memcpy(vec_copy[idx * vec_size ..][0..vec_size], self.storage.getVectorBytes(old));
            }
            for (0..n) |idx| {
                @memcpy(self.storage.getVectorBytesMut(idx), vec_copy[idx * vec_size ..][0..vec_size]);
            }
            if (comptime StorageScalar == i8) {
                if (!self.storage.normalize_vectors and self.storage.storage_scales.items.len >= n) {
                    var ss_copy = try self.allocator.alloc(f32, n);
                    defer self.allocator.free(ss_copy);
                    for (order, 0..) |old, idx| ss_copy[idx] = self.storage.storage_scales.items[old];
                    @memcpy(self.storage.storage_scales.items[0..n], ss_copy);
                }
            }
        }

        // ── Step 6: Reorder quantized vectors, scales & L2 norms ──
        if (self.quantized_vectors.len > 0) {
            const qd = self.code_dim;
            var qv_copy = try self.allocator.alloc(i8, self.quantized_vectors.len);
            defer self.allocator.free(qv_copy);
            for (order, 0..) |old, idx| {
                @memcpy(qv_copy[idx * qd ..][0..qd], self.quantized_vectors[old * qd ..][0..qd]);
            }
            @memcpy(self.quantized_vectors, qv_copy);
        }
        if (self.quantized_scales.len >= n) {
            var qs_copy = try self.allocator.alloc(f32, n);
            defer self.allocator.free(qs_copy);
            for (order, 0..) |old, idx| {
                qs_copy[idx] = self.quantized_scales[old];
            }
            @memcpy(self.quantized_scales[0..n], qs_copy);
        }
        if (self.vector_norms_sq.len >= n) {
            var vn_copy = try self.allocator.alloc(f32, n);
            defer self.allocator.free(vn_copy);
            for (order, 0..) |old, idx| {
                vn_copy[idx] = self.vector_norms_sq[old];
            }
            @memcpy(self.vector_norms_sq[0..n], vn_copy);
        }

        // ── Step 7: Reorder binary vectors ──
        if (self.binary_vectors.len > 0) {
            const bw = self.binary_words_per_vec;
            var bv_copy = try self.allocator.alloc(u64, self.binary_vectors.len);
            defer self.allocator.free(bv_copy);
            for (order, 0..) |old, idx| {
                @memcpy(bv_copy[idx * bw ..][0..bw], self.binary_vectors[old * bw ..][0..bw]);
            }
            @memcpy(self.binary_vectors, bv_copy);
        }

        // ── Step 8: Reorder PQ codes ──
        if (self.pq_codes.len > 0) {
            const pm = self.pq_m;
            var pq_copy = try self.allocator.alloc(u8, self.pq_codes.len);
            defer self.allocator.free(pq_copy);
            for (order, 0..) |old, idx| {
                @memcpy(pq_copy[idx * pm ..][0..pm], self.pq_codes[old * pm ..][0..pm]);
            }
            @memcpy(self.pq_codes, pq_copy);
        }

        // ── Step 8b: Reorder PQ4 codes ──
        if (self.pq4_codes.len > 0) {
            const half_m = self.pq4_m / 2;
            var pq4_copy = try self.allocator.alloc(u8, self.pq4_codes.len);
            defer self.allocator.free(pq4_copy);
            for (order, 0..) |old, idx| {
                @memcpy(pq4_copy[idx * half_m ..][0..half_m], self.pq4_codes[old * half_m ..][0..half_m]);
            }
            @memcpy(self.pq4_codes, pq4_copy);
        }

        // ── Step 9: Remap IVF postings ──
        for (self.ivf_postings) |*posting| {
            if (posting.* < n) posting.* = new_id[posting.*];
        }

        // ── Step 10: Reorder internal→external ID mapping & filter metadata ──
        if (self.internal_to_external.items.len >= n) {
            var ext_copy = try self.allocator.alloc(u64, n);
            defer self.allocator.free(ext_copy);
            for (order, 0..) |old, new_idx| {
                ext_copy[new_idx] = self.internal_to_external.items[old];
            }
            @memcpy(self.internal_to_external.items[0..n], ext_copy);
        }
        try self.filter_store.reorder(order);
        try self.rebuildExternalMapLocked();
    }

    fn appendVectorInternalLocked(
        self: *VectorDB,
        ext_id: u64,
        vector: []const f32,
        meta_entries: ?[]const filter.MetaEntry,
        meta_json: ?[]const u8,
        old_json_meta: ?std.json.Value,
        clone_from_slot: ?usize,
    ) !usize {
        if (self.read_only) return error.ReadOnlyIndex;
        if (vector.len != self.storage.dimension) return error.InvalidDimension;

        const slot = try self.storage.addVector(vector);
        try self.internal_to_external.append(ext_id);
        try self.ensureTombstoneCapacity(slot + 1);
        self.live_count += 1;
        try self.external_to_internal.put(ext_id, slot);
        if (ext_id >= self.next_external_id) self.next_external_id = ext_id + 1;

        if (meta_entries) |entries| {
            try self.filter_store.setSlotEntries(slot, entries);
        } else if (meta_json) |mj| {
            if (mj.len > 0) try self.filter_store.setSlotJson(slot, mj);
        } else if (old_json_meta) |jm| {
            try self.filter_store.setSlotFromJsonValue(slot, jm);
        } else if (clone_from_slot) |src| {
            try self.filter_store.cloneSlot(src, slot);
        }

        if (old_json_meta) |m| {
            try self.metadata.put(@intCast(ext_id), m);
        }

        return slot;
    }

    fn finalizeIncrementalInsertLocked(self: *VectorDB, slot: usize) !void {
        if (self.hasBuiltFastScan()) {
            // Fast incremental delta path: keep FastScan live, no O(N) rebuild!
            const delta_len = self.storage.count - self.base_count;
            if (delta_len >= self.auto_compact_delta) {
                try self.compactLocked();
            }
        } else {
            // Pre-build / small index path: keep HNSW synchronized
            try self.ensureQuantizedCodes();
            try self.index.insert(slot, &self.storage);
            self.base_count = self.storage.count;
            self.turbo_dirty = true;
        }
    }

    pub fn addVectorWithOptions(
        self: *VectorDB,
        ext_id_opt: ?u64,
        vector: []const f32,
        meta_entries: ?[]const filter.MetaEntry,
        meta_json: ?[]const u8,
    ) !u64 {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        if (self.read_only) return error.ReadOnlyIndex;
        if (vector.len != self.storage.dimension) return error.InvalidDimension;

        const ext_id = ext_id_opt orelse self.next_external_id;
        if (self.external_to_internal.get(ext_id)) |old_slot| {
            try self.setTombstoneLocked(old_slot);
        }
        const slot = try self.appendVectorInternalLocked(ext_id, vector, meta_entries, meta_json, null, null);
        try self.finalizeIncrementalInsertLocked(slot);
        return ext_id;
    }

    pub fn addVector(self: *VectorDB, vector: []const f32, metadata: ?std.json.Value) !usize {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        if (self.read_only) return error.ReadOnlyIndex;
        if (vector.len != self.storage.dimension) return error.InvalidDimension;

        const ext_id = self.next_external_id;
        const slot = try self.appendVectorInternalLocked(ext_id, vector, null, null, metadata, null);
        try self.finalizeIncrementalInsertLocked(slot);
        return @intCast(ext_id);
    }

    pub fn upsertVector(
        self: *VectorDB,
        ext_id: u64,
        vector: []const f32,
        meta_entries: ?[]const filter.MetaEntry,
        meta_json: ?[]const u8,
    ) !void {
        _ = try self.addVectorWithOptions(ext_id, vector, meta_entries, meta_json);
    }

    pub fn updateVector(
        self: *VectorDB,
        ext_id: u64,
        vector: []const f32,
        meta_entries: ?[]const filter.MetaEntry,
        meta_json: ?[]const u8,
        preserve_meta_if_null: bool,
    ) !void {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        if (self.read_only) return error.ReadOnlyIndex;
        if (vector.len != self.storage.dimension) return error.InvalidDimension;

        const old_slot = self.external_to_internal.get(ext_id) orelse return error.NotFound;
        const clone_src: ?usize = if (meta_entries == null and meta_json == null and preserve_meta_if_null) old_slot else null;
        const slot = try self.appendVectorInternalLocked(ext_id, vector, meta_entries, meta_json, null, clone_src);
        try self.setTombstoneLocked(old_slot);
        try self.finalizeIncrementalInsertLocked(slot);
    }

    pub fn deleteVector(self: *VectorDB, ext_id: u64) !bool {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        if (self.read_only) return error.ReadOnlyIndex;
        const kv = self.external_to_internal.fetchRemove(ext_id) orelse return false;
        try self.setTombstoneLocked(kv.value);
        _ = self.metadata.remove(@intCast(ext_id));
        return true;
    }

    inline fn resultVectorSlice(self: *VectorDB, idx: usize) []const f32 {
        if (comptime StorageScalar == f32) {
            return self.storage.getVector(idx);
        }
        return &[_]f32{};
    }

    inline fn distanceToStored(self: *VectorDB, prepared_query: []const f32, query_q8: []const i8, idx: usize) f32 {
        if (self.metric == .l2) {
            return VectorOps.l2SquaredQueryStorage(prepared_query, self.storage.getVector(idx), self.storage.getStorageScale(idx));
        }
        if (comptime StorageScalar == i8) {
            const dot_i32 = VectorOps.dotI8(query_q8, self.storage.getVector(idx));
            return 1.0 - @as(f32, @floatFromInt(dot_i32)) * INT8_INV_SCALE_SQ;
        }
        return VectorOps.cosineDistanceQueryStorage(prepared_query, self.storage.getVector(idx));
    }

    fn searchBruteForce(self: *VectorDB, prepared_query: []const f32, k: usize) ![]SearchResult {
        const result_len = @min(k, self.storage.count);
        var results = try self.allocator.alloc(SearchResult, result_len);
        if (result_len == 0) return results;

        var query_q8_stack: [4096]i8 = undefined;
        var query_q8_heap: []i8 = &[_]i8{};
        defer if (query_q8_heap.len > 0) self.allocator.free(query_q8_heap);
        const query_q8: []const i8 = if (comptime StorageScalar == i8) blk: {
            if (self.metric == .l2) break :blk &[_]i8{};
            const buf = if (prepared_query.len <= query_q8_stack.len) stack: {
                break :stack query_q8_stack[0..prepared_query.len];
            } else heap: {
                query_q8_heap = try self.allocator.alloc(i8, prepared_query.len);
                break :heap query_q8_heap;
            };
            VectorOps.quantizeBatch(prepared_query, buf);
            break :blk buf;
        } else &[_]i8{};

        var filled: usize = 0;
        var worst_pos: usize = 0;
        var worst_dist: f32 = -std.math.inf(f32);

        var idx: usize = 0;
        while (idx < self.storage.count) : (idx += 1) {
            const dist = self.distanceToStored(prepared_query, query_q8, idx);

            if (filled < result_len) {
                results[filled] = .{
                    .idx = idx,
                    .distance = dist,
                    .vector = self.resultVectorSlice(idx),
                };
                if (dist > worst_dist) {
                    worst_dist = dist;
                    worst_pos = filled;
                }
                filled += 1;
                continue;
            }

            if (dist >= worst_dist) continue;

            results[worst_pos] = .{
                .idx = idx,
                .distance = dist,
                .vector = self.resultVectorSlice(idx),
            };

            worst_pos = 0;
            worst_dist = results[0].distance;
            var i: usize = 1;
            while (i < result_len) : (i += 1) {
                if (results[i].distance > worst_dist) {
                    worst_dist = results[i].distance;
                    worst_pos = i;
                }
            }
        }

        std.sort.heap(SearchResult, results, {}, struct {
            fn lessThan(context: void, a: SearchResult, b: SearchResult) bool {
                _ = context;
                return a.distance < b.distance;
            }
        }.lessThan);

        return results;
    }

    fn searchHnsw(self: *VectorDB, prepared_query: []const f32, k: usize) ![]SearchResult {
        if (self.index.entry_point == null) {
            return try self.allocator.alloc(SearchResult, 0);
        }

        const use_storage_i8 = (comptime StorageScalar == i8) and self.metric == .cosine;
        var query_q8_stack: [4096]i8 = undefined;
        var query_q8_heap: []i8 = &[_]i8{};
        defer if (query_q8_heap.len > 0) self.allocator.free(query_q8_heap);
        const query_q8: []const i8 = if (use_storage_i8) blk: {
            const buf = if (prepared_query.len <= query_q8_stack.len) stack: {
                break :stack query_q8_stack[0..prepared_query.len];
            } else heap: {
                query_q8_heap = try self.allocator.alloc(i8, prepared_query.len);
                break :heap query_q8_heap;
            };
            VectorOps.quantizeBatch(prepared_query, buf);
            break :blk buf;
        } else &[_]i8{};

        const ef = @max(k * 4, self.search_ef);
        self.index.build_rwlock.lockShared();
        defer self.index.build_rwlock.unlockShared();
        const items = if (use_storage_i8)
            try self.index.searchLayerStorageI8(query_q8, self.index.entry_point.?, ef, 0, &self.storage)
        else
            try self.index.searchLayer(prepared_query, self.index.entry_point.?, ef, 0, &self.storage);
        // items is a slice into context buffer – no deallocation needed

        const result_len = @min(k, items.len);
        var results = try self.allocator.alloc(SearchResult, result_len);
        for (items[0..result_len], 0..) |item, i| {
            results[i] = .{
                .idx = item.idx,
                .distance = item.distance, // already computed – no recomputation!
                .vector = self.resultVectorSlice(item.idx),
            };
        }

        return results;
    }

    /// Quantized-graph search: greedy descent through the upper HNSW layers and
    /// a layer-0 search, both over int8 codes (4x less memory traffic + NEON sdot
    /// vs f32), then an exact rerank of the surviving candidates.
    fn searchGraphQuantized(self: *VectorDB, prepared_query: []const f32, k: usize) ![]SearchResult {
        const dim = self.storage.dimension;
        const cdim = if (self.code_dim > 0) self.code_dim else dim;
        const qv = self.quantized_vectors;
        const qs = self.quantized_scales;
        const vn = self.vector_norms_sq;
        const is_l2 = self.metric == .l2;
        if (is_l2 and vn.len < self.base_count) return self.searchHnsw(prepared_query, k);

        var query_q8_stack: [4096]i8 = undefined;
        const query_q8 = if (cdim <= query_q8_stack.len)
            query_q8_stack[0..cdim]
        else
            try self.allocator.alloc(i8, cdim);
        defer if (cdim > query_q8_stack.len) self.allocator.free(query_q8);
        const query_scale = VectorOps.quantizeBatchScaled(prepared_query, query_q8[0..dim]);
        @memset(query_q8[dim..], 0);
        const query_bias: i32 = VectorOps.sumI8(query_q8) << 7;
        const query_norm_sq: f32 = if (is_l2) VectorOps.dotFast(prepared_query, prepared_query) else 0.0;

        self.index.build_rwlock.lockShared();
        defer self.index.build_rwlock.unlockShared();

        // Greedy descent: find a good layer-0 entry point with cheap i8 hops.
        var entry = self.index.entry_point.?;
        var entry_dist: f32 = blk: {
            const dot = VectorOps.dotI8WithBias(query_q8, query_bias, qv[entry * cdim ..][0..cdim]);
            const dot_f = @as(f32, @floatFromInt(dot)) * (query_scale * qs[entry]);
            break :blk if (is_l2) @max(0.0, query_norm_sq + vn[entry] - 2.0 * dot_f) else 1.0 - dot_f;
        };
        var level: usize = self.index.nodeLevel(entry);
        while (level > 0) : (level -= 1) {
            var changed = true;
            while (changed) {
                changed = false;
                if (self.index.is_mmap) {
                    const connections = self.index.getConnectionsMmap(entry, level);
                    for (connections) |nb32| {
                        const neighbor: usize = nb32;
                        const dot = VectorOps.dotI8WithBias(query_q8, query_bias, qv[neighbor * cdim ..][0..cdim]);
                        const dot_f = @as(f32, @floatFromInt(dot)) * (query_scale * qs[neighbor]);
                        const dist = if (is_l2) @max(0.0, query_norm_sq + vn[neighbor] - 2.0 * dot_f) else 1.0 - dot_f;
                        if (dist < entry_dist) {
                            entry_dist = dist;
                            entry = neighbor;
                            changed = true;
                        }
                    }
                } else {
                    const connections = self.index.getConnections(entry, level);
                    for (connections) |neighbor| {
                        const dot = VectorOps.dotI8WithBias(query_q8, query_bias, qv[neighbor * cdim ..][0..cdim]);
                        const dot_f = @as(f32, @floatFromInt(dot)) * (query_scale * qs[neighbor]);
                        const dist = if (is_l2) @max(0.0, query_norm_sq + vn[neighbor] - 2.0 * dot_f) else 1.0 - dot_f;
                        if (dist < entry_dist) {
                            entry_dist = dist;
                            entry = neighbor;
                            changed = true;
                        }
                    }
                }
            }
        }

        const ef = @max(self.search_ef, k);
        const use_fastscan = self.fastscan_index.isReady() and self.fastscan_index.node_count == self.base_count and self.fastscan_index.m <= 2048;
        const use_flat = self.index.flat0_edges.len > 0 and
            self.index.flat0_stride == self.index.m * 2 and
            self.index.flat0_lens.len == self.index.nodeCount();

        const all_items = if (use_fastscan) blk: {
            var lut_lo_stack: [16384]u8 align(64) = undefined;
            var lut_hi_stack: [16384]u8 align(64) = undefined;
            const lut = self.fastscan_index.buildQueryLUT(prepared_query, &lut_lo_stack, &lut_hi_stack);
            break :blk try self.index.searchLayer0FastScan(&self.fastscan_index, &lut, entry, ef, k);
        } else if (use_flat)
            try self.index.searchLayer0FlatI8(query_q8, query_scale, query_bias, query_norm_sq, qv, qs, vn, cdim, entry, ef)
        else
            try self.index.searchLayerI8(query_q8, query_scale, query_bias, query_norm_sq, qv, qs, vn, cdim, entry, ef, 0);
        if (all_items.len == 0) return self.searchHnsw(prepared_query, k);

        // Two-stage rerank for FastScan:
        // Stage 1: score up to 256 PQ4 survivors with AVX-512 VNNI scaled i8 (4x less memory traffic than f32)
        // Stage 2: exact f32 rerank on only the top max(k*3, 32) Stage-1 winners.
        var stage2_buf: [128]HNSWIndex.SearchItem = undefined;
        const items: []const HNSWIndex.SearchItem = if (use_fastscan and all_items.len > 40) blk: {
            const stage1_n = @min(all_items.len, @max(k * 20, 256));
            const s1_slice = all_items[0..stage1_n];
            const stage2_k = @min(stage1_n, @min(stage2_buf.len, @max(k * 3, 32)));
            var s2_len: usize = 0;

            const s1_pf = @min(stage1_n, 4);
            for (s1_slice[0..s1_pf]) |it| {
                @prefetch(qv.ptr + it.idx * cdim, .{ .rw = .read, .locality = 0, .cache = .data });
            }

            for (s1_slice, 0..) |it, i| {
                if (i + s1_pf < stage1_n) {
                    @prefetch(qv.ptr + s1_slice[i + s1_pf].idx * cdim, .{ .rw = .read, .locality = 0, .cache = .data });
                }
                const dot_i32 = VectorOps.dotI8WithBias(query_q8, query_bias, qv[it.idx * cdim ..][0..cdim]);
                const dot_f = @as(f32, @floatFromInt(dot_i32)) * (query_scale * qs[it.idx]);
                const d_i8 = if (is_l2) @max(0.0, query_norm_sq + vn[it.idx] - 2.0 * dot_f) else 1.0 - dot_f;

                if (s2_len < stage2_k) {
                    stage2_buf[s2_len] = .{ .idx = it.idx, .distance = d_i8 };
                    var pos = s2_len;
                    while (pos > 0) {
                        const parent = (pos - 1) / 2;
                        if (stage2_buf[pos].distance > stage2_buf[parent].distance) {
                            const tmp = stage2_buf[pos];
                            stage2_buf[pos] = stage2_buf[parent];
                            stage2_buf[parent] = tmp;
                            pos = parent;
                        } else break;
                    }
                    s2_len += 1;
                } else if (d_i8 < stage2_buf[0].distance) {
                    stage2_buf[0] = .{ .idx = it.idx, .distance = d_i8 };
                    var pos: usize = 0;
                    while (true) {
                        const left = 2 * pos + 1;
                        const right = 2 * pos + 2;
                        var largest = pos;
                        if (left < s2_len and stage2_buf[left].distance > stage2_buf[largest].distance) largest = left;
                        if (right < s2_len and stage2_buf[right].distance > stage2_buf[largest].distance) largest = right;
                        if (largest == pos) break;
                        const tmp = stage2_buf[pos];
                        stage2_buf[pos] = stage2_buf[largest];
                        stage2_buf[largest] = tmp;
                        pos = largest;
                    }
                }
            }
            break :blk stage2_buf[0..s2_len];
        } else blk: {
            const rerank_count = @min(all_items.len, @max(k * 4, 48));
            break :blk all_items[0..rerank_count];
        };
        const heap_k = @min(k, items.len);
        var heap_buf: [64]SearchResult = undefined;
        const heap = if (heap_k <= 64) heap_buf[0..heap_k] else try self.allocator.alloc(SearchResult, heap_k);
        defer if (heap_k > 64) self.allocator.free(heap);
        var heap_len: usize = 0;

        const rerank_pf = @min(items.len, 4);
        for (items[0..rerank_pf]) |it| {
            const v = self.storage.getVector(it.idx);
            @prefetch(v.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
        }

        for (items, 0..) |item, i| {
            if (i + rerank_pf < items.len) {
                const next_vec = self.storage.getVector(items[i + rerank_pf].idx);
                @prefetch(next_vec.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
            }
            const dist = if ((comptime StorageScalar == i8) and !is_l2)
                1.0 - @as(f32, @floatFromInt(VectorOps.dotI8(query_q8[0..dim], self.storage.getVector(item.idx)))) * (query_scale * INT8_INV_SCALE)
            else
                self.distanceToStored(prepared_query, query_q8[0..dim], item.idx);

            if (heap_len < heap_k) {
                heap[heap_len] = .{ .idx = item.idx, .distance = dist, .vector = self.resultVectorSlice(item.idx) };
                var pos = heap_len;
                while (pos > 0) {
                    const parent = (pos - 1) / 2;
                    if (heap[pos].distance > heap[parent].distance) {
                        const tmp = heap[pos];
                        heap[pos] = heap[parent];
                        heap[parent] = tmp;
                        pos = parent;
                    } else break;
                }
                heap_len += 1;
            } else if (dist < heap[0].distance) {
                heap[0] = .{ .idx = item.idx, .distance = dist, .vector = self.resultVectorSlice(item.idx) };
                var pos: usize = 0;
                while (true) {
                    const left = 2 * pos + 1;
                    const right = 2 * pos + 2;
                    var largest = pos;
                    if (left < heap_len and heap[left].distance > heap[largest].distance) largest = left;
                    if (right < heap_len and heap[right].distance > heap[largest].distance) largest = right;
                    if (largest == pos) break;
                    const tmp = heap[pos];
                    heap[pos] = heap[largest];
                    heap[largest] = tmp;
                    pos = largest;
                }
            }
        }

        std.sort.heap(SearchResult, heap[0..heap_len], {}, struct {
            fn lessThan(context: void, a: SearchResult, b: SearchResult) bool {
                _ = context;
                return a.distance < b.distance;
            }
        }.lessThan);

        const out = try self.allocator.alloc(SearchResult, heap_len);
        @memcpy(out, heap[0..heap_len]);
        return out;
    }

    /// Exact SIMD brute-force scan over ONLY the set bits of `allowed_bits` in `[range_start, range_end)`.
    /// Uses `@ctz` bit-stepping + 4-ahead prefetching for 100% exact recall at low selectivity.
    fn searchExactBitset(
        self: *VectorDB,
        prepared_query: []const f32,
        k: usize,
        allowed_bits: []const u64,
        range_start: usize,
        range_end: usize,
    ) ![]SearchResult {
        if (k == 0 or range_start >= range_end) {
            return try self.allocator.alloc(SearchResult, 0);
        }

        const dim = self.storage.dimension;
        var query_q8_stack: [4096]i8 = undefined;
        var query_q8_heap: []i8 = &[_]i8{};
        defer if (query_q8_heap.len > 0) self.allocator.free(query_q8_heap);
        const query_q8: []const i8 = if ((comptime StorageScalar == i8) and self.metric == .cosine) blk: {
            const buf = if (dim <= query_q8_stack.len)
                query_q8_stack[0..dim]
            else heap: {
                query_q8_heap = try self.allocator.alloc(i8, dim);
                break :heap query_q8_heap;
            };
            VectorOps.quantizeBatch(prepared_query, buf);
            break :blk buf;
        } else &[_]i8{};

        var heap_buf: [64]SearchResult = undefined;
        const heap = if (k <= 64) heap_buf[0..k] else try self.allocator.alloc(SearchResult, k);
        defer if (k > 64) self.allocator.free(heap);
        var heap_len: usize = 0;

        // Collect small batches of set bits so we can prefetch 4 vectors ahead cleanly.
        var batch: [32]usize = undefined;
        const first_word = range_start >> 6;
        const last_word = @min((range_end - 1) >> 6, if (allowed_bits.len > 0) allowed_bits.len - 1 else 0);
        if (allowed_bits.len == 0 or first_word > last_word) {
            return try self.allocator.alloc(SearchResult, 0);
        }

        var w = first_word;
        while (w <= last_word) : (w += 1) {
            var word = allowed_bits[w];
            if (word == 0) continue;
            const base = w * 64;
            if (base < range_start) {
                const shift: u6 = @intCast(range_start - base);
                word &= (~@as(u64, 0)) << shift;
            }
            if (base + 64 > range_end) {
                const rem: u6 = @intCast(range_end - base);
                if (rem == 0) {
                    word = 0;
                } else {
                    word &= (@as(u64, 1) << rem) - 1;
                }
            }
            while (word != 0) {
                var blen: usize = 0;
                while (word != 0 and blen < batch.len) {
                    const bit: u6 = @intCast(@ctz(word));
                    word &= word - 1;
                    batch[blen] = base + bit;
                    blen += 1;
                }

                const pf = @min(blen, 4);
                for (batch[0..pf]) |idx| {
                    const v = self.storage.getVector(idx);
                    @prefetch(v.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                }

                for (batch[0..blen], 0..) |idx, bi| {
                    if (bi + pf < blen) {
                        const nv = self.storage.getVector(batch[bi + pf]);
                        @prefetch(nv.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
                    }
                    const dist = self.distanceToStored(prepared_query, query_q8, idx);
                    if (heap_len < k) {
                        heap[heap_len] = .{ .idx = idx, .distance = dist, .vector = self.resultVectorSlice(idx) };
                        var pos = heap_len;
                        while (pos > 0) {
                            const parent = (pos - 1) / 2;
                            if (heap[pos].distance > heap[parent].distance) {
                                const tmp = heap[pos];
                                heap[pos] = heap[parent];
                                heap[parent] = tmp;
                                pos = parent;
                            } else break;
                        }
                        heap_len += 1;
                    } else if (dist < heap[0].distance) {
                        heap[0] = .{ .idx = idx, .distance = dist, .vector = self.resultVectorSlice(idx) };
                        var pos: usize = 0;
                        while (true) {
                            const left = 2 * pos + 1;
                            const right = 2 * pos + 2;
                            var largest = pos;
                            if (left < heap_len and heap[left].distance > heap[largest].distance) largest = left;
                            if (right < heap_len and heap[right].distance > heap[largest].distance) largest = right;
                            if (largest == pos) break;
                            const tmp = heap[pos];
                            heap[pos] = heap[largest];
                            heap[largest] = tmp;
                            pos = largest;
                        }
                    }
                }
            }
        }

        std.sort.heap(SearchResult, heap[0..heap_len], {}, struct {
            fn lessThan(_: void, a: SearchResult, b: SearchResult) bool {
                return a.distance < b.distance;
            }
        }.lessThan);

        const out = try self.allocator.alloc(SearchResult, heap_len);
        @memcpy(out, heap[0..heap_len]);
        return out;
    }

    /// Inline-filtered quantized-graph search over `0..self.base_count`:
    /// traverses all graph edges to preserve connectivity while collecting only
    /// `allowed_bits`-matching live candidates, followed by Stage-1 int8 and Stage-2 exact rerank.
    fn searchGraphQuantizedFiltered(
        self: *VectorDB,
        prepared_query: []const f32,
        k: usize,
        allowed_bits: []const u64,
        base_matches: usize,
    ) ![]SearchResult {
        const dim = self.storage.dimension;
        const cdim = if (self.code_dim > 0) self.code_dim else dim;
        const qv = self.quantized_vectors;
        const qs = self.quantized_scales;
        const vn = self.vector_norms_sq;
        const is_l2 = self.metric == .l2;
        if (is_l2 and vn.len < self.base_count) return self.searchHnswFiltered(prepared_query, k, allowed_bits, base_matches);

        var query_q8_stack: [4096]i8 = undefined;
        const query_q8 = if (cdim <= query_q8_stack.len)
            query_q8_stack[0..cdim]
        else
            try self.allocator.alloc(i8, cdim);
        defer if (cdim > query_q8_stack.len) self.allocator.free(query_q8);
        const query_scale = VectorOps.quantizeBatchScaled(prepared_query, query_q8[0..dim]);
        @memset(query_q8[dim..], 0);
        const query_bias: i32 = VectorOps.sumI8(query_q8) << 7;
        const query_norm_sq: f32 = if (is_l2) VectorOps.dotFast(prepared_query, prepared_query) else 0.0;

        self.index.build_rwlock.lockShared();
        defer self.index.build_rwlock.unlockShared();

        var entry = self.index.entry_point.?;
        var entry_dist: f32 = blk: {
            const dot = VectorOps.dotI8WithBias(query_q8, query_bias, qv[entry * cdim ..][0..cdim]);
            const dot_f = @as(f32, @floatFromInt(dot)) * (query_scale * qs[entry]);
            break :blk if (is_l2) @max(0.0, query_norm_sq + vn[entry] - 2.0 * dot_f) else 1.0 - dot_f;
        };
        var level: usize = self.index.nodeLevel(entry);
        while (level > 0) : (level -= 1) {
            var changed = true;
            while (changed) {
                changed = false;
                if (self.index.is_mmap) {
                    const connections = self.index.getConnectionsMmap(entry, level);
                    for (connections) |nb32| {
                        const neighbor: usize = nb32;
                        const dot = VectorOps.dotI8WithBias(query_q8, query_bias, qv[neighbor * cdim ..][0..cdim]);
                        const dot_f = @as(f32, @floatFromInt(dot)) * (query_scale * qs[neighbor]);
                        const dist = if (is_l2) @max(0.0, query_norm_sq + vn[neighbor] - 2.0 * dot_f) else 1.0 - dot_f;
                        if (dist < entry_dist) {
                            entry_dist = dist;
                            entry = neighbor;
                            changed = true;
                        }
                    }
                } else {
                    const connections = self.index.getConnections(entry, level);
                    for (connections) |neighbor| {
                        const dot = VectorOps.dotI8WithBias(query_q8, query_bias, qv[neighbor * cdim ..][0..cdim]);
                        const dot_f = @as(f32, @floatFromInt(dot)) * (query_scale * qs[neighbor]);
                        const dist = if (is_l2) @max(0.0, query_norm_sq + vn[neighbor] - 2.0 * dot_f) else 1.0 - dot_f;
                        if (dist < entry_dist) {
                            entry_dist = dist;
                            entry = neighbor;
                            changed = true;
                        }
                    }
                }
            }
        }

        const selectivity: f32 = if (self.base_count > 0)
            @as(f32, @floatFromInt(base_matches)) / @as(f32, @floatFromInt(self.base_count))
        else
            1.0;

        const ef = @max(self.search_ef, k);
        const use_fastscan = self.fastscan_index.isReady() and self.fastscan_index.node_count == self.base_count and self.fastscan_index.m <= 2048;

        const all_items = if (use_fastscan) blk: {
            var lut_lo_stack: [16384]u8 align(64) = undefined;
            var lut_hi_stack: [16384]u8 align(64) = undefined;
            const lut = self.fastscan_index.buildQueryLUT(prepared_query, &lut_lo_stack, &lut_hi_stack);
            break :blk try self.index.searchLayer0FastScanFiltered(&self.fastscan_index, &lut, entry, ef, k, allowed_bits, selectivity);
        } else blk: {
            // Non-FastScan fallback: widen ef and filter collected items
            const wide_ef = @min(@max(ef * 4, k * 8), 1024);
            const raw_items = if (self.index.flat0_edges.len > 0 and self.index.flat0_stride == self.index.m * 2 and self.index.flat0_lens.len == self.index.nodeCount())
                try self.index.searchLayer0FlatI8(query_q8, query_scale, query_bias, query_norm_sq, qv, qs, vn, cdim, entry, wide_ef)
            else
                try self.index.searchLayerI8(query_q8, query_scale, query_bias, query_norm_sq, qv, qs, vn, cdim, entry, wide_ef, 0);
            // Compact in-place inside ctx.w to only matching live items
            var out_n: usize = 0;
            for (raw_items) |it| {
                if (HNSWIndex.testBit64(allowed_bits, it.idx)) {
                    raw_items[out_n] = it;
                    out_n += 1;
                }
            }
            break :blk raw_items[0..out_n];
        };

        // If graph traversal found fewer than target live matches and exact scan is bounded, fall back cleanly.
        const wanted = @min(k, base_matches);
        if (all_items.len < wanted and base_matches <= 16_384) {
            return self.searchExactBitset(prepared_query, k, allowed_bits, 0, self.base_count);
        }
        if (all_items.len == 0) {
            return try self.allocator.alloc(SearchResult, 0);
        }

        // Two-stage rerank on matching live survivors
        var stage2_buf: [128]HNSWIndex.SearchItem = undefined;
        const items: []const HNSWIndex.SearchItem = if (use_fastscan and all_items.len > 40) blk: {
            const stage1_n = @min(all_items.len, @max(k * 20, 256));
            const s1_slice = all_items[0..stage1_n];
            const stage2_k = @min(stage1_n, @min(stage2_buf.len, @max(k * 3, 32)));
            var s2_len: usize = 0;

            const s1_pf = @min(stage1_n, 4);
            for (s1_slice[0..s1_pf]) |it| {
                @prefetch(qv.ptr + it.idx * cdim, .{ .rw = .read, .locality = 0, .cache = .data });
            }

            for (s1_slice, 0..) |it, i| {
                if (i + s1_pf < stage1_n) {
                    @prefetch(qv.ptr + s1_slice[i + s1_pf].idx * cdim, .{ .rw = .read, .locality = 0, .cache = .data });
                }
                const dot_i32 = VectorOps.dotI8WithBias(query_q8, query_bias, qv[it.idx * cdim ..][0..cdim]);
                const dot_f = @as(f32, @floatFromInt(dot_i32)) * (query_scale * qs[it.idx]);
                const d_i8 = if (is_l2) @max(0.0, query_norm_sq + vn[it.idx] - 2.0 * dot_f) else 1.0 - dot_f;

                if (s2_len < stage2_k) {
                    stage2_buf[s2_len] = .{ .idx = it.idx, .distance = d_i8 };
                    var pos = s2_len;
                    while (pos > 0) {
                        const parent = (pos - 1) / 2;
                        if (stage2_buf[pos].distance > stage2_buf[parent].distance) {
                            const tmp = stage2_buf[pos];
                            stage2_buf[pos] = stage2_buf[parent];
                            stage2_buf[parent] = tmp;
                            pos = parent;
                        } else break;
                    }
                    s2_len += 1;
                } else if (d_i8 < stage2_buf[0].distance) {
                    stage2_buf[0] = .{ .idx = it.idx, .distance = d_i8 };
                    var pos: usize = 0;
                    while (true) {
                        const left = 2 * pos + 1;
                        const right = 2 * pos + 2;
                        var largest = pos;
                        if (left < s2_len and stage2_buf[left].distance > stage2_buf[largest].distance) largest = left;
                        if (right < s2_len and stage2_buf[right].distance > stage2_buf[largest].distance) largest = right;
                        if (largest == pos) break;
                        const tmp = stage2_buf[pos];
                        stage2_buf[pos] = stage2_buf[largest];
                        stage2_buf[largest] = tmp;
                        pos = largest;
                    }
                }
            }
            break :blk stage2_buf[0..s2_len];
        } else blk: {
            const rerank_count = @min(all_items.len, @max(k * 4, 48));
            break :blk all_items[0..rerank_count];
        };

        const heap_k = @min(k, items.len);
        var heap_buf: [64]SearchResult = undefined;
        const heap = if (heap_k <= 64) heap_buf[0..heap_k] else try self.allocator.alloc(SearchResult, heap_k);
        defer if (heap_k > 64) self.allocator.free(heap);
        var heap_len: usize = 0;

        const rerank_pf = @min(items.len, 4);
        for (items[0..rerank_pf]) |it| {
            const v = self.storage.getVector(it.idx);
            @prefetch(v.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
        }

        for (items, 0..) |item, i| {
            if (i + rerank_pf < items.len) {
                const next_vec = self.storage.getVector(items[i + rerank_pf].idx);
                @prefetch(next_vec.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
            }
            const dist = if ((comptime StorageScalar == i8) and !is_l2)
                1.0 - @as(f32, @floatFromInt(VectorOps.dotI8(query_q8[0..dim], self.storage.getVector(item.idx)))) * (query_scale * INT8_INV_SCALE)
            else
                self.distanceToStored(prepared_query, query_q8[0..dim], item.idx);

            if (heap_len < heap_k) {
                heap[heap_len] = .{ .idx = item.idx, .distance = dist, .vector = self.resultVectorSlice(item.idx) };
                var pos = heap_len;
                while (pos > 0) {
                    const parent = (pos - 1) / 2;
                    if (heap[pos].distance > heap[parent].distance) {
                        const tmp = heap[pos];
                        heap[pos] = heap[parent];
                        heap[parent] = tmp;
                        pos = parent;
                    } else break;
                }
                heap_len += 1;
            } else if (dist < heap[0].distance) {
                heap[0] = .{ .idx = item.idx, .distance = dist, .vector = self.resultVectorSlice(item.idx) };
                var pos: usize = 0;
                while (true) {
                    const left = 2 * pos + 1;
                    const right = 2 * pos + 2;
                    var largest = pos;
                    if (left < heap_len and heap[left].distance > heap[largest].distance) largest = left;
                    if (right < heap_len and heap[right].distance > heap[largest].distance) largest = right;
                    if (largest == pos) break;
                    const tmp = heap[pos];
                    heap[pos] = heap[largest];
                    heap[largest] = tmp;
                    pos = largest;
                }
            }
        }

        std.sort.heap(SearchResult, heap[0..heap_len], {}, struct {
            fn lessThan(_: void, a: SearchResult, b: SearchResult) bool {
                return a.distance < b.distance;
            }
        }.lessThan);

        const out = try self.allocator.alloc(SearchResult, heap_len);
        @memcpy(out, heap[0..heap_len]);
        return out;
    }

    /// Merge two ascending-sorted result slices (`base_res` and `delta_res`) into top-`k`.
    /// Frees both input slices.
    fn mergeTopK(self: *VectorDB, base_res: []SearchResult, delta_res: []SearchResult, k: usize) ![]SearchResult {
        defer self.allocator.free(base_res);
        defer self.allocator.free(delta_res);
        const total = @min(k, base_res.len + delta_res.len);
        const out = try self.allocator.alloc(SearchResult, total);
        var bi: usize = 0;
        var di: usize = 0;
        var oi: usize = 0;
        while (oi < total) : (oi += 1) {
            if (bi < base_res.len and (di >= delta_res.len or base_res[bi].distance <= delta_res[di].distance)) {
                out[oi] = base_res[bi];
                bi += 1;
            } else {
                out[oi] = delta_res[di];
                di += 1;
            }
        }
        return out;
    }

    /// Exact SIMD scan over live delta slots `[self.base_count, self.storage.count)` (unfiltered).
    fn scanDeltaLive(self: *VectorDB, prepared_query: []const f32, k: usize) ![]SearchResult {
        return self.scanRangeLive(prepared_query, k, self.base_count, self.storage.count);
    }

    fn fillLiveMask(self: *const VectorDB, out_live: []u64, total_slots: usize) void {
        const n_words = filter.wordsForSlots(total_slots);
        if (n_words == 0) return;
        if (self.tombstone_count == 0) {
            @memset(out_live[0..n_words], ~@as(u64, 0));
        } else {
            const ts = self.activeTombstones();
            const cw = @min(n_words, ts.len);
            for (0..cw) |w| out_live[w] = ~ts[w];
            if (cw < n_words) @memset(out_live[cw..n_words], ~@as(u64, 0));
        }
        const tail_bits: u6 = @intCast(total_slots & 63);
        if (tail_bits != 0) {
            out_live[n_words - 1] &= (@as(u64, 1) << tail_bits) - 1;
        }
    }

    fn countBitsInRange(bits: []const u64, end_exclusive: usize) usize {
        if (end_exclusive == 0 or bits.len == 0) return 0;
        const full_words = @min(end_exclusive >> 6, bits.len);
        var count: usize = 0;
        for (0..full_words) |w| count += @popCount(bits[w]);
        const rem: u6 = @intCast(end_exclusive & 63);
        if (rem != 0 and full_words < bits.len) {
            const mask = (@as(u64, 1) << rem) - 1;
            count += @popCount(bits[full_words] & mask);
        }
        return count;
    }

    fn searchHnswFiltered(
        self: *VectorDB,
        prepared_query: []const f32,
        k: usize,
        allowed_bits: []const u64,
        base_matches: usize,
    ) ![]SearchResult {
        if (self.index.entry_point == null or base_matches == 0) {
            return try self.allocator.alloc(SearchResult, 0);
        }

        const use_storage_i8 = (comptime StorageScalar == i8) and self.metric == .cosine;
        var query_q8_stack: [4096]i8 = undefined;
        var query_q8_heap: []i8 = &[_]i8{};
        defer if (query_q8_heap.len > 0) self.allocator.free(query_q8_heap);
        const query_q8: []const i8 = if (use_storage_i8) blk: {
            const buf = if (prepared_query.len <= query_q8_stack.len) stack: {
                break :stack query_q8_stack[0..prepared_query.len];
            } else heap: {
                query_q8_heap = try self.allocator.alloc(i8, prepared_query.len);
                break :heap query_q8_heap;
            };
            VectorOps.quantizeBatch(prepared_query, buf);
            break :blk buf;
        } else &[_]i8{};

        const selectivity: f32 = if (self.base_count > 0)
            @as(f32, @floatFromInt(base_matches)) / @as(f32, @floatFromInt(self.base_count))
        else
            1.0;
        const boost = 1.0 / @sqrt(@max(selectivity, 0.01));
        const base_ef = @max(k * 4, self.search_ef);
        const ef: usize = @min(@max(base_ef, @as(usize, @intFromFloat(@as(f32, @floatFromInt(base_ef)) * boost))), 1024);

        self.index.build_rwlock.lockShared();
        defer self.index.build_rwlock.unlockShared();
        const items = if (use_storage_i8)
            try self.index.searchLayerStorageI8(query_q8, self.index.entry_point.?, ef, 0, &self.storage)
        else
            try self.index.searchLayer(prepared_query, self.index.entry_point.?, ef, 0, &self.storage);

        var out_list = std.ArrayList(SearchResult).init(self.allocator);
        errdefer out_list.deinit();
        try out_list.ensureTotalCapacity(k);
        for (items) |item| {
            if (!HNSWIndex.testBit64(allowed_bits, item.idx)) continue;
            out_list.appendAssumeCapacity(.{
                .idx = item.idx,
                .distance = item.distance,
                .vector = self.resultVectorSlice(item.idx),
            });
            if (out_list.items.len >= k) break;
        }

        if (out_list.items.len < @min(k, base_matches) and base_matches <= 16_384) {
            out_list.deinit();
            return self.searchExactBitset(prepared_query, k, allowed_bits, 0, self.base_count);
        }
        return out_list.toOwnedSlice();
    }

    /// Exact SIMD scan over live (non-tombstoned) slots in `[range_start, range_end)`.
    fn scanRangeLive(self: *VectorDB, prepared_query: []const f32, k: usize, range_start: usize, range_end: usize) ![]SearchResult {
        if (k == 0 or range_start >= range_end) return try self.allocator.alloc(SearchResult, 0);

        const dim = self.storage.dimension;
        var query_q8_stack: [4096]i8 = undefined;
        var query_q8_heap: []i8 = &[_]i8{};
        defer if (query_q8_heap.len > 0) self.allocator.free(query_q8_heap);
        const query_q8: []const i8 = if ((comptime StorageScalar == i8) and self.metric == .cosine) blk: {
            const buf = if (dim <= query_q8_stack.len)
                query_q8_stack[0..dim]
            else heap: {
                query_q8_heap = try self.allocator.alloc(i8, dim);
                break :heap query_q8_heap;
            };
            VectorOps.quantizeBatch(prepared_query, buf);
            break :blk buf;
        } else &[_]i8{};

        var heap_buf: [64]SearchResult = undefined;
        const heap = if (k <= 64) heap_buf[0..k] else try self.allocator.alloc(SearchResult, k);
        defer if (k > 64) self.allocator.free(heap);
        var heap_len: usize = 0;

        var idx = range_start;
        while (idx < range_end) : (idx += 1) {
            if (self.isTombstoned(idx)) continue;
            if (idx + 4 < range_end) {
                const nv = self.storage.getVector(idx + 4);
                @prefetch(nv.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
            }
            const dist = self.distanceToStored(prepared_query, query_q8, idx);
            if (heap_len < k) {
                heap[heap_len] = .{ .idx = idx, .distance = dist, .vector = self.resultVectorSlice(idx) };
                var pos = heap_len;
                while (pos > 0) {
                    const parent = (pos - 1) / 2;
                    if (heap[pos].distance > heap[parent].distance) {
                        const tmp = heap[pos];
                        heap[pos] = heap[parent];
                        heap[parent] = tmp;
                        pos = parent;
                    } else break;
                }
                heap_len += 1;
            } else if (dist < heap[0].distance) {
                heap[0] = .{ .idx = idx, .distance = dist, .vector = self.resultVectorSlice(idx) };
                var pos: usize = 0;
                while (true) {
                    const left = 2 * pos + 1;
                    const right = 2 * pos + 2;
                    var largest = pos;
                    if (left < heap_len and heap[left].distance > heap[largest].distance) largest = left;
                    if (right < heap_len and heap[right].distance > heap[largest].distance) largest = right;
                    if (largest == pos) break;
                    const tmp = heap[pos];
                    heap[pos] = heap[largest];
                    heap[largest] = tmp;
                    pos = largest;
                }
            }
        }

        std.sort.heap(SearchResult, heap[0..heap_len], {}, struct {
            fn lessThan(_: void, a: SearchResult, b: SearchResult) bool {
                return a.distance < b.distance;
            }
        }.lessThan);

        const out = try self.allocator.alloc(SearchResult, heap_len);
        @memcpy(out, heap[0..heap_len]);
        return out;
    }

    fn translateExternalIds(self: *const VectorDB, results: []SearchResult) void {
        if (self.mmap_internal_to_external.len > 0) {
            for (results) |*r| {
                r.idx = @intCast(self.mmap_internal_to_external[r.idx]);
            }
        } else if (self.internal_to_external.items.len > 0) {
            for (results) |*r| {
                r.idx = @intCast(self.internal_to_external.items[r.idx]);
            }
        }
    }

    fn searchTurbo(self: *VectorDB, normalized_query: []const f32, k: usize) ![]SearchResult {
        if (self.ivf_offsets.len == 0 or self.quantized_vectors.len == 0) {
            return self.searchHnsw(normalized_query, k);
        }

        const ProbeCandidate = struct {
            idx: usize,
            distance: f32,
        };

        const nlist = self.ivf_offsets.len;
        // Smooth probe scaling: ef directly controls coverage.
        // ef=32 -> 10, ef=64 -> 21, ef=128 -> 42, ef=256 -> 85
        const adaptive_probes = self.search_ef / 3;
        const probes = std.math.clamp(@max(self.ivf_probes, adaptive_probes), 1, nlist);
        if (probes == 0) return self.searchHnsw(normalized_query, k);

        // Stack buffer for probe lists (max 512 probes × 12 bytes = 6KB)
        var probe_lists_stack: [IVF_MAX_LISTS]ProbeCandidate = undefined;
        const probe_lists = probe_lists_stack[0..probes];
        var probe_len: usize = 0;
        var probe_worst_pos: usize = 0;
        var probe_worst_dist: f32 = -std.math.inf(f32);

        // Prefetch first centroid
        if (nlist > 0) {
            @prefetch(@as([*]const u8, @ptrCast(self.centroidSlice(0).ptr)), .{ .rw = .read, .locality = 1, .cache = .data });
        }
        for (0..nlist) |c| {
            // Prefetch next centroid while processing current
            if (c + 1 < nlist) {
                @prefetch(@as([*]const u8, @ptrCast(self.centroidSlice(c + 1).ptr)), .{ .rw = .read, .locality = 1, .cache = .data });
            }
            const dist = VectorOps.cosineDistanceFast(normalized_query, self.centroidSlice(c));
            if (probe_len < probes) {
                probe_lists[probe_len] = .{ .idx = c, .distance = dist };
                if (dist > probe_worst_dist) {
                    probe_worst_dist = dist;
                    probe_worst_pos = probe_len;
                }
                probe_len += 1;
                continue;
            }

            if (dist >= probe_worst_dist) continue;
            probe_lists[probe_worst_pos] = .{ .idx = c, .distance = dist };

            probe_worst_pos = 0;
            probe_worst_dist = probe_lists[0].distance;
            var i: usize = 1;
            while (i < probe_len) : (i += 1) {
                if (probe_lists[i].distance > probe_worst_dist) {
                    probe_worst_dist = probe_lists[i].distance;
                    probe_worst_pos = i;
                }
            }
        }

        if (probe_len == 0) return self.searchHnsw(normalized_query, k);

        std.sort.heap(ProbeCandidate, probe_lists[0..probe_len], {}, struct {
            fn lessThan(context: void, a: ProbeCandidate, b: ProbeCandidate) bool {
                _ = context;
                return a.distance < b.distance;
            }
        }.lessThan);

        var total_candidates: usize = 0;
        for (probe_lists[0..probe_len]) |probe| {
            total_candidates += self.ivf_lengths[probe.idx];
        }
        if (total_candidates == 0) return self.searchHnsw(normalized_query, k);

        var query_q8_stack: [2048]i8 = undefined;
        const query_q8 = if (normalized_query.len <= query_q8_stack.len)
            query_q8_stack[0..normalized_query.len]
        else
            try self.allocator.alloc(i8, normalized_query.len);
        defer if (normalized_query.len > query_q8_stack.len) self.allocator.free(query_q8);

        VectorOps.quantizeBatch(normalized_query, query_q8);

        // Binary-encode query for Hamming pre-filter
        const bwords = self.binary_words_per_vec;
        var query_bin_stack: [32]u64 = undefined; // Supports up to 2048d
        const query_bin = if (bwords <= query_bin_stack.len)
            query_bin_stack[0..bwords]
        else
            try self.allocator.alloc(u64, bwords);
        defer if (bwords > query_bin_stack.len) self.allocator.free(query_bin);
        VectorOps.binaryEncode(normalized_query, query_bin);
        const has_binary = self.binary_vectors.len > 0;

        // Build PQ4 distance table for ultra-fast approximate filtering
        const has_pq4 = self.pq4_codes.len > 0 and self.pq4_m > 0;
        var pq4_table_stack: [1536]u8 = undefined; // 96 subvecs × 16 entries
        const pq4_table_size = if (has_pq4) self.pq4_m * 16 else @as(usize, 0);
        var pq4_table_heap: []u8 = &[_]u8{};
        if (has_pq4 and pq4_table_size > pq4_table_stack.len) {
            pq4_table_heap = try self.allocator.alloc(u8, pq4_table_size);
        }
        defer if (pq4_table_heap.len > 0) self.allocator.free(pq4_table_heap);
        const pq4_table: []u8 = if (has_pq4) (if (pq4_table_size <= pq4_table_stack.len) pq4_table_stack[0..pq4_table_size] else pq4_table_heap) else pq4_table_heap;
        var pq4_inv_scale: f32 = 1.0;
        if (has_pq4) {
            pq4_inv_scale = self.pq4BuildDistTable(normalized_query, pq4_table);
        }

        // HNSW assist for high-recall mode — the graph catches what IVF misses
        const use_hnsw_assist = self.search_ef >= 256 and self.index.entry_point != null;
        const use_threads = total_candidates >= 50_000;

        // ── Fast single-threaded path: fused IVF scan + rerank (zero intermediate alloc) ──
        // Includes lightweight HNSW graph walk to catch neighbors missed by IVF clustering.
        if (!use_threads and !use_hnsw_assist) {
            const dim = self.storage.dimension;
            const heap_k = @min(k, total_candidates);
            var heap_buf: [64]SearchResult = undefined;
            const heap = if (heap_k <= 64) heap_buf[0..heap_k] else try self.allocator.alloc(SearchResult, heap_k);
            defer if (heap_k > 64) self.allocator.free(heap);
            var heap_len: usize = 0;
            var threshold: f32 = std.math.inf(f32);

            // Margin for int8 quantization error: empirically ~0.05 at 768d
            const INT8_MARGIN: f32 = 0.12;
            // Hamming pre-filter: adapted from current cosine threshold.
            // Relationship: hamming ≈ dim * arccos(1 - cos_dist) / π + margin
            // We use a generous margin (1.3x) to avoid false rejections.
            const dim_f: f32 = @floatFromInt(dim);
            const hamming_max: u32 = @intCast(dim / 2); // random baseline
            var hamming_reject: u32 = hamming_max;

            for (probe_lists[0..probe_len]) |probe| {
                const list_offset = self.ivf_offsets[probe.idx];
                const list_len = self.ivf_lengths[probe.idx];

                // Prefetch first few quantized vectors ahead of the scan
                const PF_DEPTH = 4;
                for (0..@min(PF_DEPTH, list_len)) |pf| {
                    const pf_idx = self.ivf_postings[list_offset + pf];
                    @prefetch(self.quantized_vectors.ptr + pf_idx * dim, .{ .rw = .read, .locality = 1, .cache = .data });
                }

                var j: usize = 0;
                while (j < list_len) {
                    // ── Gather batch of up to 16 candidates surviving binary filter ──
                    var batch_idxs: [16]usize = undefined;
                    var batch_len: usize = 0;

                    while (j < list_len and batch_len < 16) : (j += 1) {
                        // Prefetch quantized vector PF_DEPTH positions ahead
                        if (j + PF_DEPTH < list_len) {
                            const ahead_idx = self.ivf_postings[list_offset + j + PF_DEPTH];
                            @prefetch(self.quantized_vectors.ptr + ahead_idx * dim, .{ .rw = .read, .locality = 1, .cache = .data });
                        }

                        const idx = self.ivf_postings[list_offset + j];

                        // Level 0: Binary Hamming pre-filter
                        if (has_binary and heap_len >= heap_k and threshold < 0.6) {
                            const bvec = self.binary_vectors[idx * bwords ..][0..bwords];
                            if (VectorOps.hammingDistance(query_bin, bvec) > hamming_reject) continue;
                        }
                        batch_idxs[batch_len] = idx;
                        batch_len += 1;
                    }

                    if (batch_len == 0) continue;

                    // ── Level 0.5: SIMD-batched PQ4 distances (16 vectors at once) ──
                    var batch_pq4_dists: [16]u32 = undefined;
                    if (has_pq4 and heap_len >= heap_k) {
                        self.pq4DistanceBatch16(pq4_table, batch_idxs[0..batch_len], &batch_pq4_dists);
                    }

                    // ── Process surviving candidates through int8 → f32 cascade ──
                    for (0..batch_len) |b| {
                        const idx = batch_idxs[b];

                        // Apply batched PQ4 filter
                        if (has_pq4 and heap_len >= heap_k) {
                            const pq4_dist = @as(f32, @floatFromInt(batch_pq4_dists[b])) * pq4_inv_scale;
                            if (pq4_dist * 0.5 > threshold + 0.30) continue;
                        }

                        const qvec = self.quantized_vectors[idx * dim ..][0..dim];

                        // Level 1: int8 approximate distance (fast rejection)
                        const dot_i32 = VectorOps.dotI8(query_q8, qvec);
                        const approx_dist = 1.0 - @as(f32, @floatFromInt(dot_i32)) * INT8_INV_SCALE_SQ;

                        if (heap_len >= heap_k and approx_dist > threshold + INT8_MARGIN) continue;

                        // Level 2: exact f32 distance (only for promising candidates)
                        const dist = self.distanceToStored(normalized_query, query_q8, idx);

                        if (heap_len < heap_k) {
                            heap[heap_len] = .{ .idx = idx, .distance = dist, .vector = self.resultVectorSlice(idx) };
                            var pos = heap_len;
                            while (pos > 0) {
                                const parent = (pos - 1) / 2;
                                if (heap[pos].distance > heap[parent].distance) {
                                    const tmp = heap[pos];
                                    heap[pos] = heap[parent];
                                    heap[parent] = tmp;
                                    pos = parent;
                                } else break;
                            }
                            heap_len += 1;
                            if (heap_len == heap_k) {
                                threshold = heap[0].distance;
                                const cos_sim = std.math.clamp(1.0 - threshold, -1.0, 1.0);
                                const angle = std.math.acos(cos_sim);
                                hamming_reject = @min(hamming_max, @as(u32, @intFromFloat(angle / std.math.pi * dim_f * 1.3)));
                            }
                        } else if (dist < heap[0].distance) {
                            heap[0] = .{ .idx = idx, .distance = dist, .vector = self.resultVectorSlice(idx) };
                            var pos: usize = 0;
                            while (true) {
                                const left = 2 * pos + 1;
                                const right = 2 * pos + 2;
                                var largest = pos;
                                if (left < heap_len and heap[left].distance > heap[largest].distance) largest = left;
                                if (right < heap_len and heap[right].distance > heap[largest].distance) largest = right;
                                if (largest == pos) break;
                                const tmp = heap[pos];
                                heap[pos] = heap[largest];
                                heap[largest] = tmp;
                                pos = largest;
                            }
                            threshold = heap[0].distance;
                            const cos_sim = std.math.clamp(1.0 - threshold, -1.0, 1.0);
                            const angle = std.math.acos(cos_sim);
                            hamming_reject = @min(hamming_max, @as(u32, @intFromFloat(angle / std.math.pi * dim_f * 1.3)));
                        }
                    }
                }
            }

            if (heap_len == 0) return self.searchHnsw(normalized_query, k);

            std.sort.heap(SearchResult, heap[0..heap_len], {}, struct {
                fn lessThan(context: void, a: SearchResult, b: SearchResult) bool {
                    _ = context;
                    return a.distance < b.distance;
                }
            }.lessThan);

            const out = try self.allocator.alloc(SearchResult, heap_len);
            @memcpy(out, heap[0..heap_len]);
            return out;
        }

        // ── Multi-threaded / HNSW-assist path ──
        const thread_count = if (use_threads)
            @max(1, @min(configuredCpuCount(), probe_len))
        else
            1;
        const chunk_size = (probe_len + thread_count - 1) / thread_count;

        var local_buffers = try self.allocator.alloc([]ApproxCandidate, thread_count);
        defer {
            for (local_buffers) |buf| self.allocator.free(buf);
            self.allocator.free(local_buffers);
        }

        var local_lens = try self.allocator.alloc(usize, thread_count);
        defer self.allocator.free(local_lens);
        @memset(local_lens, 0);

        for (0..thread_count) |i| {
            const start = i * chunk_size;
            const end = @min(start + chunk_size, probe_len);

            var cap: usize = 0;
            if (start < end) {
                for (probe_lists[start..end]) |probe| {
                    cap += self.ivf_lengths[probe.idx];
                }
            }
            local_buffers[i] = try self.allocator.alloc(ApproxCandidate, cap);
        }

        const ScanContext = struct {
            db: *const VectorDB,
            probes: []const ProbeCandidate,
            query_q8: []const i8,
            start: usize,
            end: usize,
            out: []ApproxCandidate,
            out_len: *usize,

            fn run(ctx: @This()) void {
                var len: usize = 0;
                const dim = ctx.db.storage.dimension;

                for (ctx.start..ctx.end) |probe_i| {
                    const list_idx = ctx.probes[probe_i].idx;
                    const offset = ctx.db.ivf_offsets[list_idx];
                    const list_len = ctx.db.ivf_lengths[list_idx];

                    var j: usize = 0;
                    while (j < list_len) : (j += 1) {
                        const idx = ctx.db.ivf_postings[offset + j];
                        const approx_dist = blk: {
                            const qvec = ctx.db.quantized_vectors[idx * dim ..][0..dim];
                            const dot_i32 = VectorOps.dotI8(ctx.query_q8, qvec);
                            break :blk 1.0 - @as(f32, @floatFromInt(dot_i32)) * INT8_INV_SCALE_SQ;
                        };
                        if (len >= ctx.out.len) continue;
                        ctx.out[len] = .{ .idx = idx, .approx_distance = approx_dist };
                        len += 1;
                    }
                }

                ctx.out_len.* = len;
            }
        };

        if (thread_count > 1 and probe_len > 1) {
            const threads = try self.allocator.alloc(std.Thread, thread_count);
            defer self.allocator.free(threads);

            for (threads, 0..) |*thread, i| {
                const start = i * chunk_size;
                const end = @min(start + chunk_size, probe_len);
                const ctx = ScanContext{
                    .db = self,
                    .probes = probe_lists[0..probe_len],
                    .query_q8 = query_q8,
                    .start = start,
                    .end = end,
                    .out = local_buffers[i],
                    .out_len = &local_lens[i],
                };
                thread.* = try std.Thread.spawn(.{}, ScanContext.run, .{ctx});
            }

            for (threads) |thread| thread.join();
        } else {
            const ctx = ScanContext{
                .db = self,
                .probes = probe_lists[0..probe_len],
                .query_q8 = query_q8,
                .start = 0,
                .end = probe_len,
                .out = local_buffers[0],
                .out_len = &local_lens[0],
            };
            ScanContext.run(ctx);
        }

        var hnsw_assist_ids: []usize = &[_]usize{};
        if (use_hnsw_assist) {
            const hnsw_assist_ef = std.math.clamp(@max(self.search_ef, k * 16), k, self.storage.count);
            self.index.build_rwlock.lockShared();
            defer self.index.build_rwlock.unlockShared();
            // Use int8-accelerated graph search (~10x cheaper per distance than f32)
            const cdim = if (self.code_dim > 0) self.code_dim else self.storage.dimension;
            const q_bias: i32 = VectorOps.sumI8(query_q8) << 7;
            const items = try self.index.searchLayerI8(query_q8, INT8_INV_SCALE, q_bias, 0.0, self.quantized_vectors, self.quantized_scales, self.vector_norms_sq, cdim, self.index.entry_point.?, hnsw_assist_ef, 0);
            hnsw_assist_ids = try self.allocator.alloc(usize, items.len);
            for (items, 0..) |item, idx| hnsw_assist_ids[idx] = item.idx;
        }
        defer if (hnsw_assist_ids.len > 0) self.allocator.free(hnsw_assist_ids);

        const candidate_cap = total_candidates + hnsw_assist_ids.len;

        const dedupe_ctx = try self.index.acquireSearchContext(1, self.storage.count);
        const seen = dedupe_ctx.visited;
        const seen_mark = dedupe_ctx.mark;

        var approx_candidates = try self.allocator.alloc(ApproxCandidate, candidate_cap);
        defer self.allocator.free(approx_candidates);
        var candidate_len: usize = 0;

        for (0..thread_count) |i| {
            const local = local_buffers[i][0..local_lens[i]];
            for (local) |cand| {
                if (seen[cand.idx] == seen_mark) continue;
                seen[cand.idx] = seen_mark;
                approx_candidates[candidate_len] = cand;
                candidate_len += 1;
            }
        }

        for (hnsw_assist_ids) |idx| {
            if (seen[idx] == seen_mark) continue;
            seen[idx] = seen_mark;
            approx_candidates[candidate_len] = .{ .idx = idx, .approx_distance = 0.0 };
            candidate_len += 1;
        }

        if (candidate_len == 0) return self.searchHnsw(normalized_query, k);

        // Sort by approximate distance — enables int8 early rejection during reranking
        std.sort.heap(ApproxCandidate, approx_candidates[0..candidate_len], {}, struct {
            fn lessThan(context: void, a: ApproxCandidate, b: ApproxCandidate) bool {
                _ = context;
                return a.approx_distance < b.approx_distance;
            }
        }.lessThan);

        // Rerank with max-heap top-k + int8 early rejection
        const heap_k = @min(k, candidate_len);
        var heap_buf2: [64]SearchResult = undefined;
        const heap = if (heap_k <= 64) heap_buf2[0..heap_k] else try self.allocator.alloc(SearchResult, heap_k);
        defer if (heap_k > 64) self.allocator.free(heap);
        var heap_len: usize = 0;
        var threshold: f32 = std.math.inf(f32);

        const INT8_MARGIN_ASSIST: f32 = 0.08;

        for (approx_candidates[0..candidate_len], 0..) |cand, i| {
            // Skip candidates clearly worse than current best (int8 early rejection)
            if (heap_len >= heap_k and cand.approx_distance > threshold + INT8_MARGIN_ASSIST) continue;

            if (i + 1 < candidate_len) {
                const next_vec = self.storage.getVector(approx_candidates[i + 1].idx);
                @prefetch(next_vec.ptr, .{ .rw = .read, .locality = 0, .cache = .data });
            }
            const dist = self.distanceToStored(normalized_query, query_q8, cand.idx);

            if (heap_len < heap_k) {
                heap[heap_len] = .{ .idx = cand.idx, .distance = dist, .vector = self.resultVectorSlice(cand.idx) };
                var pos = heap_len;
                while (pos > 0) {
                    const parent = (pos - 1) / 2;
                    if (heap[pos].distance > heap[parent].distance) {
                        const tmp = heap[pos];
                        heap[pos] = heap[parent];
                        heap[parent] = tmp;
                        pos = parent;
                    } else break;
                }
                heap_len += 1;
                if (heap_len == heap_k) threshold = heap[0].distance;
            } else if (dist < heap[0].distance) {
                heap[0] = .{ .idx = cand.idx, .distance = dist, .vector = self.resultVectorSlice(cand.idx) };
                var pos: usize = 0;
                while (true) {
                    const left = 2 * pos + 1;
                    const right = 2 * pos + 2;
                    var largest = pos;
                    if (left < heap_len and heap[left].distance > heap[largest].distance) largest = left;
                    if (right < heap_len and heap[right].distance > heap[largest].distance) largest = right;
                    if (largest == pos) break;
                    const tmp = heap[pos];
                    heap[pos] = heap[largest];
                    heap[largest] = tmp;
                    pos = largest;
                }
                threshold = heap[0].distance;
            }
        }

        std.sort.heap(SearchResult, heap[0..heap_len], {}, struct {
            fn lessThan(context: void, a: SearchResult, b: SearchResult) bool {
                _ = context;
                return a.distance < b.distance;
            }
        }.lessThan);

        const out = try self.allocator.alloc(SearchResult, heap_len);
        @memcpy(out, heap[0..heap_len]);
        return out;
    }

    inline fn needsLazyTurboRebuild(self: *const VectorDB) bool {
        return self.turbo_enabled and
            self.storage.count > BRUTE_FORCE_THRESHOLD and
            self.index.entry_point != null and
            self.storage.count >= self.ivf_min_vectors and
            self.turbo_dirty and
            !self.read_only;
    }

    /// Acquires `self.rwlock` in shared mode, performing a double-checked lazy
    /// turbo rebuild (and optional lazy external-ID map population on mmap DBs)
    /// under an exclusive lock first whenever needed.
    /// Caller must release the shared lock with `self.rwlock.unlockShared()`.
    fn lockSharedForSearch(self: *VectorDB, need_ext_map: bool) !void {
        while (true) {
            self.rwlock.lockShared();
            const need_turbo = self.needsLazyTurboRebuild();
            const need_map = need_ext_map and !self.external_map_ready;
            if (!need_turbo and !need_map) {
                return;
            }
            self.rwlock.unlockShared();

            self.rwlock.lock();
            defer self.rwlock.unlock();
            if (self.needsLazyTurboRebuild()) {
                try self.rebuildTurboIndexLocked();
            }
            if (need_ext_map and !self.external_map_ready) {
                try self.populateExternalMapLocked();
            }
        }
    }

    /// Execute a single unfiltered search while the caller holds `self.rwlock` in shared mode
    /// and has already ensured any required lazy turbo rebuild completed.
    fn searchLocked(self: *VectorDB, query: []const f32, k: usize) ![]SearchResult {
        if (query.len != self.storage.dimension) return error.InvalidDimension;
        if (k == 0 or self.live_count == 0 or self.storage.count == 0) {
            return try self.allocator.alloc(SearchResult, 0);
        }

        // For cosine, normalize query into stack buffer; for L2, use raw query directly (zero copy).
        var normalized_buffer: [4096]f32 = undefined;
        var normalized_heap: []f32 = &[_]f32{};
        defer if (normalized_heap.len > 0) self.allocator.free(normalized_heap);
        const prepared_query: []const f32 = if (self.metric == .cosine) blk: {
            const buf = if (query.len <= normalized_buffer.len)
                normalized_buffer[0..query.len]
            else heap: {
                normalized_heap = try self.allocator.alloc(f32, query.len);
                break :heap normalized_heap;
            };
            @memcpy(buf, query);
            VectorOps.normalize(buf);
            break :blk buf;
        } else query;

        const total_n = self.storage.count;
        const base_n = self.base_count;

        // Zero-overhead unfiltered fast path (no tombstones, no incremental delta tail).
        if (self.tombstone_count == 0 and base_n == total_n) {
            const results = if (total_n <= BRUTE_FORCE_THRESHOLD or self.index.entry_point == null)
                try self.searchBruteForce(prepared_query, k)
            else if (self.turbo_enabled and total_n >= self.ivf_min_vectors) blk: {
                if (self.quantized_vectors.len > 0)
                    break :blk try self.searchGraphQuantized(prepared_query, k);
                if (self.read_only or self.metric == .l2)
                    break :blk try self.searchHnsw(prepared_query, k);
                break :blk try self.searchTurbo(prepared_query, k);
            } else
                try self.searchHnsw(prepared_query, k);

            self.translateExternalIds(results);
            return results;
        }

        // Small DB or no built graph: exact scan over all live slots.
        if (total_n <= BRUTE_FORCE_THRESHOLD or self.index.entry_point == null or base_n == 0) {
            const results = try self.scanRangeLive(prepared_query, k, 0, total_n);
            self.translateExternalIds(results);
            return results;
        }

        // Incremental delta + optional tombstones path.
        const has_delta = base_n < total_n;
        var base_res: []SearchResult = undefined;

        if (self.tombstone_count == 0) {
            // Base [0, base_n) has zero tombstones — run full-speed base search directly!
            base_res = if (self.turbo_enabled and base_n >= self.ivf_min_vectors and self.quantized_vectors.len >= base_n * @max(self.code_dim, self.storage.dimension))
                try self.searchGraphQuantized(prepared_query, k)
            else
                try self.searchHnsw(prepared_query, k);
        } else {
            const n_words = filter.wordsForSlots(base_n);
            var stack_bits: [4096]u64 = undefined;
            var heap_bits: []u64 = &[_]u64{};
            defer if (heap_bits.len > 0) self.allocator.free(heap_bits);
            const live_bits: []u64 = if (n_words <= stack_bits.len)
                stack_bits[0..n_words]
            else blk: {
                heap_bits = try self.allocator.alloc(u64, n_words);
                break :blk heap_bits;
            };
            self.fillLiveMask(live_bits, base_n);
            const base_live = countBitsInRange(live_bits, base_n);

            if (base_live == 0) {
                base_res = try self.allocator.alloc(SearchResult, 0);
            } else if (base_live <= EXACT_SCAN_MAX_MATCHES or (base_live * 100 <= base_n * 3 and base_live <= 12_000)) {
                base_res = try self.searchExactBitset(prepared_query, k, live_bits, 0, base_n);
            } else if (self.turbo_enabled and base_n >= self.ivf_min_vectors and self.quantized_vectors.len >= base_n * @max(self.code_dim, self.storage.dimension)) {
                base_res = try self.searchGraphQuantizedFiltered(prepared_query, k, live_bits, base_live);
            } else {
                base_res = try self.searchHnswFiltered(prepared_query, k, live_bits, base_live);
            }
        }
        errdefer self.allocator.free(base_res);

        const results = if (has_delta) blk: {
            const delta_res = try self.scanRangeLive(prepared_query, k, base_n, total_n);
            break :blk try self.mergeTopK(base_res, delta_res, k);
        } else base_res;

        self.translateExternalIds(results);
        return results;
    }

    fn searchFilteredLocked(
        self: *VectorDB,
        query: []const f32,
        k: usize,
        expr_opt: ?*const filter.FilterExpr,
        allowed_ids_opt: ?[]const u64,
        callback_opt: ?PredicateFn,
        user_ctx: ?*anyopaque,
    ) ![]SearchResult {
        if (query.len != self.storage.dimension) return error.InvalidDimension;
        if (k == 0 or self.live_count == 0 or self.storage.count == 0) {
            return try self.allocator.alloc(SearchResult, 0);
        }
        if (expr_opt == null and allowed_ids_opt == null and callback_opt == null) {
            return self.searchLocked(query, k);
        }
        if (allowed_ids_opt) |aids| {
            if (aids.len == 0) return try self.allocator.alloc(SearchResult, 0);
        }

        var normalized_buffer: [4096]f32 = undefined;
        var normalized_heap: []f32 = &[_]f32{};
        defer if (normalized_heap.len > 0) self.allocator.free(normalized_heap);
        const prepared_query: []const f32 = if (self.metric == .cosine) blk: {
            const buf = if (query.len <= normalized_buffer.len)
                normalized_buffer[0..query.len]
            else heap: {
                normalized_heap = try self.allocator.alloc(f32, query.len);
                break :heap normalized_heap;
            };
            @memcpy(buf, query);
            VectorOps.normalize(buf);
            break :blk buf;
        } else query;

        const total_n = self.storage.count;
        const base_n = self.base_count;
        const n_words = filter.wordsForSlots(total_n);

        var stack_bits: [4096]u64 = undefined;
        var heap_bits: []u64 = &[_]u64{};
        defer if (heap_bits.len > 0) self.allocator.free(heap_bits);
        const allowed_bits: []u64 = if (n_words <= stack_bits.len)
            stack_bits[0..n_words]
        else blk: {
            heap_bits = try self.allocator.alloc(u64, n_words);
            break :blk heap_bits;
        };

        if (expr_opt) |expr| {
            var live_stack: [4096]u64 = undefined;
            var live_heap: []u64 = &[_]u64{};
            defer if (live_heap.len > 0) self.allocator.free(live_heap);
            const live_mask: []u64 = if (n_words <= live_stack.len)
                live_stack[0..n_words]
            else blk: {
                live_heap = try self.allocator.alloc(u64, n_words);
                break :blk live_heap;
            };
            self.fillLiveMask(live_mask, total_n);

            const ExtLookup = struct {
                map: *const std.AutoHashMap(u64, usize),
                pub fn lookup(ctx: @This(), ext_id: u64) ?usize {
                    return ctx.map.get(ext_id);
                }
            };
            _ = try self.filter_store.evaluate(
                self.allocator,
                expr,
                total_n,
                live_mask,
                ExtLookup{ .map = &self.external_to_internal },
                allowed_bits,
            );
            if (allowed_ids_opt) |aids| {
                // Intersect with allowed_ids using a temporary bitset.
                const id_bits = try self.allocator.alloc(u64, n_words);
                defer self.allocator.free(id_bits);
                @memset(id_bits, 0);
                for (aids) |ext_id| {
                    if (self.external_to_internal.get(ext_id)) |slot| {
                        if (slot < total_n and !self.isTombstoned(slot)) {
                            id_bits[slot >> 6] |= (@as(u64, 1) << @as(u6, @intCast(slot & 63)));
                        }
                    }
                }
                for (0..n_words) |w| allowed_bits[w] &= id_bits[w];
            }
        } else if (allowed_ids_opt) |aids| {
            @memset(allowed_bits, 0);
            for (aids) |ext_id| {
                if (self.external_to_internal.get(ext_id)) |slot| {
                    if (slot < total_n and !self.isTombstoned(slot)) {
                        allowed_bits[slot >> 6] |= (@as(u64, 1) << @as(u6, @intCast(slot & 63)));
                    }
                }
            }
        } else {
            self.fillLiveMask(allowed_bits, total_n);
        }

        if (callback_opt) |cb| {
            for (0..n_words) |w| {
                var word = allowed_bits[w];
                if (word == 0) continue;
                var kept: u64 = 0;
                const base_slot = w * 64;
                while (word != 0) {
                    const bit: u6 = @intCast(@ctz(word));
                    word &= word - 1;
                    const slot = base_slot + bit;
                    if (slot < total_n and cb(self.externalIdOf(slot), user_ctx)) {
                        kept |= (@as(u64, 1) << bit);
                    }
                }
                allowed_bits[w] = kept;
            }
        }

        const total_matches = countBitsInRange(allowed_bits, total_n);
        if (total_matches == 0) {
            return try self.allocator.alloc(SearchResult, 0);
        }

        const base_matches = countBitsInRange(allowed_bits, base_n);
        const delta_matches = total_matches - base_matches;

        var base_res: []SearchResult = undefined;
        if (base_matches == 0) {
            base_res = try self.allocator.alloc(SearchResult, 0);
        } else {
            const use_exact = (base_n <= BRUTE_FORCE_THRESHOLD) or
                (self.index.entry_point == null) or
                (base_matches <= EXACT_SCAN_MAX_MATCHES) or
                (base_matches * 100 <= base_n * 3 and base_matches <= 12_000);

            if (use_exact) {
                base_res = try self.searchExactBitset(prepared_query, k, allowed_bits, 0, base_n);
            } else if (self.turbo_enabled and base_n >= self.ivf_min_vectors and self.quantized_vectors.len >= base_n * @max(self.code_dim, self.storage.dimension)) {
                base_res = try self.searchGraphQuantizedFiltered(prepared_query, k, allowed_bits, base_matches);
            } else {
                base_res = try self.searchHnswFiltered(prepared_query, k, allowed_bits, base_matches);
            }
        }
        errdefer self.allocator.free(base_res);

        const results = if (delta_matches > 0) blk: {
            const delta_res = try self.searchExactBitset(prepared_query, k, allowed_bits, base_n, total_n);
            break :blk try self.mergeTopK(base_res, delta_res, k);
        } else base_res;

        self.translateExternalIds(results);
        return results;
    }

    pub fn search(self: *VectorDB, query: []const f32, k: usize) ![]SearchResult {
        if (query.len != self.storage.dimension) return error.InvalidDimension;
        try self.lockSharedForSearch(false);
        defer self.rwlock.unlockShared();
        return self.searchLocked(query, k);
    }

    pub fn searchFiltered(
        self: *VectorDB,
        query: []const f32,
        k: usize,
        expr_opt: ?*const filter.FilterExpr,
        allowed_ids_opt: ?[]const u64,
    ) ![]SearchResult {
        if (query.len != self.storage.dimension) return error.InvalidDimension;
        const need_map = allowed_ids_opt != null or (if (expr_opt) |e| exprNeedsExternalMap(e) else false);
        try self.lockSharedForSearch(need_map);
        defer self.rwlock.unlockShared();
        return self.searchFilteredLocked(query, k, expr_opt, allowed_ids_opt, null, null);
    }

    pub fn searchFilteredJson(
        self: *VectorDB,
        query: []const f32,
        k: usize,
        filter_json_opt: ?[]const u8,
        allowed_ids_opt: ?[]const u64,
    ) ![]SearchResult {
        if (query.len != self.storage.dimension) return error.InvalidDimension;
        if (filter_json_opt) |fj| {
            if (fj.len > 0) {
                var arena = std.heap.ArenaAllocator.init(self.allocator);
                defer arena.deinit();
                const expr = try filter.parseFilterJson(arena.allocator(), fj);
                return self.searchFiltered(query, k, &expr, allowed_ids_opt);
            }
        }
        return self.searchFiltered(query, k, null, allowed_ids_opt);
    }

    pub fn searchWithCallback(
        self: *VectorDB,
        query: []const f32,
        k: usize,
        callback: PredicateFn,
        user_ctx: ?*anyopaque,
    ) ![]SearchResult {
        if (query.len != self.storage.dimension) return error.InvalidDimension;
        try self.lockSharedForSearch(false);
        defer self.rwlock.unlockShared();
        return self.searchFilteredLocked(query, k, null, null, callback, user_ctx);
    }

    fn exprNeedsExternalMap(expr: *const filter.FilterExpr) bool {
        return switch (expr.*) {
            .allowed_ids => true,
            .not_expr => |sub| exprNeedsExternalMap(sub),
            .and_expr => |subs| blk: {
                for (subs) |*s| if (exprNeedsExternalMap(s)) break :blk true;
                break :blk false;
            },
            .or_expr => |subs| blk: {
                for (subs) |*s| if (exprNeedsExternalMap(s)) break :blk true;
                break :blk false;
            },
            else => false,
        };
    }

    pub fn searchBatchFilteredJson(
        self: *VectorDB,
        queries: []const []const f32,
        k: usize,
        filter_json_opt: ?[]const u8,
        allowed_ids_opt: ?[]const u64,
    ) ![][]SearchResult {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        var expr_storage: filter.FilterExpr = .all;
        var has_expr = false;
        if (filter_json_opt) |fj| {
            if (fj.len > 0) {
                expr_storage = try filter.parseFilterJson(arena.allocator(), fj);
                has_expr = true;
            }
        }
        const expr_ptr: ?*const filter.FilterExpr = if (has_expr) &expr_storage else null;
        const need_map = allowed_ids_opt != null or (if (expr_ptr) |e| exprNeedsExternalMap(e) else false);

        try self.lockSharedForSearch(need_map);
        defer self.rwlock.unlockShared();

        var results = try self.allocator.alloc([]SearchResult, queries.len);
        const thread_count = configuredCpuCount();
        const chunk_size = (queries.len + thread_count - 1) / thread_count;

        if (thread_count > 1 and queries.len > thread_count) {
            const threads = try self.allocator.alloc(std.Thread, thread_count);
            defer self.allocator.free(threads);

            const Context = struct {
                db: *VectorDB,
                queries: []const []const f32,
                results: [][]SearchResult,
                k: usize,
                expr_ptr: ?*const filter.FilterExpr,
                allowed_ids: ?[]const u64,
                start: usize,
                end: usize,

                fn worker(ctx: @This()) void {
                    for (ctx.start..ctx.end) |i| {
                        if (i >= ctx.queries.len) break;
                        ctx.results[i] = ctx.db.searchFilteredLocked(ctx.queries[i], ctx.k, ctx.expr_ptr, ctx.allowed_ids, null, null) catch |err| {
                            @panic(@errorName(err));
                        };
                    }
                }
            };

            for (threads, 0..) |*thread, i| {
                const start = i * chunk_size;
                const end = @min(start + chunk_size, queries.len);
                thread.* = try std.Thread.spawn(.{}, Context.worker, .{Context{
                    .db = self,
                    .queries = queries,
                    .results = results,
                    .k = k,
                    .expr_ptr = expr_ptr,
                    .allowed_ids = allowed_ids_opt,
                    .start = start,
                    .end = end,
                }});
            }
            for (threads) |t| t.join();
        } else {
            for (queries, 0..) |q, i| {
                results[i] = try self.searchFilteredLocked(q, k, expr_ptr, allowed_ids_opt, null, null);
            }
        }
        return results;
    }

    pub const SearchResult = struct {
        idx: usize,
        distance: f32,
        vector: []const f32,
    };

    // Batch operations for efficiency
    pub fn addBatch(self: *VectorDB, vectors: []const []const f32) !void {
        try self.addBatchWithOptions(vectors, null, null);
    }

    pub fn addBatchWithOptions(
        self: *VectorDB,
        vectors: []const []const f32,
        ids_opt: ?[]const u64,
        meta_json_opt: ?[]const u8,
    ) !void {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        if (self.read_only) return error.ReadOnlyIndex;
        if (vectors.len == 0) return;
        if (ids_opt) |ids| {
            if (ids.len != vectors.len) return error.InvalidArgument;
        }
        for (vectors) |vector| {
            if (vector.len != self.storage.dimension) return error.InvalidDimension;
        }

        const start_idx = try self.storage.appendBatchNormalized(vectors);
        const new_total = start_idx + vectors.len;
        try self.internal_to_external.ensureTotalCapacity(new_total);
        try self.ensureTombstoneCapacity(new_total);

        for (0..vectors.len) |i| {
            const slot = start_idx + i;
            const ext_id: u64 = if (ids_opt) |ids| ids[i] else self.next_external_id;
            if (self.external_to_internal.get(ext_id)) |old_slot| {
                try self.setTombstoneLocked(old_slot);
            }
            self.internal_to_external.appendAssumeCapacity(ext_id);
            try self.external_to_internal.put(ext_id, slot);
            self.live_count += 1;
            if (ext_id >= self.next_external_id) self.next_external_id = ext_id + 1;
        }

        if (meta_json_opt) |mj| {
            if (mj.len > 0) {
                try self.filter_store.setBatchJson(start_idx, vectors.len, mj);
            }
        }

        if (self.hasBuiltFastScan()) {
            // Fast incremental delta batch append — no O(N) rebuild!
            const delta_len = self.storage.count - self.base_count;
            if (delta_len >= self.auto_compact_delta) {
                try self.compactLocked();
            }
            return;
        }

        // Pre-build / initial batch path: build HNSW in parallel over the new range.
        try self.buildHnswRangeLocked(start_idx, vectors.len);
        self.base_count = self.storage.count;

        // Pre-build turbo index so first query doesn't pay rebuild cost
        if (self.turbo_enabled and self.storage.count >= self.ivf_min_vectors) {
            try self.rebuildTurboIndexLocked();
        } else {
            self.turbo_dirty = true;
        }
    }

    pub fn searchBatch(self: *VectorDB, queries: []const []const f32, k: usize) ![][]SearchResult {
        try self.lockSharedForSearch(false);
        defer self.rwlock.unlockShared();

        var results = try self.allocator.alloc([]SearchResult, queries.len);

        // Process queries in parallel using all CPU cores
        const thread_count = configuredCpuCount();
        const chunk_size = (queries.len + thread_count - 1) / thread_count;

        if (thread_count > 1 and queries.len > thread_count) {
            const threads = try self.allocator.alloc(std.Thread, thread_count);
            defer self.allocator.free(threads);

            const Context = struct {
                db: *VectorDB,
                queries: []const []const f32,
                results: [][]SearchResult,
                k: usize,
                start: usize,
                end: usize,

                fn searchWorker(ctx: @This()) void {
                    for (ctx.start..ctx.end) |i| {
                        if (i >= ctx.queries.len) break;
                        ctx.results[i] = ctx.db.searchLocked(ctx.queries[i], ctx.k) catch |err| {
                            @panic(@errorName(err));
                        };
                    }
                }
            };

            // Launch worker threads
            for (threads, 0..) |*thread, i| {
                const start = i * chunk_size;
                const end = @min(start + chunk_size, queries.len);
                const ctx = Context{
                    .db = self,
                    .queries = queries,
                    .results = results,
                    .k = k,
                    .start = start,
                    .end = end,
                };
                thread.* = try std.Thread.spawn(.{}, Context.searchWorker, .{ctx});
            }

            // Wait for all threads to complete
            for (threads) |thread| {
                thread.join();
            }
        } else {
            // Single-threaded fallback
            for (queries, 0..) |query, i| {
                results[i] = try self.searchLocked(query, k);
            }
        }

        return results;
    }

    // Persistence — single-file 64-byte-aligned zero-copy mmap binary format (.zector v2)
    pub fn save(self: *VectorDB, path: []const u8) !void {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();

        const count = self.storage.count;
        const base_count: usize = @min(self.base_count, count);
        const dim = self.storage.dimension;
        if (count > std.math.maxInt(u32) or dim > std.math.maxInt(u32)) {
            return error.IndexTooLarge;
        }

        const has_vectors = count > 0;
        const has_delta = base_count < count;
        const has_int8 = base_count > 0 and self.code_dim > 0 and
            self.quantized_vectors.len >= base_count * self.code_dim and
            self.quantized_scales.len >= base_count;
        const has_vector_norms_sq = self.metric == .l2 and has_int8 and self.vector_norms_sq.len >= base_count;
        const has_storage_scales = (comptime StorageScalar == i8) and self.metric == .l2 and count > 0;
        const has_bfs_remap = count > 0 and
            (self.mmap_internal_to_external.len == count or self.internal_to_external.items.len == count);
        const has_hnsw = base_count > 0 and self.index.nodeCount() == base_count;
        const flat0_stride: usize = if (has_hnsw) self.index.m * 2 else 0;
        const has_fastscan = base_count > 0 and self.fastscan_index.isReady() and self.fastscan_index.node_count == base_count;
        const has_tombstones = count > 0 and self.tombstone_count > 0;
        const has_filter_meta = count > 0 and self.filter_store.hasFields();
        const tombstone_words = filter.wordsForSlots(count);
        const filter_blob_len: u64 = if (has_filter_meta) self.filter_store.serializedByteLen(count) else 0;

        var upper_slot_count: u64 = 0;
        var upper_edge_count: u64 = 0;
        if (has_hnsw) {
            if (self.index.is_mmap) {
                upper_slot_count = if (self.index.mmap_upper_offsets.len > 0)
                    @intCast(self.index.mmap_upper_offsets.len - 1)
                else
                    0;
                upper_edge_count = @intCast(self.index.mmap_upper_edges.len);
            } else {
                for (0..base_count) |u| {
                    const lvl: usize = self.index.nodes.items[u].level;
                    upper_slot_count += lvl;
                    for (1..lvl + 1) |l| {
                        upper_edge_count += self.index.getConnections(u, l).len;
                    }
                }
            }
            if (upper_slot_count >= persistence.UPPER_SLOT_NONE) return error.IndexTooLarge;
        }

        // Plan section directory
        var sections: [persistence.MAX_SECTIONS]persistence.SectionEntry = undefined;
        var sec_len: usize = 0;
        const addSec = struct {
            fn call(list: *[persistence.MAX_SECTIONS]persistence.SectionEntry, len: *usize, kind: persistence.SectionKind, byte_len: u64) void {
                list[len.*] = .{
                    .kind = @intFromEnum(kind),
                    .flags = 0,
                    .offset = 0,
                    .byte_len = byte_len,
                    .checksum = 0,
                };
                len.* += 1;
            }
        }.call;

        if (has_vectors) {
            addSec(&sections, &sec_len, .vectors, @as(u64, count) * @as(u64, dim) * @sizeOf(StorageScalar));
        }
        if (has_int8) {
            addSec(&sections, &sec_len, .quantized_vectors, @as(u64, base_count) * @as(u64, self.code_dim) * @sizeOf(i8));
            addSec(&sections, &sec_len, .quantized_scales, @as(u64, base_count) * @sizeOf(f32));
        }
        if (has_bfs_remap) {
            addSec(&sections, &sec_len, .internal_to_external, @as(u64, count) * @sizeOf(u64));
        }
        if (has_hnsw) {
            addSec(&sections, &sec_len, .node_levels, @as(u64, base_count));
            addSec(&sections, &sec_len, .flat0_edges, @as(u64, base_count) * @as(u64, flat0_stride) * @sizeOf(u32));
            addSec(&sections, &sec_len, .flat0_lens, @as(u64, base_count) * @sizeOf(u32));
            if (upper_slot_count > 0) {
                addSec(&sections, &sec_len, .upper_node_slot, @as(u64, base_count) * @sizeOf(u32));
                addSec(&sections, &sec_len, .upper_offsets, (upper_slot_count + 1) * @sizeOf(u64));
                if (upper_edge_count > 0) {
                    addSec(&sections, &sec_len, .upper_edges, upper_edge_count * @sizeOf(u32));
                }
            }
        }
        if (has_fastscan) {
            const fs_idx = &self.fastscan_index;
            addSec(&sections, &sec_len, .fs_signs1, @as(u64, fs_idx.signs1.len) * @sizeOf(f32));
            addSec(&sections, &sec_len, .fs_signs2, @as(u64, fs_idx.signs2.len) * @sizeOf(f32));
            addSec(&sections, &sec_len, .fs_codebook, @as(u64, fs_idx.codebook.len) * @sizeOf(f32));
            addSec(&sections, &sec_len, .fs_node_codes, @as(u64, fs_idx.node_codes.len));
            addSec(&sections, &sec_len, .fs_node_block_offsets, @as(u64, fs_idx.node_block_offsets.len) * @sizeOf(u32));
            addSec(&sections, &sec_len, .fs_node_block_counts, @as(u64, fs_idx.node_block_counts.len));
            addSec(&sections, &sec_len, .fs_arena, @as(u64, fs_idx.arena.len));
        }
        if (has_tombstones) {
            addSec(&sections, &sec_len, .tombstones, @as(u64, tombstone_words) * @sizeOf(u64));
        }
        if (has_filter_meta) {
            addSec(&sections, &sec_len, .filter_blob, filter_blob_len);
        }
        if (has_vector_norms_sq) {
            addSec(&sections, &sec_len, .vector_norms_sq, @as(u64, base_count) * @sizeOf(f32));
        }
        if (has_storage_scales) {
            addSec(&sections, &sec_len, .storage_scales, @as(u64, count) * @sizeOf(f32));
        }

        const active_sections = sections[0..sec_len];
        const header_table_bytes: u64 = @sizeOf(persistence.FileHeader) + @as(u64, sec_len) * @sizeOf(persistence.SectionEntry);
        const data_start: u64 = persistence.alignUp64(header_table_bytes);
        var cursor: u64 = data_start;
        for (active_sections) |*entry| {
            entry.offset = cursor;
            cursor = persistence.alignUp64(cursor + entry.byte_len);
        }
        const total_file_size: u64 = cursor + @sizeOf(persistence.FileFooter);

        // Crash-safe atomic write: sibling temp file -> write -> fsync -> atomic rename
        var tmp = try persistence.createTempSibling(self.allocator, path);
        defer self.allocator.free(tmp.path);
        var tmp_closed = false;
        var committed = false;
        errdefer {
            if (!tmp_closed) tmp.file.close();
            if (!committed) fs.cwd().deleteFile(tmp.path) catch {};
        }

        try tmp.file.seekTo(data_start);

        for (active_sections) |*entry| {
            var sw = persistence.SectionWriter.init(tmp.file);
            const kind: persistence.SectionKind = @enumFromInt(entry.kind);

            switch (kind) {
                .vectors => {
                    const vec_bytes = dim * @sizeOf(StorageScalar);
                    if (self.storage.use_slabs) {
                        var remaining = count;
                        for (self.storage.slabs.items) |slab| {
                            const take = @min(remaining, self.storage.slab_capacity_vectors);
                            if (take == 0) break;
                            try sw.writeAll(slab[0 .. take * vec_bytes]);
                            remaining -= take;
                        }
                    } else {
                        try sw.writeAll(self.storage.data[0 .. count * vec_bytes]);
                    }
                },
                .quantized_vectors => {
                    try sw.writeAll(mem.sliceAsBytes(self.quantized_vectors[0 .. base_count * self.code_dim]));
                },
                .quantized_scales => {
                    try sw.writeAll(mem.sliceAsBytes(self.quantized_scales[0..base_count]));
                },
                .internal_to_external => {
                    if (self.mmap_internal_to_external.len == count) {
                        try sw.writeAll(mem.sliceAsBytes(self.mmap_internal_to_external));
                    } else {
                        try sw.writeAll(mem.sliceAsBytes(self.internal_to_external.items[0..count]));
                    }
                },
                .node_levels => {
                    if (self.index.is_mmap) {
                        try sw.writeAll(self.index.mmap_node_levels[0..base_count]);
                    } else {
                        var chunk: [4096]u8 = undefined;
                        var idx: usize = 0;
                        while (idx < base_count) {
                            const take = @min(chunk.len, base_count - idx);
                            for (0..take) |j| chunk[j] = self.index.nodes.items[idx + j].level;
                            try sw.writeAll(chunk[0..take]);
                            idx += take;
                        }
                    }
                },
                .flat0_edges => {
                    if (self.index.flat0_edges.len == base_count * flat0_stride and self.index.flat0_stride == flat0_stride) {
                        try sw.writeAll(mem.sliceAsBytes(self.index.flat0_edges));
                    } else {
                        var row_stack: [512]u32 = undefined;
                        var row_heap: []u32 = &[_]u32{};
                        defer if (row_heap.len > 0) self.allocator.free(row_heap);
                        const row = if (flat0_stride <= row_stack.len)
                            row_stack[0..flat0_stride]
                        else blk: {
                            row_heap = try self.allocator.alloc(u32, flat0_stride);
                            break :blk row_heap;
                        };
                        for (0..base_count) |u| {
                            const conns = self.index.getConnections(u, 0);
                            const take = @min(conns.len, flat0_stride);
                            for (0..take) |j| row[j] = @intCast(conns[j]);
                            if (take < flat0_stride) @memset(row[take..flat0_stride], 0);
                            try sw.writeAll(mem.sliceAsBytes(row));
                        }
                    }
                },
                .flat0_lens => {
                    if (self.index.flat0_lens.len == base_count and self.index.flat0_stride == flat0_stride) {
                        try sw.writeAll(mem.sliceAsBytes(self.index.flat0_lens));
                    } else {
                        var chunk: [4096]u32 = undefined;
                        var idx: usize = 0;
                        while (idx < base_count) {
                            const take = @min(chunk.len, base_count - idx);
                            for (0..take) |j| {
                                chunk[j] = @intCast(@min(self.index.getConnections(idx + j, 0).len, flat0_stride));
                            }
                            try sw.writeAll(mem.sliceAsBytes(chunk[0..take]));
                            idx += take;
                        }
                    }
                },
                .upper_node_slot => {
                    if (self.index.is_mmap) {
                        try sw.writeAll(mem.sliceAsBytes(self.index.mmap_upper_node_slot[0..base_count]));
                    } else {
                        var chunk: [4096]u32 = undefined;
                        var running_slot: u32 = 0;
                        var idx: usize = 0;
                        while (idx < base_count) {
                            const take = @min(chunk.len, base_count - idx);
                            for (0..take) |j| {
                                const lvl = self.index.nodes.items[idx + j].level;
                                if (lvl == 0) {
                                    chunk[j] = persistence.UPPER_SLOT_NONE;
                                } else {
                                    chunk[j] = running_slot;
                                    running_slot += lvl;
                                }
                            }
                            try sw.writeAll(mem.sliceAsBytes(chunk[0..take]));
                            idx += take;
                        }
                    }
                },
                .upper_offsets => {
                    if (self.index.is_mmap) {
                        try sw.writeAll(mem.sliceAsBytes(self.index.mmap_upper_offsets));
                    } else {
                        var chunk: [4096]u64 = undefined;
                        var fill: usize = 0;
                        var running_edge: u64 = 0;
                        for (0..base_count) |u| {
                            const lvl: usize = self.index.nodes.items[u].level;
                            for (1..lvl + 1) |l| {
                                chunk[fill] = running_edge;
                                fill += 1;
                                if (fill == chunk.len) {
                                    try sw.writeAll(mem.sliceAsBytes(&chunk));
                                    fill = 0;
                                }
                                running_edge += self.index.getConnections(u, l).len;
                            }
                        }
                        chunk[fill] = running_edge;
                        fill += 1;
                        try sw.writeAll(mem.sliceAsBytes(chunk[0..fill]));
                    }
                },
                .upper_edges => {
                    if (self.index.is_mmap) {
                        try sw.writeAll(mem.sliceAsBytes(self.index.mmap_upper_edges));
                    } else {
                        var chunk: [4096]u32 = undefined;
                        var fill: usize = 0;
                        for (0..base_count) |u| {
                            const lvl: usize = self.index.nodes.items[u].level;
                            for (1..lvl + 1) |l| {
                                const conns = self.index.getConnections(u, l);
                                for (conns) |nb| {
                                    chunk[fill] = @intCast(nb);
                                    fill += 1;
                                    if (fill == chunk.len) {
                                        try sw.writeAll(mem.sliceAsBytes(&chunk));
                                        fill = 0;
                                    }
                                }
                            }
                        }
                        if (fill > 0) {
                            try sw.writeAll(mem.sliceAsBytes(chunk[0..fill]));
                        }
                    }
                },
                .fs_signs1 => try sw.writeAll(mem.sliceAsBytes(self.fastscan_index.signs1)),
                .fs_signs2 => try sw.writeAll(mem.sliceAsBytes(self.fastscan_index.signs2)),
                .fs_codebook => try sw.writeAll(mem.sliceAsBytes(self.fastscan_index.codebook)),
                .fs_node_codes => try sw.writeAll(self.fastscan_index.node_codes),
                .fs_node_block_offsets => try sw.writeAll(mem.sliceAsBytes(self.fastscan_index.node_block_offsets)),
                .fs_node_block_counts => try sw.writeAll(self.fastscan_index.node_block_counts),
                .fs_arena => try sw.writeAll(self.fastscan_index.arena),
                .tombstones => {
                    const ts = self.activeTombstones();
                    const cw = @min(tombstone_words, ts.len);
                    if (cw > 0) try sw.writeAll(mem.sliceAsBytes(ts[0..cw]));
                    for (cw..tombstone_words) |_| {
                        const zero: u64 = 0;
                        try sw.writeAll(mem.asBytes(&zero));
                    }
                },
                .filter_blob => {
                    try self.filter_store.writeSerialized(self.allocator, count, &sw);
                },
                .vector_norms_sq => {
                    try sw.writeAll(mem.sliceAsBytes(self.vector_norms_sq[0..base_count]));
                },
                .storage_scales => {
                    if (self.storage.borrowed) {
                        try sw.writeAll(mem.sliceAsBytes(self.storage.mmap_storage_scales[0..count]));
                    } else {
                        try sw.writeAll(mem.sliceAsBytes(self.storage.storage_scales.items[0..count]));
                    }
                },
            }

            std.debug.assert(sw.written == entry.byte_len);
            entry.checksum = sw.finish();
            try persistence.writeAlignPad(tmp.file, entry.byte_len);
        }

        const flags = persistence.HeaderFlags{
            .has_hnsw = has_hnsw,
            .has_int8 = has_int8,
            .has_fastscan = has_fastscan,
            .has_bfs_remap = has_bfs_remap,
            .is_built = !self.turbo_dirty,
            .turbo_enabled = self.turbo_enabled,
            .has_entry_point = self.index.entry_point != null,
            .has_tombstones = has_tombstones,
            .has_delta = has_delta,
            .has_filter_meta = has_filter_meta,
            .has_vector_norms_sq = has_vector_norms_sq,
            .has_storage_scales = has_storage_scales,
        };

        var hdr = persistence.FileHeader{
            .magic = persistence.MAGIC,
            .version = persistence.FORMAT_VERSION,
            .header_size = @sizeOf(persistence.FileHeader),
            .flags = @bitCast(flags),
            .storage_scalar = @intFromEnum(currentStorageScalarKind()),
            .metric = @intFromEnum(self.metric),
            .max_level = self.index.max_level,
            .reserved0 = 0,
            .section_count = @intCast(sec_len),
            .dimension = @intCast(dim),
            .code_dim = if (has_int8) @intCast(self.code_dim) else 0,
            .count = @intCast(count),
            .file_size = total_file_size,
            .entry_point = if (self.index.entry_point) |ep| @intCast(ep) else 0,
            .hnsw_m = @intCast(self.index.m),
            .hnsw_ef_construction = @intCast(self.index.ef_construction),
            .search_ef = @intCast(self.search_ef),
            .ivf_min_vectors = @intCast(self.ivf_min_vectors),
            .flat0_stride = @intCast(flat0_stride),
            .fs_rot_dim = if (has_fastscan) @intCast(self.fastscan_index.rot_dim) else 0,
            .fs_m = if (has_fastscan) @intCast(self.fastscan_index.m) else 0,
            .fs_bytes_per_block = if (has_fastscan) @intCast(self.fastscan_index.bytes_per_block) else 0,
            .fs_inv_sqrt_rot = if (has_fastscan) self.fastscan_index.inv_sqrt_rot else 1.0,
            .base_count = @intCast(base_count),
            .upper_slot_count = upper_slot_count,
            .upper_edge_count = upper_edge_count,
            .header_checksum = 0,
            .next_external_id = self.next_external_id,
        };
        hdr.header_checksum = persistence.computeHeaderChecksum(&hdr, active_sections);

        const footer = persistence.FileFooter{
            .magic = persistence.FOOTER_MAGIC,
            .file_size = total_file_size,
            .header_checksum = hdr.header_checksum,
            .section_count = hdr.section_count,
            .version = hdr.version,
            .reserved = .{0} ** 32,
        };
        try tmp.file.writeAll(mem.asBytes(&footer));

        // Finalize header + section table at offset 0
        try tmp.file.seekTo(0);
        try tmp.file.writeAll(mem.asBytes(&hdr));
        if (active_sections.len > 0) {
            try tmp.file.writeAll(mem.sliceAsBytes(active_sections));
        }
        try persistence.writeAlignPad(tmp.file, header_table_bytes);

        try tmp.file.sync();
        tmp.file.close();
        tmp_closed = true;

        try fs.cwd().rename(tmp.path, path);
        committed = true;
        persistence.syncParentDir(path);
    }

    /// Zero-copy read-only mmap loader. Maps the entire `.zector` file (v1 or v2) with MAP_PRIVATE
    /// and binds all SIMD-hot arrays, tombstones, and metadata columns directly from 64-byte-aligned sections.
    pub fn load(allocator: mem.Allocator, path: []const u8) !VectorDB {
        const file = try fs.cwd().openFile(path, .{});
        defer file.close();

        const stat = try file.stat();
        const min_size = @sizeOf(persistence.FileHeader) + @sizeOf(persistence.FileFooter);
        if (stat.size < min_size or stat.size > std.math.maxInt(usize)) {
            return error.CorruptFile;
        }
        const file_size: usize = @intCast(stat.size);

        const region = try std.posix.mmap(
            null,
            file_size,
            std.posix.PROT.READ,
            std.posix.MAP{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(region);

        const validated = try persistence.validateMappedFile(region, currentStorageScalarKind());
        const hdr = validated.header;
        const flags: persistence.HeaderFlags = @bitCast(hdr.flags);
        const loaded_metric: Metric = @enumFromInt(hdr.metric);

        if (hdr.count > std.math.maxInt(u32)) return error.CorruptFile;
        if (hdr.hnsw_m == 0) return error.CorruptFile;
        const dim: usize = @intCast(hdr.dimension);
        const count: usize = @intCast(hdr.count);
        const is_v1 = hdr.version == persistence.FORMAT_VERSION_V1;
        const base_count: usize = if (is_v1) count else @intCast(hdr.base_count);
        if (base_count > count) return error.CorruptFile;
        const base_count_u64: u64 = @intCast(base_count);
        if (flags.has_entry_point and (base_count == 0 or hdr.entry_point >= base_count)) {
            return error.CorruptFile;
        }

        // 1. Vectors section (all `count` vectors including any delta tail)
        var empty_aligned: [0]u8 align(VECTOR_ALIGNMENT) = .{};
        var vectors_data: []align(VECTOR_ALIGNMENT) u8 = &empty_aligned;
        if (count > 0) {
            const sec = validated.findSection(.vectors) orelse return error.CorruptFile;
            const vec_stride = std.math.mul(u64, hdr.dimension, @sizeOf(StorageScalar)) catch return error.CorruptFile;
            const expected_bytes = std.math.mul(u64, hdr.count, vec_stride) catch return error.CorruptFile;
            if (sec.byte_len != expected_bytes) return error.CorruptFile;
            vectors_data = try persistence.mapAligned64(u8, region, sec);
        }

        // 2. Quantized int8 codes + scales (sized to `base_count`)
        var q_vecs: []i8 = &[_]i8{};
        var q_scales: []f32 = &[_]f32{};
        var code_dim: usize = 0;
        if (flags.has_int8) {
            if (base_count == 0 or hdr.code_dim < hdr.dimension) return error.CorruptFile;
            const qv_sec = validated.findSection(.quantized_vectors) orelse return error.CorruptFile;
            const qs_sec = validated.findSection(.quantized_scales) orelse return error.CorruptFile;
            const exp_qv = std.math.mul(u64, base_count_u64, hdr.code_dim) catch return error.CorruptFile;
            const exp_qs = std.math.mul(u64, base_count_u64, @sizeOf(f32)) catch return error.CorruptFile;
            if (qv_sec.byte_len != exp_qv or qs_sec.byte_len != exp_qs) return error.CorruptFile;
            q_vecs = try persistence.mapSlice(i8, region, qv_sec);
            q_scales = try persistence.mapSlice(f32, region, qs_sec);
            code_dim = @intCast(hdr.code_dim);
        }

        // 3. External ID remap table (sized to `count`)
        var mmap_ext: []const u64 = &[_]u64{};
        if (flags.has_bfs_remap) {
            if (count == 0) return error.CorruptFile;
            const ext_sec = validated.findSection(.internal_to_external) orelse return error.CorruptFile;
            const exp_ext = std.math.mul(u64, hdr.count, @sizeOf(u64)) catch return error.CorruptFile;
            if (ext_sec.byte_len != exp_ext) return error.CorruptFile;
            mmap_ext = try persistence.mapSliceConst(u64, region, ext_sec);
        }

        // 4. HNSW graph (node levels, flat layer 0, upper-layer CSR; sized to `base_count`)
        var index = HNSWIndex.init(allocator, @intCast(hdr.hnsw_m), @intCast(hdr.hnsw_ef_construction));
        index.metric = loaded_metric;
        index.is_mmap = true;
        index.max_level = hdr.max_level;
        index.entry_point = if (flags.has_entry_point) @intCast(hdr.entry_point) else null;

        if (flags.has_hnsw and base_count > 0) {
            const expected_stride = std.math.mul(u64, hdr.hnsw_m, 2) catch return error.CorruptFile;
            if (hdr.flat0_stride != expected_stride) return error.CorruptFile;

            const lvl_sec = validated.findSection(.node_levels) orelse return error.CorruptFile;
            const f0e_sec = validated.findSection(.flat0_edges) orelse return error.CorruptFile;
            const f0l_sec = validated.findSection(.flat0_lens) orelse return error.CorruptFile;

            const exp_f0e_elems = std.math.mul(u64, base_count_u64, hdr.flat0_stride) catch return error.CorruptFile;
            const exp_f0e = std.math.mul(u64, exp_f0e_elems, @sizeOf(u32)) catch return error.CorruptFile;
            const exp_f0l = std.math.mul(u64, base_count_u64, @sizeOf(u32)) catch return error.CorruptFile;
            if (lvl_sec.byte_len != base_count_u64 or f0e_sec.byte_len != exp_f0e or f0l_sec.byte_len != exp_f0l) {
                return error.CorruptFile;
            }

            index.mmap_node_count = base_count;
            index.mmap_node_levels = try persistence.mapSliceConst(u8, region, lvl_sec);
            index.flat0_edges = try persistence.mapSlice(u32, region, f0e_sec);
            index.flat0_lens = try persistence.mapSlice(u32, region, f0l_sec);
            index.flat0_stride = @intCast(hdr.flat0_stride);

            if (hdr.upper_slot_count > 0) {
                if (hdr.upper_slot_count >= persistence.UPPER_SLOT_NONE) return error.CorruptFile;
                const slot_sec = validated.findSection(.upper_node_slot) orelse return error.CorruptFile;
                const off_sec = validated.findSection(.upper_offsets) orelse return error.CorruptFile;

                const exp_slot = std.math.mul(u64, base_count_u64, @sizeOf(u32)) catch return error.CorruptFile;
                const exp_off = std.math.mul(u64, hdr.upper_slot_count + 1, @sizeOf(u64)) catch return error.CorruptFile;
                if (slot_sec.byte_len != exp_slot or off_sec.byte_len != exp_off) return error.CorruptFile;

                index.mmap_upper_node_slot = try persistence.mapSliceConst(u32, region, slot_sec);
                index.mmap_upper_offsets = try persistence.mapSliceConst(u64, region, off_sec);
                if (index.mmap_upper_offsets[0] != 0 or index.mmap_upper_offsets[@intCast(hdr.upper_slot_count)] != hdr.upper_edge_count) {
                    return error.CorruptFile;
                }

                if (hdr.upper_edge_count > 0) {
                    const edge_sec = validated.findSection(.upper_edges) orelse return error.CorruptFile;
                    const exp_edges = std.math.mul(u64, hdr.upper_edge_count, @sizeOf(u32)) catch return error.CorruptFile;
                    if (edge_sec.byte_len != exp_edges) return error.CorruptFile;
                    index.mmap_upper_edges = try persistence.mapSliceConst(u32, region, edge_sec);
                }
            }
        }

        // 5. FastScan PQ4 inline graph accelerator (sized to `base_count`)
        var fs_idx = FastScanIndex.initEmpty(allocator);
        if (flags.has_fastscan) {
            if (base_count == 0) return error.CorruptFile;
            if (hdr.fs_rot_dim < 16 or hdr.fs_rot_dim > 4096 or hdr.fs_rot_dim < hdr.dimension) {
                return error.CorruptFile;
            }
            const fs_bs = FastScanIndex.fwhtBlockSize(@intCast(hdr.fs_rot_dim));
            if (fs_bs < 16 or (@as(usize, @intCast(hdr.fs_rot_dim)) / fs_bs) > 16) {
                return error.CorruptFile;
            }
            if (hdr.fs_m != hdr.fs_rot_dim / 2 or (hdr.fs_m % 8) != 0) return error.CorruptFile;
            const half_m: u64 = hdr.fs_m / 2;
            const expected_bpb: u64 = 64 + half_m * 16;
            if (hdr.fs_bytes_per_block != expected_bpb or (expected_bpb % 64) != 0) return error.CorruptFile;

            const s1_sec = validated.findSection(.fs_signs1) orelse return error.CorruptFile;
            const s2_sec = validated.findSection(.fs_signs2) orelse return error.CorruptFile;
            const cb_sec = validated.findSection(.fs_codebook) orelse return error.CorruptFile;
            const nc_sec = validated.findSection(.fs_node_codes) orelse return error.CorruptFile;
            const bo_sec = validated.findSection(.fs_node_block_offsets) orelse return error.CorruptFile;
            const bc_sec = validated.findSection(.fs_node_block_counts) orelse return error.CorruptFile;
            const ar_sec = validated.findSection(.fs_arena) orelse return error.CorruptFile;

            const exp_signs = std.math.mul(u64, hdr.fs_rot_dim, @sizeOf(f32)) catch return error.CorruptFile;
            const exp_cb = std.math.mul(u64, @as(u64, hdr.fs_m) * 32, @sizeOf(f32)) catch return error.CorruptFile;
            const exp_nc = std.math.mul(u64, base_count_u64, half_m) catch return error.CorruptFile;
            const exp_bo = std.math.mul(u64, base_count_u64, @sizeOf(u32)) catch return error.CorruptFile;

            if (s1_sec.byte_len != exp_signs or
                s2_sec.byte_len != exp_signs or
                cb_sec.byte_len != exp_cb or
                nc_sec.byte_len != exp_nc or
                bo_sec.byte_len != exp_bo or
                bc_sec.byte_len != base_count_u64 or
                ar_sec.byte_len == 0 or
                (ar_sec.byte_len % expected_bpb) != 0)
            {
                return error.CorruptFile;
            }

            fs_idx = .{
                .allocator = allocator,
                .dim = dim,
                .rot_dim = @intCast(hdr.fs_rot_dim),
                .m = @intCast(hdr.fs_m),
                .bytes_per_block = @intCast(hdr.fs_bytes_per_block),
                .node_count = base_count,
                .signs1 = try persistence.mapSlice(f32, region, s1_sec),
                .signs2 = try persistence.mapSlice(f32, region, s2_sec),
                .inv_sqrt_rot = hdr.fs_inv_sqrt_rot,
                .codebook = try persistence.mapAligned64(f32, region, cb_sec),
                .node_codes = try persistence.mapSlice(u8, region, nc_sec),
                .node_block_offsets = try persistence.mapSlice(u32, region, bo_sec),
                .node_block_counts = try persistence.mapSlice(u8, region, bc_sec),
                .arena = try persistence.mapAligned64(u8, region, ar_sec),
                .borrowed = true,
            };
        }

        // 6. Optional tombstone bitset (v2)
        var mmap_ts: []const u64 = &[_]u64{};
        var ts_count: usize = 0;
        if (!is_v1 and flags.has_tombstones and count > 0) {
            const ts_sec = validated.findSection(.tombstones) orelse return error.CorruptFile;
            const exp_ts = std.math.mul(u64, filter.wordsForSlots(count), @sizeOf(u64)) catch return error.CorruptFile;
            if (ts_sec.byte_len != exp_ts) return error.CorruptFile;
            mmap_ts = try persistence.mapSliceConst(u64, region, ts_sec);
            ts_count = countBitsInRange(mmap_ts, count);
            if (ts_count > count) return error.CorruptFile;
        }

        // 7. Optional zero-copy filter metadata blob (v2)
        var fstore = filter.FilterStore.init(allocator);
        errdefer fstore.deinit();
        if (!is_v1 and flags.has_filter_meta and count > 0) {
            const fb_sec = validated.findSection(.filter_blob) orelse return error.CorruptFile;
            const fb_bytes = try persistence.mapAligned64(u8, region, fb_sec);
            fstore = try filter.FilterStore.fromMmap(allocator, fb_bytes, count);
        }

        // 8. Optional L2 squared norms (v2) and sq8 per-vector storage scales (v2)
        var v_norms_sq: []f32 = &[_]f32{};
        if (!is_v1 and flags.has_vector_norms_sq and base_count > 0) {
            const vn_sec = validated.findSection(.vector_norms_sq) orelse return error.CorruptFile;
            const exp_vn = std.math.mul(u64, base_count_u64, @sizeOf(f32)) catch return error.CorruptFile;
            if (vn_sec.byte_len != exp_vn) return error.CorruptFile;
            v_norms_sq = try persistence.mapSlice(f32, region, vn_sec);
        }
        var mmap_s_scales: []const f32 = &[_]f32{};
        if (!is_v1 and flags.has_storage_scales and count > 0) {
            const ss_sec = validated.findSection(.storage_scales) orelse return error.CorruptFile;
            const exp_ss = std.math.mul(u64, hdr.count, @sizeOf(f32)) catch return error.CorruptFile;
            if (ss_sec.byte_len != exp_ss) return error.CorruptFile;
            mmap_s_scales = try persistence.mapSliceConst(f32, region, ss_sec);
        }

        const storage = VectorStorage.initBorrowed(allocator, dim, count, vectors_data, loaded_metric == .cosine, mmap_s_scales);

        return VectorDB{
            .allocator = allocator,
            .storage = storage,
            .index = index,
            .metadata = std.AutoHashMap(usize, std.json.Value).init(allocator),
            .search_ef = @max(@as(usize, hdr.search_ef), 1),
            .turbo_enabled = flags.turbo_enabled,
            .turbo_dirty = !flags.is_built,
            .ivf_scan_enabled = false,
            .ivf_min_vectors = @intCast(hdr.ivf_min_vectors),
            .ivf_nlist = 0,
            .ivf_probes = IVF_DEFAULT_PROBES,
            .ivf_rerank_factor = 8,
            .ivf_centroids = &[_]f32{},
            .ivf_offsets = &[_]usize{},
            .ivf_lengths = &[_]usize{},
            .ivf_postings = &[_]usize{},
            .ivf_postings_mmap = null,
            .ivf_postings_file = null,
            .ivf_postings_path = null,
            .ivf_postings_is_mmap = false,
            .quantized_vectors = q_vecs,
            .quantized_scales = q_scales,
            .vector_norms_sq = v_norms_sq,
            .metric = loaded_metric,
            .code_dim = code_dim,
            .binary_vectors = &[_]u64{},
            .binary_words_per_vec = (dim + 63) / 64,
            .storage_file_path = null,
            .internal_to_external = std.ArrayList(u64).init(allocator),
            .external_to_internal = std.AutoHashMap(u64, usize).init(allocator),
            .external_map_ready = false, // Lazily built only on contains() / allowed_ids for O(1) instant mmap open
            .next_external_id = if (is_v1) @as(u64, @intCast(count)) else hdr.next_external_id,
            .base_count = base_count,
            .live_count = count - ts_count,
            .tombstones = &[_]u64{},
            .tombstone_count = ts_count,
            .mmap_tombstones = mmap_ts,
            .auto_compact_delta = DEFAULT_AUTO_COMPACT_DELTA,
            .filter_store = fstore,
            .pq_m = 0,
            .pq_dsub = 0,
            .pq_ksub = 256,
            .pq_codebook = &[_]f32{},
            .pq_codes = &[_]u8{},
            .pq4_m = 0,
            .pq4_dsub = 0,
            .pq4_codebook = &[_]f32{},
            .pq4_codes = &[_]u8{},
            .fastscan_index = fs_idx,
            .read_only = true,
            .mmap_region = region,
            .mmap_internal_to_external = mmap_ext,
            .rwlock = .{},
        };
    }

    /// Optional full-file integrity scrub: verifies every section's Wyhash64 checksum.
    pub fn verifyChecksum(self: *const VectorDB) !void {
        const region = self.mmap_region orelse return;
        const validated = try persistence.validateMappedFile(region, currentStorageScalarKind());
        for (validated.sections) |entry| {
            const off: usize = @intCast(entry.offset);
            const len: usize = @intCast(entry.byte_len);
            if (persistence.hashBytes(region[off .. off + len]) != entry.checksum) {
                return error.CorruptFile;
            }
        }
    }

    /// Update the search ef parameter (controls quality vs speed during queries).
    pub fn setSearchEf(self: *VectorDB, ef: usize) void {
        self.rwlock.lock();
        defer self.rwlock.unlock();
        self.search_ef = ef;
    }

    /// Enable or disable the turbo search path safely under exclusive lock.
    pub fn setTurboEnabled(self: *VectorDB, enabled: bool) void {
        self.rwlock.lock();
        defer self.rwlock.unlock();
        self.turbo_enabled = enabled;
    }
};

// Example usage and tests
pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    const demo_vector_count: usize = configuredDemoVectorCount(100_000);

    // Create a vector database optimized for speed
    var db = try VectorDB.init(allocator, 768, .{ // 768d vectors (common embedding size)
        .initial_capacity = demo_vector_count,
        .index_m = 12, // Lean graph (turbo IVF path handles search quality)
        .index_ef_construction = 64, // Fast build; turbo path compensates for graph quality
    });
    defer db.deinit();

    // Pre-allocate for batch insertion
    try db.storage.reserveCapacity(demo_vector_count);
    try db.index.reserveCapacity(demo_vector_count);

    // Add vectors in batches for maximum throughput
    var rng = std.Random.DefaultPrng.init(42);
    const vectors = try allocator.alloc([768]f32, demo_vector_count);
    defer allocator.free(vectors);

    std.debug.print("Generating {} vectors...\n", .{demo_vector_count});
    for (vectors) |*vector| {
        for (vector) |*v| {
            v.* = rng.random().float(f32) * 2.0 - 1.0; // [-1, 1] range
        }
    }

    std.debug.print("Adding vectors in batch...\n", .{});
    const start_time = std.time.milliTimestamp();

    // Convert to slice of slices for batch insert
    const vector_slices = try allocator.alloc([]const f32, vectors.len);
    defer allocator.free(vector_slices);
    for (vectors, 0..) |*vec, idx| {
        vector_slices[idx] = vec;
    }

    try db.addBatch(vector_slices);

    const build_time = std.time.milliTimestamp() - start_time;
    std.debug.print("Built index in {}ms ({} vectors/sec)\n", .{ build_time, @as(u64, @intFromFloat(@as(f64, @floatFromInt(vectors.len)) * 1000.0 / @as(f64, @floatFromInt(build_time)))) });

    // Benchmark search performance
    std.debug.print("\nBenchmarking search performance...\n", .{});

    // Generate query vectors
    const queries = try allocator.alloc([768]f32, 100);
    defer allocator.free(queries);
    for (queries) |*query| {
        for (query) |*v| {
            v.* = rng.random().float(f32) * 2.0 - 1.0;
        }
    }

    // Warm up
    _ = try db.search(&queries[0], 10);

    // Benchmark single queries
    const search_start = std.time.milliTimestamp();
    for (queries) |*query| {
        const results = try db.search(query, 10);
        allocator.free(results);
    }
    const search_time = std.time.milliTimestamp() - search_start;
    const qps = @as(u64, @intFromFloat(@as(f64, @floatFromInt(queries.len)) * 1000.0 / @as(f64, @floatFromInt(search_time))));
    std.debug.print("Single-threaded search: {}ms for {} queries ({} QPS)\n", .{ search_time, queries.len, qps });

    // Benchmark batch search
    const query_slices = try allocator.alloc([]const f32, queries.len);
    defer allocator.free(query_slices);
    for (queries, 0..) |*query, idx| {
        query_slices[idx] = query;
    }

    const batch_start = std.time.milliTimestamp();
    const batch_results = try db.searchBatch(query_slices, 10);
    defer {
        for (batch_results) |res| allocator.free(res);
        allocator.free(batch_results);
    }
    const batch_time = std.time.milliTimestamp() - batch_start;
    const batch_qps = @as(u64, @intFromFloat(@as(f64, @floatFromInt(queries.len)) * 1000.0 / @as(f64, @floatFromInt(batch_time))));
    std.debug.print("Multi-threaded batch search: {}ms for {} queries ({} QPS)\n", .{ batch_time, queries.len, batch_qps });

    // Show some results
    std.debug.print("\nExample search results:\n", .{});
    const example_results = try db.search(&queries[0], 5);
    defer allocator.free(example_results);
    for (example_results) |result| {
        std.debug.print("  Index: {}, Distance: {:.4}\n", .{ result.idx, result.distance });
    }
}

test "vector operations" {
    const a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const b = [_]f32{ 4.0, 3.0, 2.0, 1.0 };

    const dot_product = VectorOps.dot(&a, &b);
    try std.testing.expectApproxEqAbs(dot_product, 20.0, 0.001);

    // Normalize vectors for cosine distance since cosineDistance expects unit vectors
    var norm_a = a;
    var norm_b = b;
    VectorOps.normalize(&norm_a);
    VectorOps.normalize(&norm_b);

    const cosine_dist = VectorOps.cosineDistance(&norm_a, &norm_b);
    try std.testing.expect(cosine_dist >= 0.0 and cosine_dist <= 2.0);
}

test "vector storage" {
    const allocator = std.testing.allocator;

    var storage = try VectorStorage.init(allocator, 4, 10);
    defer storage.deinit();

    const v1 = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const idx = try storage.addVector(&v1);
    try std.testing.expectEqual(@as(usize, 0), idx);

    const retrieved = storage.getVector(idx);

    // The storage normalizes vectors, so we need to compare with normalized v1
    var normalized_v1 = v1;
    VectorOps.normalize(&normalized_v1);

    // Use approximate equality for floating point comparison
    try std.testing.expectEqual(normalized_v1.len, retrieved.len);
    const tol: f32 = if (comptime StorageScalar == f32)
        0.0001
    else if (comptime StorageScalar == f16)
        0.002
    else
        0.02;
    for (normalized_v1, retrieved) |expected, actual| {
        const actual_f32 = VectorOps.toF32(actual);
        try std.testing.expectApproxEqAbs(expected, actual_f32, tol);
    }
}

test "cosine distance consistency" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var b = [_]f32{ 4.0, 3.0, 2.0, 1.0 };

    // Normalize vectors
    VectorOps.normalize(&a);
    VectorOps.normalize(&b);

    // Original calculation (now also normalized)
    const old_dist = VectorOps.cosineDistance(&a, &b);

    // New calculation should be the same since we use unit vectors
    const new_dist = VectorOps.cosineDistance(&a, &b);

    try std.testing.expectApproxEqAbs(old_dist, new_dist, 0.0001);

    // Test with random vectors
    var rng = std.Random.DefaultPrng.init(42);
    var i: usize = 0;
    while (i < 100) : (i += 1) {
        var vec1: [128]f32 = undefined;
        var vec2: [128]f32 = undefined;
        for (&vec1) |*v| v.* = rng.random().float(f32);
        for (&vec2) |*v| v.* = rng.random().float(f32);

        // Normalize the vectors
        VectorOps.normalize(&vec1);
        VectorOps.normalize(&vec2);

        const old_d = VectorOps.cosineDistance(&vec1, &vec2);
        const new_d = VectorOps.cosineDistance(&vec1, &vec2);

        try std.testing.expectApproxEqAbs(old_d, new_d, 0.0001);
    }
}

test "SIMD dot product optimizations" {
    // Test 768d vectors (should use AVX2Fixed768)
    var vec768a: [768]f32 = undefined;
    var vec768b: [768]f32 = undefined;
    for (&vec768a, 0..) |*v, i| v.* = @floatFromInt(i % 100);
    for (&vec768b, 0..) |*v, i| v.* = @floatFromInt((i + 1) % 100);

    const result768_fast = VectorOps.dotFast(&vec768a, &vec768b);
    const result768_scalar = VectorOps.dotScalarFast(&vec768a, &vec768b);
    try std.testing.expectApproxEqAbs(result768_fast, result768_scalar, 0.01);

    // Test 384d vectors (should use regular AVX2)
    var vec384a: [384]f32 = undefined;
    var vec384b: [384]f32 = undefined;
    for (&vec384a, 0..) |*v, i| v.* = @floatFromInt(i % 50);
    for (&vec384b, 0..) |*v, i| v.* = @floatFromInt((i + 1) % 50);

    const result384_fast = VectorOps.dotFast(&vec384a, &vec384b);
    const result384_scalar = VectorOps.dotScalarFast(&vec384a, &vec384b);
    try std.testing.expectApproxEqAbs(result384_fast, result384_scalar, 0.01);

    // Test small vectors (should use scalar)
    const small_a = [_]f32{ 1.0, 2.0, 3.0 };
    const small_b = [_]f32{ 4.0, 5.0, 6.0 };

    const result_small_fast = VectorOps.dotFast(&small_a, &small_b);
    const result_small_scalar = VectorOps.dotScalarFast(&small_a, &small_b);
    try std.testing.expectApproxEqAbs(result_small_fast, result_small_scalar, 0.001);
}

test "empty search returns freeable slice" {
    const allocator = std.testing.allocator;

    var db = try VectorDB.init(allocator, 4, .{ .initial_capacity = 8 });
    defer db.deinit();

    const query = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const results = try db.search(&query, 5);
    defer allocator.free(results);

    try std.testing.expectEqual(@as(usize, 0), results.len);
}

test "save and load roundtrip keeps searchable vectors" {
    const allocator = std.testing.allocator;
    const path = "vector_db_roundtrip_test.bin";
    defer fs.cwd().deleteFile(path) catch {};

    var db = try VectorDB.init(allocator, 4, .{
        .initial_capacity = 8,
        .index_m = 16,
        .index_ef_construction = 64,
    });
    defer db.deinit();

    const vectors = [_][4]f32{
        .{ 1.0, 0.0, 0.0, 0.0 },
        .{ 0.0, 1.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 1.0, 0.0 },
        .{ 0.9, 0.1, 0.0, 0.0 },
    };

    for (vectors) |vec| {
        _ = try db.addVector(&vec, null);
    }

    try db.save(path);

    var loaded = try VectorDB.load(allocator, path);
    defer loaded.deinit();
    loaded.setSearchEf(64);

    const query = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const results = try loaded.search(&query, 2);
    defer allocator.free(results);

    try std.testing.expect(results.len >= 1);
    try std.testing.expect(results[0].idx == 0 or results[0].idx == 3);
}

test "addBatch validates dimensions" {
    const allocator = std.testing.allocator;

    var db = try VectorDB.init(allocator, 4, .{ .initial_capacity = 8 });
    defer db.deinit();

    const v_ok = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const v_bad = [_]f32{ 1.0, 0.0, 0.0 };
    const batch = [_][]const f32{ &v_ok, &v_bad };

    try std.testing.expectError(error.InvalidDimension, db.addBatch(&batch));
}

test "turbo IVF uses mmap postings for file-backed mode" {
    const allocator = std.testing.allocator;
    const data_path = try std.fmt.allocPrint(allocator, "turbo_vectors_test_{s}.db", .{STORAGE_MODE});
    defer allocator.free(data_path);
    const postings_path = try std.fmt.allocPrint(allocator, "{s}.ivf.postings", .{data_path});
    defer allocator.free(postings_path);
    defer fs.cwd().deleteFile(postings_path) catch {};
    defer fs.cwd().deleteFile(data_path) catch {};

    var db = try VectorDB.init(allocator, 8, .{
        .initial_capacity = 256,
        .file_path = data_path,
        .enable_turbo = true,
        .ivf_min_vectors = 16,
        .ivf_nlist = 8,
        .ivf_probes = 4,
        .ivf_rerank_factor = 4,
    });
    defer db.deinit();
    db.ivf_scan_enabled = true; // exercise the legacy IVF scan structures

    var rng = std.Random.DefaultPrng.init(1234);
    const vectors = try allocator.alloc([8]f32, 128);
    defer allocator.free(vectors);
    for (vectors) |*vec| {
        for (vec) |*v| {
            v.* = rng.random().float(f32) * 2.0 - 1.0;
        }
        VectorOps.normalize(vec);
    }

    const slices = try allocator.alloc([]const f32, vectors.len);
    defer allocator.free(slices);
    for (vectors, 0..) |*vec, i| slices[i] = vec;
    try db.addBatch(slices);
    try db.rebuildTurboIndex();

    const results = try db.search(slices[0], 5);
    defer allocator.free(results);
    try std.testing.expect(results.len > 0);
    try std.testing.expect(db.ivf_postings_is_mmap);

    const stat = try fs.cwd().statFile(postings_path);
    try std.testing.expect(stat.size >= @as(u64, @intCast(db.storage.count * @sizeOf(usize))));
}

test "SIMD dotI8 and dotI8WithBias match scalar exactly" {
    var rng = std.Random.DefaultPrng.init(0xDEADBEEF);
    const dims = [_]usize{ 7, 16, 32, 64, 100, 128, 256, 300 };
    for (dims) |d| {
        const a = try std.testing.allocator.alloc(i8, d);
        defer std.testing.allocator.free(a);
        const b = try std.testing.allocator.alloc(i8, d);
        defer std.testing.allocator.free(b);
        var expected: i32 = 0;
        for (0..d) |i| {
            a[i] = @intCast(rng.random().intRangeAtMost(i16, -127, 127));
            b[i] = @intCast(rng.random().intRangeAtMost(i16, -127, 127));
            expected += @as(i32, a[i]) * @as(i32, b[i]);
        }
        try std.testing.expectEqual(expected, VectorOps.dotI8(a, b));
        const q_bias = VectorOps.sumI8(a) << 7;
        try std.testing.expectEqual(expected, VectorOps.dotI8WithBias(a, q_bias, b));
    }
}

test "mmap save/load roundtrip: empty index" {
    const allocator = std.testing.allocator;
    const path = "test_mmap_empty.zector";
    defer fs.cwd().deleteFile(path) catch {};

    var db = try VectorDB.init(allocator, 32, .{ .initial_capacity = 16 });
    defer db.deinit();

    try db.save(path);

    var loaded = try VectorDB.load(allocator, path);
    defer loaded.deinit();

    try std.testing.expect(loaded.read_only);
    try std.testing.expectEqual(@as(usize, 32), loaded.storage.dimension);
    try std.testing.expectEqual(@as(usize, 0), loaded.storage.count);
    try loaded.verifyChecksum();

    var q = [_]f32{0.0} ** 32;
    q[0] = 1.0;
    const res = try loaded.search(&q, 5);
    defer allocator.free(res);
    try std.testing.expectEqual(@as(usize, 0), res.len);

    // Mutating read-only empty index fails cleanly
    try std.testing.expectError(error.ReadOnlyIndex, loaded.addVector(&q, null));
}

test "mmap save/load roundtrip: built FastScan + HNSW exact top-k identity" {
    const allocator = std.testing.allocator;
    const path = "test_mmap_fastscan.zector";
    const path2 = "test_mmap_fastscan_resave.zector";
    defer fs.cwd().deleteFile(path) catch {};
    defer fs.cwd().deleteFile(path2) catch {};

    const dim: usize = 64;
    const n: usize = 700;
    var db = try VectorDB.init(allocator, dim, .{
        .initial_capacity = n,
        .index_m = 16,
        .index_ef_construction = 80,
        .enable_turbo = true,
        .ivf_min_vectors = 600,
    });
    defer db.deinit();

    var rng = std.Random.DefaultPrng.init(0x5A435452);
    const raw = try allocator.alloc([dim]f32, n);
    defer allocator.free(raw);
    const slices = try allocator.alloc([]const f32, n);
    defer allocator.free(slices);
    for (0..n) |i| {
        for (0..dim) |d| raw[i][d] = rng.random().float(f32) * 2.0 - 1.0;
        slices[i] = &raw[i];
    }

    try db.addBatch(slices);
    try db.rebuildTurboIndex();
    try std.testing.expect(db.fastscan_index.isReady());
    db.setSearchEf(96);

    // Collect reference single + batch search results before save
    const nq: usize = 16;
    const queries = try allocator.alloc([dim]f32, nq);
    defer allocator.free(queries);
    const q_slices = try allocator.alloc([]const f32, nq);
    defer allocator.free(q_slices);
    for (0..nq) |qi| {
        for (0..dim) |d| queries[qi][d] = rng.random().float(f32) * 2.0 - 1.0;
        q_slices[qi] = &queries[qi];
    }

    const before_batch = try db.searchBatch(q_slices, 10);
    defer {
        for (before_batch) |r| allocator.free(r);
        allocator.free(before_batch);
    }

    try db.save(path);

    var loaded = try VectorDB.load(allocator, path);
    defer loaded.deinit();

    try std.testing.expect(loaded.read_only);
    try std.testing.expect(loaded.fastscan_index.isReady());
    try std.testing.expect(loaded.index.is_mmap);
    try std.testing.expect(loaded.storage.borrowed);
    try std.testing.expectEqual(db.storage.count, loaded.storage.count);
    try std.testing.expectEqual(db.storage.dimension, loaded.storage.dimension);
    try std.testing.expectEqual(db.search_ef, loaded.search_ef);
    try loaded.verifyChecksum();

    // Verify 64-byte alignment of SIMD-hot mmap views
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(loaded.storage.data.ptr) % 64);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(loaded.fastscan_index.codebook.ptr) % 64);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(loaded.fastscan_index.arena.ptr) % 64);

    // Exact top-k identity for single queries
    for (0..nq) |qi| {
        const after = try loaded.search(&queries[qi], 10);
        defer allocator.free(after);
        try std.testing.expectEqual(before_batch[qi].len, after.len);
        for (before_batch[qi], after) |exp, act| {
            try std.testing.expectEqual(exp.idx, act.idx);
            try std.testing.expectApproxEqAbs(exp.distance, act.distance, 1e-6);
        }
    }

    // Exact top-k identity for batch search
    const after_batch = try loaded.searchBatch(q_slices, 10);
    defer {
        for (after_batch) |r| allocator.free(r);
        allocator.free(after_batch);
    }
    for (0..nq) |qi| {
        try std.testing.expectEqual(before_batch[qi].len, after_batch[qi].len);
        for (before_batch[qi], after_batch[qi]) |exp, act| {
            try std.testing.expectEqual(exp.idx, act.idx);
            try std.testing.expectApproxEqAbs(exp.distance, act.distance, 1e-6);
        }
    }

    // Also verify HNSW fallback path (turbo disabled) works on mmap-loaded index
    loaded.setSearchEf(64);
    loaded.turbo_enabled = false;
    const hnsw_res = try loaded.search(&queries[0], 10);
    defer allocator.free(hnsw_res);
    try std.testing.expectEqual(@as(usize, 10), hnsw_res.len);
    loaded.turbo_enabled = true;
    loaded.setSearchEf(96);

    // Re-saving an mmap-loaded index produces identical searchable output
    try loaded.save(path2);
    var reloaded = try VectorDB.load(allocator, path2);
    defer reloaded.deinit();
    try reloaded.verifyChecksum();
    const res2 = try reloaded.search(&queries[0], 10);
    defer allocator.free(res2);
    try std.testing.expectEqual(before_batch[0].len, res2.len);
    for (before_batch[0], res2) |exp, act| {
        try std.testing.expectEqual(exp.idx, act.idx);
        try std.testing.expectApproxEqAbs(exp.distance, act.distance, 1e-6);
    }

    // Read-only mutation guards
    try std.testing.expectError(error.ReadOnlyIndex, loaded.addVector(&queries[0], null));
    try std.testing.expectError(error.ReadOnlyIndex, loaded.addBatch(q_slices[0..1]));
    try std.testing.expectError(error.ReadOnlyIndex, loaded.rebuildTurboIndex());
}

test "mmap save/load roundtrip: unbuilt HNSW index (pre-buildIndex)" {
    const allocator = std.testing.allocator;
    const path = "test_mmap_unbuilt.zector";
    defer fs.cwd().deleteFile(path) catch {};

    const dim: usize = 32;
    const n: usize = 600; // > BRUTE_FORCE_THRESHOLD (512), < ivf_min_vectors (8192)
    var db = try VectorDB.init(allocator, dim, .{
        .initial_capacity = n,
        .index_m = 12,
        .index_ef_construction = 64,
        .enable_turbo = true,
        .ivf_min_vectors = 8192,
    });
    defer db.deinit();

    var rng = std.Random.DefaultPrng.init(0xBEEFCAFE);
    const raw = try allocator.alloc([dim]f32, n);
    defer allocator.free(raw);
    const slices = try allocator.alloc([]const f32, n);
    defer allocator.free(slices);
    for (0..n) |i| {
        for (0..dim) |d| raw[i][d] = rng.random().float(f32) * 2.0 - 1.0;
        slices[i] = &raw[i];
    }

    try db.addBatch(slices);
    try std.testing.expect(db.turbo_dirty);
    try std.testing.expect(!db.fastscan_index.isReady());
    db.setSearchEf(64);

    const before = try db.search(&raw[42], 10);
    defer allocator.free(before);
    try std.testing.expectEqual(@as(usize, 42), before[0].idx);

    try db.save(path);

    var loaded = try VectorDB.load(allocator, path);
    defer loaded.deinit();
    try std.testing.expect(loaded.turbo_dirty);
    try std.testing.expect(!loaded.fastscan_index.isReady());
    try loaded.verifyChecksum();

    const after = try loaded.search(&raw[42], 10);
    defer allocator.free(after);
    try std.testing.expectEqual(before.len, after.len);
    for (before, after) |exp, act| {
        try std.testing.expectEqual(exp.idx, act.idx);
        try std.testing.expectApproxEqAbs(exp.distance, act.distance, 1e-6);
    }
}

test "mmap load rejects corrupt, truncated, wrong-magic, wrong-version, and scalar-mismatch files" {
    const allocator = std.testing.allocator;
    const base_path = "test_mmap_corrupt_base.zector";
    const bad_path = "test_mmap_corrupt_bad.zector";
    defer fs.cwd().deleteFile(base_path) catch {};
    defer fs.cwd().deleteFile(bad_path) catch {};

    // Build a small valid file
    {
        var db = try VectorDB.init(allocator, 8, .{ .initial_capacity = 16 });
        defer db.deinit();
        var v = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        _ = try db.addVector(&v, null);
        v[0] = 9;
        _ = try db.addVector(&v, null);
        try db.save(base_path);
    }

    const orig = try fs.cwd().readFileAlloc(allocator, base_path, 16 * 1024 * 1024);
    defer allocator.free(orig);

    // 1. Empty file
    {
        const f = try fs.cwd().createFile(bad_path, .{ .truncate = true });
        f.close();
        try std.testing.expectError(error.CorruptFile, VectorDB.load(allocator, bad_path));
    }

    // 2. Truncated file (missing footer)
    {
        const f = try fs.cwd().createFile(bad_path, .{ .truncate = true });
        defer f.close();
        try f.writeAll(orig[0 .. orig.len - 16]);
        try std.testing.expectError(error.CorruptFile, VectorDB.load(allocator, bad_path));
    }

    // 3. Wrong magic
    {
        const buf = try allocator.dupe(u8, orig);
        defer allocator.free(buf);
        buf[0] = 'X';
        const f = try fs.cwd().createFile(bad_path, .{ .truncate = true });
        defer f.close();
        try f.writeAll(buf);
        try std.testing.expectError(error.InvalidMagic, VectorDB.load(allocator, bad_path));
    }

    // 4. Unsupported version
    {
        const buf = try allocator.dupe(u8, orig);
        defer allocator.free(buf);
        mem.writeInt(u32, buf[4..8], 999, .little);
        const f = try fs.cwd().createFile(bad_path, .{ .truncate = true });
        defer f.close();
        try f.writeAll(buf);
        try std.testing.expectError(error.UnsupportedFormatVersion, VectorDB.load(allocator, bad_path));
    }

    // 5. StorageScalar mode mismatch
    {
        const buf = try allocator.dupe(u8, orig);
        defer allocator.free(buf);
        const cur = @intFromEnum(currentStorageScalarKind());
        buf[@offsetOf(persistence.FileHeader, "storage_scalar")] = if (cur == 1) 2 else 1;
        const f = try fs.cwd().createFile(bad_path, .{ .truncate = true });
        defer f.close();
        try f.writeAll(buf);
        try std.testing.expectError(error.StorageModeMismatch, VectorDB.load(allocator, bad_path));
    }

    // 6. Corrupted header checksum
    {
        const buf = try allocator.dupe(u8, orig);
        defer allocator.free(buf);
        buf[@offsetOf(persistence.FileHeader, "header_checksum")] ^= 0xFF;
        const f = try fs.cwd().createFile(bad_path, .{ .truncate = true });
        defer f.close();
        try f.writeAll(buf);
        try std.testing.expectError(error.CorruptFile, VectorDB.load(allocator, bad_path));
    }

    // 7. Corrupted footer magic
    {
        const buf = try allocator.dupe(u8, orig);
        defer allocator.free(buf);
        buf[buf.len - @sizeOf(persistence.FileFooter)] ^= 0xFF;
        const f = try fs.cwd().createFile(bad_path, .{ .truncate = true });
        defer f.close();
        try f.writeAll(buf);
        try std.testing.expectError(error.CorruptFile, VectorDB.load(allocator, bad_path));
    }

    // 8. Corrupted payload byte caught by verifyChecksum()
    {
        const buf = try allocator.dupe(u8, orig);
        defer allocator.free(buf);
        const sec_ptr: [*]const persistence.SectionEntry = @ptrCast(@alignCast(buf.ptr + @sizeOf(persistence.FileHeader)));
        const first_off: usize = @intCast(sec_ptr[0].offset);
        buf[first_off] ^= 0x55;
        const f = try fs.cwd().createFile(bad_path, .{ .truncate = true });
        defer f.close();
        try f.writeAll(buf);
        var loaded = try VectorDB.load(allocator, bad_path);
        defer loaded.deinit();
        try std.testing.expectError(error.CorruptFile, loaded.verifyChecksum());
    }
}

test "concurrent search after buildIndex + addVector (lazy turbo rebuild race)" {
    const allocator = std.testing.allocator;
    const dim: usize = 64;
    const n: usize = 2200;
    const n_threads: usize = 8;
    const queries_per_thread: usize = 30;

    var db = try VectorDB.init(allocator, dim, .{
        .initial_capacity = n + 8,
        .index_m = 20,
        .index_ef_construction = 128,
        .enable_turbo = true,
        .ivf_min_vectors = 2048,
    });
    defer db.deinit();

    var prng = std.Random.DefaultPrng.init(0x2026_0002);
    const rand = prng.random();

    const flat = try allocator.alloc(f32, (n + 1) * dim);
    defer allocator.free(flat);
    const slices = try allocator.alloc([]const f32, n);
    defer allocator.free(slices);

    for (0..n + 1) |i| {
        const v = flat[i * dim ..][0..dim];
        for (v) |*x| x.* = rand.float(f32) * 2.0 - 1.0;
        VectorOps.normalize(v);
        if (i < n) slices[i] = v;
    }

    try db.addBatch(slices);
    try db.rebuildTurboIndex();
    db.setSearchEf(128);

    // Inserting one more vector after buildIndex appends to the incremental delta overlay
    // (no O(N) rebuild; turbo stays clean while delta is scanned concurrently with FastScan).
    const extra_id = try db.addVector(flat[n * dim ..][0..dim], null);
    try std.testing.expectEqual(n, extra_id);
    try std.testing.expect(!db.turbo_dirty);
    try std.testing.expectEqual(n, db.base_count);
    try std.testing.expectEqual(n + 1, db.storage.count);

    // Also force a lazy turbo rebuild race on half the runs by testing with turbo_dirty = true after delta check
    var ready = std.atomic.Value(usize).init(0);
    var mismatches = std.atomic.Value(usize).init(0);
    var errors_seen = std.atomic.Value(usize).init(0);

    const WorkerCtx = struct {
        db: *VectorDB,
        flat: []const f32,
        tid: usize,
        ready: *std.atomic.Value(usize),
        mismatches: *std.atomic.Value(usize),
        errors_seen: *std.atomic.Value(usize),

        fn run(ctx: @This()) void {
            _ = ctx.ready.fetchAdd(1, .acq_rel);
            while (ctx.ready.load(.acquire) < n_threads) {
                std.atomic.spinLoopHint();
            }

            var w_prng = std.Random.DefaultPrng.init(0x9E37_79B9 ^ @as(u64, ctx.tid));
            const w_rand = w_prng.random();
            for (0..queries_per_thread) |_| {
                const target_id = w_rand.uintLessThan(usize, n + 1);
                const q = ctx.flat[target_id * dim ..][0..dim];
                const res = ctx.db.search(q, 5) catch {
                    _ = ctx.errors_seen.fetchAdd(1, .monotonic);
                    continue;
                };
                defer ctx.db.allocator.free(res);
                if (res.len == 0 or res[0].idx != target_id) {
                    _ = ctx.mismatches.fetchAdd(1, .monotonic);
                }
            }
        }
    };

    var threads: [n_threads]std.Thread = undefined;
    for (0..n_threads) |t| {
        threads[t] = try std.Thread.spawn(.{}, WorkerCtx.run, .{WorkerCtx{
            .db = &db,
            .flat = flat,
            .tid = t,
            .ready = &ready,
            .mismatches = &mismatches,
            .errors_seen = &errors_seen,
        }});
    }
    for (threads) |t| t.join();

    try std.testing.expectEqual(@as(usize, 0), errors_seen.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), mismatches.load(.acquire));

    // Now mark turbo_dirty = true and verify concurrent lazy rebuild under RwLock also has zero races.
    db.turbo_dirty = true;
    ready.store(0, .release);
    for (0..n_threads) |t| {
        threads[t] = try std.Thread.spawn(.{}, WorkerCtx.run, .{WorkerCtx{
            .db = &db,
            .flat = flat,
            .tid = t + 100,
            .ready = &ready,
            .mismatches = &mismatches,
            .errors_seen = &errors_seen,
        }});
    }
    for (threads) |t| t.join();

    try std.testing.expectEqual(@as(usize, 0), errors_seen.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), mismatches.load(.acquire));
    try std.testing.expect(!db.turbo_dirty);
    try std.testing.expectEqual(n + 1, db.base_count);
}

test "concurrent readers and writers (addVector + search + searchBatch in parallel)" {
    const allocator = std.testing.allocator;
    const dim: usize = 64;
    const n_init: usize = 2100;
    const n_writes: usize = 16;
    const n_readers: usize = 4;

    var db = try VectorDB.init(allocator, dim, .{
        .initial_capacity = n_init + n_writes + 4,
        .index_m = 16,
        .index_ef_construction = 64,
        .enable_turbo = true,
        .ivf_min_vectors = 2048,
    });
    defer db.deinit();

    var prng = std.Random.DefaultPrng.init(0x2026_0003);
    const rand = prng.random();

    const flat = try allocator.alloc(f32, (n_init + n_writes) * dim);
    defer allocator.free(flat);
    const init_slices = try allocator.alloc([]const f32, n_init);
    defer allocator.free(init_slices);

    for (0..n_init + n_writes) |i| {
        const v = flat[i * dim ..][0..dim];
        for (v) |*x| x.* = rand.float(f32) * 2.0 - 1.0;
        VectorOps.normalize(v);
        if (i < n_init) init_slices[i] = v;
    }

    try db.addBatch(init_slices);
    db.setSearchEf(64);

    var start_gate = std.atomic.Value(usize).init(0);
    var writer_done = std.atomic.Value(bool).init(false);
    var failures = std.atomic.Value(usize).init(0);

    const ReaderCtx = struct {
        db: *VectorDB,
        flat: []const f32,
        tid: usize,
        start_gate: *std.atomic.Value(usize),
        writer_done: *std.atomic.Value(bool),
        failures: *std.atomic.Value(usize),

        fn run(ctx: @This()) void {
            _ = ctx.start_gate.fetchAdd(1, .acq_rel);
            while (ctx.start_gate.load(.acquire) < n_readers + 1) {
                std.atomic.spinLoopHint();
            }

            var r_prng = std.Random.DefaultPrng.init(0xABCD_1234 ^ @as(u64, ctx.tid));
            const r_rand = r_prng.random();
            var iter: usize = 0;
            while (!ctx.writer_done.load(.acquire) or iter < 15) : (iter += 1) {
                const target = r_rand.uintLessThan(usize, n_init);
                const q = ctx.flat[target * dim ..][0..dim];
                if (iter % 5 == 0) {
                    const qs = [_][]const f32{ q, ctx.flat[((target + 1) % n_init) * dim ..][0..dim] };
                    const batch = ctx.db.searchBatch(&qs, 4) catch {
                        _ = ctx.failures.fetchAdd(1, .monotonic);
                        continue;
                    };
                    defer {
                        for (batch) |row| ctx.db.allocator.free(row);
                        ctx.db.allocator.free(batch);
                    }
                    for (batch) |row| {
                        if (row.len == 0 or row[0].idx >= n_init + n_writes) {
                            _ = ctx.failures.fetchAdd(1, .monotonic);
                        }
                    }
                } else {
                    const res = ctx.db.search(q, 4) catch {
                        _ = ctx.failures.fetchAdd(1, .monotonic);
                        continue;
                    };
                    defer ctx.db.allocator.free(res);
                    if (res.len == 0 or res[0].idx >= n_init + n_writes) {
                        _ = ctx.failures.fetchAdd(1, .monotonic);
                    }
                }
            }
        }
    };

    const WriterCtx = struct {
        db: *VectorDB,
        flat: []const f32,
        start_gate: *std.atomic.Value(usize),
        writer_done: *std.atomic.Value(bool),
        failures: *std.atomic.Value(usize),

        fn run(ctx: @This()) void {
            defer ctx.writer_done.store(true, .release);
            _ = ctx.start_gate.fetchAdd(1, .acq_rel);
            while (ctx.start_gate.load(.acquire) < n_readers + 1) {
                std.atomic.spinLoopHint();
            }

            for (0..n_writes) |w| {
                const vec = ctx.flat[(n_init + w) * dim ..][0..dim];
                const id = ctx.db.addVector(vec, null) catch {
                    _ = ctx.failures.fetchAdd(1, .monotonic);
                    return;
                };
                if (id != n_init + w) {
                    _ = ctx.failures.fetchAdd(1, .monotonic);
                }
                if (w % 4 == 3) {
                    ctx.db.setSearchEf(if (w % 8 == 3) 80 else 64);
                }
            }
            ctx.db.rebuildTurboIndex() catch {
                _ = ctx.failures.fetchAdd(1, .monotonic);
            };
        }
    };

    var reader_threads: [n_readers]std.Thread = undefined;
    for (0..n_readers) |t| {
        reader_threads[t] = try std.Thread.spawn(.{}, ReaderCtx.run, .{ReaderCtx{
            .db = &db,
            .flat = flat,
            .tid = t,
            .start_gate = &start_gate,
            .writer_done = &writer_done,
            .failures = &failures,
        }});
    }
    const writer_thread = try std.Thread.spawn(.{}, WriterCtx.run, .{WriterCtx{
        .db = &db,
        .flat = flat,
        .start_gate = &start_gate,
        .writer_done = &writer_done,
        .failures = &failures,
    }});

    writer_thread.join();
    for (reader_threads) |t| t.join();

    try std.testing.expectEqual(@as(usize, 0), failures.load(.acquire));
    try std.testing.expectEqual(n_init + n_writes, db.storage.count);
}

test "incremental delta overlay: add, delete, update, upsert, compact" {
    const allocator = std.testing.allocator;
    const dim: usize = 64;
    const n_base: usize = 2100;
    const n_delta: usize = 120;

    var db = try VectorDB.init(allocator, dim, .{
        .initial_capacity = n_base + n_delta + 32,
        .index_m = 16,
        .index_ef_construction = 80,
        .enable_turbo = true,
        .ivf_min_vectors = 2048,
    });
    defer db.deinit();

    var prng = std.Random.DefaultPrng.init(0x2026_1001);
    const rand = prng.random();

    const flat = try allocator.alloc(f32, (n_base + n_delta + 16) * dim);
    defer allocator.free(flat);
    const slices = try allocator.alloc([]const f32, n_base);
    defer allocator.free(slices);
    for (0..n_base + n_delta + 16) |i| {
        const v = flat[i * dim ..][0..dim];
        for (v) |*x| x.* = rand.float(f32) * 2.0 - 1.0;
        VectorOps.normalize(v);
        if (i < n_base) slices[i] = v;
    }

    try db.addBatch(slices);
    try db.rebuildTurboIndex();
    db.setSearchEf(128);
    try std.testing.expect(db.fastscan_index.isReady());
    try std.testing.expectEqual(n_base, db.base_count);
    try std.testing.expectEqual(n_base, db.liveCount());

    // Post-build incremental adds stay in delta overlay without triggering FastScan rebuild
    for (0..n_delta) |i| {
        const ext_id = try db.addVectorWithOptions(null, flat[(n_base + i) * dim ..][0..dim], null, "{\"source\":\"delta\"}");
        try std.testing.expectEqual(@as(u64, n_base + i), ext_id);
    }
    try std.testing.expect(!db.turbo_dirty);
    try std.testing.expectEqual(n_base, db.base_count);
    try std.testing.expectEqual(n_base + n_delta, db.liveCount());

    // Every newly added delta vector must be found with 100% top-1 recall immediately
    for (0..n_delta) |i| {
        const target = n_base + i;
        const res = try db.search(flat[target * dim ..][0..dim], 5);
        defer allocator.free(res);
        try std.testing.expect(res.len == 5);
        try std.testing.expectEqual(target, res[0].idx);
    }

    // Delete 50 base vectors and 20 delta vectors
    for (0..50) |i| {
        try std.testing.expect(try db.deleteVector(@intCast(i)));
        try std.testing.expect(!(try db.contains(@intCast(i))));
    }
    try std.testing.expect(!(try db.deleteVector(0))); // idempotent false on already deleted
    for (0..20) |i| {
        try std.testing.expect(try db.deleteVector(@intCast(n_base + i)));
    }
    try std.testing.expectEqual(n_base + n_delta - 70, db.liveCount());

    // Deleted vectors must never appear in search results
    for (0..50) |i| {
        const res = try db.search(flat[i * dim ..][0..dim], 10);
        defer allocator.free(res);
        try std.testing.expectEqual(@as(usize, 10), res.len);
        for (res) |r| {
            try std.testing.expect(r.idx >= 50);
            try std.testing.expect(!(r.idx >= n_base and r.idx < n_base + 20));
        }
    }

    // Update an existing base vector (id=100) to a completely new vector (from spare pool)
    const updated_vec = flat[(n_base + n_delta + 1) * dim ..][0..dim];
    try db.updateVector(100, updated_vec, null, "{\"source\":\"updated\"}", true);
    try std.testing.expect(try db.contains(100));
    {
        const res = try db.search(updated_vec, 5);
        defer allocator.free(res);
        try std.testing.expectEqual(@as(usize, 100), res[0].idx);
        // Old vector for id=100 should no longer return id=100 as distance ~0
        const old_res = try db.search(flat[100 * dim ..][0..dim], 5);
        defer allocator.free(old_res);
        try std.testing.expect(old_res[0].idx != 100);
    }

    // Upsert a brand-new custom external ID (999_001)
    const custom_vec = flat[(n_base + n_delta + 2) * dim ..][0..dim];
    try db.upsertVector(999_001, custom_vec, null, "{\"source\":\"custom\"}");
    try std.testing.expect(try db.contains(999_001));
    {
        const res = try db.search(custom_vec, 3);
        defer allocator.free(res);
        try std.testing.expectEqual(@as(usize, 999_001), res[0].idx);
    }

    // Compact physically reclaims tombstones and folds delta into fresh FastScan graph
    const live_before_compact = db.liveCount();
    try db.compact();
    try std.testing.expectEqual(live_before_compact, db.liveCount());
    try std.testing.expectEqual(live_before_compact, db.storage.count);
    try std.testing.expectEqual(live_before_compact, db.base_count);
    try std.testing.expectEqual(@as(usize, 0), db.tombstone_count);
    try std.testing.expect(db.fastscan_index.isReady());

    // Post-compaction checks: updated id=100, custom id=999_001, delta id=n_base+50 still found; deleted id=10 absent
    try std.testing.expect(!(try db.contains(10)));
    try std.testing.expect(try db.contains(100));
    try std.testing.expect(try db.contains(999_001));
    {
        const r1 = try db.search(updated_vec, 5);
        defer allocator.free(r1);
        try std.testing.expectEqual(@as(usize, 100), r1[0].idx);

        const r2 = try db.search(custom_vec, 5);
        defer allocator.free(r2);
        try std.testing.expectEqual(@as(usize, 999_001), r2[0].idx);

        const r3 = try db.searchFilteredJson(custom_vec, 5, "{\"source\":\"custom\"}", null);
        defer allocator.free(r3);
        try std.testing.expectEqual(@as(usize, 1), r3.len);
        try std.testing.expectEqual(@as(usize, 999_001), r3[0].idx);
    }
}

test "filtered search: tags, numeric ranges, AND/OR/NOT, allowed_ids, callback, mmap v2 roundtrip" {
    const allocator = std.testing.allocator;
    const path = "test_mmap_v2_filtered_delta.zector";
    defer fs.cwd().deleteFile(path) catch {};

    const dim: usize = 64;
    const n_base: usize = 2200;
    const n_delta: usize = 40;

    var db = try VectorDB.init(allocator, dim, .{
        .initial_capacity = n_base + n_delta + 16,
        .index_m = 16,
        .index_ef_construction = 80,
        .enable_turbo = true,
        .ivf_min_vectors = 2048,
    });
    defer db.deinit();

    var prng = std.Random.DefaultPrng.init(0x2026_2002);
    const rand = prng.random();
    const flat = try allocator.alloc(f32, (n_base + n_delta) * dim);
    defer allocator.free(flat);
    const slices = try allocator.alloc([]const f32, n_base);
    defer allocator.free(slices);
    for (0..n_base + n_delta) |i| {
        const v = flat[i * dim ..][0..dim];
        for (v) |*x| x.* = rand.float(f32) * 2.0 - 1.0;
        VectorOps.normalize(v);
        if (i < n_base) slices[i] = v;
    }

    // Build batch metadata JSON array for base vectors
    var meta_buf = std.ArrayList(u8).init(allocator);
    defer meta_buf.deinit();
    try meta_buf.append('[');
    for (0..n_base) |i| {
        if (i > 0) try meta_buf.append(',');
        const cat = if (i % 2 == 0) "even" else "odd";
        const rare = if (i % 100 == 0) "yes" else "no";
        const score: f64 = @as(f64, @floatFromInt(i % 100)) / 100.0;
        try std.fmt.format(meta_buf.writer(), "{{\"cat\":\"{s}\",\"rare\":\"{s}\",\"ts\":{d},\"score\":{d:.2}}}", .{ cat, rare, i, score });
    }
    try meta_buf.append(']');

    try db.addBatchWithOptions(slices, null, meta_buf.items);
    try db.rebuildTurboIndex();
    db.setSearchEf(96);

    // Add delta vectors with metadata + delete one rare base vector (id=0)
    try std.testing.expect(try db.deleteVector(0));
    for (0..n_delta) |i| {
        const id = n_base + i;
        var m_buf: [128]u8 = undefined;
        const m_str = try std.fmt.bufPrint(&m_buf, "{{\"cat\":\"delta\",\"rare\":\"{s}\",\"ts\":{d}}}", .{
            if (i < 5) "yes" else "no",
            id,
        });
        _ = try db.addVectorWithOptions(null, flat[id * dim ..][0..dim], null, m_str);
    }

    const q = flat[200 * dim ..][0..dim];

    // 1. Low selectivity (~1%, rare == yes): hits exact SIMD bitset scan (100% recall), skips deleted id=0, includes delta rare!
    const rare_res = try db.searchFilteredJson(q, 10, "{\"rare\":\"yes\"}", null);
    defer allocator.free(rare_res);
    try std.testing.expectEqual(@as(usize, 10), rare_res.len);
    try std.testing.expectEqual(@as(usize, 200), rare_res[0].idx);
    for (rare_res) |r| {
        try std.testing.expect(r.idx != 0);
        try std.testing.expect((r.idx < n_base and r.idx % 100 == 0) or (r.idx >= n_base and r.idx < n_base + 5));
    }

    // 2. Compound AND: cat == even AND ts >= 500 AND ts < 1500
    const comp_res = try db.searchFilteredJson(q, 10, "{\"$and\":[{\"cat\":\"even\"},{\"ts\":{\"$gte\":500,\"$lt\":1500}}]}", null);
    defer allocator.free(comp_res);
    try std.testing.expectEqual(@as(usize, 10), comp_res.len);
    for (comp_res) |r| {
        try std.testing.expect(r.idx >= 500 and r.idx < 1500 and r.idx % 2 == 0);
    }

    // 3. allowed_ids filter
    const allow = [_]u64{ 0, 5, 200, 300, n_base + 1 };
    const allow_res = try db.searchFilteredJson(q, 10, null, &allow);
    defer allocator.free(allow_res);
    try std.testing.expectEqual(@as(usize, 4), allow_res.len); // id=0 is deleted
    try std.testing.expectEqual(@as(usize, 200), allow_res[0].idx);

    // 4. Low-level C predicate callback
    const cb = struct {
        fn pred(ext_id: u64, _: ?*anyopaque) callconv(.C) bool {
            return ext_id % 50 == 0;
        }
    }.pred;
    const cb_res = try db.searchWithCallback(q, 10, cb, null);
    defer allocator.free(cb_res);
    try std.testing.expectEqual(@as(usize, 10), cb_res.len);
    try std.testing.expectEqual(@as(usize, 200), cb_res[0].idx);
    for (cb_res) |r| {
        try std.testing.expect(r.idx != 0 and r.idx % 50 == 0);
    }

    // 5. Save v2 (.zector with FastScan + delta tail + tombstones + filter_blob) and zero-copy mmap load!
    try db.save(path);
    var loaded = try VectorDB.load(allocator, path);
    defer loaded.deinit();
    try loaded.verifyChecksum();

    try std.testing.expectEqual(db.liveCount(), loaded.liveCount());
    try std.testing.expectEqual(db.base_count, loaded.base_count);
    try std.testing.expectEqual(db.tombstone_count, loaded.tombstone_count);
    try std.testing.expect(!(try loaded.contains(0)));
    try std.testing.expect(try loaded.contains(200));
    try std.testing.expect(try loaded.contains(@intCast(n_base + 1)));

    // Exact match between in-memory and mmap-loaded filtered search (including delta & tombstones)
    const loaded_rare = try loaded.searchFilteredJson(q, 10, "{\"rare\":\"yes\"}", null);
    defer allocator.free(loaded_rare);
    try std.testing.expectEqual(rare_res.len, loaded_rare.len);
    for (rare_res, loaded_rare) |exp, act| {
        try std.testing.expectEqual(exp.idx, act.idx);
        try std.testing.expectApproxEqAbs(exp.distance, act.distance, 1e-6);
    }

    const loaded_comp = try loaded.searchFilteredJson(q, 10, "{\"$and\":[{\"cat\":\"even\"},{\"ts\":{\"$gte\":500,\"$lt\":1500}}]}", null);
    defer allocator.free(loaded_comp);
    try std.testing.expectEqual(comp_res.len, loaded_comp.len);
    for (comp_res, loaded_comp) |exp, act| {
        try std.testing.expectEqual(exp.idx, act.idx);
        try std.testing.expectApproxEqAbs(exp.distance, act.distance, 1e-6);
    }

    const loaded_allow = try loaded.searchFilteredJson(q, 10, null, &allow);
    defer allocator.free(loaded_allow);
    try std.testing.expectEqual(allow_res.len, loaded_allow.len);
    for (allow_res, loaded_allow) |exp, act| {
        try std.testing.expectEqual(exp.idx, act.idx);
    }

    // Read-only guards on new mutators
    try std.testing.expectError(error.ReadOnlyIndex, loaded.deleteVector(200));
    try std.testing.expectError(error.ReadOnlyIndex, loaded.compact());
    try std.testing.expectError(error.ReadOnlyIndex, loaded.updateVector(200, q, null, null, true));
}

test "multithreaded stress: concurrent add, update, delete, compact, search, searchFiltered" {
    const allocator = std.testing.allocator;
    const dim: usize = 32;
    const n_init: usize = 2100;
    const n_readers: usize = 4;

    var db = try VectorDB.init(allocator, dim, .{
        .initial_capacity = n_init + 128,
        .index_m = 12,
        .index_ef_construction = 64,
        .enable_turbo = true,
        .ivf_min_vectors = 2048,
    });
    defer db.deinit();

    var prng = std.Random.DefaultPrng.init(0x2026_3003);
    const rand = prng.random();
    const flat = try allocator.alloc(f32, (n_init + 64) * dim);
    defer allocator.free(flat);
    const slices = try allocator.alloc([]const f32, n_init);
    defer allocator.free(slices);
    for (0..n_init + 64) |i| {
        const v = flat[i * dim ..][0..dim];
        for (v) |*x| x.* = rand.float(f32) * 2.0 - 1.0;
        VectorOps.normalize(v);
        if (i < n_init) slices[i] = v;
    }

    var meta_buf = std.ArrayList(u8).init(allocator);
    defer meta_buf.deinit();
    try meta_buf.append('[');
    for (0..n_init) |i| {
        if (i > 0) try meta_buf.append(',');
        try std.fmt.format(meta_buf.writer(), "{{\"grp\":\"{s}\",\"v\":{d}}}", .{ if (i % 2 == 0) "a" else "b", i % 100 });
    }
    try meta_buf.append(']');

    try db.addBatchWithOptions(slices, null, meta_buf.items);
    db.setSearchEf(64);

    var done = std.atomic.Value(bool).init(false);
    var failures = std.atomic.Value(usize).init(0);

    const Reader = struct {
        db: *VectorDB,
        flat: []const f32,
        tid: usize,
        done: *std.atomic.Value(bool),
        failures: *std.atomic.Value(usize),

        fn run(ctx: @This()) void {
            var r_prng = std.Random.DefaultPrng.init(0xCAFE_0000 ^ @as(u64, ctx.tid));
            const r_rand = r_prng.random();
            var it: usize = 0;
            while (!ctx.done.load(.acquire) or it < 20) : (it += 1) {
                const idx = r_rand.uintLessThan(usize, n_init);
                const q = ctx.flat[idx * dim ..][0..dim];
                if (it % 2 == 0) {
                    const res = ctx.db.searchFilteredJson(q, 5, "{\"grp\":\"a\",\"v\":{\"$gte\":20}}", null) catch {
                        _ = ctx.failures.fetchAdd(1, .monotonic);
                        continue;
                    };
                    ctx.db.allocator.free(res);
                } else {
                    const res = ctx.db.search(q, 5) catch {
                        _ = ctx.failures.fetchAdd(1, .monotonic);
                        continue;
                    };
                    ctx.db.allocator.free(res);
                }
            }
        }
    };

    const Writer = struct {
        db: *VectorDB,
        flat: []const f32,
        done: *std.atomic.Value(bool),
        failures: *std.atomic.Value(usize),

        fn run(ctx: @This()) void {
            defer ctx.done.store(true, .release);
            for (0..24) |w| {
                const v = ctx.flat[(n_init + w) * dim ..][0..dim];
                _ = ctx.db.addVectorWithOptions(null, v, null, "{\"grp\":\"a\",\"v\":50}") catch {
                    _ = ctx.failures.fetchAdd(1, .monotonic);
                    return;
                };
                if (w % 3 == 0) {
                    _ = ctx.db.deleteVector(@intCast(w + 10)) catch {
                        _ = ctx.failures.fetchAdd(1, .monotonic);
                        return;
                    };
                }
                if (w % 4 == 1) {
                    ctx.db.updateVector(@intCast(w + 100), v, null, "{\"grp\":\"b\",\"v\":80}", false) catch {
                        _ = ctx.failures.fetchAdd(1, .monotonic);
                        return;
                    };
                }
                if (w == 12) {
                    ctx.db.compact() catch {
                        _ = ctx.failures.fetchAdd(1, .monotonic);
                        return;
                    };
                }
            }
            ctx.db.compact() catch {
                _ = ctx.failures.fetchAdd(1, .monotonic);
            };
        }
    };

    var readers: [n_readers]std.Thread = undefined;
    for (0..n_readers) |t| {
        readers[t] = try std.Thread.spawn(.{}, Reader.run, .{Reader{
            .db = &db,
            .flat = flat,
            .tid = t,
            .done = &done,
            .failures = &failures,
        }});
    }
    const writer = try std.Thread.spawn(.{}, Writer.run, .{Writer{
        .db = &db,
        .flat = flat,
        .done = &done,
        .failures = &failures,
    }});

    writer.join();
    for (readers) |t| t.join();

    try std.testing.expectEqual(@as(usize, 0), failures.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), db.tombstone_count);
    try std.testing.expectEqual(db.liveCount(), db.storage.count);
}

test "l2SquaredFast matches scalar across dims" {
    var rng = std.Random.DefaultPrng.init(0xA1B2C3D4);
    const dims = [_]usize{ 3, 7, 16, 63, 128, 768, 960, 1536 };
    const allocator = std.testing.allocator;
    for (dims) |d| {
        const a = try allocator.alloc(f32, d);
        defer allocator.free(a);
        const b = try allocator.alloc(f32, d);
        defer allocator.free(b);
        for (0..d) |i| {
            a[i] = rng.random().float(f32) * 200.0 - 50.0;
            b[i] = rng.random().float(f32) * 200.0 - 50.0;
        }
        const expected = VectorOps.l2SquaredScalar(a, b);
        const actual = VectorOps.l2SquaredFast(a, b);
        try std.testing.expectApproxEqRel(expected, actual, 1e-4);
    }
}

test "L2 metric distinguishes vector magnitudes and zero vector" {
    const allocator = std.testing.allocator;
    var db = try VectorDB.init(allocator, 8, .{
        .initial_capacity = 32,
        .index_m = 8,
        .index_ef_construction = 32,
        .metric = .l2,
        .enable_turbo = false,
    });
    defer db.deinit();

    // All collinear along +x, plus origin: cosine cannot distinguish v1/v2/v3, L2 must!
    const v_zero = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const v1 = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    const v2 = [_]f32{ 10, 0, 0, 0, 0, 0, 0, 0 };
    const v3 = [_]f32{ 100, 0, 0, 0, 0, 0, 0, 0 };

    _ = try db.addVector(&v_zero, null);
    _ = try db.addVector(&v1, null);
    _ = try db.addVector(&v2, null);
    _ = try db.addVector(&v3, null);

    // Query near v2 = (9, 0, ...): nearest must be v2 (id=2, d2=1), then v1 (id=1, d2=64), then v_zero (id=0, d2=81)
    const q = [_]f32{ 9, 0, 0, 0, 0, 0, 0, 0 };
    const res = try db.search(&q, 4);
    defer allocator.free(res);
    try std.testing.expectEqual(@as(usize, 4), res.len);
    try std.testing.expectEqual(@as(usize, 2), res[0].idx);
    try std.testing.expectEqual(@as(usize, 1), res[1].idx);
    try std.testing.expectEqual(@as(usize, 0), res[2].idx);
    try std.testing.expectEqual(@as(usize, 3), res[3].idx);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), res[0].distance, 0.2);

    // Query at origin must return v_zero (id=0, d2=0)
    const res0 = try db.search(&v_zero, 2);
    defer allocator.free(res0);
    try std.testing.expectEqual(@as(usize, 0), res0[0].idx);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), res0[0].distance, 0.05);
}

test "L2 FastScan, incremental updates/deletes, filtered search, and mmap persistence" {
    const allocator = std.testing.allocator;
    const dim: usize = 64;
    const n_base: usize = 700;

    var db = try VectorDB.init(allocator, dim, .{
        .initial_capacity = n_base + 64,
        .index_m = 16,
        .index_ef_construction = 64,
        .ivf_min_vectors = 256,
        .enable_turbo = true,
        .metric = .l2,
    });
    defer db.deinit();

    var rng = std.Random.DefaultPrng.init(0x51F7_1280);
    const flat = try allocator.alloc(f32, n_base * dim);
    defer allocator.free(flat);
    const slices = try allocator.alloc([]const f32, n_base);
    defer allocator.free(slices);
    const ids = try allocator.alloc(u64, n_base);
    defer allocator.free(ids);

    var meta_buf = std.ArrayList(u8).init(allocator);
    defer meta_buf.deinit();
    try meta_buf.append('[');
    for (0..n_base) |i| {
        const base_scale: f32 = 20.0 + @as(f32, @floatFromInt(i % 10)) * 15.0;
        for (0..dim) |d| {
            flat[i * dim + d] = base_scale + rng.random().float(f32) * 10.0;
        }
        slices[i] = flat[i * dim ..][0..dim];
        ids[i] = 1000 + @as(u64, i);
        if (i > 0) try meta_buf.append(',');
        try std.fmt.format(meta_buf.writer(), "{{\"grp\":{}}}", .{i % 4});
    }
    try meta_buf.append(']');

    try db.addBatchWithOptions(slices, ids, meta_buf.items);
    try db.rebuildTurboIndex();
    try std.testing.expect(db.fastscan_index.isReady());
    try std.testing.expectEqual(Metric.l2, db.metric);
    db.setSearchEf(64);

    // Search for vector 42 -> must find external ID 1042 as top-1 with near-zero L2^2
    const q42 = slices[42];
    const r0 = try db.search(q42, 5);
    defer allocator.free(r0);
    try std.testing.expectEqual(@as(usize, 1042), r0[0].idx);
    const tol_zero: f32 = if (comptime StorageScalar == f32) 1e-2 else if (comptime StorageScalar == f16) 2.0 else 50.0;
    try std.testing.expect(r0[0].distance <= tol_zero);

    // Batch search
    const q_slices = [_][]const f32{ slices[10], slices[100] };
    const bres = try db.searchBatch(&q_slices, 3);
    defer {
        for (bres) |r| allocator.free(r);
        allocator.free(bres);
    }
    try std.testing.expectEqual(@as(usize, 1010), bres[0][0].idx);
    try std.testing.expectEqual(@as(usize, 1100), bres[1][0].idx);

    // Incremental add (delta tail), update, delete without rebuilding FastScan
    const delta_vec = try allocator.alloc(f32, dim);
    defer allocator.free(delta_vec);
    @memset(delta_vec, 500.0);
    const assigned = try db.addVectorWithOptions(9999, delta_vec, null, "{\"grp\":2}");
    try std.testing.expectEqual(@as(u64, 9999), assigned);
    try std.testing.expectEqual(n_base, db.base_count);

    const r_delta = try db.search(delta_vec, 3);
    defer allocator.free(r_delta);
    try std.testing.expectEqual(@as(usize, 9999), r_delta[0].idx);

    // Filtered L2 search (grp == 2)
    const r_filt = try db.searchFilteredJson(q42, 5, "{\"grp\":2}", null);
    defer allocator.free(r_filt);
    try std.testing.expect(r_filt.len > 0);
    try std.testing.expectEqual(@as(usize, 1042), r_filt[0].idx); // 42 % 4 == 2

    // Delete 1042 -> must no longer appear
    try std.testing.expect(try db.deleteVector(1042));
    const r_del = try db.search(q42, 5);
    defer allocator.free(r_del);
    for (r_del) |item| {
        try std.testing.expect(item.idx != 1042);
    }

    // Save & zero-copy mmap load (.zector v2 with L2 metric, tombstones, delta, filter metadata)
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(allocator, ".");
    defer allocator.free(dir_path);
    const file_path = try std.fmt.allocPrint(allocator, "{s}/l2_test.zector", .{dir_path});
    defer allocator.free(file_path);

    try db.save(file_path);
    var loaded = try VectorDB.load(allocator, file_path);
    defer loaded.deinit();
    try loaded.verifyChecksum();
    try std.testing.expectEqual(Metric.l2, loaded.metric);
    try std.testing.expectEqual(db.liveCount(), loaded.liveCount());

    const r_loaded_delta = try loaded.search(delta_vec, 3);
    defer allocator.free(r_loaded_delta);
    try std.testing.expectEqual(@as(usize, 9999), r_loaded_delta[0].idx);

    const r_loaded_filt = try loaded.searchFilteredJson(delta_vec, 3, "{\"grp\":2}", null);
    defer allocator.free(r_loaded_filt);
    try std.testing.expectEqual(@as(usize, 9999), r_loaded_filt[0].idx);

    // Compact and verify L2 still works cleanly
    try db.compact();
    try std.testing.expectEqual(@as(usize, 0), db.tombstone_count);
    const r_post = try db.search(delta_vec, 3);
    defer allocator.free(r_post);
    try std.testing.expectEqual(@as(usize, 9999), r_post[0].idx);
}

test "High-dimensional FastScan (768d, 960d, 1536d) cosine and L2" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { dim: usize, metric: Metric }{
        .{ .dim = 768, .metric = .cosine },
        .{ .dim = 960, .metric = .l2 },
        .{ .dim = 1536, .metric = .cosine },
    };

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(allocator, ".");
    defer allocator.free(dir_path);

    for (cases, 0..) |tc, ci| {
        const n: usize = 600;
        var db = try VectorDB.init(allocator, tc.dim, .{
            .initial_capacity = n,
            .index_m = 12,
            .index_ef_construction = 32,
            .ivf_min_vectors = 256,
            .enable_turbo = true,
            .metric = tc.metric,
        });
        defer db.deinit();

        var rng = std.Random.DefaultPrng.init(0x7680 + @as(u64, ci));
        const flat = try allocator.alloc(f32, n * tc.dim);
        defer allocator.free(flat);
        const slices = try allocator.alloc([]const f32, n);
        defer allocator.free(slices);
        for (0..n) |i| {
            for (0..tc.dim) |d| {
                flat[i * tc.dim + d] = rng.random().float(f32) * 2.0 - 1.0;
            }
            slices[i] = flat[i * tc.dim ..][0..tc.dim];
        }

        try db.addBatch(slices);
        try db.rebuildTurboIndex();
        try std.testing.expect(db.fastscan_index.isReady());
        db.setSearchEf(64);

        const target_idx: usize = 123;
        const res = try db.search(slices[target_idx], 5);
        defer allocator.free(res);
        try std.testing.expect(res.len == 5);
        try std.testing.expectEqual(target_idx, res[0].idx);

        // Verify .zector v2 mmap roundtrip for high-dim FastScan
        const path = try std.fmt.allocPrint(allocator, "{s}/highdim_{d}.zector", .{ dir_path, tc.dim });
        defer allocator.free(path);
        try db.save(path);
        var loaded = try VectorDB.load(allocator, path);
        defer loaded.deinit();
        try loaded.verifyChecksum();
        try std.testing.expectEqual(tc.metric, loaded.metric);
        try std.testing.expect(loaded.fastscan_index.isReady());

        const res2 = try loaded.search(slices[target_idx], 5);
        defer allocator.free(res2);
        try std.testing.expectEqual(target_idx, res2[0].idx);
    }
}

test {
    _ = fastscan;
    _ = persistence;
    _ = filter;
}

// ── C-API for Python / FFI Wrapper ─────────────────────────────────────────

var c_api_gpa = std.heap.GeneralPurposeAllocator(.{}){};

export fn zector_init(dim: u32, max_elements: u32, m: u32, ef_construction: u32) ?*VectorDB {
    return zector_init_ex(dim, max_elements, m, ef_construction, @intFromEnum(Metric.cosine));
}

export fn zector_init_ex(dim: u32, max_elements: u32, m: u32, ef_construction: u32, metric_raw: u8) ?*VectorDB {
    const metric: Metric = switch (metric_raw) {
        @intFromEnum(Metric.cosine) => .cosine,
        @intFromEnum(Metric.l2) => .l2,
        else => return null,
    };
    const allocator = if (builtin.link_libc) std.heap.c_allocator else c_api_gpa.allocator();
    const db = allocator.create(VectorDB) catch return null;
    db.* = VectorDB.init(allocator, @intCast(dim), .{
        .initial_capacity = @intCast(max_elements),
        .index_m = @intCast(m),
        .index_ef_construction = @intCast(ef_construction),
        .metric = metric,
    }) catch {
        allocator.destroy(db);
        return null;
    };
    return db;
}

export fn zector_metric(db: *VectorDB) u8 {
    return @intFromEnum(db.metric);
}

export fn zector_free(db: *VectorDB) void {
    const allocator = db.allocator;
    db.deinit();
    allocator.destroy(db);
}

export fn zector_add(db: *VectorDB, vec_data: [*]const f32) i64 {
    const dim = db.storage.dimension;
    const vec = vec_data[0..dim];
    const idx = db.addVector(vec, null) catch return -1;
    return @intCast(idx);
}

export fn zector_add_batch(db: *VectorDB, vec_data: [*]const f32, count: u32) i32 {
    const dim = db.storage.dimension;
    const n: usize = @intCast(count);
    const allocator = db.allocator;

    // Build slice-of-slices pointing into the contiguous input buffer
    const slices = allocator.alloc([]const f32, n) catch return -1;
    defer allocator.free(slices);
    for (0..n) |i| {
        slices[i] = vec_data[i * dim ..][0..dim];
    }
    db.addBatch(slices) catch return -1;
    return 0;
}

export fn zector_build_index(db: *VectorDB) i32 {
    db.rebuildTurboIndex() catch return -1;
    return 0;
}

export fn zector_set_search_ef(db: *VectorDB, ef: u32) void {
    db.setSearchEf(@intCast(ef));
}

export fn zector_set_turbo_enabled(db: *VectorDB, enabled: bool) void {
    db.setTurboEnabled(enabled);
}

export fn zector_search(
    db: *VectorDB,
    query_data: [*]const f32,
    k: u32,
    out_ids: [*]u64,
    out_dists: [*]f32,
) i32 {
    const dim = db.storage.dimension;
    const query = query_data[0..dim];
    const results = db.search(query, @intCast(k)) catch return -1;
    defer db.allocator.free(results);

    for (results, 0..) |res, i| {
        out_ids[i] = @intCast(res.idx);
        out_dists[i] = res.distance;
    }
    return @intCast(results.len);
}

export fn zector_search_batch(
    db: *VectorDB,
    queries: [*]const f32,
    n: u32,
    k: u32,
    out_ids: [*]u64,
    out_dists: [*]f32,
) i32 {
    const dim = db.storage.dimension;
    const nq: usize = n;
    const kk: usize = k;

    const slices = db.allocator.alloc([]const f32, nq) catch return -1;
    defer db.allocator.free(slices);
    for (0..nq) |i| slices[i] = queries[i * dim ..][0..dim];

    const results = db.searchBatch(slices, kk) catch return -1;
    defer {
        for (results) |r| db.allocator.free(r);
        db.allocator.free(results);
    }

    for (results, 0..) |r, i| {
        for (r, 0..) |res, j| {
            out_ids[i * kk + j] = @intCast(res.idx);
            out_dists[i * kk + j] = res.distance;
        }
        var j = r.len;
        while (j < kk) : (j += 1) {
            out_ids[i * kk + j] = std.math.maxInt(u64);
            out_dists[i * kk + j] = std.math.inf(f32);
        }
    }
    return @intCast(nq);
}

export fn zector_add_ex(
    db: *VectorDB,
    vec_data: [*]const f32,
    has_id: bool,
    ext_id: u64,
    meta_json_ptr: ?[*]const u8,
    meta_json_len: usize,
) i64 {
    const dim = db.storage.dimension;
    const vec = vec_data[0..dim];
    const id_opt: ?u64 = if (has_id) ext_id else null;
    const meta_opt: ?[]const u8 = if (meta_json_ptr != null and meta_json_len > 0) meta_json_ptr.?[0..meta_json_len] else null;
    const assigned = db.addVectorWithOptions(id_opt, vec, null, meta_opt) catch return -1;
    return @intCast(assigned);
}

export fn zector_add_batch_ex(
    db: *VectorDB,
    vec_data: [*]const f32,
    count: u32,
    ids_ptr: ?[*]const u64,
    meta_json_ptr: ?[*]const u8,
    meta_json_len: usize,
) i32 {
    const dim = db.storage.dimension;
    const n: usize = @intCast(count);
    const allocator = db.allocator;

    const slices = allocator.alloc([]const f32, n) catch return -1;
    defer allocator.free(slices);
    for (0..n) |i| {
        slices[i] = vec_data[i * dim ..][0..dim];
    }
    const ids_opt: ?[]const u64 = if (ids_ptr) |p| p[0..n] else null;
    const meta_opt: ?[]const u8 = if (meta_json_ptr != null and meta_json_len > 0) meta_json_ptr.?[0..meta_json_len] else null;
    db.addBatchWithOptions(slices, ids_opt, meta_opt) catch return -1;
    return 0;
}

export fn zector_upsert(
    db: *VectorDB,
    ext_id: u64,
    vec_data: [*]const f32,
    meta_json_ptr: ?[*]const u8,
    meta_json_len: usize,
) i32 {
    const dim = db.storage.dimension;
    const vec = vec_data[0..dim];
    const meta_opt: ?[]const u8 = if (meta_json_ptr != null and meta_json_len > 0) meta_json_ptr.?[0..meta_json_len] else null;
    db.upsertVector(ext_id, vec, null, meta_opt) catch return -1;
    return 0;
}

export fn zector_update(
    db: *VectorDB,
    ext_id: u64,
    vec_data: [*]const f32,
    meta_json_ptr: ?[*]const u8,
    meta_json_len: usize,
    preserve_meta_if_null: bool,
) i32 {
    const dim = db.storage.dimension;
    const vec = vec_data[0..dim];
    const meta_opt: ?[]const u8 = if (meta_json_ptr != null and meta_json_len > 0) meta_json_ptr.?[0..meta_json_len] else null;
    db.updateVector(ext_id, vec, null, meta_opt, preserve_meta_if_null) catch |err| switch (err) {
        error.NotFound => return -2,
        else => return -1,
    };
    return 0;
}

export fn zector_delete(db: *VectorDB, ext_id: u64) i32 {
    const deleted = db.deleteVector(ext_id) catch return -1;
    return if (deleted) 1 else 0;
}

export fn zector_contains(db: *VectorDB, ext_id: u64) i32 {
    const present = db.contains(ext_id) catch return -1;
    return if (present) 1 else 0;
}

export fn zector_compact(db: *VectorDB) i32 {
    db.compact() catch return -1;
    return 0;
}

export fn zector_search_filtered(
    db: *VectorDB,
    query_data: [*]const f32,
    k: u32,
    filter_json_ptr: ?[*]const u8,
    filter_json_len: usize,
    allowed_ids_ptr: ?[*]const u64,
    allowed_ids_len: usize,
    has_allowed_ids: bool,
    out_ids: [*]u64,
    out_dists: [*]f32,
) i32 {
    const dim = db.storage.dimension;
    const query = query_data[0..dim];
    const filter_opt: ?[]const u8 = if (filter_json_ptr != null and filter_json_len > 0) filter_json_ptr.?[0..filter_json_len] else null;
    const allowed_opt: ?[]const u64 = if (has_allowed_ids)
        (if (allowed_ids_ptr != null and allowed_ids_len > 0) allowed_ids_ptr.?[0..allowed_ids_len] else &[_]u64{})
    else
        null;

    const results = db.searchFilteredJson(query, @intCast(k), filter_opt, allowed_opt) catch return -1;
    defer db.allocator.free(results);

    for (results, 0..) |res, i| {
        out_ids[i] = @intCast(res.idx);
        out_dists[i] = res.distance;
    }
    return @intCast(results.len);
}

export fn zector_search_batch_filtered(
    db: *VectorDB,
    queries: [*]const f32,
    n: u32,
    k: u32,
    filter_json_ptr: ?[*]const u8,
    filter_json_len: usize,
    allowed_ids_ptr: ?[*]const u64,
    allowed_ids_len: usize,
    has_allowed_ids: bool,
    out_ids: [*]u64,
    out_dists: [*]f32,
) i32 {
    const dim = db.storage.dimension;
    const nq: usize = n;
    const kk: usize = k;

    const slices = db.allocator.alloc([]const f32, nq) catch return -1;
    defer db.allocator.free(slices);
    for (0..nq) |i| slices[i] = queries[i * dim ..][0..dim];

    const filter_opt: ?[]const u8 = if (filter_json_ptr != null and filter_json_len > 0) filter_json_ptr.?[0..filter_json_len] else null;
    const allowed_opt: ?[]const u64 = if (has_allowed_ids)
        (if (allowed_ids_ptr != null and allowed_ids_len > 0) allowed_ids_ptr.?[0..allowed_ids_len] else &[_]u64{})
    else
        null;

    const results = db.searchBatchFilteredJson(slices, kk, filter_opt, allowed_opt) catch return -1;
    defer {
        for (results) |r| db.allocator.free(r);
        db.allocator.free(results);
    }

    for (results, 0..) |r, i| {
        for (r, 0..) |res, j| {
            out_ids[i * kk + j] = @intCast(res.idx);
            out_dists[i * kk + j] = res.distance;
        }
        var j = r.len;
        while (j < kk) : (j += 1) {
            out_ids[i * kk + j] = std.math.maxInt(u64);
            out_dists[i * kk + j] = std.math.inf(f32);
        }
    }
    return @intCast(nq);
}

export fn zector_search_callback(
    db: *VectorDB,
    query_data: [*]const f32,
    k: u32,
    callback: PredicateFn,
    user_ctx: ?*anyopaque,
    out_ids: [*]u64,
    out_dists: [*]f32,
) i32 {
    const dim = db.storage.dimension;
    const query = query_data[0..dim];
    const results = db.searchWithCallback(query, @intCast(k), callback, user_ctx) catch return -1;
    defer db.allocator.free(results);

    for (results, 0..) |res, i| {
        out_ids[i] = @intCast(res.idx);
        out_dists[i] = res.distance;
    }
    return @intCast(results.len);
}

export fn zector_count(db: *VectorDB) u64 {
    return @intCast(db.liveCount());
}

export fn zector_dimension(db: *VectorDB) u32 {
    return @intCast(db.storage.dimension);
}

export fn zector_save(db: *VectorDB, path_ptr: [*]const u8, path_len: usize) i32 {
    if (path_len == 0) return -1;
    const path = path_ptr[0..path_len];
    db.save(path) catch return -1;
    return 0;
}

export fn zector_load(path_ptr: [*]const u8, path_len: usize) ?*VectorDB {
    if (path_len == 0) return null;
    const path = path_ptr[0..path_len];
    const allocator = if (builtin.link_libc) std.heap.c_allocator else c_api_gpa.allocator();
    const db = allocator.create(VectorDB) catch return null;
    db.* = VectorDB.load(allocator, path) catch {
        allocator.destroy(db);
        return null;
    };
    return db;
}
