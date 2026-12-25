const std = @import("std");
const mem = std.mem;
const fs = std.fs;
const builtin = @import("builtin");

comptime {
    if (builtin.cpu.arch.endian() != .little) {
        @compileError("Zector mmap persistence requires a little-endian target");
    }
}

pub const MAGIC: [4]u8 = .{ 'Z', 'C', 'T', 'R' };
pub const FOOTER_MAGIC: [8]u8 = .{ 'Z', 'C', 'T', 'R', 'E', 'N', 'D', '1' };
pub const FORMAT_VERSION_V1: u32 = 1;
pub const FORMAT_VERSION: u32 = 2;
pub const SECTION_ALIGN: usize = 64;
pub const MAX_SECTIONS: usize = 32;
pub const UPPER_SLOT_NONE: u32 = 0xFFFF_FFFF;

pub const StorageScalarKind = enum(u8) {
    f32 = 1,
    f16 = 2,
    sq8 = 3,
};

pub const MetricKind = enum(u8) {
    cosine = 1,
    l2 = 2,
    dot = 3,
};

pub const HeaderFlags = packed struct(u32) {
    has_hnsw: bool = false,
    has_int8: bool = false,
    has_fastscan: bool = false,
    has_bfs_remap: bool = false,
    is_built: bool = false,
    turbo_enabled: bool = false,
    has_entry_point: bool = false,
    has_tombstones: bool = false,
    has_delta: bool = false,
    has_filter_meta: bool = false,
    has_vector_norms_sq: bool = false,
    has_storage_scales: bool = false,
    _reserved: u20 = 0,
};

pub const SectionKind = enum(u32) {
    vectors = 1,
    quantized_vectors = 2,
    quantized_scales = 3,
    internal_to_external = 4,
    node_levels = 5,
    flat0_edges = 6,
    flat0_lens = 7,
    upper_node_slot = 8,
    upper_offsets = 9,
    upper_edges = 10,
    fs_signs1 = 11,
    fs_signs2 = 12,
    fs_codebook = 13,
    fs_node_codes = 14,
    fs_node_block_offsets = 15,
    fs_node_block_counts = 16,
    fs_arena = 17,
    tombstones = 18,
    filter_blob = 19,
    vector_norms_sq = 20,
    storage_scales = 21,
};

/// 128-byte fixed-size file header at offset 0.
pub const FileHeader = extern struct {
    magic: [4]u8,
    version: u32,
    header_size: u32,
    flags: u32,
    storage_scalar: u8,
    metric: u8,
    max_level: u8,
    reserved0: u8,
    section_count: u32,
    dimension: u32,
    code_dim: u32,
    count: u64,
    file_size: u64,
    entry_point: u64,
    hnsw_m: u32,
    hnsw_ef_construction: u32,
    search_ef: u32,
    ivf_min_vectors: u32,
    flat0_stride: u32,
    fs_rot_dim: u32,
    fs_m: u32,
    fs_bytes_per_block: u32,
    fs_inv_sqrt_rot: f32,
    base_count: u32,
    upper_slot_count: u64,
    upper_edge_count: u64,
    header_checksum: u64,
    next_external_id: u64,
};

/// 32-byte section directory entry. Every section payload starts at a 64-byte aligned offset.
pub const SectionEntry = extern struct {
    kind: u32,
    flags: u32,
    offset: u64,
    byte_len: u64,
    checksum: u64,
};

/// 64-byte trailing footer at the end of the file to detect truncated/torn writes in O(1).
pub const FileFooter = extern struct {
    magic: [8]u8,
    file_size: u64,
    header_checksum: u64,
    section_count: u32,
    version: u32,
    reserved: [32]u8,
};

comptime {
    if (@sizeOf(FileHeader) != 128) @compileError("FileHeader must be 128 bytes");
    if (@offsetOf(FileHeader, "header_checksum") != 112) @compileError("FileHeader.header_checksum offset mismatch");
    if (@sizeOf(SectionEntry) != 32) @compileError("SectionEntry must be 32 bytes");
    if (@sizeOf(FileFooter) != 64) @compileError("FileFooter must be 64 bytes");
}

pub const LoadError = error{
    InvalidMagic,
    UnsupportedFormatVersion,
    StorageModeMismatch,
    UnsupportedMetric,
    CorruptFile,
};

pub inline fn alignUp64(n: u64) u64 {
    return (n + (SECTION_ALIGN - 1)) & ~@as(u64, SECTION_ALIGN - 1);
}

/// Compute deterministic 64-bit Wyhash over `header[0..112]` and the section table bytes.
pub fn computeHeaderChecksum(header: *const FileHeader, sections: []const SectionEntry) u64 {
    var hasher = std.hash.Wyhash.init(0x5A435452_48445231);
    const hdr_bytes = mem.asBytes(header);
    hasher.update(hdr_bytes[0..@offsetOf(FileHeader, "header_checksum")]);
    hasher.update(mem.sliceAsBytes(sections));
    return hasher.final();
}

/// Compute 64-bit Wyhash over a section payload slice.
pub fn hashBytes(bytes: []const u8) u64 {
    if (bytes.len == 0) return 0;
    return std.hash.Wyhash.hash(0x5A435452_53454331, bytes);
}

/// Streaming writer that tracks exact bytes written and computes a Wyhash checksum on the fly.
pub const SectionWriter = struct {
    file: fs.File,
    hasher: std.hash.Wyhash,
    written: u64,

    pub fn init(file: fs.File) SectionWriter {
        return .{
            .file = file,
            .hasher = std.hash.Wyhash.init(0x5A435452_53454331),
            .written = 0,
        };
    }

    pub fn writeAll(self: *SectionWriter, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        try self.file.writeAll(bytes);
        self.hasher.update(bytes);
        self.written += bytes.len;
    }

    pub fn finish(self: *SectionWriter) u64 {
        if (self.written == 0) return 0;
        return self.hasher.final();
    }
};

const ZERO_PAD: [SECTION_ALIGN]u8 = .{0} ** SECTION_ALIGN;

pub fn writeAlignPad(file: fs.File, byte_len: u64) !void {
    const rem: usize = @intCast(byte_len & (SECTION_ALIGN - 1));
    if (rem != 0) {
        try file.writeAll(ZERO_PAD[0 .. SECTION_ALIGN - rem]);
    }
}

/// Open a unique temporary file in the same directory as `target_path` for crash-safe atomic save.
pub fn createTempSibling(allocator: mem.Allocator, target_path: []const u8) !struct { path: []u8, file: fs.File } {
    var attempt: usize = 0;
    while (attempt < 16) : (attempt += 1) {
        const rand_token = std.crypto.random.int(u64);
        const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp.{x:0>16}", .{ target_path, rand_token });
        const file = fs.cwd().createFile(tmp_path, .{
            .exclusive = true,
            .truncate = true,
        }) catch |err| {
            allocator.free(tmp_path);
            if (err == error.PathAlreadyExists) continue;
            return err;
        };
        return .{ .path = tmp_path, .file = file };
    }
    return error.PathAlreadyExists;
}

/// Best-effort fsync of the parent directory after an atomic rename.
pub fn syncParentDir(target_path: []const u8) void {
    if (comptime builtin.os.tag == .linux or builtin.os.tag == .macos) {
        const dir_path = fs.path.dirname(target_path) orelse ".";
        var dir = fs.cwd().openDir(dir_path, .{ .iterate = true }) catch return;
        defer dir.close();
        if (comptime builtin.os.tag == .linux) {
            _ = std.os.linux.fsync(dir.fd);
        } else {
            _ = std.c.fsync(dir.fd);
        }
    }
}

/// Validate header, footer, and section directory of an mmap'd `.zector` file in O(1) pages.
pub const ValidatedFile = struct {
    header: FileHeader,
    sections: []const SectionEntry,

    pub fn findSection(self: *const ValidatedFile, kind: SectionKind) ?SectionEntry {
        const target = @intFromEnum(kind);
        for (self.sections) |entry| {
            if (entry.kind == target) return entry;
        }
        return null;
    }
};

pub fn validateMappedFile(
    region: []align(std.heap.page_size_min) const u8,
    expected_scalar: StorageScalarKind,
) LoadError!ValidatedFile {
    const min_size = @sizeOf(FileHeader) + @sizeOf(FileFooter);
    if (region.len < min_size) return error.CorruptFile;

    var hdr: FileHeader = undefined;
    @memcpy(mem.asBytes(&hdr), region[0..@sizeOf(FileHeader)]);

    if (!mem.eql(u8, &hdr.magic, &MAGIC)) return error.InvalidMagic;
    if (hdr.version != FORMAT_VERSION and hdr.version != FORMAT_VERSION_V1) return error.UnsupportedFormatVersion;
    if (hdr.header_size != @sizeOf(FileHeader)) return error.CorruptFile;
    if (hdr.file_size != region.len) return error.CorruptFile;
    if (hdr.storage_scalar != @intFromEnum(expected_scalar)) return error.StorageModeMismatch;
    if (hdr.metric != @intFromEnum(MetricKind.cosine) and hdr.metric != @intFromEnum(MetricKind.l2)) {
        return error.UnsupportedMetric;
    }
    if (hdr.dimension == 0) return error.CorruptFile;
    if (hdr.section_count > MAX_SECTIONS) return error.CorruptFile;

    const section_count: usize = hdr.section_count;
    const table_start: usize = @sizeOf(FileHeader);
    const table_bytes = section_count * @sizeOf(SectionEntry);
    const data_start: u64 = alignUp64(@as(u64, table_start + table_bytes));
    const footer_offset: usize = region.len - @sizeOf(FileFooter);
    if (data_start > footer_offset) return error.CorruptFile;

    const sections_ptr: [*]const SectionEntry = @ptrCast(@alignCast(region.ptr + table_start));
    const sections = sections_ptr[0..section_count];

    const expected_hdr_csum = computeHeaderChecksum(&hdr, sections);
    if (expected_hdr_csum != hdr.header_checksum) return error.CorruptFile;

    var footer: FileFooter = undefined;
    @memcpy(mem.asBytes(&footer), region[footer_offset..region.len]);
    if (!mem.eql(u8, &footer.magic, &FOOTER_MAGIC)) return error.CorruptFile;
    if (footer.file_size != hdr.file_size) return error.CorruptFile;
    if (footer.header_checksum != hdr.header_checksum) return error.CorruptFile;
    if (footer.section_count != hdr.section_count) return error.CorruptFile;
    if (footer.version != hdr.version) return error.CorruptFile;

    // Validate section alignment, bounds, monotonicity, and uniqueness.
    var prev_end: u64 = data_start;
    var seen_mask: u64 = 0;
    for (sections) |entry| {
        if (entry.kind == 0 or entry.kind > 63) return error.CorruptFile;
        const bit = @as(u64, 1) << @as(u6, @intCast(entry.kind));
        if ((seen_mask & bit) != 0) return error.CorruptFile;
        seen_mask |= bit;

        if ((entry.offset & (SECTION_ALIGN - 1)) != 0) return error.CorruptFile;
        if (entry.offset < prev_end) return error.CorruptFile;
        const end = std.math.add(u64, entry.offset, entry.byte_len) catch return error.CorruptFile;
        if (end > footer_offset) return error.CorruptFile;
        prev_end = alignUp64(end);
    }

    return .{
        .header = hdr,
        .sections = sections,
    };
}

/// Typed zero-copy slice view into a 64-byte-aligned mmap section.
pub fn mapSlice(comptime T: type, region: []align(std.heap.page_size_min) u8, entry: SectionEntry) LoadError![]T {
    const elem_size = @sizeOf(T);
    if (entry.byte_len % elem_size != 0) return error.CorruptFile;
    const off: usize = @intCast(entry.offset);
    const len: usize = @intCast(entry.byte_len);
    const count = len / elem_size;
    const ptr: [*]T = @ptrCast(@alignCast(region.ptr + off));
    return ptr[0..count];
}

pub fn mapSliceConst(comptime T: type, region: []align(std.heap.page_size_min) const u8, entry: SectionEntry) LoadError![]const T {
    const elem_size = @sizeOf(T);
    if (entry.byte_len % elem_size != 0) return error.CorruptFile;
    const off: usize = @intCast(entry.offset);
    const len: usize = @intCast(entry.byte_len);
    const count = len / elem_size;
    const ptr: [*]const T = @ptrCast(@alignCast(region.ptr + off));
    return ptr[0..count];
}

pub fn mapAligned64(comptime T: type, region: []align(std.heap.page_size_min) u8, entry: SectionEntry) LoadError![]align(64) T {
    const elem_size = @sizeOf(T);
    if (entry.byte_len % elem_size != 0) return error.CorruptFile;
    const off: usize = @intCast(entry.offset);
    const len: usize = @intCast(entry.byte_len);
    const count = len / elem_size;
    const ptr: [*]align(64) T = @ptrCast(@alignCast(region.ptr + off));
    return ptr[0..count];
}
