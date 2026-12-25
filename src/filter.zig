const std = @import("std");
const mem = std.mem;
const math = std.math;
const persistence = @import("persistence.zig");

pub const TAG_NONE: u32 = 0xFFFF_FFFF;
pub const ZONE_BLOCK_SIZE: usize = 1024;
pub const FILTER_BLOB_MAGIC: [4]u8 = .{ 'Z', 'F', 'L', 'T' };
pub const FILTER_BLOB_VERSION: u32 = 1;

pub const MetaValue = union(enum) {
    str: []const u8,
    int: i64,
    float: f64,
    bool_val: bool,
};

pub const MetaEntry = struct {
    key: []const u8,
    value: MetaValue,
};

pub const NumOp = enum(u8) {
    eq,
    ne,
    lt,
    le,
    gt,
    ge,
};

pub const FilterExpr = union(enum) {
    all,
    none,
    eq_str: struct { field: []const u8, value: []const u8 },
    ne_str: struct { field: []const u8, value: []const u8 },
    in_str: struct { field: []const u8, values: []const []const u8 },
    cmp_i64: struct { field: []const u8, op: NumOp, value: i64 },
    in_i64: struct { field: []const u8, values: []const i64 },
    cmp_f64: struct { field: []const u8, op: NumOp, value: f64 },
    in_f64: struct { field: []const u8, values: []const f64 },
    exists: struct { field: []const u8, expected: bool },
    allowed_ids: []const u64,
    and_expr: []const FilterExpr,
    or_expr: []const FilterExpr,
    not_expr: *const FilterExpr,
};

pub inline fn wordsForSlots(slots: usize) usize {
    return (slots + 63) / 64;
}

inline fn setBit(bits: []u64, idx: usize) void {
    bits[idx >> 6] |= (@as(u64, 1) << @as(u6, @intCast(idx & 63)));
}

inline fn clearBit(bits: []u64, idx: usize) void {
    bits[idx >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(idx & 63)));
}

inline fn testBit(bits: []const u64, idx: usize) bool {
    return (bits[idx >> 6] & (@as(u64, 1) << @as(u6, @intCast(idx & 63)))) != 0;
}

inline fn alignUp8(n: usize) usize {
    return (n + 7) & ~@as(usize, 7);
}

pub const TagField = struct {
    name: []u8,
    // Mutable mode storage
    values: std.ArrayList([]u8),
    val_map: std.StringHashMap(u32),
    bitsets: std.ArrayList([]u64),
    slot_vals: []u32,
    word_cap: usize,
    // Zero-copy mmap mode storage (sorted by value string for O(log V) lookup)
    borrowed: bool,
    mmap_name: []const u8,
    mmap_val_offsets: []const u32,
    mmap_val_bytes: []const u8,
    mmap_bitsets: []const u64,
    mmap_word_len: usize,

    fn initMutable(allocator: mem.Allocator, name: []const u8, slot_cap: usize) !TagField {
        const name_copy = try allocator.dupe(u8, name);
        errdefer allocator.free(name_copy);
        const wcap = wordsForSlots(slot_cap);
        const svals: []u32 = if (slot_cap > 0) blk: {
            const s = try allocator.alloc(u32, slot_cap);
            @memset(s, TAG_NONE);
            break :blk s;
        } else &[_]u32{};
        return .{
            .name = name_copy,
            .values = std.ArrayList([]u8).init(allocator),
            .val_map = std.StringHashMap(u32).init(allocator),
            .bitsets = std.ArrayList([]u64).init(allocator),
            .slot_vals = svals,
            .word_cap = wcap,
            .borrowed = false,
            .mmap_name = name_copy,
            .mmap_val_offsets = &[_]u32{},
            .mmap_val_bytes = &[_]u8{},
            .mmap_bitsets = &[_]u64{},
            .mmap_word_len = 0,
        };
    }

    fn deinit(self: *TagField, allocator: mem.Allocator) void {
        if (!self.borrowed) {
            allocator.free(self.name);
            for (self.values.items) |v| allocator.free(v);
            for (self.bitsets.items) |bs| {
                if (bs.len > 0) allocator.free(bs);
            }
            if (self.slot_vals.len > 0) allocator.free(self.slot_vals);
        }
        self.values.deinit();
        self.val_map.deinit();
        self.bitsets.deinit();
    }

    pub fn fieldName(self: *const TagField) []const u8 {
        return if (self.borrowed) self.mmap_name else self.name;
    }

    fn ensureSlotCap(self: *TagField, allocator: mem.Allocator, new_slot_cap: usize) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        const new_wcap = wordsForSlots(new_slot_cap);
        if (new_slot_cap > self.slot_vals.len) {
            const grown = try allocator.alloc(u32, new_slot_cap);
            if (self.slot_vals.len > 0) {
                @memcpy(grown[0..self.slot_vals.len], self.slot_vals);
                allocator.free(self.slot_vals);
            }
            @memset(grown[self.slot_vals.len..], TAG_NONE);
            self.slot_vals = grown;
        }
        if (new_wcap > self.word_cap) {
            for (self.bitsets.items) |*bs| {
                const grown = try allocator.alloc(u64, new_wcap);
                @memset(grown, 0);
                if (bs.len > 0) {
                    @memcpy(grown[0..bs.len], bs.*);
                    allocator.free(bs.*);
                }
                bs.* = grown;
            }
            self.word_cap = new_wcap;
        }
    }

    fn getOrCreateValId(self: *TagField, allocator: mem.Allocator, val: []const u8) !u32 {
        if (self.val_map.get(val)) |id| return id;
        const id: u32 = @intCast(self.values.items.len);
        const dup = try allocator.dupe(u8, val);
        errdefer allocator.free(dup);
        const bs: []u64 = if (self.word_cap > 0) blk: {
            const b = try allocator.alloc(u64, self.word_cap);
            @memset(b, 0);
            break :blk b;
        } else &[_]u64{};
        errdefer if (bs.len > 0) allocator.free(bs);

        try self.values.append(dup);
        errdefer _ = self.values.pop();
        try self.bitsets.append(bs);
        errdefer _ = self.bitsets.pop();
        try self.val_map.put(dup, id);
        return id;
    }

    fn setSlot(self: *TagField, allocator: mem.Allocator, slot: usize, val: []const u8) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        self.clearSlot(slot);
        const vid = try self.getOrCreateValId(allocator, val);
        self.slot_vals[slot] = vid;
        setBit(self.bitsets.items[vid], slot);
    }

    fn clearSlot(self: *TagField, slot: usize) void {
        if (self.borrowed or slot >= self.slot_vals.len) return;
        const prev = self.slot_vals[slot];
        if (prev != TAG_NONE) {
            clearBit(self.bitsets.items[prev], slot);
            self.slot_vals[slot] = TAG_NONE;
        }
    }

    fn cloneSlot(self: *TagField, src: usize, dst: usize) void {
        if (self.borrowed or src >= self.slot_vals.len or dst >= self.slot_vals.len) return;
        self.clearSlot(dst);
        const vid = self.slot_vals[src];
        if (vid != TAG_NONE) {
            self.slot_vals[dst] = vid;
            setBit(self.bitsets.items[vid], dst);
        }
    }

    fn lookupBitset(self: *const TagField, val: []const u8) ?[]const u64 {
        if (self.borrowed) {
            if (self.mmap_val_offsets.len <= 1) return null;
            const n_vals = self.mmap_val_offsets.len - 1;
            var lo: usize = 0;
            var hi: usize = n_vals;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                const s0 = self.mmap_val_offsets[mid];
                const s1 = self.mmap_val_offsets[mid + 1];
                const candidate = self.mmap_val_bytes[s0..s1];
                switch (mem.order(u8, val, candidate)) {
                    .lt => hi = mid,
                    .gt => lo = mid + 1,
                    .eq => return self.mmap_bitsets[mid * self.mmap_word_len ..][0..self.mmap_word_len],
                }
            }
            return null;
        } else {
            const vid = self.val_map.get(val) orelse return null;
            return self.bitsets.items[vid];
        }
    }

    fn fillPresentBits(self: *const TagField, out: []u64) void {
        @memset(out, 0);
        if (self.borrowed) {
            if (self.mmap_val_offsets.len <= 1) return;
            const n_vals = self.mmap_val_offsets.len - 1;
            const n_words = @min(out.len, self.mmap_word_len);
            for (0..n_vals) |vid| {
                const bs = self.mmap_bitsets[vid * self.mmap_word_len ..][0..n_words];
                for (0..n_words) |w| out[w] |= bs[w];
            }
        } else {
            for (self.bitsets.items) |bs| {
                const n_words = @min(out.len, bs.len);
                for (0..n_words) |w| out[w] |= bs[w];
            }
        }
    }

    fn reorder(self: *TagField, allocator: mem.Allocator, order: []const usize) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        const n = order.len;
        if (n == 0) return;
        const new_svals = try allocator.alloc(u32, self.slot_vals.len);
        defer allocator.free(new_svals);
        @memset(new_svals, TAG_NONE);
        for (order, 0..) |old_slot, new_slot| {
            if (old_slot < self.slot_vals.len) {
                new_svals[new_slot] = self.slot_vals[old_slot];
            }
        }
        // Preserve any slots beyond order.len if present
        if (n < self.slot_vals.len) {
            @memcpy(new_svals[n..], self.slot_vals[n..]);
        }
        @memcpy(self.slot_vals, new_svals);

        for (self.bitsets.items) |bs| @memset(bs, 0);
        for (self.slot_vals, 0..) |vid, s| {
            if (vid != TAG_NONE) setBit(self.bitsets.items[vid], s);
        }
    }

    fn compactLive(self: *TagField, allocator: mem.Allocator, live_slots: []const usize) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        const new_n = live_slots.len;
        const new_cap = @max(new_n, 64);
        const new_wcap = wordsForSlots(new_cap);

        const new_svals = try allocator.alloc(u32, new_cap);
        @memset(new_svals, TAG_NONE);
        for (live_slots, 0..) |old_slot, new_slot| {
            if (old_slot < self.slot_vals.len) {
                new_svals[new_slot] = self.slot_vals[old_slot];
            }
        }
        if (self.slot_vals.len > 0) allocator.free(self.slot_vals);
        self.slot_vals = new_svals;

        for (self.bitsets.items) |*bs| {
            const fresh = try allocator.alloc(u64, new_wcap);
            @memset(fresh, 0);
            if (bs.len > 0) allocator.free(bs.*);
            bs.* = fresh;
        }
        self.word_cap = new_wcap;

        for (0..new_n) |s| {
            const vid = self.slot_vals[s];
            if (vid != TAG_NONE) setBit(self.bitsets.items[vid], s);
        }
    }
};

pub fn NumericField(comptime T: type) type {
    return struct {
        const Self = @This();

        name: []u8,
        values: []T,
        present: []u64,
        word_cap: usize,
        // Lazy zone maps (min/max per ZONE_BLOCK_SIZE slots)
        zone_min: []T,
        zone_max: []T,
        zone_count: usize,
        zone_dirty: bool,
        // Zero-copy mmap mode
        borrowed: bool,
        mmap_name: []const u8,
        mmap_values: []const T,
        mmap_present: []const u64,

        fn initMutable(allocator: mem.Allocator, name: []const u8, slot_cap: usize) !Self {
            const name_copy = try allocator.dupe(u8, name);
            errdefer allocator.free(name_copy);
            const wcap = wordsForSlots(slot_cap);
            const vals: []T = if (slot_cap > 0) blk: {
                const v = try allocator.alloc(T, slot_cap);
                @memset(v, 0);
                break :blk v;
            } else &[_]T{};
            errdefer if (vals.len > 0) allocator.free(vals);
            const pres: []u64 = if (wcap > 0) blk: {
                const p = try allocator.alloc(u64, wcap);
                @memset(p, 0);
                break :blk p;
            } else &[_]u64{};
            return .{
                .name = name_copy,
                .values = vals,
                .present = pres,
                .word_cap = wcap,
                .zone_min = &[_]T{},
                .zone_max = &[_]T{},
                .zone_count = 0,
                .zone_dirty = true,
                .borrowed = false,
                .mmap_name = name_copy,
                .mmap_values = &[_]T{},
                .mmap_present = &[_]u64{},
            };
        }

        fn deinit(self: *Self, allocator: mem.Allocator) void {
            if (!self.borrowed) {
                allocator.free(self.name);
                if (self.values.len > 0) allocator.free(self.values);
                if (self.present.len > 0) allocator.free(self.present);
            }
            if (self.zone_min.len > 0) allocator.free(self.zone_min);
            if (self.zone_max.len > 0) allocator.free(self.zone_max);
        }

        pub fn fieldName(self: *const Self) []const u8 {
            return if (self.borrowed) self.mmap_name else self.name;
        }

        fn valuesSlice(self: *const Self) []const T {
            return if (self.borrowed) self.mmap_values else self.values;
        }

        fn presentSlice(self: *const Self) []const u64 {
            return if (self.borrowed) self.mmap_present else self.present;
        }

        fn ensureSlotCap(self: *Self, allocator: mem.Allocator, new_slot_cap: usize) !void {
            if (self.borrowed) return error.ReadOnlyIndex;
            const new_wcap = wordsForSlots(new_slot_cap);
            if (new_slot_cap > self.values.len) {
                const grown = try allocator.alloc(T, new_slot_cap);
                if (self.values.len > 0) {
                    @memcpy(grown[0..self.values.len], self.values);
                    allocator.free(self.values);
                }
                @memset(grown[self.values.len..], 0);
                self.values = grown;
            }
            if (new_wcap > self.word_cap) {
                const grown = try allocator.alloc(u64, new_wcap);
                @memset(grown, 0);
                if (self.present.len > 0) {
                    @memcpy(grown[0..self.present.len], self.present);
                    allocator.free(self.present);
                }
                self.present = grown;
                self.word_cap = new_wcap;
            }
        }

        fn setSlot(self: *Self, slot: usize, val: T) void {
            if (self.borrowed) return;
            self.values[slot] = val;
            setBit(self.present, slot);
            self.zone_dirty = true;
        }

        fn clearSlot(self: *Self, slot: usize) void {
            if (self.borrowed or slot >= self.values.len) return;
            if (testBit(self.present, slot)) {
                clearBit(self.present, slot);
                self.zone_dirty = true;
            }
        }

        fn cloneSlot(self: *Self, src: usize, dst: usize) void {
            if (self.borrowed or src >= self.values.len or dst >= self.values.len) return;
            if (testBit(self.present, src)) {
                self.values[dst] = self.values[src];
                setBit(self.present, dst);
                self.zone_dirty = true;
            } else {
                self.clearSlot(dst);
            }
        }

        fn reorder(self: *Self, allocator: mem.Allocator, order: []const usize) !void {
            if (self.borrowed) return error.ReadOnlyIndex;
            const n = order.len;
            if (n == 0) return;
            const new_vals = try allocator.alloc(T, n);
            defer allocator.free(new_vals);
            const nw = wordsForSlots(n);
            const new_pres = try allocator.alloc(u64, nw);
            defer allocator.free(new_pres);
            @memset(new_pres, 0);

            for (order, 0..) |old_slot, new_slot| {
                if (old_slot < self.values.len and testBit(self.present, old_slot)) {
                    new_vals[new_slot] = self.values[old_slot];
                    setBit(new_pres, new_slot);
                } else {
                    new_vals[new_slot] = 0;
                }
            }
            @memcpy(self.values[0..n], new_vals);
            // Clear bits in 0..n and copy back
            for (0..n) |s| {
                if (testBit(new_pres, s)) {
                    setBit(self.present, s);
                } else {
                    clearBit(self.present, s);
                }
            }
            self.zone_dirty = true;
        }

        fn compactLive(self: *Self, allocator: mem.Allocator, live_slots: []const usize) !void {
            if (self.borrowed) return error.ReadOnlyIndex;
            const new_n = live_slots.len;
            const new_cap = @max(new_n, 64);
            const new_wcap = wordsForSlots(new_cap);

            const new_vals = try allocator.alloc(T, new_cap);
            @memset(new_vals, 0);
            const new_pres = try allocator.alloc(u64, new_wcap);
            @memset(new_pres, 0);

            for (live_slots, 0..) |old_slot, new_slot| {
                if (old_slot < self.values.len and testBit(self.present, old_slot)) {
                    new_vals[new_slot] = self.values[old_slot];
                    setBit(new_pres, new_slot);
                }
            }
            if (self.values.len > 0) allocator.free(self.values);
            if (self.present.len > 0) allocator.free(self.present);
            self.values = new_vals;
            self.present = new_pres;
            self.word_cap = new_wcap;
            self.zone_dirty = true;
        }

        inline fn matchCmp(v: T, op: NumOp, target: T) bool {
            return switch (op) {
                .eq => v == target,
                .ne => v != target,
                .lt => v < target,
                .le => v <= target,
                .gt => v > target,
                .ge => v >= target,
            };
        }

        inline fn evalCmpSimd(comptime op: NumOp, vals: []const T, pres: []const u64, target: T, limit: usize, out: []u64, comptime and_in_place: bool) void {
            const V = @Vector(8, T);
            const tvec: V = @splat(target);
            const full_words = limit / 64;
            const max_full = @min(full_words, @min(pres.len, out.len));

            for (0..max_full) |w| {
                const active = if (and_in_place) (out[w] & pres[w]) else pres[w];
                if (active == 0) {
                    out[w] = 0;
                    continue;
                }
                const base = w * 64;
                var word: u64 = 0;
                inline for (0..8) |g| {
                    const v: V = vals[base + g * 8 ..][0..8].*;
                    const cmp: @Vector(8, bool) = switch (op) {
                        .eq => v == tvec,
                        .ne => v != tvec,
                        .lt => v < tvec,
                        .le => v <= tvec,
                        .gt => v > tvec,
                        .ge => v >= tvec,
                    };
                    const m: u8 = @bitCast(cmp);
                    word |= @as(u64, m) << @as(u6, @intCast(g * 8));
                }
                out[w] = word & active;
            }

            // Tail word (< 64 slots)
            const rem = limit & 63;
            if (rem != 0 and full_words < pres.len and full_words < out.len) {
                const w = full_words;
                var p = if (and_in_place) (out[w] & pres[w]) else pres[w];
                var res: u64 = 0;
                const base = w * 64;
                while (p != 0) {
                    const bit: u6 = @intCast(@ctz(p));
                    p &= p - 1;
                    const idx = base + bit;
                    if (idx < limit and matchCmp(vals[idx], op, target)) {
                        res |= (@as(u64, 1) << bit);
                    }
                }
                out[w] = res;
            }

            const written_words = wordsForSlots(limit);
            if (written_words < out.len) {
                @memset(out[written_words..], 0);
            }
        }

        fn evalCmp(self: *const Self, op: NumOp, target: T, total_slots: usize, out: []u64) void {
            const vals = self.valuesSlice();
            const pres = self.presentSlice();
            const limit = @min(total_slots, vals.len);
            if (limit == 0 or pres.len == 0) {
                @memset(out, 0);
                return;
            }
            switch (op) {
                .eq => evalCmpSimd(.eq, vals, pres, target, limit, out, false),
                .ne => evalCmpSimd(.ne, vals, pres, target, limit, out, false),
                .lt => evalCmpSimd(.lt, vals, pres, target, limit, out, false),
                .le => evalCmpSimd(.le, vals, pres, target, limit, out, false),
                .gt => evalCmpSimd(.gt, vals, pres, target, limit, out, false),
                .ge => evalCmpSimd(.ge, vals, pres, target, limit, out, false),
            }
        }

        fn evalCmpAnd(self: *const Self, op: NumOp, target: T, total_slots: usize, out: []u64) void {
            const vals = self.valuesSlice();
            const pres = self.presentSlice();
            const limit = @min(total_slots, vals.len);
            if (limit == 0 or pres.len == 0) {
                @memset(out, 0);
                return;
            }
            switch (op) {
                .eq => evalCmpSimd(.eq, vals, pres, target, limit, out, true),
                .ne => evalCmpSimd(.ne, vals, pres, target, limit, out, true),
                .lt => evalCmpSimd(.lt, vals, pres, target, limit, out, true),
                .le => evalCmpSimd(.le, vals, pres, target, limit, out, true),
                .gt => evalCmpSimd(.gt, vals, pres, target, limit, out, true),
                .ge => evalCmpSimd(.ge, vals, pres, target, limit, out, true),
            }
        }

        fn evalIn(self: *const Self, targets: []const T, total_slots: usize, out: []u64) void {
            @memset(out, 0);
            if (targets.len == 0) return;
            const vals = self.valuesSlice();
            const pres = self.presentSlice();
            const limit = @min(total_slots, vals.len);
            const n_words = wordsForSlots(limit);
            if (n_words == 0 or pres.len == 0) return;
            const max_w = @min(n_words, @min(pres.len, out.len));

            for (0..max_w) |w| {
                var p = pres[w];
                if (p == 0) continue;
                const base = w * 64;
                var res: u64 = 0;
                while (p != 0) {
                    const bit: u6 = @intCast(@ctz(p));
                    p &= p - 1;
                    const idx = base + bit;
                    if (idx < limit) {
                        const v = vals[idx];
                        for (targets) |t| {
                            if (v == t) {
                                res |= (@as(u64, 1) << bit);
                                break;
                            }
                        }
                    }
                }
                out[w] = res;
            }
        }
    };
}

pub const Int64Field = NumericField(i64);
pub const Float64Field = NumericField(f64);

pub const FilterStore = struct {
    allocator: mem.Allocator,
    slot_cap: usize,
    borrowed: bool,
    tag_fields: std.ArrayList(TagField),
    i64_fields: std.ArrayList(Int64Field),
    f64_fields: std.ArrayList(Float64Field),

    pub fn init(allocator: mem.Allocator) FilterStore {
        return .{
            .allocator = allocator,
            .slot_cap = 0,
            .borrowed = false,
            .tag_fields = std.ArrayList(TagField).init(allocator),
            .i64_fields = std.ArrayList(Int64Field).init(allocator),
            .f64_fields = std.ArrayList(Float64Field).init(allocator),
        };
    }

    pub fn deinit(self: *FilterStore) void {
        for (self.tag_fields.items) |*f| f.deinit(self.allocator);
        for (self.i64_fields.items) |*f| f.deinit(self.allocator);
        for (self.f64_fields.items) |*f| f.deinit(self.allocator);
        self.tag_fields.deinit();
        self.i64_fields.deinit();
        self.f64_fields.deinit();
    }

    pub fn hasFields(self: *const FilterStore) bool {
        return self.tag_fields.items.len > 0 or self.i64_fields.items.len > 0 or self.f64_fields.items.len > 0;
    }

    pub fn ensureCapacity(self: *FilterStore, needed_slots: usize) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        if (needed_slots <= self.slot_cap) return;
        var new_cap = @max(self.slot_cap, 64);
        while (new_cap < needed_slots) new_cap *= 2;
        for (self.tag_fields.items) |*f| try f.ensureSlotCap(self.allocator, new_cap);
        for (self.i64_fields.items) |*f| try f.ensureSlotCap(self.allocator, new_cap);
        for (self.f64_fields.items) |*f| try f.ensureSlotCap(self.allocator, new_cap);
        self.slot_cap = new_cap;
    }

    fn findTagField(self: *const FilterStore, name: []const u8) ?usize {
        for (self.tag_fields.items, 0..) |*f, i| {
            if (mem.eql(u8, f.fieldName(), name)) return i;
        }
        return null;
    }

    fn findI64Field(self: *const FilterStore, name: []const u8) ?usize {
        for (self.i64_fields.items, 0..) |*f, i| {
            if (mem.eql(u8, f.fieldName(), name)) return i;
        }
        return null;
    }

    fn findF64Field(self: *const FilterStore, name: []const u8) ?usize {
        for (self.f64_fields.items, 0..) |*f, i| {
            if (mem.eql(u8, f.fieldName(), name)) return i;
        }
        return null;
    }

    fn getOrCreateTagField(self: *FilterStore, name: []const u8) !*TagField {
        if (self.findTagField(name)) |idx| return &self.tag_fields.items[idx];
        const field = try TagField.initMutable(self.allocator, name, self.slot_cap);
        try self.tag_fields.append(field);
        return &self.tag_fields.items[self.tag_fields.items.len - 1];
    }

    fn getOrCreateI64Field(self: *FilterStore, name: []const u8) !*Int64Field {
        if (self.findI64Field(name)) |idx| return &self.i64_fields.items[idx];
        const field = try Int64Field.initMutable(self.allocator, name, self.slot_cap);
        try self.i64_fields.append(field);
        return &self.i64_fields.items[self.i64_fields.items.len - 1];
    }

    fn getOrCreateF64Field(self: *FilterStore, name: []const u8) !*Float64Field {
        if (self.findF64Field(name)) |idx| return &self.f64_fields.items[idx];
        const field = try Float64Field.initMutable(self.allocator, name, self.slot_cap);
        try self.f64_fields.append(field);
        return &self.f64_fields.items[self.f64_fields.items.len - 1];
    }

    pub fn setSlotEntries(self: *FilterStore, slot: usize, entries: []const MetaEntry) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        try self.ensureCapacity(slot + 1);
        self.clearSlot(slot);
        for (entries) |entry| {
            switch (entry.value) {
                .str => |s| {
                    const f = try self.getOrCreateTagField(entry.key);
                    try f.setSlot(self.allocator, slot, s);
                },
                .bool_val => |b| {
                    const f = try self.getOrCreateTagField(entry.key);
                    try f.setSlot(self.allocator, slot, if (b) "true" else "false");
                },
                .int => |v| {
                    // If this field already exists as f64, keep it unified in f64
                    if (self.findF64Field(entry.key)) |fi| {
                        self.f64_fields.items[fi].setSlot(slot, @floatFromInt(v));
                    } else {
                        const f = try self.getOrCreateI64Field(entry.key);
                        f.setSlot(slot, v);
                    }
                },
                .float => |v| {
                    // If this field already exists as i64, promote/mirror to f64
                    if (self.findI64Field(entry.key)) |ii| {
                        try self.promoteI64ToF64(ii);
                        const fi = self.findF64Field(entry.key).?;
                        self.f64_fields.items[fi].setSlot(slot, v);
                    } else {
                        const f = try self.getOrCreateF64Field(entry.key);
                        f.setSlot(slot, v);
                    }
                },
            }
        }
    }

    fn promoteI64ToF64(self: *FilterStore, i64_idx: usize) !void {
        var old = self.i64_fields.orderedRemove(i64_idx);
        defer old.deinit(self.allocator);
        var f = try Float64Field.initMutable(self.allocator, old.name, self.slot_cap);
        errdefer f.deinit(self.allocator);
        const limit = @min(old.values.len, f.values.len);
        const wlimit = @min(old.present.len, f.present.len);
        if (wlimit > 0) @memcpy(f.present[0..wlimit], old.present[0..wlimit]);
        for (0..limit) |s| {
            if (testBit(f.present, s)) {
                f.values[s] = @floatFromInt(old.values[s]);
            }
        }
        try self.f64_fields.append(f);
    }

    pub fn setSlotFromJsonValue(self: *FilterStore, slot: usize, val: std.json.Value) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        if (val == .null) return;
        if (val != .object) return error.InvalidMetadata;
        try self.ensureCapacity(slot + 1);
        self.clearSlot(slot);
        var it = val.object.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            switch (kv.value_ptr.*) {
                .null => {},
                .string => |s| {
                    const f = try self.getOrCreateTagField(key);
                    try f.setSlot(self.allocator, slot, s);
                },
                .bool => |b| {
                    const f = try self.getOrCreateTagField(key);
                    try f.setSlot(self.allocator, slot, if (b) "true" else "false");
                },
                .integer => |v| {
                    if (self.findF64Field(key)) |fi| {
                        self.f64_fields.items[fi].setSlot(slot, @floatFromInt(v));
                    } else {
                        const f = try self.getOrCreateI64Field(key);
                        f.setSlot(slot, v);
                    }
                },
                .float => |v| {
                    if (self.findI64Field(key)) |ii| {
                        try self.promoteI64ToF64(ii);
                        const fi = self.findF64Field(key).?;
                        self.f64_fields.items[fi].setSlot(slot, v);
                    } else {
                        const f = try self.getOrCreateF64Field(key);
                        f.setSlot(slot, v);
                    }
                },
                .number_string => |ns| {
                    if (std.fmt.parseInt(i64, ns, 10)) |iv| {
                        if (self.findF64Field(key)) |fi| {
                            self.f64_fields.items[fi].setSlot(slot, @floatFromInt(iv));
                        } else {
                            const f = try self.getOrCreateI64Field(key);
                            f.setSlot(slot, iv);
                        }
                    } else |_| {
                        const fv = std.fmt.parseFloat(f64, ns) catch return error.InvalidMetadata;
                        if (self.findI64Field(key)) |ii| {
                            try self.promoteI64ToF64(ii);
                            const fi = self.findF64Field(key).?;
                            self.f64_fields.items[fi].setSlot(slot, fv);
                        } else {
                            const f = try self.getOrCreateF64Field(key);
                            f.setSlot(slot, fv);
                        }
                    }
                },
                else => return error.InvalidMetadata,
            }
        }
    }

    pub fn setSlotJson(self: *FilterStore, slot: usize, json_bytes: []const u8) !void {
        if (json_bytes.len == 0) return;
        const parsed = std.json.parseFromSlice(std.json.Value, self.allocator, json_bytes, .{}) catch return error.InvalidMetadata;
        defer parsed.deinit();
        try self.setSlotFromJsonValue(slot, parsed.value);
    }

    pub fn setBatchJson(self: *FilterStore, start_slot: usize, count: usize, json_bytes: []const u8) !void {
        if (json_bytes.len == 0 or count == 0) return;
        const parsed = std.json.parseFromSlice(std.json.Value, self.allocator, json_bytes, .{}) catch return error.InvalidMetadata;
        defer parsed.deinit();
        if (parsed.value != .array or parsed.value.array.items.len != count) {
            return error.InvalidMetadata;
        }
        try self.ensureCapacity(start_slot + count);
        for (parsed.value.array.items, 0..) |item, i| {
            try self.setSlotFromJsonValue(start_slot + i, item);
        }
    }

    pub fn clearSlot(self: *FilterStore, slot: usize) void {
        if (self.borrowed) return;
        for (self.tag_fields.items) |*f| f.clearSlot(slot);
        for (self.i64_fields.items) |*f| f.clearSlot(slot);
        for (self.f64_fields.items) |*f| f.clearSlot(slot);
    }

    pub fn cloneSlot(self: *FilterStore, src: usize, dst: usize) !void {
        if (self.borrowed) return error.ReadOnlyIndex;
        try self.ensureCapacity(dst + 1);
        for (self.tag_fields.items) |*f| f.cloneSlot(src, dst);
        for (self.i64_fields.items) |*f| f.cloneSlot(src, dst);
        for (self.f64_fields.items) |*f| f.cloneSlot(src, dst);
    }

    pub fn reorder(self: *FilterStore, order: []const usize) !void {
        if (self.borrowed or !self.hasFields()) return;
        for (self.tag_fields.items) |*f| try f.reorder(self.allocator, order);
        for (self.i64_fields.items) |*f| try f.reorder(self.allocator, order);
        for (self.f64_fields.items) |*f| try f.reorder(self.allocator, order);
    }

    pub fn compactLive(self: *FilterStore, live_slots: []const usize) !void {
        if (self.borrowed or !self.hasFields()) return;
        for (self.tag_fields.items) |*f| try f.compactLive(self.allocator, live_slots);
        for (self.i64_fields.items) |*f| try f.compactLive(self.allocator, live_slots);
        for (self.f64_fields.items) |*f| try f.compactLive(self.allocator, live_slots);
        self.slot_cap = @max(live_slots.len, 64);
    }

    /// Evaluate `expr` into `out_bits[0..wordsForSlots(total_slots)]` masked by `live_mask`.
    /// Returns the exact count of matching live slots.
    pub fn evaluate(
        self: *const FilterStore,
        scratch_alloc: mem.Allocator,
        expr: *const FilterExpr,
        total_slots: usize,
        live_mask: []const u64,
        ext_lookup: anytype,
        out_bits: []u64,
    ) !usize {
        const n_words = wordsForSlots(total_slots);
        std.debug.assert(out_bits.len >= n_words);
        try self.evalNode(scratch_alloc, expr, total_slots, live_mask, ext_lookup, out_bits[0..n_words]);

        // Always mask by live_mask and clear tail bits beyond total_slots
        const tail_bits: u6 = @intCast(total_slots & 63);
        const tail_mask: u64 = if (tail_bits == 0) ~@as(u64, 0) else (@as(u64, 1) << tail_bits) - 1;
        var count: usize = 0;
        for (0..n_words) |w| {
            var word = out_bits[w] & live_mask[w];
            if (w + 1 == n_words) word &= tail_mask;
            out_bits[w] = word;
            count += @popCount(word);
        }
        return count;
    }

    fn evalNode(
        self: *const FilterStore,
        scratch_alloc: mem.Allocator,
        expr: *const FilterExpr,
        total_slots: usize,
        live_mask: []const u64,
        ext_lookup: anytype,
        out: []u64,
    ) !void {
        const n_words = out.len;
        switch (expr.*) {
            .all => {
                @memcpy(out, live_mask[0..n_words]);
            },
            .none => {
                @memset(out, 0);
            },
            .eq_str => |p| {
                @memset(out, 0);
                const fi = self.findTagField(p.field) orelse return;
                const bs = self.tag_fields.items[fi].lookupBitset(p.value) orelse return;
                const copy_w = @min(n_words, bs.len);
                @memcpy(out[0..copy_w], bs[0..copy_w]);
            },
            .ne_str => |p| {
                @memcpy(out, live_mask[0..n_words]);
                const fi = self.findTagField(p.field) orelse return;
                const bs = self.tag_fields.items[fi].lookupBitset(p.value) orelse return;
                const copy_w = @min(n_words, bs.len);
                for (0..copy_w) |w| out[w] &= ~bs[w];
            },
            .in_str => |p| {
                @memset(out, 0);
                const fi = self.findTagField(p.field) orelse return;
                const field = &self.tag_fields.items[fi];
                for (p.values) |v| {
                    const bs = field.lookupBitset(v) orelse continue;
                    const copy_w = @min(n_words, bs.len);
                    for (0..copy_w) |w| out[w] |= bs[w];
                }
            },
            .cmp_i64 => |p| {
                if (self.findI64Field(p.field)) |fi| {
                    self.i64_fields.items[fi].evalCmp(p.op, p.value, total_slots, out);
                } else if (self.findF64Field(p.field)) |fi| {
                    self.f64_fields.items[fi].evalCmp(p.op, @floatFromInt(p.value), total_slots, out);
                } else {
                    @memset(out, 0);
                }
            },
            .in_i64 => |p| {
                if (self.findI64Field(p.field)) |fi| {
                    self.i64_fields.items[fi].evalIn(p.values, total_slots, out);
                } else if (self.findF64Field(p.field)) |fi| {
                    const fvals = try scratch_alloc.alloc(f64, p.values.len);
                    defer scratch_alloc.free(fvals);
                    for (p.values, 0..) |iv, i| fvals[i] = @floatFromInt(iv);
                    self.f64_fields.items[fi].evalIn(fvals, total_slots, out);
                } else {
                    @memset(out, 0);
                }
            },
            .cmp_f64 => |p| {
                if (self.findF64Field(p.field)) |fi| {
                    self.f64_fields.items[fi].evalCmp(p.op, p.value, total_slots, out);
                } else if (self.findI64Field(p.field)) |fi| {
                    // Evaluate float comparison against i64 column accurately
                    @memset(out, 0);
                    const field = &self.i64_fields.items[fi];
                    const vals = field.valuesSlice();
                    const pres = field.presentSlice();
                    const limit = @min(total_slots, vals.len);
                    const max_w = @min(n_words, pres.len);
                    for (0..max_w) |w| {
                        var pr = pres[w];
                        if (pr == 0) continue;
                        const base = w * 64;
                        var res: u64 = 0;
                        while (pr != 0) {
                            const bit: u6 = @intCast(@ctz(pr));
                            pr &= pr - 1;
                            const idx = base + bit;
                            if (idx < limit) {
                                const fv: f64 = @floatFromInt(vals[idx]);
                                if (Float64Field.matchCmp(fv, p.op, p.value)) {
                                    res |= (@as(u64, 1) << bit);
                                }
                            }
                        }
                        out[w] = res;
                    }
                } else {
                    @memset(out, 0);
                }
            },
            .in_f64 => |p| {
                if (self.findF64Field(p.field)) |fi| {
                    self.f64_fields.items[fi].evalIn(p.values, total_slots, out);
                } else if (self.findI64Field(p.field)) |fi| {
                    @memset(out, 0);
                    const field = &self.i64_fields.items[fi];
                    const vals = field.valuesSlice();
                    const pres = field.presentSlice();
                    const limit = @min(total_slots, vals.len);
                    const max_w = @min(n_words, pres.len);
                    for (0..max_w) |w| {
                        var pr = pres[w];
                        if (pr == 0) continue;
                        const base = w * 64;
                        var res: u64 = 0;
                        while (pr != 0) {
                            const bit: u6 = @intCast(@ctz(pr));
                            pr &= pr - 1;
                            const idx = base + bit;
                            if (idx < limit) {
                                const fv: f64 = @floatFromInt(vals[idx]);
                                for (p.values) |tv| {
                                    if (fv == tv) {
                                        res |= (@as(u64, 1) << bit);
                                        break;
                                    }
                                }
                            }
                        }
                        out[w] = res;
                    }
                } else {
                    @memset(out, 0);
                }
            },
            .exists => |p| {
                @memset(out, 0);
                if (self.findTagField(p.field)) |fi| {
                    self.tag_fields.items[fi].fillPresentBits(out);
                } else if (self.findI64Field(p.field)) |fi| {
                    const pres = self.i64_fields.items[fi].presentSlice();
                    const cw = @min(n_words, pres.len);
                    @memcpy(out[0..cw], pres[0..cw]);
                } else if (self.findF64Field(p.field)) |fi| {
                    const pres = self.f64_fields.items[fi].presentSlice();
                    const cw = @min(n_words, pres.len);
                    @memcpy(out[0..cw], pres[0..cw]);
                }
                if (!p.expected) {
                    for (0..n_words) |w| out[w] = live_mask[w] & ~out[w];
                }
            },
            .allowed_ids => |ids| {
                @memset(out, 0);
                for (ids) |ext_id| {
                    if (ext_lookup.lookup(ext_id)) |slot| {
                        if (slot < total_slots) setBit(out, slot);
                    }
                }
            },
            .and_expr => |children| {
                if (children.len == 0) {
                    @memcpy(out, live_mask[0..n_words]);
                    return;
                }
                try self.evalNode(scratch_alloc, &children[0], total_slots, live_mask, ext_lookup, out);
                if (children.len == 1) return;
                var tmp_opt: ?[]u64 = null;
                defer if (tmp_opt) |t| scratch_alloc.free(t);
                for (children[1..]) |*child| {
                    // Fast zero-alloc in-place AND for common leaf clauses (tag equality & SIMD numeric ranges)
                    switch (child.*) {
                        .eq_str => |p| {
                            if (self.findTagField(p.field)) |fi| {
                                if (self.tag_fields.items[fi].lookupBitset(p.value)) |bs| {
                                    const cw = @min(n_words, bs.len);
                                    for (0..cw) |w| out[w] &= bs[w];
                                    if (cw < n_words) @memset(out[cw..n_words], 0);
                                } else {
                                    @memset(out, 0);
                                    return;
                                }
                            } else {
                                @memset(out, 0);
                                return;
                            }
                        },
                        .ne_str => |p| {
                            if (self.findTagField(p.field)) |fi| {
                                if (self.tag_fields.items[fi].lookupBitset(p.value)) |bs| {
                                    const cw = @min(n_words, bs.len);
                                    for (0..cw) |w| out[w] &= ~bs[w];
                                }
                            }
                        },
                        .cmp_i64 => |p| {
                            if (self.findI64Field(p.field)) |fi| {
                                self.i64_fields.items[fi].evalCmpAnd(p.op, p.value, total_slots, out);
                            } else if (self.findF64Field(p.field)) |fi| {
                                self.f64_fields.items[fi].evalCmpAnd(p.op, @floatFromInt(p.value), total_slots, out);
                            } else {
                                @memset(out, 0);
                                return;
                            }
                        },
                        .cmp_f64 => |p| {
                            if (self.findF64Field(p.field)) |fi| {
                                self.f64_fields.items[fi].evalCmpAnd(p.op, p.value, total_slots, out);
                            } else {
                                const tmp = tmp_opt orelse blk: {
                                    const t = try scratch_alloc.alloc(u64, n_words);
                                    tmp_opt = t;
                                    break :blk t;
                                };
                                try self.evalNode(scratch_alloc, child, total_slots, live_mask, ext_lookup, tmp);
                                for (0..n_words) |w| out[w] &= tmp[w];
                            }
                        },
                        else => {
                            const tmp = tmp_opt orelse blk: {
                                const t = try scratch_alloc.alloc(u64, n_words);
                                tmp_opt = t;
                                break :blk t;
                            };
                            try self.evalNode(scratch_alloc, child, total_slots, live_mask, ext_lookup, tmp);
                            for (0..n_words) |w| out[w] &= tmp[w];
                        },
                    }
                    var any: u64 = 0;
                    for (0..n_words) |w| any |= out[w];
                    if (any == 0) break;
                }
            },
            .or_expr => |children| {
                @memset(out, 0);
                if (children.len == 0) return;
                try self.evalNode(scratch_alloc, &children[0], total_slots, live_mask, ext_lookup, out);
                if (children.len == 1) return;
                const tmp = try scratch_alloc.alloc(u64, n_words);
                defer scratch_alloc.free(tmp);
                for (children[1..]) |*child| {
                    try self.evalNode(scratch_alloc, child, total_slots, live_mask, ext_lookup, tmp);
                    for (0..n_words) |w| out[w] |= tmp[w];
                }
            },
            .not_expr => |child| {
                try self.evalNode(scratch_alloc, child, total_slots, live_mask, ext_lookup, out);
                for (0..n_words) |w| out[w] = live_mask[w] & ~out[w];
            },
        }
    }

    // ── Zero-copy binary serialization for .zector persistence ──

    const BlobHeader = extern struct {
        magic: [4]u8,
        version: u32,
        slot_count: u32,
        word_len: u32,
        num_tag_fields: u32,
        num_i64_fields: u32,
        num_f64_fields: u32,
        reserved: u32,
    };

    comptime {
        if (@sizeOf(BlobHeader) != 32) @compileError("FilterStore.BlobHeader must be 32 bytes");
    }

    /// Compute exact byte length of the serialized `filter_blob` section for `slot_count` slots.
    pub fn serializedByteLen(self: *const FilterStore, slot_count: usize) u64 {
        if (!self.hasFields()) return 0;
        const wlen = wordsForSlots(slot_count);
        var total: u64 = @sizeOf(BlobHeader);

        for (self.tag_fields.items) |*f| {
            const name = f.fieldName();
            total += 8 + alignUp8(name.len); // name_len(u32) + num_vals(u32) + name
            const n_vals = if (f.borrowed)
                (if (f.mmap_val_offsets.len > 0) f.mmap_val_offsets.len - 1 else 0)
            else
                f.values.items.len;
            const offsets_bytes = (n_vals + 1) * @sizeOf(u32);
            var str_bytes: usize = 0;
            if (f.borrowed) {
                str_bytes = f.mmap_val_bytes.len;
            } else {
                for (f.values.items) |v| str_bytes += v.len;
            }
            total += alignUp8(offsets_bytes);
            total += 8 + alignUp8(str_bytes); // str_bytes(u64) + raw strings
            total += @as(u64, n_vals) * @as(u64, wlen) * @sizeOf(u64);
        }

        for (self.i64_fields.items) |*f| {
            const name = f.fieldName();
            total += 8 + alignUp8(name.len);
            total += @as(u64, wlen) * @sizeOf(u64);
            total += @as(u64, slot_count) * @sizeOf(i64);
        }

        for (self.f64_fields.items) |*f| {
            const name = f.fieldName();
            total += 8 + alignUp8(name.len);
            total += @as(u64, wlen) * @sizeOf(u64);
            total += @as(u64, slot_count) * @sizeOf(f64);
        }

        return total;
    }

    const PAD8: [8]u8 = .{0} ** 8;

    fn writePad8(sw: *persistence.SectionWriter, len: usize) !void {
        const rem = len & 7;
        if (rem != 0) try sw.writeAll(PAD8[0 .. 8 - rem]);
    }

    pub fn writeSerialized(self: *const FilterStore, scratch_alloc: mem.Allocator, slot_count: usize, sw: *persistence.SectionWriter) !void {
        if (!self.hasFields()) return;
        const wlen = wordsForSlots(slot_count);

        const hdr = BlobHeader{
            .magic = FILTER_BLOB_MAGIC,
            .version = FILTER_BLOB_VERSION,
            .slot_count = @intCast(slot_count),
            .word_len = @intCast(wlen),
            .num_tag_fields = @intCast(self.tag_fields.items.len),
            .num_i64_fields = @intCast(self.i64_fields.items.len),
            .num_f64_fields = @intCast(self.f64_fields.items.len),
            .reserved = 0,
        };
        try sw.writeAll(mem.asBytes(&hdr));

        // Tag fields (write values sorted lexicographically so mmap binary search works in O(log V))
        for (self.tag_fields.items) |*f| {
            const name = f.fieldName();
            if (f.borrowed) {
                const n_vals: usize = if (f.mmap_val_offsets.len > 0) f.mmap_val_offsets.len - 1 else 0;
                const fh = [2]u32{ @intCast(name.len), @intCast(n_vals) };
                try sw.writeAll(mem.asBytes(&fh));
                try sw.writeAll(name);
                try writePad8(sw, name.len);

                try sw.writeAll(mem.sliceAsBytes(f.mmap_val_offsets[0 .. n_vals + 1]));
                try writePad8(sw, (n_vals + 1) * @sizeOf(u32));

                const sb_len: u64 = @intCast(f.mmap_val_bytes.len);
                try sw.writeAll(mem.asBytes(&sb_len));
                try sw.writeAll(f.mmap_val_bytes);
                try writePad8(sw, f.mmap_val_bytes.len);

                for (0..n_vals) |vid| {
                    const src_bs = f.mmap_bitsets[vid * f.mmap_word_len ..][0..f.mmap_word_len];
                    const cw = @min(wlen, src_bs.len);
                    if (cw > 0) try sw.writeAll(mem.sliceAsBytes(src_bs[0..cw]));
                    for (cw..wlen) |_| {
                        const zero: u64 = 0;
                        try sw.writeAll(mem.asBytes(&zero));
                    }
                }
            } else {
                const n_vals = f.values.items.len;
                const order = try scratch_alloc.alloc(usize, n_vals);
                defer scratch_alloc.free(order);
                for (0..n_vals) |i| order[i] = i;

                const SortCtx = struct {
                    vals: []const []u8,
                    fn lessThan(ctx: @This(), a: usize, b: usize) bool {
                        return mem.order(u8, ctx.vals[a], ctx.vals[b]) == .lt;
                    }
                };
                std.sort.pdq(usize, order, SortCtx{ .vals = f.values.items }, SortCtx.lessThan);

                const fh = [2]u32{ @intCast(name.len), @intCast(n_vals) };
                try sw.writeAll(mem.asBytes(&fh));
                try sw.writeAll(name);
                try writePad8(sw, name.len);

                const offsets = try scratch_alloc.alloc(u32, n_vals + 1);
                defer scratch_alloc.free(offsets);
                var running: u32 = 0;
                for (order, 0..) |orig_id, i| {
                    offsets[i] = running;
                    running += @intCast(f.values.items[orig_id].len);
                }
                offsets[n_vals] = running;
                try sw.writeAll(mem.sliceAsBytes(offsets));
                try writePad8(sw, offsets.len * @sizeOf(u32));

                const sb_len: u64 = running;
                try sw.writeAll(mem.asBytes(&sb_len));
                for (order) |orig_id| {
                    try sw.writeAll(f.values.items[orig_id]);
                }
                try writePad8(sw, @intCast(sb_len));

                for (order) |orig_id| {
                    const bs = f.bitsets.items[orig_id];
                    const cw = @min(wlen, bs.len);
                    if (cw > 0) try sw.writeAll(mem.sliceAsBytes(bs[0..cw]));
                    for (cw..wlen) |_| {
                        const zero: u64 = 0;
                        try sw.writeAll(mem.asBytes(&zero));
                    }
                }
            }
        }

        // Int64 fields
        for (self.i64_fields.items) |*f| {
            const name = f.fieldName();
            const fh = [2]u32{ @intCast(name.len), 0 };
            try sw.writeAll(mem.asBytes(&fh));
            try sw.writeAll(name);
            try writePad8(sw, name.len);

            const pres = f.presentSlice();
            const cw = @min(wlen, pres.len);
            if (cw > 0) try sw.writeAll(mem.sliceAsBytes(pres[0..cw]));
            for (cw..wlen) |_| {
                const zero: u64 = 0;
                try sw.writeAll(mem.asBytes(&zero));
            }

            const vals = f.valuesSlice();
            const cv = @min(slot_count, vals.len);
            if (cv > 0) try sw.writeAll(mem.sliceAsBytes(vals[0..cv]));
            for (cv..slot_count) |_| {
                const zero: i64 = 0;
                try sw.writeAll(mem.asBytes(&zero));
            }
        }

        // Float64 fields
        for (self.f64_fields.items) |*f| {
            const name = f.fieldName();
            const fh = [2]u32{ @intCast(name.len), 0 };
            try sw.writeAll(mem.asBytes(&fh));
            try sw.writeAll(name);
            try writePad8(sw, name.len);

            const pres = f.presentSlice();
            const cw = @min(wlen, pres.len);
            if (cw > 0) try sw.writeAll(mem.sliceAsBytes(pres[0..cw]));
            for (cw..wlen) |_| {
                const zero: u64 = 0;
                try sw.writeAll(mem.asBytes(&zero));
            }

            const vals = f.valuesSlice();
            const cv = @min(slot_count, vals.len);
            if (cv > 0) try sw.writeAll(mem.sliceAsBytes(vals[0..cv]));
            for (cv..slot_count) |_| {
                const zero: f64 = 0.0;
                try sw.writeAll(mem.asBytes(&zero));
            }
        }
    }

    /// Zero-copy bind of `FilterStore` directly over an mmap'd 64-byte-aligned `filter_blob`.
    pub fn fromMmap(allocator: mem.Allocator, blob: []align(64) const u8, expected_slots: usize) !FilterStore {
        if (blob.len < @sizeOf(BlobHeader)) return error.CorruptFile;
        var hdr: BlobHeader = undefined;
        @memcpy(mem.asBytes(&hdr), blob[0..@sizeOf(BlobHeader)]);
        if (!mem.eql(u8, &hdr.magic, &FILTER_BLOB_MAGIC)) return error.CorruptFile;
        if (hdr.version != FILTER_BLOB_VERSION) return error.UnsupportedFormatVersion;
        if (hdr.slot_count != expected_slots) return error.CorruptFile;
        const wlen: usize = hdr.word_len;
        if (wlen != wordsForSlots(expected_slots)) return error.CorruptFile;

        var store = FilterStore.init(allocator);
        errdefer store.deinit();
        store.borrowed = true;
        store.slot_cap = expected_slots;

        var pos: usize = @sizeOf(BlobHeader);
        const take = struct {
            fn bytes(buf: []const u8, cursor: *usize, n: usize) ![]const u8 {
                if (n > buf.len - cursor.*) return error.CorruptFile;
                const s = buf[cursor.* .. cursor.* + n];
                cursor.* += n;
                return s;
            }
            fn skipPad8(buf: []const u8, cursor: *usize, len: usize) !void {
                const rem = len & 7;
                if (rem != 0) {
                    const pad = 8 - rem;
                    if (pad > buf.len - cursor.*) return error.CorruptFile;
                    cursor.* += pad;
                }
            }
        };

        // Tag fields
        try store.tag_fields.ensureTotalCapacity(hdr.num_tag_fields);
        for (0..hdr.num_tag_fields) |_| {
            const fh_bytes = try take.bytes(blob, &pos, 8);
            const fh: [2]u32 = mem.bytesToValue([2]u32, fh_bytes[0..8]);
            const name_len: usize = fh[0];
            const n_vals: usize = fh[1];
            const name = try take.bytes(blob, &pos, name_len);
            try take.skipPad8(blob, &pos, name_len);

            const off_bytes_len = (n_vals + 1) * @sizeOf(u32);
            const off_raw = try take.bytes(blob, &pos, off_bytes_len);
            try take.skipPad8(blob, &pos, off_bytes_len);
            const offsets: []const u32 = @as([*]const u32, @ptrCast(@alignCast(off_raw.ptr)))[0 .. n_vals + 1];

            const sb_len_bytes = try take.bytes(blob, &pos, 8);
            const sb_len: usize = @intCast(mem.bytesToValue(u64, sb_len_bytes[0..8]));
            const val_bytes = try take.bytes(blob, &pos, sb_len);
            try take.skipPad8(blob, &pos, sb_len);

            // Validate offset table monotonicity
            if (offsets[0] != 0 or offsets[n_vals] != sb_len) return error.CorruptFile;
            for (0..n_vals) |i| {
                if (offsets[i] > offsets[i + 1]) return error.CorruptFile;
            }

            const bs_count = std.math.mul(usize, n_vals, wlen) catch return error.CorruptFile;
            const bs_bytes_len = std.math.mul(usize, bs_count, @sizeOf(u64)) catch return error.CorruptFile;
            const bs_raw = try take.bytes(blob, &pos, bs_bytes_len);
            const bitsets: []const u64 = if (bs_count > 0)
                @as([*]const u64, @ptrCast(@alignCast(bs_raw.ptr)))[0..bs_count]
            else
                &[_]u64{};

            store.tag_fields.appendAssumeCapacity(.{
                .name = &[_]u8{},
                .values = std.ArrayList([]u8).init(allocator),
                .val_map = std.StringHashMap(u32).init(allocator),
                .bitsets = std.ArrayList([]u64).init(allocator),
                .slot_vals = &[_]u32{},
                .word_cap = wlen,
                .borrowed = true,
                .mmap_name = name,
                .mmap_val_offsets = offsets,
                .mmap_val_bytes = val_bytes,
                .mmap_bitsets = bitsets,
                .mmap_word_len = wlen,
            });
        }

        // Int64 fields
        try store.i64_fields.ensureTotalCapacity(hdr.num_i64_fields);
        for (0..hdr.num_i64_fields) |_| {
            const fh_bytes = try take.bytes(blob, &pos, 8);
            const fh: [2]u32 = mem.bytesToValue([2]u32, fh_bytes[0..8]);
            const name_len: usize = fh[0];
            const name = try take.bytes(blob, &pos, name_len);
            try take.skipPad8(blob, &pos, name_len);

            const pres_raw = try take.bytes(blob, &pos, wlen * @sizeOf(u64));
            const pres: []const u64 = if (wlen > 0)
                @as([*]const u64, @ptrCast(@alignCast(pres_raw.ptr)))[0..wlen]
            else
                &[_]u64{};

            const vals_raw = try take.bytes(blob, &pos, expected_slots * @sizeOf(i64));
            const vals: []const i64 = if (expected_slots > 0)
                @as([*]const i64, @ptrCast(@alignCast(vals_raw.ptr)))[0..expected_slots]
            else
                &[_]i64{};

            store.i64_fields.appendAssumeCapacity(.{
                .name = &[_]u8{},
                .values = &[_]i64{},
                .present = &[_]u64{},
                .word_cap = wlen,
                .zone_min = &[_]i64{},
                .zone_max = &[_]i64{},
                .zone_count = 0,
                .zone_dirty = true,
                .borrowed = true,
                .mmap_name = name,
                .mmap_values = vals,
                .mmap_present = pres,
            });
        }

        // Float64 fields
        try store.f64_fields.ensureTotalCapacity(hdr.num_f64_fields);
        for (0..hdr.num_f64_fields) |_| {
            const fh_bytes = try take.bytes(blob, &pos, 8);
            const fh: [2]u32 = mem.bytesToValue([2]u32, fh_bytes[0..8]);
            const name_len: usize = fh[0];
            const name = try take.bytes(blob, &pos, name_len);
            try take.skipPad8(blob, &pos, name_len);

            const pres_raw = try take.bytes(blob, &pos, wlen * @sizeOf(u64));
            const pres: []const u64 = if (wlen > 0)
                @as([*]const u64, @ptrCast(@alignCast(pres_raw.ptr)))[0..wlen]
            else
                &[_]u64{};

            const vals_raw = try take.bytes(blob, &pos, expected_slots * @sizeOf(f64));
            const vals: []const f64 = if (expected_slots > 0)
                @as([*]const f64, @ptrCast(@alignCast(vals_raw.ptr)))[0..expected_slots]
            else
                &[_]f64{};

            store.f64_fields.appendAssumeCapacity(.{
                .name = &[_]u8{},
                .values = &[_]f64{},
                .present = &[_]u64{},
                .word_cap = wlen,
                .zone_min = &[_]f64{},
                .zone_max = &[_]f64{},
                .zone_count = 0,
                .zone_dirty = true,
                .borrowed = true,
                .mmap_name = name,
                .mmap_values = vals,
                .mmap_present = pres,
            });
        }

        if (pos != blob.len) return error.CorruptFile;
        return store;
    }
};

// ── Ergonomic JSON Filter Parser ─────────────────────────────────────────────
// Supports:
//   {"space": "eng", "ts": {">=": 100, "<": 500}}
//   {"tag": {"in": ["a", "b"]}}
//   {"$or": [{"space": "eng"}, {"priority": {">=": 3}}]}
//   {"$and": [...], "$not": {...}}  (also accepts "and"/"or"/"not" and "$eq"/"$ne"/"$lt"/"$lte"/"$gt"/"$gte"/"$in"/"$exists")

pub const FilterParseError = error{
    InvalidFilter,
    OutOfMemory,
};

pub fn parseFilterJson(arena_alloc: mem.Allocator, json_bytes: []const u8) FilterParseError!FilterExpr {
    if (json_bytes.len == 0) return .all;
    const parsed = std.json.parseFromSlice(std.json.Value, arena_alloc, json_bytes, .{}) catch return error.InvalidFilter;
    return parseFilterValue(arena_alloc, parsed.value);
}

fn parseOp(op_str: []const u8) ?NumOp {
    if (mem.eql(u8, op_str, "==") or mem.eql(u8, op_str, "eq") or mem.eql(u8, op_str, "$eq")) return .eq;
    if (mem.eql(u8, op_str, "!=") or mem.eql(u8, op_str, "ne") or mem.eql(u8, op_str, "$ne")) return .ne;
    if (mem.eql(u8, op_str, "<") or mem.eql(u8, op_str, "lt") or mem.eql(u8, op_str, "$lt")) return .lt;
    if (mem.eql(u8, op_str, "<=") or mem.eql(u8, op_str, "lte") or mem.eql(u8, op_str, "$lte")) return .le;
    if (mem.eql(u8, op_str, ">") or mem.eql(u8, op_str, "gt") or mem.eql(u8, op_str, "$gt")) return .gt;
    if (mem.eql(u8, op_str, ">=") or mem.eql(u8, op_str, "gte") or mem.eql(u8, op_str, "$gte")) return .ge;
    return null;
}

fn parseFilterValue(alloc: mem.Allocator, val: std.json.Value) FilterParseError!FilterExpr {
    if (val == .null) return .all;
    if (val != .object) return error.InvalidFilter;
    const obj = val.object;
    if (obj.count() == 0) return .all;

    var clauses = std.ArrayList(FilterExpr).init(alloc);
    var it = obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const v = kv.value_ptr.*;

        if (mem.eql(u8, key, "$and") or mem.eql(u8, key, "and")) {
            if (v != .array) return error.InvalidFilter;
            const children = try alloc.alloc(FilterExpr, v.array.items.len);
            for (v.array.items, 0..) |item, i| {
                children[i] = try parseFilterValue(alloc, item);
            }
            try clauses.append(.{ .and_expr = children });
        } else if (mem.eql(u8, key, "$or") or mem.eql(u8, key, "or")) {
            if (v != .array) return error.InvalidFilter;
            const children = try alloc.alloc(FilterExpr, v.array.items.len);
            for (v.array.items, 0..) |item, i| {
                children[i] = try parseFilterValue(alloc, item);
            }
            try clauses.append(.{ .or_expr = children });
        } else if (mem.eql(u8, key, "$not") or mem.eql(u8, key, "not")) {
            const sub = try alloc.create(FilterExpr);
            sub.* = try parseFilterValue(alloc, v);
            try clauses.append(.{ .not_expr = sub });
        } else {
            try parseFieldClause(alloc, key, v, &clauses);
        }
    }

    if (clauses.items.len == 0) return .all;
    if (clauses.items.len == 1) return clauses.items[0];
    return .{ .and_expr = try clauses.toOwnedSlice() };
}

fn parseFieldClause(alloc: mem.Allocator, field: []const u8, v: std.json.Value, clauses: *std.ArrayList(FilterExpr)) FilterParseError!void {
    switch (v) {
        .string => |s| try clauses.append(.{ .eq_str = .{ .field = field, .value = s } }),
        .bool => |b| try clauses.append(.{ .eq_str = .{ .field = field, .value = if (b) "true" else "false" } }),
        .integer => |iv| try clauses.append(.{ .cmp_i64 = .{ .field = field, .op = .eq, .value = iv } }),
        .float => |fv| try clauses.append(.{ .cmp_f64 = .{ .field = field, .op = .eq, .value = fv } }),
        .number_string => |ns| {
            if (std.fmt.parseInt(i64, ns, 10)) |iv| {
                try clauses.append(.{ .cmp_i64 = .{ .field = field, .op = .eq, .value = iv } });
            } else |_| {
                const fv = std.fmt.parseFloat(f64, ns) catch return error.InvalidFilter;
                try clauses.append(.{ .cmp_f64 = .{ .field = field, .op = .eq, .value = fv } });
            }
        },
        .object => |op_obj| {
            var it = op_obj.iterator();
            while (it.next()) |op_kv| {
                const op_key = op_kv.key_ptr.*;
                const op_val = op_kv.value_ptr.*;
                if (mem.eql(u8, op_key, "in") or mem.eql(u8, op_key, "$in")) {
                    if (op_val != .array) return error.InvalidFilter;
                    const items = op_val.array.items;
                    if (items.len == 0) {
                        try clauses.append(.none);
                        continue;
                    }
                    switch (items[0]) {
                        .string, .bool => {
                            const vals = try alloc.alloc([]const u8, items.len);
                            for (items, 0..) |it_v, i| {
                                vals[i] = switch (it_v) {
                                    .string => |s| s,
                                    .bool => |b| if (b) "true" else "false",
                                    else => return error.InvalidFilter,
                                };
                            }
                            try clauses.append(.{ .in_str = .{ .field = field, .values = vals } });
                        },
                        .integer => {
                            var any_float = false;
                            for (items) |it_v| {
                                if (it_v == .float) any_float = true;
                            }
                            if (any_float) {
                                const vals = try alloc.alloc(f64, items.len);
                                for (items, 0..) |it_v, i| {
                                    vals[i] = switch (it_v) {
                                        .integer => |iv| @floatFromInt(iv),
                                        .float => |fv| fv,
                                        else => return error.InvalidFilter,
                                    };
                                }
                                try clauses.append(.{ .in_f64 = .{ .field = field, .values = vals } });
                            } else {
                                const vals = try alloc.alloc(i64, items.len);
                                for (items, 0..) |it_v, i| {
                                    vals[i] = switch (it_v) {
                                        .integer => |iv| iv,
                                        else => return error.InvalidFilter,
                                    };
                                }
                                try clauses.append(.{ .in_i64 = .{ .field = field, .values = vals } });
                            }
                        },
                        .float => {
                            const vals = try alloc.alloc(f64, items.len);
                            for (items, 0..) |it_v, i| {
                                vals[i] = switch (it_v) {
                                    .integer => |iv| @floatFromInt(iv),
                                    .float => |fv| fv,
                                    else => return error.InvalidFilter,
                                };
                            }
                            try clauses.append(.{ .in_f64 = .{ .field = field, .values = vals } });
                        },
                        else => return error.InvalidFilter,
                    }
                } else if (mem.eql(u8, op_key, "exists") or mem.eql(u8, op_key, "$exists")) {
                    if (op_val != .bool) return error.InvalidFilter;
                    try clauses.append(.{ .exists = .{ .field = field, .expected = op_val.bool } });
                } else if (parseOp(op_key)) |op| {
                    switch (op_val) {
                        .string => |s| {
                            if (op == .eq) {
                                try clauses.append(.{ .eq_str = .{ .field = field, .value = s } });
                            } else if (op == .ne) {
                                try clauses.append(.{ .ne_str = .{ .field = field, .value = s } });
                            } else {
                                return error.InvalidFilter;
                            }
                        },
                        .bool => |b| {
                            const bs = if (b) "true" else "false";
                            if (op == .eq) {
                                try clauses.append(.{ .eq_str = .{ .field = field, .value = bs } });
                            } else if (op == .ne) {
                                try clauses.append(.{ .ne_str = .{ .field = field, .value = bs } });
                            } else {
                                return error.InvalidFilter;
                            }
                        },
                        .integer => |iv| try clauses.append(.{ .cmp_i64 = .{ .field = field, .op = op, .value = iv } }),
                        .float => |fv| try clauses.append(.{ .cmp_f64 = .{ .field = field, .op = op, .value = fv } }),
                        .number_string => |ns| {
                            if (std.fmt.parseInt(i64, ns, 10)) |iv| {
                                try clauses.append(.{ .cmp_i64 = .{ .field = field, .op = op, .value = iv } });
                            } else |_| {
                                const fv = std.fmt.parseFloat(f64, ns) catch return error.InvalidFilter;
                                try clauses.append(.{ .cmp_f64 = .{ .field = field, .op = op, .value = fv } });
                            }
                        },
                        else => return error.InvalidFilter,
                    }
                } else {
                    return error.InvalidFilter;
                }
            }
        },
        else => return error.InvalidFilter,
    }
}

test "FilterStore basic tags, numeric ranges, boolean combinators, and mmap roundtrip" {
    const allocator = std.testing.allocator;
    var store = FilterStore.init(allocator);
    defer store.deinit();

    try store.setSlotJson(0, "{\"space\":\"eng\",\"ts\":100,\"score\":0.9,\"active\":true}");
    try store.setSlotJson(1, "{\"space\":\"eng\",\"ts\":200,\"score\":0.4,\"active\":false}");
    try store.setSlotJson(2, "{\"space\":\"sales\",\"ts\":300,\"score\":0.8,\"active\":true}");
    try store.setSlotJson(3, "{\"space\":\"infra\",\"ts\":150,\"score\":0.7}");

    const live_mask = [_]u64{0b1111};
    var out = [_]u64{0};
    const DummyLookup = struct {
        pub fn lookup(_: @This(), ext_id: u64) ?usize {
            return if (ext_id < 4) @intCast(ext_id) else null;
        }
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    // Compound AND: space == "eng" AND ts >= 150
    const e1 = try parseFilterJson(arena.allocator(), "{\"space\":\"eng\",\"ts\":{\">=\":150}}");
    const c1 = try store.evaluate(allocator, &e1, 4, &live_mask, DummyLookup{}, &out);
    try std.testing.expectEqual(@as(usize, 1), c1);
    try std.testing.expectEqual(@as(u64, 0b0010), out[0]);

    // OR + NOT: (space in ["sales", "infra"]) AND NOT (ts < 200)
    const e2 = try parseFilterJson(arena.allocator(), "{\"space\":{\"in\":[\"sales\",\"infra\"]},\"$not\":{\"ts\":{\"<\":200}}}");
    const c2 = try store.evaluate(allocator, &e2, 4, &live_mask, DummyLookup{}, &out);
    try std.testing.expectEqual(@as(usize, 1), c2);
    try std.testing.expectEqual(@as(u64, 0b0100), out[0]);

    // Serialize + zero-copy fromMmap roundtrip
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const f = try tmp_dir.dir.createFile("filter.bin", .{ .read = true, .truncate = true });
    defer f.close();
    var sw = persistence.SectionWriter.init(f);
    const expected_len = store.serializedByteLen(4);
    try store.writeSerialized(allocator, 4, &sw);
    try std.testing.expectEqual(expected_len, sw.written);

    try f.seekTo(0);
    const blob = try allocator.alignedAlloc(u8, 64, @intCast(expected_len));
    defer allocator.free(blob);
    const n_read = try f.readAll(blob);
    try std.testing.expectEqual(expected_len, n_read);

    var mapped = try FilterStore.fromMmap(allocator, blob, 4);
    defer mapped.deinit();

    const c1_m = try mapped.evaluate(allocator, &e1, 4, &live_mask, DummyLookup{}, &out);
    try std.testing.expectEqual(@as(usize, 1), c1_m);
    try std.testing.expectEqual(@as(u64, 0b0010), out[0]);

    const c2_m = try mapped.evaluate(allocator, &e2, 4, &live_mask, DummyLookup{}, &out);
    try std.testing.expectEqual(@as(usize, 1), c2_m);
    try std.testing.expectEqual(@as(u64, 0b0100), out[0]);
}
