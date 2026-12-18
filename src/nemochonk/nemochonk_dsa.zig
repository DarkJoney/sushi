//! NemoChonk DSA: NoPE sparse MQA (16 query heads sharing one K/V head of 256) picked by a lightning indexer, and the
//! per-request cache it reads, after the official reference (`indexer.py`, `sparse_mqa.py`, `sparse_mqa_fp8_cache.py`):
//! - Each token appends its K/V row (checkpoint FP8 528-byte rows, or BF16 for a teacher) and, on a `full` layer, its
//!   indexer key (FP8 132-byte rows, or BF16).
//! - A `full` layer scores every visible key `sum_h w_h * relu(q_h . k)` in f32 and keeps the top-k per row (ties to
//!   the lower position); `shared` reuses the latest `full` layer's picks, `off` attends every visible key.
//! - A row seeing at most top-k keys picks them all, in order, so it attends exactly as the dense path does.
//! - The fused CUDA numerics are followed: power-of-two FP8 scales, f32 scores and base-2 online softmax over fixed
//!   64-key splits; the softmax weights stay f32 where the Triton kernel rounds them to bf16 before `P @ V`. A row's
//!   output depends only on its own keys: decode, verify, prefill and joined rows agree bit for bit.
//! The caller projects q/k/v and the indexer inputs (LayerNorms included); this module owns the cache rows.
const std = @import("std");
const api = @import("../tensor/api.zig");
const config = @import("nemochonk_config.zig");
const kern = @import("nemochonk_dsa_kernels.zig");
const Arr = api.Arr;

pub const Sharing = config.Sharing;
pub const specs = kern.specs;

pub const Error = error{NemochonkDsaShape};

/// The indexer's selection buffers: a row tile's f32 scores over a chunk of at most `keys` keys and its running and
/// merged picks (`topk` i32 positions and f32 scores each) within `bytes` (one row at least), so they never grow with
/// the context.
pub const ScoreLimits = struct {
    bytes: u64,
    keys: u32,

    /// Rows a score launch takes and keys a row it scores, for `rows` rows whose widest sees `widest` keys.
    pub fn tile(l: ScoreLimits, rows: u32, widest: u32, topk: u32) struct { rows: u32, keys: u32 } {
        const keys = @max(1, @min(widest, l.keys));
        return .{ .rows = @intCast(std.math.clamp(l.bytes / rowBytes(keys, topk), 1, rows)), .keys = keys };
    }

    /// A tile row's bytes: its chunk's scores and two sets of picks.
    pub fn rowBytes(keys: u32, topk: u32) u64 {
        return 4 * @as(u64, keys) + 16 * @as(u64, topk);
    }

    /// The most bytes a row tile holds, whatever the context: `bytes`, or one row of a full chunk when that is more.
    pub fn tileBytes(l: ScoreLimits, topk: u32) u64 {
        return @max(l.bytes, rowBytes(l.keys, topk));
    }
};

pub const score_limits: ScoreLimits = .{ .bytes = 64 << 20, .keys = 1 << 16 };

/// Keys a wide FP8 prefill dequantizes to its bf16 workspace at most: a deeper request attends the FP8 rows directly
/// (the same bits), so the workspace never grows with the context.
pub const workspace_keys: u32 = 1 << 16;

/// The bf16 workspace bytes an attention of `rows` rows of one request may hold (`attendGroup`).
pub fn workspaceBytes(g: Geometry, rows: u32) u64 {
    if (!g.fp8_kv or rows < 2) return 0;
    return @min(@as(u64, rows) * 256, workspace_keys) * 4 * g.head_dim;
}

pub const Geometry = struct {
    q_heads: u32,
    head_dim: u32,
    idx_heads: u32,
    idx_dim: u32,
    topk: u32,
    fp8_kv: bool,
    fp8_index: bool,
    q_amax_floor: f32 = 0,
    k_amax_floor: f32 = 0,
    kv_scale_floor: f32 = 0,

    /// The geometry of a layer with `dsa` (the trunk's or the MTP head's).
    pub fn of(c: *const config.Config, dsa: config.Dsa) Geometry {
        return .{
            .q_heads = c.num_attention_heads,
            .head_dim = c.head_dim,
            .idx_heads = dsa.n_heads,
            .idx_dim = dsa.head_dim,
            .topk = dsa.topk,
            .fp8_kv = dsa.fp8_kv_cache,
            .fp8_index = dsa.fp8_indexer,
            .q_amax_floor = dsa.q_amax_floor,
            .k_amax_floor = dsa.k_amax_floor,
            .kv_scale_floor = dsa.kv_scale_floor,
        };
    }

    pub fn check(g: Geometry) Error!void {
        const d = g.head_dim;
        if (d < 32 or d > 256 or d % 32 != 0 or d % g.kvGroup() != 0) return error.NemochonkDsaShape;
        if (!kern.attnFits(@intCast(g.q_heads), @intCast(d))) return error.NemochonkDsaShape;
        if (g.idx_dim < 32 or g.idx_dim > kern.max_group or g.idx_dim % 32 != 0) return error.NemochonkDsaShape;
        if (g.idx_heads == 0 or g.idx_heads > 64 or g.idx_heads * g.idx_dim > 4096 or g.topk == 0) return error.NemochonkDsaShape;
    }

    /// Values per K/V scale: 128, or the whole head when narrower.
    pub fn kvGroup(g: Geometry) u32 {
        return @min(g.head_dim, kern.max_group);
    }

    /// A cached token's K/V bytes: `[K e4m3 | V e4m3 | f32 scales]` (528 at D 256) or bf16 `[K | V]`.
    pub fn kvRowBytes(g: Geometry) u32 {
        return if (g.fp8_kv) 2 * g.head_dim + 4 * (2 * g.head_dim / g.kvGroup()) else 4 * g.head_dim;
    }

    /// A cached token's indexer key bytes: `[e4m3 | f32 scale]` (132 at Di 128) or bf16.
    pub fn indexRowBytes(g: Geometry) u32 {
        return if (g.fp8_index) g.idx_dim + 4 else 2 * g.idx_dim;
    }

    pub fn bytesPerToken(g: Geometry, indexed: bool) u64 {
        return g.kvRowBytes() + if (indexed) g.indexRowBytes() else 0;
    }

    /// `index_head_dim ** -0.5 * index_n_heads ** -0.5`, as the reference forms it in f64.
    pub fn weightScale(g: Geometry) f32 {
        const di: f64 = @floatFromInt(g.idx_dim);
        const hi: f64 = @floatFromInt(g.idx_heads);
        return @floatCast(std.math.pow(f64, di, -0.5) * std.math.pow(f64, hi, -0.5));
    }

    /// The attention scale in base 2, `log2(e) / sqrt(D)`.
    fn scaleLog2(g: Geometry) f32 {
        return @floatCast(std.math.pow(f64, @floatFromInt(g.head_dim), -0.5) * std.math.log2e);
    }

    fn kvShape(g: Geometry) kern.KvShape {
        return .{ .d = @intCast(g.head_dim), .gs = @intCast(g.kvGroup()), .fp8 = g.fp8_kv };
    }

    fn idxShape(g: Geometry) kern.IdxShape {
        return .{ .heads = @intCast(g.idx_heads), .dim = @intCast(g.idx_dim), .fp8 = g.fp8_index };
    }
};

pub const Part = enum { kv, index };

/// One request's DSA rows: K/V rows and, on an indexed (`full`) layer, indexer keys, at rows `[base, base + cap)` of
/// buffers it owns or shares with the other caches of a `Pool` (whose rows one launch serves together).
pub const Cache = struct {
    g: Geometry,
    indexed: bool,
    kv: Arr,
    idx: Arr,
    base: u32 = 0,
    cap: u32,
    len: u32 = 0,
    owned: bool = true,

    pub fn init(g: Geometry, indexed: bool, cap: u32) !Cache {
        try g.check();
        const kv = try api.zerosOnGpu(&.{ @intCast(cap), @intCast(g.kvRowBytes()) }, .uint8);
        errdefer api.free(kv);
        const idx = try api.zerosOnGpu(if (indexed) &.{ @intCast(cap), @intCast(g.indexRowBytes()) } else &.{ 1, 4 }, .uint8);
        return .{ .g = g, .indexed = indexed, .kv = kv, .idx = idx, .cap = cap };
    }

    pub fn deinit(self: *Cache) void {
        if (self.owned) {
            api.free(self.kv);
            api.free(self.idx);
        }
        self.* = undefined;
    }

    /// Room for `cap` tokens, keeping the cached rows; a pooled cache cannot grow past its slot.
    pub fn reserve(self: *Cache, cap: u32) !void {
        if (cap <= self.cap) return;
        if (!self.owned) return error.NemochonkDsaShape;
        var grown = try Cache.init(self.g, self.indexed, cap);
        errdefer grown.deinit();
        if (self.len > 0) {
            inline for (.{ Part.kv, Part.index }) |part| {
                if (part == .kv or self.indexed) {
                    const rows = try self.readRows(part, 0, self.len);
                    defer api.free(rows);
                    try grown.writeRows(part, 0, rows);
                }
            }
        }
        grown.len = self.len;
        self.deinit();
        self.* = grown;
    }

    /// Forgets every token from `n` on.
    pub fn truncate(self: *Cache, n: u32) void {
        std.debug.assert(n <= self.len);
        self.len = n;
    }

    pub fn bytesPerToken(self: *const Cache) u64 {
        return self.g.bytesPerToken(self.indexed);
    }

    fn store(self: *const Cache, part: Part) !Arr {
        if (part == .index and !self.indexed) return error.NemochonkDsaShape;
        return if (part == .kv) self.kv else self.idx;
    }

    /// A copy of tokens `[from, to)`'s raw rows `[to - from, row bytes]` u8, for a prefix checkpoint.
    pub fn readRows(self: *const Cache, part: Part, from: u32, to: u32) !Arr {
        if (from >= to or to > self.len) return error.NemochonkDsaShape;
        const src = try self.store(part);
        const rb = api.getShape(src)[1];
        const view = try api.slice(src, &.{ @intCast(self.base + from), 0 }, &.{ @intCast(self.base + to), rb }, &.{ 1, 1 });
        defer api.free(view);
        const out = try api.copyOwned(view);
        errdefer api.free(out);
        try api.eval(out);
        return out;
    }

    /// Restores raw rows `rows [n, row bytes]` as tokens `[at, at + n)`; the cache then holds `at + n` tokens of the
    /// part's kind. Restore the K/V rows last: they set the token count.
    pub fn writeRows(self: *Cache, part: Part, at: u32, rows: Arr) !void {
        const dst = try self.store(part);
        const sh = api.getShape(rows);
        if (sh.len != 2 or sh[1] != api.getShape(dst)[1] or api.dtype(rows) != .uint8) return error.NemochonkDsaShape;
        const n: u32 = @intCast(sh[0]);
        if (at > self.len or at + n > self.cap) return error.NemochonkDsaShape;
        try kern.put(rows, dst, self.base + at);
        if (part == .kv) self.len = at + n;
    }
};

/// Caches of one geometry sharing buffers, `slots` requests of `cap` tokens each: joined rows of its caches run in
/// one launch per kernel.
pub const Pool = struct {
    g: Geometry,
    indexed: bool,
    kv: Arr,
    idx: Arr,
    cap: u32,
    slots: u32,

    pub fn init(g: Geometry, indexed: bool, slots: u32, cap: u32) !Pool {
        const c = try Cache.init(g, indexed, slots * cap);
        return .{ .g = g, .indexed = indexed, .kv = c.kv, .idx = c.idx, .cap = cap, .slots = slots };
    }

    pub fn deinit(self: *Pool) void {
        api.free(self.kv);
        api.free(self.idx);
        self.* = undefined;
    }

    /// Slot `slot`'s empty cache; it lives as long as the pool.
    pub fn cache(self: *const Pool, slot: u32) Cache {
        std.debug.assert(slot < self.slots);
        return .{ .g = self.g, .indexed = self.indexed, .kv = self.kv, .idx = self.idx, .base = slot * self.cap, .cap = self.cap, .owned = false };
    }
};

/// The keys the latest `full` layer picked for each row of a call, for the `shared` layers after it.
pub const Selection = struct {
    /// `[rows, topk]` i32 cache positions (ascending, -1 past a row's keys); none when every row saw all its keys.
    idx: Arr = api.none,
    rows: u32 = 0,

    pub fn deinit(self: *Selection) void {
        if (self.idx.ctx != null) api.free(self.idx);
        self.* = .{};
    }

    fn dense(self: *const Selection) bool {
        return self.idx.ctx == null;
    }
};

/// One request's rows of a joined call: `rows` consecutive rows appended to `cache`.
pub const Segment = struct { cache: *Cache, rows: u32 };

/// `attendSegments` for one request.
pub fn attend(q: Arr, k: Arr, v: Arr, iq: Arr, ik: Arr, iw: Arr, cache: *Cache, sharing: Sharing, sel: *Selection) !Arr {
    const seg = [_]Segment{.{ .cache = cache, .rows = @intCast(api.getShape(q)[0]) }};
    return attendSegments(q, k, v, iq, ik, iw, &seg, sharing, sel);
}

/// Appends each segment's rows to its cache and attends them causally: `q [T, Hq * D]`, `k`/`v [T, D]` bf16 (one KV
/// head); on a `full` layer `iq [T, Hi * Di]` = `wq_b(LayerNorm(x))`, `ik [T, Di]` = `k_norm(wk(x))` and
/// `iw [T, Hi]` = `weights_proj(x)` (bf16), unused otherwise. `full` replaces `sel` with its picks, `shared` attends
/// `sel`'s (the same rows' picks of the latest `full` layer). Returns the attention output `[T, Hq * D]` bf16; a row
/// computes the same bits whichever segments it is joined with.
pub fn attendSegments(q: Arr, k: Arr, v: Arr, iq: Arr, ik: Arr, iw: Arr, segs: []const Segment, sharing: Sharing, sel: *Selection) !Arr {
    if (segs.len == 0) return error.NemochonkDsaShape;
    const g = segs[0].cache.g;
    var total: u32 = 0;
    var widest: u32 = 0;
    var joined = true;
    for (segs) |s| {
        const c = s.cache;
        if (s.rows == 0 or !std.meta.eql(c.g, g) or c.len + s.rows > c.cap) return error.NemochonkDsaShape;
        if (sharing == .full and !c.indexed) return error.NemochonkDsaShape;
        joined = joined and c.kv.ctx == segs[0].cache.kv.ctx and c.indexed == segs[0].cache.indexed;
        total += s.rows;
        widest = @max(widest, c.len + s.rows);
    }
    try checkRows(q, total, g.q_heads * g.head_dim);
    try checkRows(k, total, g.head_dim);
    try checkRows(v, total, g.head_dim);
    if (sharing == .full) {
        try checkRows(iq, total, g.idx_heads * g.idx_dim);
        try checkRows(ik, total, g.idx_dim);
        try checkRows(iw, total, g.idx_heads);
    }
    if (sharing == .shared and sel.rows != total) return error.NemochonkDsaShape;

    var parts: Parts = .{};
    defer parts.deinit();
    const n_groups = if (joined) 1 else segs.len;
    var row0: u32 = 0;
    for (0..n_groups) |gi| {
        const group = if (joined) segs else segs[gi .. gi + 1];
        const rows = rowsOf(group);
        try appendRows(g, group, row0, rows, total, k, v, ik, sharing == .full);
        row0 += rows;
    }
    for (segs) |s| s.cache.len += s.rows;

    const sparse = switch (sharing) {
        .off => false,
        .full => widest > g.topk,
        .shared => !sel.dense(),
    };
    if (sharing == .full) {
        sel.deinit();
        sel.rows = total;
    }
    row0 = 0;
    for (0..n_groups) |gi| {
        const group = if (joined) segs else segs[gi .. gi + 1];
        const rows = rowsOf(group);
        defer row0 += rows;
        const meta = try metaOf(group, 0);
        defer std.heap.c_allocator.free(meta);
        var picks: ?Arr = null;
        if (sparse and sharing == .full) {
            picks = try select(g, group[0].cache.idx, meta, try parts.rowsOf(iq, row0, rows, total), try parts.rowsOf(iw, row0, rows, total), score_limits);
            try parts.keep(picks.?);
        } else if (sparse) {
            picks = try parts.rowsOf(sel.idx, row0, rows, total);
        }
        try parts.out(try attendGroup(g, group, meta, try parts.rowsOf(q, row0, rows, total), picks));
    }
    if (sparse and sharing == .full) sel.idx = try parts.joinPicks();
    return parts.joinOut();
}

fn checkRows(a: Arr, rows: u32, cols: u32) Error!void {
    const sh = api.getShape(a);
    if (sh.len != 2 or sh[0] != rows or sh[1] != cols or api.dtype(a) != .bfloat16) return error.NemochonkDsaShape;
}

fn rowsOf(group: []const Segment) u32 {
    var n: u32 = 0;
    for (group) |s| n += s.rows;
    return n;
}

/// `{stride, (base, n) per row}` of a group's rows (after their append), `n` a row's visible keys.
fn metaOf(group: []const Segment, stride: i32) ![]i32 {
    const meta = try std.heap.c_allocator.alloc(i32, 1 + 2 * rowsOf(group));
    meta[0] = stride;
    var at: usize = 1;
    for (group) |s| {
        const first = s.cache.len - s.rows;
        for (0..s.rows) |i| {
            meta[at] = @intCast(s.cache.base);
            meta[at + 1] = @intCast(first + i + 1);
            at += 2;
        }
    }
    return meta;
}

fn appendRows(g: Geometry, group: []const Segment, row0: u32, rows: u32, total: u32, k: Arr, v: Arr, ik: Arr, has_idx: bool) !void {
    const dst = try std.heap.c_allocator.alloc(i32, rows);
    defer std.heap.c_allocator.free(dst);
    var at: usize = 0;
    for (group) |s| for (0..s.rows) |i| {
        dst[at] = @intCast(s.cache.base + s.cache.len + i);
        at += 1;
    };
    var parts: Parts = .{};
    defer parts.deinit();
    const c = group[0].cache;
    const ks = try parts.rowsOf(k, row0, rows, total);
    try kern.write(
        ks,
        try parts.rowsOf(v, row0, rows, total),
        if (has_idx) try parts.rowsOf(ik, row0, rows, total) else ks,
        dst,
        c.kv,
        c.idx,
        g.kvShape(),
        g.idxShape(),
        has_idx,
        kern.fp8_max * g.kv_scale_floor,
        g.k_amax_floor,
    );
}

/// The top-k picks `[rows, topk]` of a group's rows from their indexer scores: row tiles over key chunks within
/// `lim`, each chunk's best merged into the picks of the chunks before it.
fn select(g: Geometry, idx: Arr, meta: []i32, iq: Arr, iw: Arr, lim: ScoreLimits) !Arr {
    const rows: u32 = @intCast((meta.len - 1) / 2);
    var widest: u32 = 1;
    for (0..rows) |r| widest = @max(widest, @as(u32, @intCast(meta[2 + 2 * r])));
    const t = lim.tile(rows, widest, g.topk);
    const tm = try std.heap.c_allocator.alloc(i32, 1 + 2 * t.rows);
    defer std.heap.c_allocator.free(tm);
    const cm = try std.heap.c_allocator.alloc(i32, 1 + 2 * t.rows);
    defer std.heap.c_allocator.free(cm);
    var parts: Parts = .{};
    defer parts.deinit();
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += t.rows) {
        const n = @min(t.rows, rows - r0);
        const rm = tm[0 .. 1 + 2 * n];
        @memcpy(rm[1..], meta[1 + 2 * r0 ..][0 .. 2 * n]);
        var keys: u32 = 0;
        for (0..n) |r| keys = @max(keys, @as(u32, @intCast(rm[2 + 2 * r])));
        rm[0] = @intCast(t.keys);
        const qi = try parts.rowsOf(iq, r0, n, rows);
        const wi = try parts.rowsOf(iw, r0, n, rows);
        var best: ?kern.Picks = null;
        defer if (best) |b| b.deinit();
        var c0: u32 = 0;
        while (c0 < keys) : (c0 += t.keys) {
            const ch = cm[0 .. 1 + 2 * n];
            ch[0] = @intCast(@min(t.keys, keys - c0));
            for (0..n) |r| {
                ch[1 + 2 * r] = rm[1 + 2 * r] + @as(i32, @intCast(c0));
                ch[2 + 2 * r] = std.math.clamp(rm[2 + 2 * r] - @as(i32, @intCast(c0)), 0, ch[0]);
            }
            const scores = try kern.score(qi, wi, idx, ch, g.idxShape(), g.weightScale(), g.q_amax_floor);
            defer api.free(scores);
            const next = try kern.topk(scores, best, c0, rm, g.topk);
            if (best) |b| b.deinit();
            best = next;
        }
        const b = best.?;
        best = null;
        api.free(b.scores);
        try parts.out(b.idx);
    }
    return parts.joinOut();
}

/// Attention of a group's rows. A wide FP8 prefill of one request dequantizes its rows once to a bf16 workspace
/// (`num_fp8_prefills`: rows * 256 at least its keys, and at most `workspace_keys` keys); the workspace holds exactly
/// the FP8 rows' values.
fn attendGroup(g: Geometry, group: []const Segment, meta: []i32, q: Arr, picks: ?Arr) !Arr {
    const c = group[0].cache;
    const rows = rowsOf(group);
    if (g.fp8_kv and group.len == 1 and rows > 1 and @as(u64, rows) * 256 >= c.len and c.len <= workspace_keys) {
        const ws = try kern.dequant(c.kv, c.base, c.len, g.kvShape());
        defer api.free(ws);
        var r: usize = 0;
        while (r < rows) : (r += 1) meta[1 + 2 * r] = 0;
        var shape = g.kvShape();
        shape.fp8 = false;
        return kern.attn(q, ws, picks, g.topk, meta, @intCast(g.q_heads), shape, g.scaleLog2());
    }
    return kern.attn(q, c.kv, picks, g.topk, meta, @intCast(g.q_heads), g.kvShape(), g.scaleLog2());
}

/// Arrays a call makes and frees together: row slices of its inputs, and the per-group outputs it joins.
const Parts = struct {
    temps: std.ArrayList(Arr) = .empty,
    outs: std.ArrayList(Arr) = .empty,
    picks: std.ArrayList(Arr) = .empty,

    fn deinit(self: *Parts) void {
        inline for (.{ &self.temps, &self.outs, &self.picks }) |list| {
            for (list.items) |a| api.free(a);
            list.deinit(std.heap.c_allocator);
        }
    }

    /// Rows `[r0, r0 + n)` of `a`, `a` itself when that is all `total` of them.
    fn rowsOf(self: *Parts, a: Arr, r0: u32, n: u32, total: u32) !Arr {
        if (r0 == 0 and n == total) return a;
        const cols = api.getShape(a)[1];
        const s = try api.slice(a, &.{ @intCast(r0), 0 }, &.{ @intCast(r0 + n), cols }, &.{ 1, 1 });
        try add(&self.temps, s);
        return s;
    }

    fn add(list: *std.ArrayList(Arr), a: Arr) !void {
        list.append(std.heap.c_allocator, a) catch |e| {
            api.free(a);
            return e;
        };
    }

    fn out(self: *Parts, a: Arr) !void {
        try add(&self.outs, a);
    }

    fn keep(self: *Parts, a: Arr) !void {
        try add(&self.picks, a);
    }

    fn join(list: *std.ArrayList(Arr)) !Arr {
        if (list.items.len == 1) {
            const a = list.items[0];
            list.clearRetainingCapacity();
            return a;
        }
        return api.concat(list.items, 0);
    }

    fn joinOut(self: *Parts) !Arr {
        return join(&self.outs);
    }

    fn joinPicks(self: *Parts) !Arr {
        return join(&self.picks);
    }
};

const testing = std.testing;
const gpa = testing.allocator;

fn bf16Round(v: f32) f32 {
    const b: u32 = @bitCast(v);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

fn toBf16(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(bf16Round(v))) >> 16);
}

fn fromBf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// `max(amax, floor) / 448` rounded up to a power of two, by frexp rather than the kernels' bit trick.
fn oracleScale(amax: f32, floor_v: f32) f32 {
    const s = @max(amax, floor_v) / 448.0;
    if (s == 0) return 0;
    const fr = std.math.frexp(s);
    return std.math.ldexp(@as(f32, 1.0), if (fr.significand == 0.5) fr.exponent - 1 else fr.exponent);
}

/// The e4m3fn code nearest `x` by search over every finite code, ties to the even code.
fn oracleCode(x: f32) u8 {
    const a: f64 = @abs(x);
    var best: u8 = 0;
    var best_d = std.math.inf(f64);
    for (0..127) |c| {
        const d = @abs(@as(f64, kern.e4m3Value(@intCast(c))) - a);
        if (d < best_d or (d == best_d and c % 2 == 0)) {
            best = @intCast(c);
            best_d = d;
        }
    }
    return best | @as(u8, if (std.math.signbit(x)) 0x80 else 0);
}

fn oracleQuant(vals: []const f32, floor_v: f32, codes: []u8) f32 {
    var amax: f32 = 0;
    for (vals) |x| amax = @max(amax, @abs(x));
    const scale = oracleScale(amax, floor_v);
    const inv: f32 = if (scale == 0) 0 else 1.0 / scale;
    for (vals, codes) |x, *c| c.* = oracleCode(std.math.clamp(x * inv, -448.0, 448.0));
    return scale;
}

/// Host copies of a call's inputs, `[rows, cols]` bf16 each.
const Inputs = struct {
    g: Geometry,
    rows: u32,
    q: []u16,
    k: []u16,
    v: []u16,
    iq: []u16,
    ik: []u16,
    iw: []u16,

    fn init(g: Geometry, rows: u32, seed: u64) !Inputs {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const none: []u16 = @constCast(&[_]u16{});
        var self: Inputs = .{ .g = g, .rows = rows, .q = none, .k = none, .v = none, .iq = none, .ik = none, .iw = none };
        errdefer self.deinit();
        const widths = [_]u32{ g.q_heads * g.head_dim, g.head_dim, g.head_dim, g.idx_heads * g.idx_dim, g.idx_dim, g.idx_heads };
        const scales = [_]f32{ 1.0, 1.0, 2.0, 1.0, 1.0, 1.0 };
        inline for (.{ "q", "k", "v", "iq", "ik", "iw" }, 0..) |name, i| {
            const buf = try gpa.alloc(u16, rows * widths[i]);
            @field(self, name) = buf;
            for (buf) |*x| x.* = toBf16(rnd.floatNorm(f32) * scales[i]);
        }
        return self;
    }

    fn deinit(self: *Inputs) void {
        inline for (.{ "q", "k", "v", "iq", "ik", "iw" }) |name| gpa.free(@field(self, name));
    }

    fn cols(self: *const Inputs, comptime name: []const u8) u32 {
        return @intCast(@field(self, name).len / self.rows);
    }

    fn arrays(self: *const Inputs, r0: u32, n: u32) !Arrays {
        var out: Arrays = .{};
        errdefer out.deinit();
        inline for (.{ "q", "k", "v", "iq", "ik", "iw" }) |name| {
            const c = self.cols(name);
            @field(out, name) = try api.newData(@field(self, name)[r0 * c ..].ptr, &.{ @intCast(n), @intCast(c) }, .bfloat16);
        }
        return out;
    }

    fn rowOf(self: *const Inputs, comptime name: []const u8, r: u32) []const u16 {
        const c = self.cols(name);
        return @field(self, name)[r * c ..][0..c];
    }
};

const Arrays = struct {
    q: Arr = api.none,
    k: Arr = api.none,
    v: Arr = api.none,
    iq: Arr = api.none,
    ik: Arr = api.none,
    iw: Arr = api.none,

    fn deinit(self: *Arrays) void {
        inline for (.{ "q", "k", "v", "iq", "ik", "iw" }) |name| if (@field(self, name).ctx != null) api.free(@field(self, name));
    }
};

/// Attends rows `[r0, r0 + n)` of `in` on `cache`; the caller frees the output.
fn run(in: *const Inputs, r0: u32, n: u32, cache: *Cache, sharing: Sharing, sel: *Selection) !Arr {
    var a = try in.arrays(r0, n);
    defer a.deinit();
    return attend(a.q, a.k, a.v, a.iq, a.ik, a.iw, cache, sharing, sel);
}

/// A cache's K/V and index keys as the f32 values its rows hold.
const Decoded = struct {
    k: []f32,
    v: []f32,
    ik: []f32,
    kscale: []f32,

    fn of(c: *const Cache) !Decoded {
        const g = c.g;
        const d = g.head_dim;
        const n = c.len;
        var self: Decoded = .{ .k = try gpa.alloc(f32, n * d), .v = try gpa.alloc(f32, n * d), .ik = try gpa.alloc(f32, n * g.idx_dim), .kscale = try gpa.alloc(f32, n) };
        errdefer self.deinit();
        const rows = try c.readRows(.kv, 0, n);
        defer api.free(rows);
        const kb = try api.data(u8, rows);
        const rb = g.kvRowBytes();
        for (0..n) |t| {
            const row = kb[t * rb ..][0..rb];
            for (0..2 * d) |e| {
                const val: f32 = if (g.fp8_kv)
                    kern.e4m3Value(row[e]) * @as(f32, @bitCast(std.mem.readInt(u32, row[2 * d + 4 * (e / g.kvGroup()) ..][0..4], .little)))
                else
                    fromBf16(std.mem.readInt(u16, row[2 * e ..][0..2], .little));
                if (e < d) self.k[t * d + e] = val else self.v[t * d + e - d] = val;
            }
        }
        if (c.indexed) {
            const irows = try c.readRows(.index, 0, n);
            defer api.free(irows);
            const ib = try api.data(u8, irows);
            const ir = g.indexRowBytes();
            const di = g.idx_dim;
            for (0..n) |t| {
                const row = ib[t * ir ..][0..ir];
                self.kscale[t] = if (g.fp8_index) @bitCast(std.mem.readInt(u32, row[di..][0..4], .little)) else 1;
                for (0..di) |j| self.ik[t * di + j] = if (g.fp8_index) kern.e4m3Value(row[j]) else fromBf16(std.mem.readInt(u16, row[2 * j ..][0..2], .little));
            }
        }
        return self;
    }

    fn deinit(self: *Decoded) void {
        inline for (.{ "k", "v", "ik", "kscale" }) |name| gpa.free(@field(self, name));
    }
};

/// Row `t`'s indexer scores over keys `[0, n)` in f64: the FP8 indexer quantizes each q head as the reference does.
fn oracleScores(in: *const Inputs, t: u32, dec: *const Decoded, n: u32, out: []f64) void {
    const g = in.g;
    const di = g.idx_dim;
    var qv: [64 * 128]f32 = undefined;
    var w: [64]f32 = undefined;
    const iq = in.rowOf("iq", t);
    const iw = in.rowOf("iw", t);
    for (0..g.idx_heads) |h| {
        var vals: [128]f32 = undefined;
        for (0..di) |j| vals[j] = fromBf16(iq[h * di + j]);
        if (g.fp8_index) {
            var codes: [128]u8 = undefined;
            const scale = oracleQuant(vals[0..di], g.q_amax_floor, codes[0..di]);
            for (0..di) |j| qv[h * di + j] = kern.e4m3Value(codes[j]);
            w[h] = fromBf16(iw[h]) * scale * g.weightScale();
        } else {
            @memcpy(qv[h * di ..][0..di], vals[0..di]);
            w[h] = fromBf16(iw[h]) * g.weightScale();
        }
    }
    for (0..n) |s| {
        var total: f64 = 0;
        for (0..g.idx_heads) |h| {
            var dot: f64 = 0;
            for (0..di) |j| dot += @as(f64, qv[h * di + j]) * dec.ik[s * di + j];
            total += @as(f64, w[h]) * @max(dot, 0);
        }
        out[s] = total * dec.kscale[s];
    }
}

/// The `k` best of `scores[0..n]`, ascending, ties to the lower index, -1 past `n`.
fn oracleTopk(scores: anytype, n: usize, k: usize, out: []i32) !void {
    const ids = try gpa.alloc(usize, n);
    defer gpa.free(ids);
    for (ids, 0..) |*x, i| x.* = i;
    std.mem.sort(usize, ids, scores, struct {
        fn lt(s: @TypeOf(scores), a: usize, b: usize) bool {
            return s[a] > s[b] or (s[a] == s[b] and a < b);
        }
    }.lt);
    const m = @min(n, k);
    std.mem.sort(usize, ids[0..m], {}, std.sort.asc(usize));
    for (out, 0..) |*o, i| o.* = if (i < m) @intCast(ids[i]) else -1;
}

/// Checks row `t`'s attention output `got [Hq * D]` over keys `picks` against f64 attention: each value within its
/// bf16 rounding (2^-8 relative) plus f32 slack, each head within 2e-3 relative in norm.
fn expectAttention(in: *const Inputs, t: u32, dec: *const Decoded, picks: []const i32, got: []const u16) !void {
    const g = in.g;
    const d = g.head_dim;
    const q = in.rowOf("q", t);
    const s = try gpa.alloc(f64, picks.len);
    defer gpa.free(s);
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
    for (0..g.q_heads) |h| {
        var mx = -std.math.inf(f64);
        for (picks, s) |p, *sj| {
            var dot: f64 = 0;
            for (0..d) |c| dot += @as(f64, fromBf16(q[h * d + c])) * dec.k[@as(usize, @intCast(p)) * d + c];
            sj.* = dot * scale;
            mx = @max(mx, sj.*);
        }
        var sum: f64 = 0;
        for (s) |*sj| {
            sj.* = @exp(sj.* - mx);
            sum += sj.*;
        }
        var want: [256]f64 = @splat(0);
        var peak: f64 = 0;
        for (0..d) |c| {
            for (picks, s) |p, sj| want[c] += sj * dec.v[@as(usize, @intCast(p)) * d + c];
            want[c] /= sum;
            peak = @max(peak, @abs(want[c]));
        }
        var err2: f64 = 0;
        var want2: f64 = 0;
        for (0..d) |c| {
            const err = @abs(@as(f64, fromBf16(got[h * d + c])) - want[c]);
            try testing.expect(err <= @abs(want[c]) / 256 + 1e-5 * peak);
            err2 += err * err;
            want2 += want[c] * want[c];
        }
        try testing.expect(@sqrt(err2) <= 2e-3 * @sqrt(want2));
    }
}

fn allKeys(n: u32, buf: []i32) []const i32 {
    for (0..n) |i| buf[i] = @intCast(i);
    return buf[0..n];
}

const tiny: Geometry = .{ .q_heads = 4, .head_dim = 64, .idx_heads = 2, .idx_dim = 32, .topk = 4, .fp8_kv = true, .fp8_index = true };

test "nemochonk DSA: release geometry bills 528-byte K/V rows and 132-byte index rows" {
    var c: config.Config = .{};
    c.mtp.dsa = .{ .fp8_kv_cache = false };
    const g = Geometry.of(&c, c.dsa);
    try g.check();
    try testing.expectEqual(@as(u32, 528), g.kvRowBytes());
    try testing.expectEqual(@as(u32, 132), g.indexRowBytes());
    try testing.expectEqual(@as(u64, 660), g.bytesPerToken(true));
    try testing.expectEqual(@as(u64, 528), g.bytesPerToken(false));
    const mtp = Geometry.of(&c, c.mtp.dsa);
    try testing.expectEqual(@as(u32, 1024), mtp.kvRowBytes());
    try testing.expectEqual(@as(u32, 132), mtp.indexRowBytes());
    try testing.expectEqual(@as(f32, @floatCast(1.0 / @sqrt(512.0))), g.weightScale());
}

test "nemochonk DSA: FP8 K/V and index rows hold the reference's power-of-two scales and e4m3 codes" {
    try api.requireGpu();
    const floors = [_][2]f32{ .{ 0, 0 }, .{ std.math.ldexp(@as(f32, 1), -12), 0.5 } };
    for (floors) |fl| {
        const g: Geometry = .{ .q_heads = 16, .head_dim = 256, .idx_heads = 4, .idx_dim = 128, .topk = 2048, .fp8_kv = true, .fp8_index = true, .kv_scale_floor = fl[0], .k_amax_floor = fl[1] };
        const rows = 5;
        var in = try Inputs.init(g, rows, 11);
        defer in.deinit();
        // Row 1: ties at scale 1 (448 sets it) between e4m3 neighbours, and e4m3 subnormals. Row 2: zeros. Row 3: wide.
        const ties = [_]f32{ 448, 1.0625, 1.1875, -1.0625, std.math.ldexp(@as(f32, 1), -10), 3 * std.math.ldexp(@as(f32, 1), -10), 0.001, -0.004, 300, 17 };
        inline for (.{ "k", "v", "ik" }) |name| {
            const c = in.cols(name);
            const buf = @field(in, name);
            for (0..c) |j| buf[c + j] = toBf16(if (j % 128 < ties.len) ties[j % 128] else 0.01 * @as(f32, @floatFromInt(j % 7)));
            @memset(buf[2 * c ..][0..c], 0);
            for (0..c) |j| buf[3 * c + j] = toBf16(fromBf16(buf[j]) * 1000);
        }
        var cache = try Cache.init(g, true, 8);
        defer cache.deinit();
        var sel: Selection = .{};
        defer sel.deinit();
        const out = try run(&in, 0, rows, &cache, .full, &sel);
        api.free(out);

        const kv = try cache.readRows(.kv, 0, rows);
        defer api.free(kv);
        const idx = try cache.readRows(.index, 0, rows);
        defer api.free(idx);
        try testing.expectEqualSlices(c_int, &.{ rows, 528 }, api.getShape(kv));
        try testing.expectEqualSlices(c_int, &.{ rows, 132 }, api.getShape(idx));
        const kb = try api.data(u8, kv);
        const ib = try api.data(u8, idx);
        for (0..rows) |t| {
            var want: [528]u8 = undefined;
            for (0..4) |grp| {
                const src = if (grp < 2) in.rowOf("k", @intCast(t)) else in.rowOf("v", @intCast(t));
                var vals: [128]f32 = undefined;
                for (0..128) |j| vals[j] = fromBf16(src[(grp % 2) * 128 + j]);
                const scale = oracleQuant(&vals, 448 * fl[0], want[grp * 128 ..][0..128]);
                std.mem.writeInt(u32, want[512 + 4 * grp ..][0..4], @bitCast(scale), .little);
            }
            try testing.expectEqualSlices(u8, &want, kb[t * 528 ..][0..528]);
            var iwant: [132]u8 = undefined;
            var ivals: [128]f32 = undefined;
            for (0..128) |j| ivals[j] = fromBf16(in.rowOf("ik", @intCast(t))[j]);
            const iscale = oracleQuant(&ivals, fl[1], iwant[0..128]);
            std.mem.writeInt(u32, iwant[128..][0..4], @bitCast(iscale), .little);
            try testing.expectEqualSlices(u8, &iwant, ib[t * 132 ..][0..132]);
        }
        // The crafted row's ties round to even: 1.0625 -> 1.0, 1.1875 -> 1.25, 2^-10 -> 0, 3 * 2^-10 -> 2^-8.
        try testing.expectEqual(@as(u8, 0x38), kb[528 + 1]);
        try testing.expectEqual(@as(u8, 0x3A), kb[528 + 2]);
        try testing.expectEqual(@as(u8, 0x00), kb[528 + 4]);
        try testing.expectEqual(@as(u8, 0x02), kb[528 + 5]);
    }
}

/// Row `t`'s output among a call's `out` whose first row is `r0`.
fn rowOut(in: *const Inputs, out: []const u16, r0: u32, t: u32) []const u16 {
    const w = in.g.q_heads * in.g.head_dim;
    return out[(t - r0) * w ..][0..w];
}

test "nemochonk DSA: indexer scores match an f64 oracle and top-k keeps the best keys, ties to the lower position" {
    try api.requireGpu();
    for ([_]bool{ true, false }) |fp8| {
        const g: Geometry = .{ .q_heads = 2, .head_dim = 64, .idx_heads = 4, .idx_dim = 128, .topk = 16, .fp8_kv = true, .fp8_index = fp8 };
        const n = 200;
        var in = try Inputs.init(g, n, 23);
        defer in.deinit();
        @memcpy(in.ik[150 * 128 ..][0 .. 10 * 128], in.ik[20 * 128 ..][0 .. 10 * 128]);
        var cache = try Cache.init(g, true, n);
        defer cache.deinit();
        var sel: Selection = .{};
        defer sel.deinit();
        api.free(try run(&in, 0, n, &cache, .full, &sel));
        var dec = try Decoded.of(&cache);
        defer dec.deinit();
        const picks = try api.data(i32, sel.idx);
        try testing.expectEqual(@as(usize, n * 16), picks.len);
        try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 }, picks[5 * 16 ..][0..16]);

        var a = try in.arrays(n - 3, 3);
        defer a.deinit();
        const meta = [_]i32{ n, 0, n - 2, 0, n - 1, 0, n };
        const scores = try kern.score(a.iq, a.iw, cache.idx, &meta, g.idxShape(), g.weightScale(), g.q_amax_floor);
        defer api.free(scores);
        const got = try api.data(f32, scores);
        var want: [n]f64 = undefined;
        for (0..3) |i| {
            const t: u32 = @intCast(n - 3 + i);
            const vis = t + 1;
            oracleScores(&in, t, &dec, vis, &want);
            var peak: f64 = 0;
            for (want[0..vis]) |x| peak = @max(peak, @abs(x));
            for (0..vis) |s| try testing.expect(@abs(@as(f64, got[i * n + s]) - want[s]) <= 1e-5 * peak);
            try testing.expectEqual(got[i * n + 20], got[i * n + 150]);
            var wk: [16]i32 = undefined;
            try oracleTopk(got[i * n ..][0..vis], vis, 16, &wk);
            try testing.expectEqualSlices(i32, &wk, picks[t * 16 ..][0..16]);
        }

        // Every key alike: every score ties, and the lowest positions win.
        for (1..n) |t| @memcpy(in.ik[t * 128 ..][0..128], in.ik[0..128]);
        var same = try Cache.init(g, true, n);
        defer same.deinit();
        api.free(try run(&in, 0, n, &same, .full, &sel));
        const tied = try api.data(i32, sel.idx);
        for (16..n) |t| for (0..16) |j| try testing.expectEqual(@as(i32, @intCast(j)), tied[t * 16 + j]);
    }
}

test "nemochonk DSA: scoring in row tiles over key chunks picks what one pass over every key picks" {
    try api.requireGpu();
    for ([_]bool{ true, false }) |fp8| {
        const g: Geometry = .{ .q_heads = 2, .head_dim = 64, .idx_heads = 4, .idx_dim = 128, .topk = 16, .fp8_kv = true, .fp8_index = fp8 };
        const n = 200;
        var in = try Inputs.init(g, n, 61);
        defer in.deinit();
        // Repeated keys tie across chunk edges; the lower position must still win.
        @memcpy(in.ik[150 * 128 ..][0 .. 10 * 128], in.ik[30 * 128 ..][0 .. 10 * 128]);
        @memcpy(in.ik[74 * 128 ..][0 .. 4 * 128], in.ik[72 * 128 ..][0 .. 4 * 128]);
        var cache = try Cache.init(g, true, n);
        defer cache.deinit();
        var sel: Selection = .{};
        defer sel.deinit();
        api.free(try run(&in, 0, n, &cache, .full, &sel));
        const want = try api.data(i32, sel.idx);
        var a = try in.arrays(0, n);
        defer a.deinit();
        var meta: [1 + 2 * n]i32 = undefined;
        meta[0] = 0;
        for (0..n) |t| {
            meta[1 + 2 * t] = 0;
            meta[2 + 2 * t] = @intCast(t + 1);
        }
        for ([_]ScoreLimits{ .{ .bytes = 7 * ScoreLimits.rowBytes(37, 16), .keys = 37 }, .{ .bytes = 3 * ScoreLimits.rowBytes(16, 16), .keys = 16 }, .{ .bytes = 1, .keys = 75 } }) |lim| {
            const got = try select(g, cache.idx, &meta, a.iq, a.iw, lim);
            defer api.free(got);
            try testing.expectEqualSlices(i32, want, try api.data(i32, got));
        }
    }
}

test "nemochonk DSA: -0 and +0 scores tie at the top-k cut, and the lower positions win" {
    try api.requireGpu();
    const z: f32 = @bitCast(@as(u32, 0x8000_0000));
    // ReLU zeros times negative head weights are -0: five zero scores straddle the cut of 4 after 0.7 and 0.5.
    const scores = [_]f32{ z, 0.5, 0.0, z, 0.7, 0.0, -1.0, 0.0, 0.0, z, 0.5, -0.25, 0.0, z, z, 0.0 };
    const arr = try api.newData(&scores, &.{ 2, 8 }, .float32);
    defer api.free(arr);
    const meta = [_]i32{ 8, 0, 8, 0, 8 };
    const picks = try kern.topk(arr, null, 0, &meta, 4);
    defer picks.deinit();
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 4, 0, 1, 2, 4 }, try api.data(i32, picks.idx));
}

test "nemochonk DSA: a full layer attends densely up to top-k keys and over the indexer's picks past them" {
    try api.requireGpu();
    const g = tiny;
    var in = try Inputs.init(g, 8, 31);
    defer in.deinit();
    var cache = try Cache.init(g, true, 16);
    defer cache.deinit();
    var sel: Selection = .{};
    defer sel.deinit();
    const out0 = try run(&in, 0, 4, &cache, .full, &sel);
    defer api.free(out0);
    try testing.expect(sel.dense() and sel.rows == 4);
    const out1 = try run(&in, 4, 1, &cache, .full, &sel);
    defer api.free(out1);
    try testing.expect(!sel.dense() and sel.rows == 1);
    var picks: [8 * 4]i32 = undefined;
    @memcpy(picks[4 * 4 ..][0..4], try api.data(i32, sel.idx));
    const out2 = try run(&in, 5, 3, &cache, .full, &sel);
    defer api.free(out2);
    @memcpy(picks[5 * 4 ..][0..12], try api.data(i32, sel.idx));

    var dec = try Decoded.of(&cache);
    defer dec.deinit();
    var keys: [8]i32 = undefined;
    const o0 = try api.data(u16, out0);
    for (0..4) |t| try expectAttention(&in, @intCast(t), &dec, allKeys(@intCast(t + 1), &keys), rowOut(&in, o0, 0, @intCast(t)));
    const o1 = try api.data(u16, out1);
    const o2 = try api.data(u16, out2);
    var want: [8]f64 = undefined;
    for (4..8) |t| {
        oracleScores(&in, @intCast(t), &dec, @intCast(t + 1), &want);
        var wk: [4]i32 = undefined;
        try oracleTopk(want[0 .. t + 1], t + 1, 4, &wk);
        try testing.expectEqualSlices(i32, &wk, picks[t * 4 ..][0..4]);
        const got = if (t == 4) rowOut(&in, o1, 4, 4) else rowOut(&in, o2, 5, @intCast(t));
        try expectAttention(&in, @intCast(t), &dec, &wk, got);
    }

    // `off` attends every visible key at any length and leaves the selection alone.
    var plain = try Cache.init(g, false, 16);
    defer plain.deinit();
    const out_off = try run(&in, 0, 8, &plain, .off, &sel);
    defer api.free(out_off);
    try testing.expectEqual(@as(u32, 3), sel.rows);
    var pdec = try Decoded.of(&plain);
    defer pdec.deinit();
    try expectAttention(&in, 7, &pdec, allKeys(8, &keys), rowOut(&in, try api.data(u16, out_off), 0, 7));
}

test "nemochonk DSA: a shared layer attends the full layer's picks as its own indexer would pick them" {
    try api.requireGpu();
    const g = tiny;
    var in_a = try Inputs.init(g, 8, 41);
    defer in_a.deinit();
    var in_b = try Inputs.init(g, 8, 43);
    defer in_b.deinit();
    @memcpy(in_b.iq, in_a.iq);
    @memcpy(in_b.ik, in_a.ik);
    @memcpy(in_b.iw, in_a.iw);
    var full = try Cache.init(g, true, 8);
    defer full.deinit();
    var shared = try Cache.init(g, false, 8);
    defer shared.deinit();
    var own = try Cache.init(g, true, 8);
    defer own.deinit();
    var sel: Selection = .{};
    defer sel.deinit();
    var sel_own: Selection = .{};
    defer sel_own.deinit();
    api.free(try run(&in_a, 0, 8, &full, .full, &sel));
    const via_shared = try run(&in_b, 0, 8, &shared, .shared, &sel);
    defer api.free(via_shared);
    const via_own = try run(&in_b, 0, 8, &own, .full, &sel_own);
    defer api.free(via_own);
    try testing.expectEqualSlices(i32, try api.data(i32, sel_own.idx), try api.data(i32, sel.idx));
    try testing.expectEqualSlices(u16, try api.data(u16, via_own), try api.data(u16, via_shared));
    try testing.expect(!std.mem.eql(u16, in_a.k, in_b.k));
}

test "nemochonk DSA: decoding after a prompt equals one prefill, and truncating then re-appending equals never appending" {
    try api.requireGpu();
    const g = tiny;
    const n = 11;
    var in = try Inputs.init(g, n, 53);
    defer in.deinit();
    var junk = try Inputs.init(g, 3, 59);
    defer junk.deinit();
    var whole = try Cache.init(g, true, 16);
    defer whole.deinit();
    var chunked = try Cache.init(g, true, 16);
    defer chunked.deinit();
    var sel_w: Selection = .{};
    defer sel_w.deinit();
    var sel_c: Selection = .{};
    defer sel_c.deinit();
    const ref = try run(&in, 0, n, &whole, .full, &sel_w);
    defer api.free(ref);
    const want = try api.data(u16, ref);
    const picks = try api.data(i32, sel_w.idx);
    const w = g.q_heads * g.head_dim;

    const prompt = try run(&in, 0, 8, &chunked, .full, &sel_c);
    defer api.free(prompt);
    try testing.expectEqualSlices(u16, want[0 .. 8 * w], try api.data(u16, prompt));
    try testing.expectEqualSlices(i32, picks[0 .. 8 * 4], try api.data(i32, sel_c.idx));
    for (8..n) |t| {
        const one = try run(&in, @intCast(t), 1, &chunked, .full, &sel_c);
        defer api.free(one);
        try testing.expectEqualSlices(u16, want[t * w ..][0..w], try api.data(u16, one));
        try testing.expectEqualSlices(i32, picks[t * 4 ..][0..4], try api.data(i32, sel_c.idx));
    }

    var rewound = try Cache.init(g, true, 16);
    defer rewound.deinit();
    api.free(try run(&in, 0, 8, &rewound, .full, &sel_c));
    api.free(try run(&junk, 0, 3, &rewound, .full, &sel_c));
    rewound.truncate(8);
    const again = try run(&in, 8, 3, &rewound, .full, &sel_c);
    defer api.free(again);
    try testing.expectEqualSlices(u16, want[8 * w ..], try api.data(u16, again));
    inline for (.{ Part.kv, Part.index }) |part| {
        const a = try whole.readRows(part, 0, n);
        defer api.free(a);
        const b = try rewound.readRows(part, 0, n);
        defer api.free(b);
        try testing.expectEqualSlices(u8, try api.data(u8, a), try api.data(u8, b));
    }

    // Raw rows restore a cache that then attends as the original.
    var restored = try Cache.init(g, true, 4);
    defer restored.deinit();
    try restored.reserve(16);
    inline for (.{ Part.index, Part.kv }) |part| {
        const rows = try whole.readRows(part, 0, 8);
        defer api.free(rows);
        try restored.writeRows(part, 0, rows);
    }
    try testing.expectEqual(@as(u32, 8), restored.len);
    const resumed = try run(&in, 8, 3, &restored, .full, &sel_c);
    defer api.free(resumed);
    try testing.expectEqualSlices(u16, want[8 * w ..], try api.data(u16, resumed));
}

test "nemochonk DSA: joined requests attend bit-exactly as each alone" {
    try api.requireGpu();
    const g = tiny;
    const lens = [_]u32{ 3, 6, 9 };
    var ins: [3]Inputs = undefined;
    var made: usize = 0;
    defer for (ins[0..made]) |*x| x.deinit();
    for (&ins, 0..) |*x, i| {
        x.* = try Inputs.init(g, lens[i] + 1, 61 + i);
        made += 1;
    }
    const w = g.q_heads * g.head_dim;
    var solo_out: [3][]u16 = undefined;
    var solo_sel: [3][4]i32 = undefined;
    defer for (solo_out) |o| gpa.free(o);
    for (&ins, 0..) |*x, i| {
        var c = try Cache.init(g, true, 16);
        defer c.deinit();
        var sel: Selection = .{};
        defer sel.deinit();
        api.free(try run(x, 0, lens[i], &c, .full, &sel));
        const o = try run(x, lens[i], 1, &c, .full, &sel);
        defer api.free(o);
        solo_out[i] = try gpa.dupe(u16, try api.data(u16, o));
        solo_sel[i] = .{ 0, 1, 2, 3 };
        if (sel.idx.ctx != null) @memcpy(&solo_sel[i], (try api.data(i32, sel.idx))[0..4]);
    }

    for ([_]bool{ true, false }) |pooled| {
        var pool = try Pool.init(g, true, 3, 16);
        defer pool.deinit();
        var own: [3]Cache = undefined;
        var owned: usize = 0;
        defer for (own[0..owned]) |*c| c.deinit();
        for (&own, 0..) |*c, i| {
            c.* = if (pooled) pool.cache(@intCast(i)) else try Cache.init(g, true, 16);
            if (!pooled) owned += 1;
        }
        var sel: Selection = .{};
        defer sel.deinit();
        var segs: [3]Segment = undefined;
        for (&segs, 0..) |*s, i| s.* = .{ .cache = &own[i], .rows = lens[i] };
        // Prefill the three prompts joined, then decode one row each, joined.
        var prompt = try joinedArrays(&ins, &lens, false);
        defer prompt.deinit();
        api.free(try attendSegments(prompt.q, prompt.k, prompt.v, prompt.iq, prompt.ik, prompt.iw, &segs, .full, &sel));
        for (&segs) |*s| s.rows = 1;
        var step = try joinedArrays(&ins, &lens, true);
        defer step.deinit();
        const o = try attendSegments(step.q, step.k, step.v, step.iq, step.ik, step.iw, &segs, .full, &sel);
        defer api.free(o);
        const got = try api.data(u16, o);
        const picks = try api.data(i32, sel.idx);
        for (0..3) |i| {
            try testing.expectEqualSlices(u16, solo_out[i], got[i * w ..][0..w]);
            try testing.expectEqualSlices(i32, &solo_sel[i], picks[i * 4 ..][0..4]);
        }
    }
}

/// Each request's prompt rows (or its one decode row after them), concatenated in request order.
fn joinedArrays(ins: []Inputs, lens: []const u32, decode: bool) !Arrays {
    var out: Arrays = .{};
    errdefer out.deinit();
    inline for (.{ "q", "k", "v", "iq", "ik", "iw" }) |name| {
        var parts: [3]Arr = undefined;
        var made: usize = 0;
        defer for (parts[0..made]) |p| api.free(p);
        for (ins, lens, 0..) |*x, len, i| {
            var a = try x.arrays(if (decode) len else 0, if (decode) 1 else len);
            defer a.deinit();
            parts[i] = try api.retain(@field(a, name));
            made += 1;
        }
        @field(out, name) = try api.concat(parts[0..made], 0);
    }
    return out;
}

test "nemochonk DSA: BF16 caches pick and attend as an f64 oracle of the reference" {
    try api.requireGpu();
    const g: Geometry = .{ .q_heads = 16, .head_dim = 256, .idx_heads = 4, .idx_dim = 128, .topk = 8, .fp8_kv = false, .fp8_index = false };
    const n = 20;
    var in = try Inputs.init(g, n, 71);
    defer in.deinit();
    var cache = try Cache.init(g, true, n);
    defer cache.deinit();
    var sel: Selection = .{};
    defer sel.deinit();
    const out = try run(&in, 0, n, &cache, .full, &sel);
    defer api.free(out);
    try testing.expectEqual(@as(u32, 1024), g.kvRowBytes());
    var dec = try Decoded.of(&cache);
    defer dec.deinit();
    for (0..n) |t| for (0..g.head_dim) |c| try testing.expectEqual(fromBf16(in.rowOf("k", @intCast(t))[c]), dec.k[t * g.head_dim + c]);
    const got = try api.data(u16, out);
    const picks = try api.data(i32, sel.idx);
    var want: [n]f64 = undefined;
    for (0..n) |t| {
        oracleScores(&in, @intCast(t), &dec, @intCast(t + 1), &want);
        var wk: [8]i32 = undefined;
        try oracleTopk(want[0 .. t + 1], t + 1, 8, &wk);
        try testing.expectEqualSlices(i32, &wk, picks[t * 8 ..][0..8]);
        const m = @min(t + 1, 8);
        try expectAttention(&in, @intCast(t), &dec, wk[0..m], rowOut(&in, got, 0, @intCast(t)));
    }
}

test "nemochonk DSA: rows over several key splits match the oracle, and a decode row keeps its prefill bits" {
    try api.requireGpu();
    const cases = [_]struct { g: Geometry, n: u32 }{
        .{ .g = .{ .q_heads = 16, .head_dim = 256, .idx_heads = 4, .idx_dim = 128, .topk = 150, .fp8_kv = true, .fp8_index = true }, .n = 300 },
        .{ .g = .{ .q_heads = 4, .head_dim = 64, .idx_heads = 2, .idx_dim = 32, .topk = 100, .fp8_kv = false, .fp8_index = false }, .n = 160 },
    };
    for (cases) |cs| {
        const g = cs.g;
        const n = cs.n;
        var in = try Inputs.init(g, n, 83);
        defer in.deinit();
        var whole = try Cache.init(g, true, n);
        defer whole.deinit();
        var steps = try Cache.init(g, true, n);
        defer steps.deinit();
        var sel: Selection = .{};
        defer sel.deinit();
        const ref = try run(&in, 0, n, &whole, .full, &sel);
        defer api.free(ref);
        const want = try api.data(u16, ref);
        const picks = try api.data(i32, sel.idx);
        const w = g.q_heads * g.head_dim;
        var dec = try Decoded.of(&whole);
        defer dec.deinit();
        for ([_]u32{ 70, 130, n - 1 }) |t| {
            const m = @min(t + 1, g.topk);
            try expectAttention(&in, t, &dec, picks[t * g.topk ..][0..m], rowOut(&in, want, 0, t));
        }
        var sel_s: Selection = .{};
        defer sel_s.deinit();
        api.free(try run(&in, 0, n - 2, &steps, .full, &sel_s));
        for (n - 2..n) |t| {
            const one = try run(&in, @intCast(t), 1, &steps, .full, &sel_s);
            defer api.free(one);
            try testing.expectEqualSlices(u16, want[t * w ..][0..w], try api.data(u16, one));
        }
    }
}
