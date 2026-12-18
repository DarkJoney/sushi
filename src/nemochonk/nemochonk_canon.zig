//! NemoChonk's raw consolidated checkpoint as canonical tensors, MLX-free (the loader and `bento pack` share it):
//! which raw tensors fill each canonical tensor, where, and the host transforms they take on the way
//! (`nemochonk_census.mapRaw` names them):
//! - wide-residual logits become their f32 read/write/retain factors; `A_log`, `dt_bias`, router bias and weight
//!   widen to f32 (the reference routes in f32); the head stays BF16 (`nemochonk_head` products are exact in f32);
//! - GDP `wq|wk|wv` fuse into `linear_attn.qkv_proj.weight` and their convs into `linear_attn.conv1d.weight`, the
//!   head-major `[H, R, ...]` key/value/beta rows reordered update-major `[R, H, ...]`;
//! - a BF16 weight with a `.qscale_weight` is stored MXFP8, the codes of its FP8 grid (`<w>.weight` U8) and the
//!   UE8M0 exponents of its power-of-two block scales (`<w>.scales` U8), `code * scale` being the snapped value
//!   (`fp8_grid.snapSpan`) the reference serves;
//! - per-expert MXFP4 `w1`/`w2` stack into native banks `mlp.switch_mlp.{gate,down}_proj.{weight,scales}`.
const std = @import("std");
const census = @import("nemochonk_census.zig");
const nemochonk_config = @import("nemochonk_config.zig");
const fp8_grid = @import("../fp8_grid.zig");
const log = @import("../log.zig");
const Config = nemochonk_config.Config;

pub const Dtype = enum { float32, bfloat16, uint32, uint8 };

/// A raw tensor of the checkpoint; `id` is the caller's handle to its bytes.
pub const Src = struct {
    name: []const u8,
    dtype: Dtype,
    shape: [4]u64 = @splat(0),
    ndim: u8,
    nbytes: u64,
    id: u32 = 0,
};

/// `sigmoid(logit)` as the reference computes a read factor (`1 / (1 + exp(-logit))` in f32).
pub fn readWeight(logit: f32) f32 {
    return 1.0 / (1.0 + @exp(-logit));
}

/// `2 * sigmoid(logit)`: a write factor.
pub fn writeWeight(logit: f32) f32 {
    return readWeight(logit) * 2.0;
}

/// `1 - max_forget * sigmoid(-logit)` as the reference's `fma(sigmoid(-logit), -max_forget, 1)`.
pub fn retainWeight(logit: f32, max_forget: f32) f32 {
    return @mulAdd(f32, readWeight(-logit), -max_forget, 1.0);
}

/// How a raw piece lands in its canonical tensor.
pub const Fill = union(enum) {
    /// Bytes copied as they are.
    copy,
    /// BF16 `[H, R, X, cols]` rows written `[R, H, X, cols]`.
    updates: struct { heads: u32, r: u32, block_bytes: usize },
    /// BF16 logits `[R]` to their f32 wide factors.
    factor: census.Transform,
    /// BF16 (or f32) to f32.
    widen,
    /// BF16 values to the e4m3 codes of their FP8 grid (the piece's `qscale`), one byte each.
    mxfp8,
    /// F32 power-of-two block scales to their UE8M0 exponent bytes.
    ue8m0,
};

pub const Piece = struct {
    entry: *const Src,
    /// Byte offset of this piece in the canonical tensor.
    at: usize,
    fill: Fill = .copy,
    /// The raw `.qscale_weight` the piece snaps to (BF16 `[out, in]`, scales `[out, in/32]`).
    qscale: ?*const Src = null,
    staged: []u8 = &.{},
    scales: []u8 = &.{},
};

pub const Out = struct {
    name: []const u8,
    dtype: Dtype,
    shape: [4]c_int = @splat(0),
    ndim: u8,
    bytes: usize,
    pieces: std.ArrayList(Piece) = .empty,

    /// Bytes the pieces fill, which must equal `bytes`.
    pub fn filled(self: *const Out) usize {
        var n: usize = 0;
        for (self.pieces.items) |pc| n += switch (pc.fill) {
            .factor, .widen => @as(usize, @intCast(pc.entry.nbytes)) * @as(usize, if (pc.entry.dtype == .float32) 1 else 2),
            .mxfp8, .ue8m0 => @as(usize, @intCast(pc.entry.nbytes)) / dtypeBytes(pc.entry.dtype),
            else => @intCast(pc.entry.nbytes),
        };
        return n;
    }
};

pub const Plan = struct {
    gpa: std.mem.Allocator,
    outs: std.ArrayList(Out) = .empty,
    by_name: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn deinit(self: *Plan) void {
        for (self.outs.items) |*o| {
            for (o.pieces.items) |p| {
                if (p.staged.len > 0) self.gpa.free(p.staged);
                if (p.scales.len > 0) self.gpa.free(p.scales);
            }
            o.pieces.deinit(self.gpa);
            self.gpa.free(o.name);
        }
        self.outs.deinit(self.gpa);
        self.by_name.deinit(self.gpa);
    }

    fn out(self: *Plan, name: []const u8, dtype: Dtype, shape: []const c_int) !*Out {
        if (self.by_name.get(name)) |i| return &self.outs.items[i];
        var n: usize = dtypeBytes(dtype);
        for (shape) |d| n *= @intCast(d);
        const owned = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(owned);
        var o: Out = .{ .name = owned, .dtype = dtype, .ndim = @intCast(shape.len), .bytes = n };
        for (shape, 0..) |d, i| o.shape[i] = d;
        try self.outs.append(self.gpa, o);
        try self.by_name.put(self.gpa, owned, self.outs.items.len - 1);
        return &self.outs.items[self.outs.items.len - 1];
    }
};

fn dtypeBytes(d: Dtype) usize {
    return switch (d) {
        .float32, .uint32 => 4,
        .bfloat16 => 2,
        .uint8 => 1,
    };
}

fn dims(entry: *const Src, i: usize) c_int {
    return @intCast(entry.shape[i]);
}

fn wantsKey(e: census.Entry, want_vision: bool, want_mtp: bool) bool {
    if (e.role == .vision) return want_vision;
    if (e.mtp) return want_mtp;
    return true;
}

/// Swaps a canonical `<...>.qscale_weight` name for the weight it scales.
fn weightOfScale(name: []const u8, buf: []u8) ![]const u8 {
    const stem = name[0 .. name.len - "qscale_weight".len];
    return std.fmt.bufPrint(buf, "{s}weight", .{stem});
}

/// Plans every canonical tensor `srcs` fill; a qscale goes to the weight it snaps. Unknown raw names fail by name.
pub fn planRaw(p: *Plan, c: *const Config, srcs: []const Src, want_vision: bool, want_mtp: bool) !void {
    var scales: std.StringHashMapUnmanaged(*const Src) = .empty;
    defer {
        var it = scales.keyIterator();
        while (it.next()) |k| p.gpa.free(k.*);
        scales.deinit(p.gpa);
    }
    var buf: [192]u8 = undefined;
    for (srcs) |*entry| {
        const e = (census.mapRaw(c, entry.name, &buf) catch |err| {
            log.err("nemochonk: the checkpoint holds {s}, a tensor the release does not ship\n", .{entry.name});
            return err;
        }) orelse continue;
        if (!wantsKey(e, want_vision, want_mtp)) continue;
        if (e.role == .qscale) {
            var wbuf: [192]u8 = undefined;
            const w = try weightOfScale(e.name, &wbuf);
            const key = try p.gpa.dupe(u8, w);
            errdefer p.gpa.free(key);
            try scales.put(p.gpa, key, entry);
            continue;
        }
        try planEntry(p, c, entry, e);
    }
    for (p.outs.items) |*o| for (o.pieces.items) |*pc| {
        if (scales.get(o.name)) |s| pc.qscale = s;
    };
    try planMxfp8(p);
}

/// Turns each one-piece BF16 weight with a qscale into MXFP8: U8 codes in place, `<stem>.scales` U8 beside it.
fn planMxfp8(p: *Plan) !void {
    const n = p.outs.items.len;
    for (0..n) |i| {
        const o = &p.outs.items[i];
        if (o.pieces.items.len != 1) continue;
        const pc = &o.pieces.items[0];
        const qs = pc.qscale orelse continue;
        if (pc.fill != .copy or pc.at != 0 or o.dtype != .bfloat16 or o.ndim != 2 or @rem(o.shape[1], 32) != 0 or
            !std.mem.endsWith(u8, o.name, ".weight")) return error.NemochonkTensorUnknown;
        pc.fill = .mxfp8;
        o.dtype = .uint8;
        o.bytes /= 2;
        const rows = o.shape[0];
        const blocks = @divExact(o.shape[1], 32);
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}scales", .{o.name[0 .. o.name.len - "weight".len]});
        const so = try p.out(name, .uint8, &.{ rows, blocks });
        try so.pieces.append(p.gpa, .{ .entry = qs, .at = 0, .fill = .ue8m0 });
    }
}

/// The f32 block scale at `i` of a qscale tensor's bytes, refused unless a positive normal power of two.
fn blockScale(bytes: []const u8, i: usize) !f32 {
    const s: f32 = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
    if (!fp8_grid.isBlockScale(s)) return error.NemochonkQscaleInvalid;
    return s;
}

fn planEntry(p: *Plan, c: *const Config, entry: *const Src, e: census.Entry) !void {
    const g = c.gdp;
    const bf = Dtype.bfloat16;
    switch (e.role) {
        .wide, .head_read => {
            const o = try p.out(e.name, .float32, &.{dims(entry, 0)});
            try o.pieces.append(p.gpa, .{ .entry = entry, .at = 0, .fill = .{ .factor = e.transform } });
        },
        .router, .router_bias, .gdp_param => {
            var shape: [4]c_int = undefined;
            for (0..entry.ndim) |i| shape[i] = dims(entry, i);
            const o = try p.out(e.name, .float32, shape[0..entry.ndim]);
            try o.pieces.append(p.gpa, .{ .entry = entry, .at = 0, .fill = .widen });
        },
        .gdp_conv => {
            const k = dims(entry, entry.ndim - 1);
            const o = try p.out(e.name, bf, &.{ @intCast(g.convDim()), k });
            const row: usize = @as(usize, @intCast(k)) * 2;
            const part = e.conv.?;
            const at: usize = switch (part) {
                .q => 0,
                .k => g.qDim() * row,
                .v => (g.qDim() + g.kDim()) * row,
            };
            const dh: u32 = if (part == .v) g.v_head_dim else g.qk_head_dim;
            const fill: Fill = if (part == .q) .copy else .{ .updates = .{ .heads = g.n_qk_heads, .r = g.num_householder, .block_bytes = dh * row } };
            try o.pieces.append(p.gpa, .{ .entry = entry, .at = at, .fill = fill });
        },
        .gdp_proj => {
            const cols = dims(entry, 1);
            const row: usize = @as(usize, @intCast(cols)) * 2;
            const leaf = e.name[std.mem.lastIndexOf(u8, e.name[0 .. e.name.len - ".weight".len], ".").? + 1 ..];
            const is_q = std.mem.startsWith(u8, leaf, "q_proj.");
            const is_k = std.mem.startsWith(u8, leaf, "k_proj.");
            const is_v = std.mem.startsWith(u8, leaf, "v_proj.");
            if (is_q or is_k or is_v) {
                var nbuf: [128]u8 = undefined;
                const stem = e.name[0 .. e.name.len - leaf.len];
                const name = try std.fmt.bufPrint(&nbuf, "{s}qkv_proj.weight", .{stem});
                const o = try p.out(name, bf, &.{ @intCast(g.convDim()), cols });
                const at: usize = if (is_q) 0 else if (is_k) g.qDim() * row else (g.qDim() + g.kDim()) * row;
                const dh: u32 = if (is_v) g.v_head_dim else g.qk_head_dim;
                const fill: Fill = if (is_q) .copy else .{ .updates = .{ .heads = g.n_qk_heads, .r = g.num_householder, .block_bytes = dh * row } };
                try o.pieces.append(p.gpa, .{ .entry = entry, .at = at, .fill = fill });
                return;
            }
            const o = try p.out(e.name, bf, &.{ dims(entry, 0), cols });
            const fill: Fill = if (e.transform == .gdp_updates) .{ .updates = .{ .heads = g.n_qk_heads, .r = g.num_householder, .block_bytes = row } } else .copy;
            try o.pieces.append(p.gpa, .{ .entry = entry, .at = 0, .fill = fill });
        },
        .expert => {
            const n_exp: c_int = @intCast(c.moe.num_experts);
            var shape: [3]c_int = .{ n_exp, dims(entry, 0), dims(entry, 1) };
            const is_scale = std.mem.endsWith(u8, e.name, ".scales");
            const dt: Dtype = if (is_scale) .uint8 else .uint32;
            if (!is_scale) shape[2] = @divExact(shape[2], 4);
            const o = try p.out(e.name, dt, &shape);
            try o.pieces.append(p.gpa, .{ .entry = entry, .at = @as(usize, e.expert.?) * @as(usize, @intCast(entry.nbytes)) });
        },
        else => {
            var shape: [4]c_int = undefined;
            for (0..entry.ndim) |i| shape[i] = dims(entry, i);
            const o = try p.out(e.name, entry.dtype, shape[0..entry.ndim]);
            try o.pieces.append(p.gpa, .{ .entry = entry, .at = 0 });
        },
    }
}

/// A piece read straight into its canonical tensor; the rest are staged and transformed by `finish`.
pub fn readsDirect(pc: *const Piece) bool {
    return pc.fill == .copy;
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Applies the staged pieces' transforms and the qscale snapping to `dst`, the canonical bytes of `o`.
pub fn finish(o: *Out, dst: []u8, max_forget: f32) !void {
    for (o.pieces.items) |*pc| {
        switch (pc.fill) {
            .copy => {},
            .updates => |u| {
                const src = pc.staged;
                const per_head = u.r * u.block_bytes;
                for (0..u.heads) |h| for (0..u.r) |r| {
                    const from = h * per_head + r * u.block_bytes;
                    const to = pc.at + (r * u.heads + h) * u.block_bytes;
                    @memcpy(dst[to..][0..u.block_bytes], src[from..][0..u.block_bytes]);
                };
            },
            .factor => |t| {
                const n = pc.staged.len / 2;
                for (0..n) |i| {
                    const v = bf16ToF32(std.mem.readInt(u16, pc.staged[i * 2 ..][0..2], .little));
                    const f: f32 = switch (t) {
                        .sigmoid => readWeight(v),
                        .write_gate => writeWeight(v),
                        .retain => retainWeight(v, max_forget),
                        else => return error.NemochonkTensorUnknown,
                    };
                    std.mem.writeInt(u32, dst[pc.at + i * 4 ..][0..4], @bitCast(f), .little);
                }
            },
            .widen => {
                if (pc.entry.dtype == .float32) {
                    @memcpy(dst[pc.at..][0..pc.staged.len], pc.staged);
                } else {
                    const n = pc.staged.len / 2;
                    for (0..n) |i| {
                        const v = bf16ToF32(std.mem.readInt(u16, pc.staged[i * 2 ..][0..2], .little));
                        std.mem.writeInt(u32, dst[pc.at + i * 4 ..][0..4], @bitCast(v), .little);
                    }
                }
            },
            .mxfp8 => {
                const qs = pc.qscale orelse return error.NemochonkTensorUnknown;
                if (pc.entry.dtype != .bfloat16 or qs.dtype != .float32 or qs.ndim != 2) return error.NemochonkTensorUnknown;
                const rows: usize = @intCast(pc.entry.shape[0]);
                const cols: usize = @intCast(pc.entry.shape[1]);
                const blocks: usize = @intCast(qs.shape[1]);
                if (qs.shape[0] != rows or blocks * 32 != cols) return error.NemochonkTensorUnknown;
                for (0..rows) |r| for (0..blocks) |j| {
                    const s = try blockScale(pc.scales, r * blocks + j);
                    for (r * cols + j * 32..r * cols + j * 32 + 32) |i| {
                        const x = bf16ToF32(std.mem.readInt(u16, pc.staged[i * 2 ..][0..2], .little));
                        if (!std.math.isFinite(x) or !std.math.isFinite(fp8_grid.round(x / s) * s)) return error.NonFiniteSourceWeight;
                        dst[pc.at + i] = fp8_grid.encode(x / s);
                    }
                };
                continue;
            },
            .ue8m0 => {
                if (pc.entry.dtype != .float32) return error.NemochonkTensorUnknown;
                for (0..pc.staged.len / 4) |i| dst[pc.at + i] = @intCast(@as(u32, @bitCast(try blockScale(pc.staged, i))) >> 23);
            },
        }
        if (pc.qscale) |qs| {
            if (pc.entry.dtype != .bfloat16 or qs.ndim != 2) return error.NemochonkTensorUnknown;
            const rows: usize = @intCast(pc.entry.shape[0]);
            const cols: usize = @intCast(pc.entry.shape[1]);
            const blocks: usize = @intCast(qs.shape[1]);
            if (qs.shape[0] != rows or blocks * 32 != cols) return error.NemochonkTensorUnknown;
            const w = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(dst[pc.at..][0 .. rows * cols * 2])));
            for (0..rows) |r| for (0..blocks) |j| {
                const at = r * cols + j * 32;
                try fp8_grid.snapSpan(w[at .. at + 32], try blockScale(pc.scales, r * blocks + j));
            };
        }
    }
}

const testing = std.testing;

test "nemochonk canon: update-major reorder, wide factors and FP8 snapping of a raw piece" {
    const gpa = testing.allocator;
    var entry: Src = .{ .name = "x", .dtype = .bfloat16, .ndim = 1, .nbytes = 0 };
    // [H=2, R=3, X=1, cols=2] BF16 -> [R, H, X, cols].
    var staged: [24]u8 = undefined;
    for (0..12) |i| std.mem.writeInt(u16, staged[i * 2 ..][0..2], @intCast(i), .little);
    var o: Out = .{ .name = "o", .dtype = .bfloat16, .ndim = 2, .bytes = 24 };
    defer o.pieces.deinit(gpa);
    try o.pieces.append(gpa, .{ .entry = &entry, .at = 0, .fill = .{ .updates = .{ .heads = 2, .r = 3, .block_bytes = 4 } }, .staged = &staged });
    var dst: [24]u8 = undefined;
    try finish(&o, &dst, 0.1);
    const want = [_]u16{ 0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11 };
    for (want, 0..) |w, i| try testing.expectEqual(w, std.mem.readInt(u16, dst[i * 2 ..][0..2], .little));

    var logits: [6]u8 = undefined;
    for ([_]f32{ 0.0, 2.0, -1.0 }, 0..) |v, i| std.mem.writeInt(u16, logits[i * 2 ..][0..2], @intCast(@as(u32, @bitCast(v)) >> 16), .little);
    var f: Out = .{ .name = "f", .dtype = .float32, .ndim = 1, .bytes = 12 };
    defer f.pieces.deinit(gpa);
    try f.pieces.append(gpa, .{ .entry = &entry, .at = 0, .fill = .{ .factor = .retain }, .staged = &logits });
    var fd: [12]u8 = undefined;
    try finish(&f, &fd, 0.1);
    for ([_]f32{ 0.0, 2.0, -1.0 }, 0..) |v, i| {
        const got: f32 = @bitCast(std.mem.readInt(u32, fd[i * 4 ..][0..4], .little));
        try testing.expectEqual(retainWeight(v, 0.1), got);
    }

    // One row of 32 BF16 values snapped to scale 2^-4: bf16(0.30) / 0.0625 = 4.8125 -> e4m3 5.0 -> 0.3125.
    var qs_entry = entry;
    qs_entry.ndim = 2;
    qs_entry.shape[0] = 1;
    qs_entry.shape[1] = 1;
    var w_entry = entry;
    w_entry.ndim = 2;
    w_entry.shape[0] = 1;
    w_entry.shape[1] = 32;
    var wbytes: [64]u8 align(2) = undefined;
    for (0..32) |i| std.mem.writeInt(u16, wbytes[i * 2 ..][0..2], @intCast(@as(u32, @bitCast(@as(f32, 0.30))) >> 16), .little);
    var sbytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &sbytes, @bitCast(@as(f32, 0.0625)), .little);
    var s: Out = .{ .name = "s", .dtype = .bfloat16, .ndim = 2, .bytes = 64 };
    defer s.pieces.deinit(gpa);
    try s.pieces.append(gpa, .{ .entry = &w_entry, .at = 0, .qscale = &qs_entry, .scales = &sbytes });
    try finish(&s, &wbytes, 0.1);
    try testing.expectEqual(@as(f32, 0.3125), bf16ToF32(std.mem.readInt(u16, wbytes[0..2], .little)));
}

test "nemochonk canon: a weight with a qscale plans and fills as MXFP8 codes and UE8M0 exponents" {
    const gpa = testing.allocator;
    const c = try nemochonk_config.parseText(nemochonk_config.tiny_params);
    // Raw sublayer 2 is block 1's DSA mixer: wq [n_heads * head_dim, dim] BF16 with its F32 qscale.
    const rows: u64 = c.num_attention_heads * c.head_dim;
    const cols: u64 = c.hidden_size;
    const srcs = [_]Src{
        .{ .name = "layers.2.attention.wq.weight", .dtype = .bfloat16, .shape = .{ rows, cols, 0, 0 }, .ndim = 2, .nbytes = rows * cols * 2, .id = 0 },
        .{ .name = "layers.2.attention.wq.qscale_weight", .dtype = .float32, .shape = .{ rows, cols / 32, 0, 0 }, .ndim = 2, .nbytes = rows * cols / 32 * 4, .id = 1 },
    };
    var p: Plan = .{ .gpa = gpa };
    defer p.deinit();
    try planRaw(&p, &c, &srcs, false, false);
    try testing.expectEqual(@as(usize, 2), p.outs.items.len);
    const w = &p.outs.items[p.by_name.get("model.layers.1.self_attn.q_proj.weight").?];
    const s = &p.outs.items[p.by_name.get("model.layers.1.self_attn.q_proj.scales").?];
    try testing.expectEqual(Dtype.uint8, w.dtype);
    try testing.expectEqual(Dtype.uint8, s.dtype);
    try testing.expectEqualSlices(c_int, &.{ @intCast(rows), @intCast(cols) }, w.shape[0..w.ndim]);
    try testing.expectEqualSlices(c_int, &.{ @intCast(rows), @intCast(cols / 32) }, s.shape[0..s.ndim]);
    try testing.expectEqual(w.bytes, w.filled());
    try testing.expectEqual(s.bytes, s.filled());
    try testing.expect(!readsDirect(&w.pieces.items[0]) and !readsDirect(&s.pieces.items[0]));

    // Every value decodes back to its snapped BF16 value; ties and saturation follow `fp8_grid.snapSpan`.
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const n: usize = @intCast(rows * cols);
    const staged = try gpa.alloc(u8, n * 2);
    defer gpa.free(staged);
    const snapped = try gpa.alloc(u16, n);
    defer gpa.free(snapped);
    for (0..n) |i| {
        const v: u16 = @intCast(@as(u32, @bitCast(rnd.floatNorm(f32) * 0.05)) >> 16);
        std.mem.writeInt(u16, staged[i * 2 ..][0..2], v, .little);
        snapped[i] = v;
    }
    const nb: usize = @intCast(rows * cols / 32);
    const qbytes = try gpa.alloc(u8, nb * 4);
    defer gpa.free(qbytes);
    for (0..nb) |j| {
        const sc = std.math.ldexp(@as(f32, 1), -12 + @as(i32, rnd.uintLessThan(u8, 4)));
        std.mem.writeInt(u32, qbytes[j * 4 ..][0..4], @bitCast(sc), .little);
        try fp8_grid.snapSpan(@as([]u16, snapped[j * 32 ..][0..32]), sc);
    }
    w.pieces.items[0].staged = staged;
    w.pieces.items[0].scales = qbytes;
    s.pieces.items[0].staged = qbytes;
    defer {
        w.pieces.items[0].staged = &.{};
        w.pieces.items[0].scales = &.{};
        s.pieces.items[0].staged = &.{};
    }
    const codes = try gpa.alloc(u8, w.bytes);
    defer gpa.free(codes);
    const exps = try gpa.alloc(u8, s.bytes);
    defer gpa.free(exps);
    try finish(w, codes, 0.1);
    try finish(s, exps, 0.1);
    for (0..n) |i| {
        const sc: f32 = @bitCast(@as(u32, exps[i / 32]) << 23);
        const v = (try fp8_grid.decode(codes[i])) * sc;
        try testing.expectEqual(snapped[i], @as(u16, @intCast(@as(u32, @bitCast(v)) >> 16)));
    }
    std.mem.writeInt(u32, qbytes[0..4], @bitCast(@as(f32, 0.75)), .little);
    try testing.expectError(error.NemochonkQscaleInvalid, finish(s, exps, 0.1));
}
