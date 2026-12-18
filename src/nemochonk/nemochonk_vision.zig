//! NemoChonk's Pixtral vision tower on Sushi Cooler, from vLLM `model_executor/models/pixtral.py` and the NemoChonk
//! multimodal wrapper: `patch_conv` (stride = patch, no bias) -> `ln_pre` RMSNorm -> `N` pre-norm blocks
//! (bidirectional MHA with 2D RoPE `precompute_freqs_cis_2d`, then a SwiGLU `w2(silu(w1 x) * w3 x)`) ->
//! `pre_mm_projector_norm` RMSNorm (text `rms_norm_eps`) -> `PatchMerger` (2x2 `unfold`, channel-major) ->
//! `VisionLanguageAdapter` `w_out(gelu_tanh(w_in x))`. One output row per `[IMG]` id, merged cells row-major.
//!
//! Precision follows the BF16 reference: BF16 activations and products with F32 accumulation; RMSNorm rounds the
//! F32-normalized value before the weight product; RoPE rotates in F32 with BF16 output; attention keeps scores and
//! softmax in F32 and multiplies BF16 probabilities by `V` (the flash-attention contract); `silu(g)` and the GELU are
//! computed in F32 with one BF16 rounding each, as vLLM's `SiluAndMul` and torch's `GELU(approximate="tanh")`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const nemochonk_config = @import("nemochonk_config.zig");
const Cache = @import("nemochonk_kcfg.zig").Cache;
const Arr = api.Arr;

/// RMSNorm epsilon of the tower's own norms (`TransformerBlock`, `ln_pre`).
const vit_eps: f32 = 1e-5;

/// Query rows one attention step scores, bounding the F32 score sheet to `heads * rows * patches`.
pub const attn_query_rows: u32 = 256;

const Layer = struct {
    attn_norm: Arr,
    wq: Arr,
    wk: Arr,
    wv: Arr,
    wo: Arr,
    ffn_norm: Arr,
    w1: Arr,
    w2: Arr,
    w3: Arr,
};

pub const Tower = struct {
    gpa: std.mem.Allocator,
    v: nemochonk_config.Vision,
    text_hidden: u32,
    text_eps: f32,
    patch_conv: Arr,
    ln_pre: Arr,
    layers: []Layer,
    pre_norm: ?Arr,
    merge: Arr,
    w_in: Arr,
    w_out: Arr,

    /// Binds the checkpoint's tower tensors (raw consolidated names), checking every shape; `c.vision` is the tower.
    /// The tower borrows the arrays: `w` outlives it.
    pub fn init(gpa: std.mem.Allocator, c: nemochonk_config.Config, w: *const model_weights.Weights) !Tower {
        const v = c.vision orelse return error.NemochonkVisionMissing;
        if (!v.gelu_tanh) return refuse("an erf GELU adapter (projector_gelu_tanh_approximate = false)", .{});
        const d: c_int = @intCast(v.hidden_size);
        const it: c_int = @intCast(v.intermediate_size);
        const t: c_int = @intCast(c.hidden_size);
        const p: c_int = @intCast(v.patch_size);
        const m: c_int = @intCast(v.spatial_merge_size);
        const layers = try gpa.alloc(Layer, v.num_hidden_layers);
        errdefer gpa.free(layers);
        const pfx = "vision_encoder.transformer.layers.{d}.";
        for (layers, 0..) |*l, i| l.* = .{
            .attn_norm = try need(w, pfx ++ "attention_norm.weight", .{i}, &.{d}),
            .wq = try need(w, pfx ++ "attention.wq.weight", .{i}, &.{ d, d }),
            .wk = try need(w, pfx ++ "attention.wk.weight", .{i}, &.{ d, d }),
            .wv = try need(w, pfx ++ "attention.wv.weight", .{i}, &.{ d, d }),
            .wo = try need(w, pfx ++ "attention.wo.weight", .{i}, &.{ d, d }),
            .ffn_norm = try need(w, pfx ++ "ffn_norm.weight", .{i}, &.{d}),
            .w1 = try need(w, pfx ++ "feed_forward.w1.weight", .{i}, &.{ it, d }),
            .w2 = try need(w, pfx ++ "feed_forward.w2.weight", .{i}, &.{ d, it }),
            .w3 = try need(w, pfx ++ "feed_forward.w3.weight", .{i}, &.{ it, d }),
        };
        return .{
            .gpa = gpa,
            .v = v,
            .text_hidden = c.hidden_size,
            .text_eps = c.rms_norm_eps,
            .patch_conv = try need(w, "vision_encoder.patch_conv.weight", .{}, &.{ d, @intCast(v.num_channels), p, p }),
            .ln_pre = try need(w, "vision_encoder.ln_pre.weight", .{}, &.{d}),
            .layers = layers,
            .pre_norm = if (v.pre_projector_norm) try need(w, "pre_mm_projector_norm.weight", .{}, &.{d}) else null,
            .merge = try need(w, "patch_merger.merging_layer.weight", .{}, &.{ d, d * m * m }),
            .w_in = try need(w, "vision_language_adapter.w_in.weight", .{}, &.{ t, d }),
            .w_out = try need(w, "vision_language_adapter.w_out.weight", .{}, &.{ t, t }),
        };
    }

    pub fn deinit(self: *Tower) void {
        self.gpa.free(self.layers);
        self.* = undefined;
    }

    /// `pixels [3, H, W]` F32 (`nemochonk_media_pre.pixels`), each side a whole number of merged cells ->
    /// `[(H / cell) * (W / cell), text_hidden]` BF16, owned by `o`.
    pub fn encode(self: *const Tower, o: *Ops, pixels: Arr) !Arr {
        const v = self.v;
        const p: c_int = @intCast(v.patch_size);
        const m: c_int = @intCast(v.spatial_merge_size);
        const ps = api.getShape(pixels);
        if (ps.len != 3 or ps[0] != v.num_channels or ps[1] <= 0 or ps[2] <= 0 or
            @rem(ps[1], p * m) != 0 or @rem(ps[2], p * m) != 0) return error.NemochonkVisionShape;
        const gh = @divExact(ps[1], p);
        const gw = @divExact(ps[2], p);
        const n = gh * gw;
        const d: c_int = @intCast(v.hidden_size);
        const c_in: c_int = @intCast(v.num_channels);

        // `pack_image_patches`: row-major patches, each flattened `(C, ph, pw)` like the conv weight.
        const px = try o.cast(pixels, .bfloat16);
        const patches = try o.reshape(try o.transpose(try o.reshape(px, &.{ c_in, gh, p, gw, p }), &.{ 1, 3, 0, 2, 4 }), &.{ n, c_in * p * p });
        var x = try o.binary(.mm, patches, try o.transpose(try o.reshape(self.patch_conv, &.{ d, c_in * p * p }), &.{ 1, 0 }));
        x = try o.rms(x, self.ln_pre, vit_eps);

        const cs = try o.own(try self.ropeTable(@intCast(gh), @intCast(gw)));
        for (self.layers) |*l| {
            var lo: Ops = .{ .s = o.s };
            defer lo.deinit();
            x = try o.own(try lo.result(try self.block(&lo, x, l, cs)));
        }
        if (self.pre_norm) |pn| x = try o.rms(x, pn, self.text_eps);

        // `get_sub_grids`: `unfold(kernel = stride = m)` puts channel `c`, offset `(i, j)` at `c*m*m + i*m + j`.
        const cells = try o.reshape(try o.transpose(try o.reshape(x, &.{ @divExact(gh, m), m, @divExact(gw, m), m, d }), &.{ 0, 2, 4, 1, 3 }), &.{ @divExact(n, m * m), d * m * m });
        const merged = try mm(o, cells, self.merge);
        const a = try o.own(try gelu(try o.contiguous(try mm(o, merged, self.w_in))));
        return mm(o, a, self.w_out);
    }

    fn block(self: *const Tower, o: *Ops, x: Arr, l: *const Layer, cs: Arr) !Arr {
        const heads: c_int = @intCast(self.v.num_attention_heads);
        const hd: c_int = @intCast(self.v.headDim());
        const n = api.getShape(x)[0];
        const h = try o.rms(x, l.attn_norm, vit_eps);
        const q = try o.own(try rope(try mm(o, h, l.wq), cs, heads, hd, false));
        const kt = try o.own(try rope(try mm(o, h, l.wk), cs, heads, hd, true));
        const vh = try o.transpose(try o.reshape(try mm(o, h, l.wv), &.{ n, heads, hd }), &.{ 1, 0, 2 });
        const ctx = try self.attend(o, q, kt, vh);
        const y = try o.binary(.add, x, try mm(o, ctx, l.wo));
        const h2 = try o.rms(y, l.ffn_norm, vit_eps);
        const act = try o.own(try swiglu(try mm(o, h2, l.w1), try mm(o, h2, l.w3)));
        return o.binary(.add, y, try mm(o, act, l.w2));
    }

    /// `q [H, N, hd]` and `kt [H, hd, N]` F32 (BF16 values), `vh [H, N, hd]` BF16 -> `[N, H*hd]` BF16.
    fn attend(self: *const Tower, o: *Ops, q: Arr, kt: Arr, vh: Arr) !Arr {
        const qs = api.getShape(q);
        const n = qs[1];
        const d = qs[0] * qs[2];
        const scale = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(qs[2]))), .float32);
        const rows: c_int = @intCast(@min(attn_query_rows, @as(u32, @intCast(n))));
        const chunks: usize = @intCast(@divFloor(n + rows - 1, rows));
        const parts = try self.gpa.alloc(Arr, chunks);
        defer self.gpa.free(parts);
        for (parts, 0..) |*part, ci| {
            const r0 = @as(c_int, @intCast(ci)) * rows;
            const r1 = @min(n, r0 + rows);
            var co: Ops = .{ .s = o.s };
            defer co.deinit();
            const s = try co.binary(.mul, try co.binary(.mm, try co.slice(q, 1, r0, r1), kt), scale);
            const pr = try co.cast(try co.softmax(s, 2), .bfloat16);
            const out = try co.reshape(try co.transpose(try co.binary(.mm, pr, vh), &.{ 1, 0, 2 }), &.{ r1 - r0, d });
            part.* = try o.own(try co.result(out));
        }
        return if (chunks == 1) parts[0] else o.concat(parts, 0);
    }

    /// `(cos, sin)` of every patch's 2D rotary angles, `[N, hd/2, 2]` F32: pair `j < hd/4` turns by
    /// `row * f[2j]`, pair `hd/4 + j` by `col * f[2j+1]`, `f[i] = 1 / theta^(2i / hd)` in F32 as torch computes it.
    fn ropeTable(self: *const Tower, gh: usize, gw: usize) !Arr {
        const hd = self.v.headDim();
        const half = hd / 2;
        const quarter = hd / 4;
        var freqs: [max_head_dim / 2]f32 = undefined;
        if (hd > max_head_dim) return error.NemochonkVisionShape;
        for (freqs[0..half], 0..) |*f, i| {
            const e = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(hd));
            f.* = 1.0 / std.math.pow(f32, self.v.rope_theta, e);
        }
        const tab = try self.gpa.alloc(f32, gh * gw * hd);
        defer self.gpa.free(tab);
        for (0..gh) |r| {
            for (0..gw) |c| {
                const row = tab[(r * gw + c) * hd ..][0..hd];
                for (0..half) |j| {
                    const ang = if (j < quarter)
                        @as(f32, @floatFromInt(r)) * freqs[2 * j]
                    else
                        @as(f32, @floatFromInt(c)) * freqs[2 * (j - quarter) + 1];
                    row[2 * j] = @cos(ang);
                    row[2 * j + 1] = @sin(ang);
                }
            }
        }
        return api.newData(tab.ptr, &.{ @intCast(gh * gw), @intCast(half), 2 }, .float32);
    }
};

const max_head_dim = 512;

fn mm(o: *Ops, x: Arr, w: Arr) !Arr {
    return o.binary(.mm, x, try o.transpose(w, &.{ 1, 0 }));
}

fn refuse(comptime fmt: []const u8, args: anytype) error{NemochonkVisionUnsupported} {
    if (!@import("builtin").is_test) log.err("nemochonk vision: refusing " ++ fmt ++ "\n", args);
    return error.NemochonkVisionUnsupported;
}

fn need(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype, dims: []const c_int) !Arr {
    var buf: [128]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
    const a = w.get(name) orelse {
        if (!@import("builtin").is_test) log.err("nemochonk vision: missing tensor {s}\n", .{name});
        return error.MissingWeight;
    };
    if (!std.mem.eql(c_int, api.getShape(a), dims) or api.dtype(a) != .bfloat16) {
        if (!@import("builtin").is_test) log.err("nemochonk vision: tensor {s} is not BF16 {any}\n", .{ name, dims });
        return error.NemochonkVisionWeight;
    }
    return a;
}

// ── Kernels ───────────────────────────────────────────────────────────────────────────────────────────────────────

/// One thread per (pair, patch, head): `(a + ib)(cos + i sin)` in F32, rounded to BF16 as `type_as` does, stored F32
/// head-major `[H, N, HD]`, or `[H, HD, N]` (keys, ready for `q k^T`) under `KT`.
pub const rope_source: []const u8 =
    \\const int p = int(thread_position_in_grid.x);
    \\const int n = int(thread_position_in_grid.y);
    \\const int h = int(thread_position_in_grid.z);
    \\const int N = x_shape[0];
    \\if (p >= HD / 2 || n >= N || h >= H) return;
    \\const size_t xi = size_t(n) * size_t(H * HD) + size_t(h * HD + 2 * p);
    \\const float a = float(x[xi]);
    \\const float b = float(x[xi + 1]);
    \\const size_t ci = (size_t(n) * size_t(HD / 2) + size_t(p)) * 2;
    \\const float c = cs[ci];
    \\const float s = cs[ci + 1];
    \\const float re = float(bfloat16_t(a * c - b * s));
    \\const float im = float(bfloat16_t(a * s + b * c));
    \\if (KT) {
    \\  const size_t o = (size_t(h) * size_t(HD) + size_t(2 * p)) * size_t(N) + size_t(n);
    \\  out[o] = re;
    \\  out[o + size_t(N)] = im;
    \\} else {
    \\  const size_t o = (size_t(h) * size_t(N) + size_t(n)) * size_t(HD) + size_t(2 * p);
    \\  out[o] = re;
    \\  out[o + 1] = im;
    \\}
;

/// `bf16(bf16(silu(g)) * u)`, the reference's `SiluAndMul` roundings. Sizes come from the shapes, so one pipeline
/// serves every image.
pub const swiglu_source: []const u8 =
    \\const size_t i = size_t(thread_position_in_grid.x);
    \\if (i >= size_t(gate_shape[0]) * size_t(gate_shape[1])) return;
    \\const float g = float(gate[i]);
    \\const float sg = float(bfloat16_t(g / (1.0f + metal::precise::exp(-g))));
    \\out[i] = bfloat16_t(sg * float(up[i]));
;

/// torch's tanh GELU, `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`, in F32 with one BF16 rounding.
pub const gelu_source: []const u8 =
    \\const size_t i = size_t(thread_position_in_grid.x);
    \\if (i >= size_t(x_shape[0]) * size_t(x_shape[1])) return;
    \\const float v = float(x[i]);
    \\const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    \\out[i] = bfloat16_t(0.5f * v * (1.0f + metal::precise::tanh(inner)));
;

var rope_kernel: ?api.Kernel = null;
const RopeKey = struct { n: c_int, h: c_int, hd: c_int, kt: bool };
var rope_cfgs: Cache(RopeKey) = .{};

fn buildRope(k: RopeKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(if (k.kt) &.{ k.h, k.hd, k.n } else &.{ k.h, k.n, k.hd }, .float32);
    cfg.grid = .{ @divExact(k.hd, 2), k.n, k.h };
    cfg.group = .{ @min(@divExact(k.hd, 2), 64), 1, 1 };
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("HD", .{ .int = k.hd });
    try cfg.addTemplate("KT", .{ .boolean = k.kt });
    return cfg;
}

/// `x [N, H*hd]` BF16, `cs [N, hd/2, 2]` F32 -> rotated F32 `[H, N, hd]` (`[H, hd, N]` when `kt`); the caller owns it.
fn rope(x: Arr, cs: Arr, heads: c_int, hd: c_int, kt: bool) !Arr {
    const k = rope_kernel orelse blk: {
        const made = try api.createKernel("sushi_nemochonk_vision_rope", &.{ "x", "cs" }, &.{"out"}, rope_source, "", true, false);
        rope_kernel = made;
        break :blk made;
    };
    const cfg = try rope_cfgs.get(.{ .n = api.getShape(x)[0], .h = heads, .hd = hd, .kt = kt }, buildRope);
    return api.launch1(k, &.{ x, cs }, cfg);
}

var swiglu_kernel: ?api.Kernel = null;
var gelu_kernel: ?api.Kernel = null;
const EltKey = struct { n: c_int, dims: [2]c_int };
var swiglu_cfgs: Cache(EltKey) = .{};
var gelu_cfgs: Cache(EltKey) = .{};

fn buildElt(k: EltKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&k.dims, .bfloat16);
    cfg.grid = .{ k.n, 1, 1 };
    cfg.group = .{ @min(k.n, 256), 1, 1 };
    return cfg;
}

fn eltKey(x: Arr) !EltKey {
    const s = api.getShape(x);
    if (s.len != 2 or api.dtype(x) != .bfloat16) return error.NemochonkVisionShape;
    return .{ .n = s[0] * s[1], .dims = .{ s[0], s[1] } };
}

/// `[T, I]` BF16 gate and up -> `[T, I]` BF16; the caller owns it.
fn swiglu(gate: Arr, up: Arr) !Arr {
    const k = swiglu_kernel orelse blk: {
        const made = try api.createKernel("sushi_nemochonk_vision_swiglu", &.{ "gate", "up" }, &.{"out"}, swiglu_source, "", true, false);
        swiglu_kernel = made;
        break :blk made;
    };
    const key = try eltKey(gate);
    if (!std.mem.eql(c_int, api.getShape(up), &key.dims)) return error.NemochonkVisionShape;
    return api.launch1(k, &.{ gate, up }, try swiglu_cfgs.get(key, buildElt));
}

/// `[T, D]` BF16 -> `[T, D]` BF16; the caller owns it.
fn gelu(x: Arr) !Arr {
    const k = gelu_kernel orelse blk: {
        const made = try api.createKernel("sushi_nemochonk_vision_gelu", &.{"x"}, &.{"out"}, gelu_source, "", true, false);
        gelu_kernel = made;
        break :blk made;
    };
    return api.launch1(k, &.{x}, try gelu_cfgs.get(try eltKey(x), buildElt));
}

fn intArg(targs: []const custom.RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| {
        if (std.mem.eql(u8, ta.name, name)) return switch (ta.value) {
            .int => |v| v,
            else => null,
        };
    }
    return null;
}

fn ropeFilter(targs: []const custom.RuntimeTarg) bool {
    const h = intArg(targs, "H") orelse return false;
    const hd = intArg(targs, "HD") orelse return false;
    return h >= 1 and hd >= 4 and @rem(hd, 4) == 0;
}

/// The Cooler kernels this module launches (`metallib.zig` lists them).
pub const specs: []const custom.KernelSpec = &.{
    .{
        .name = "sushi_nemochonk_vision_rope",
        .source = if (custom.is_codegen) rope_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "cs", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "HD", .kind = .fc_int },
            .{ .name = "KT", .kind = .fc_bool },
        },
        .fc_filter = ropeFilter,
    },
    .{
        .name = "sushi_nemochonk_vision_swiglu",
        .source = if (custom.is_codegen) swiglu_source else "",
        .inputs = &.{
            .{ .name = "gate", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "up", .ty = .{ .fixed = .bfloat16 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }},
    },
    .{
        .name = "sushi_nemochonk_vision_gelu",
        .source = if (custom.is_codegen) gelu_source else "",
        .inputs = &.{.{ .name = "x", .ty = .{ .fixed = .bfloat16 } }},
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }},
    },
};

// ── Tests ─────────────────────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const media_pre = @import("nemochonk_media_pre.zig");
const safetensors = @import("../safetensors.zig");

fn bf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @intCast((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

/// `tiny_vals` of `tests/dump_nemochonk_vision.py`: exact F32 multiples of `amp / 1024`.
pub fn tinyVal(seed: u32, i: usize, amp: f32) f32 {
    var v: u32 = @as(u32, @intCast(i)) *% 2654435761 +% seed *% 97531;
    v ^= v >> 13;
    v *%= 0x5bd1e995;
    v ^= v >> 15;
    return @as(f32, @floatFromInt(@as(i32, @intCast(v % 2048)) - 1024)) / 1024 * amp;
}

fn putTiny(w: *model_weights.Weights, name: []const u8, seed: u32, dims: []const c_int, amp: f32, norm: bool) !void {
    var n: usize = 1;
    for (dims) |x| n *= @intCast(x);
    const bits = try testing.allocator.alloc(u16, n);
    defer testing.allocator.free(bits);
    for (bits, 0..) |*b, i| b.* = bf16Bits(tinyVal(seed, i, amp) + @as(f32, if (norm) 1 else 0));
    const a = try api.newData(bits.ptr, dims, .bfloat16);
    errdefer api.free(a);
    const key = try w.allocator.dupe(u8, name);
    errdefer w.allocator.free(key);
    try w.map.put(key, a);
}

pub fn tinyConfig() nemochonk_config.Config {
    var c: nemochonk_config.Config = .{ .hidden_size = 48, .rms_norm_eps = 1e-5 };
    c.vision = .{ .hidden_size = 64, .num_hidden_layers = 2, .num_attention_heads = 2, .intermediate_size = 96 };
    return c;
}

/// The tiny tower of `dump_nemochonk_vision.py tiny`.
pub fn tinyWeights() !model_weights.Weights {
    var w = model_weights.Weights.init(testing.allocator);
    errdefer w.deinit();
    const d = 64;
    const it = 96;
    const t = 48;
    try putTiny(&w, "vision_encoder.patch_conv.weight", 1, &.{ d, 3, 14, 14 }, 1.0 / 16.0, false);
    try putTiny(&w, "vision_encoder.ln_pre.weight", 2, &.{d}, 0.25, true);
    try putTiny(&w, "pre_mm_projector_norm.weight", 3, &.{d}, 0.25, true);
    try putTiny(&w, "patch_merger.merging_layer.weight", 4, &.{ d, 4 * d }, 0.125, false);
    try putTiny(&w, "vision_language_adapter.w_in.weight", 5, &.{ t, d }, 0.25, false);
    try putTiny(&w, "vision_language_adapter.w_out.weight", 6, &.{ t, t }, 0.25, false);
    const Leaf = struct { name: []const u8, dims: []const c_int, amp: f32, norm: bool = false };
    const leaves = [_]Leaf{
        .{ .name = "attention_norm", .dims = &.{d}, .amp = 0.25, .norm = true },
        .{ .name = "attention.wq", .dims = &.{ d, d }, .amp = 0.25 },
        .{ .name = "attention.wk", .dims = &.{ d, d }, .amp = 0.25 },
        .{ .name = "attention.wv", .dims = &.{ d, d }, .amp = 0.25 },
        .{ .name = "attention.wo", .dims = &.{ d, d }, .amp = 0.25 },
        .{ .name = "ffn_norm", .dims = &.{d}, .amp = 0.25, .norm = true },
        .{ .name = "feed_forward.w1", .dims = &.{ it, d }, .amp = 0.25 },
        .{ .name = "feed_forward.w2", .dims = &.{ d, it }, .amp = 0.125 },
        .{ .name = "feed_forward.w3", .dims = &.{ it, d }, .amp = 0.25 },
    };
    var buf: [96]u8 = undefined;
    for (0..2) |l| {
        for (leaves, 0..) |leaf, j| {
            const name = try std.fmt.bufPrint(&buf, "vision_encoder.transformer.layers.{d}.{s}.weight", .{ l, leaf.name });
            try putTiny(&w, name, @intCast(10 + 16 * l + j), leaf.dims, leaf.amp, leaf.norm);
        }
    }
    return w;
}

// `dump_nemochonk_vision.py tiny`: the tiny tower on an 84x56 image (4x6 patches, 2x3 output rows), `[6, 48]`.
const tiny_want = [_]f32{
    0.921875, -0.4453125, 2.53125, -1.65625, 0.2578125, -1.9609375, 1.484375, -0.84375,
    -1.125, 1.3515625, 0.53515625, 0.515625, -0.8828125, -0.6796875, -2.140625, -0.01531982421875,
    -0.60546875, -0.7265625, -0.97265625, -0.44921875, -2.3125, -0.94140625, 0.6484375, 0.1572265625,
    1.5859375, -0.71875, 0.67578125, 0.7578125, -1.171875, 0.7578125, 2.671875, 0.84375,
    1.09375, -1.84375, 1.3359375, -0.373046875, 2.578125, -1.109375, -0.24609375, -2.0625,
    0.42578125, -1.890625, -0.09716796875, 0.9765625, -0.427734375, -0.392578125, -1.4140625, -1.6640625,
    0.8125, -0.04638671875, 0.26953125, -0.3046875, 0.57421875, -0.3984375, 0.73828125, 0.1474609375,
    0.0272216796875, 0.359375, 0.054443359375, 0.0498046875, 0.51953125, -0.1298828125, -0.07080078125, -0.4140625,
    -0.291015625, -1.1015625, 0.30078125, 0.12890625, -0.2421875, 0.298828125, 0.177734375, -0.09130859375,
    0.462890625, -0.64453125, 0.5546875, -0.0142822265625, 0.7578125, -0.51171875, 0.12109375, 1.390625,
    -0.91796875, 0.765625, 0.875, 1.0078125, 0.2578125, -0.19140625, 0.62890625, 0.0245361328125,
    0.2001953125, 0.00083160400390625, 0.50390625, 1.0390625, -0.10400390625, 0.373046875, 0.298828125, -0.48828125,
    2.0625, 0.8125, 2.046875, -0.6015625, -0.2294921875, -1.3203125, 0.42578125, -0.47265625,
    -0.00156402587890625, 0.451171875, 0.1416015625, 0.08740234375, -0.04443359375, -0.78125, -0.244140625, -0.9375,
    0.13671875, -1.578125, 0.75, 0.375, 0.01043701171875, -1.1953125, -0.09033203125, -0.57421875,
    1.1328125, -1.7890625, -1.2265625, -0.5234375, 0.92578125, -0.060791015625, -0.66015625, 2.078125,
    0.703125, 0.283203125, 1.0390625, 1.71875, 0.640625, 0.5234375, 0.2373046875, -1.515625,
    0.546875, -0.390625, -0.53515625, 0.85546875, 0.11572265625, 1.2578125, -0.76171875, -2.25,
    2.25, -0.3828125, 1.6875, 0.0341796875, 0.26953125, -1.984375, 1.15625, -0.765625,
    -1.3515625, -0.60546875, 0.85546875, 0.62109375, -0.251953125, -0.490234375, -1.328125, -0.55859375,
    -0.1796875, -2.5, -0.4453125, -0.83203125, -0.578125, -0.8515625, 0.0296630859375, -0.365234375,
    1.484375, -1.1484375, 0.1259765625, -0.0830078125, -0.46875, 0.30078125, 0.7109375, 1.6015625,
    1.1015625, -0.578125, 0.0185546875, 0.024169921875, 1.578125, -2.40625, 0.16796875, -1.1640625,
    1.125, -1.46875, 1.4765625, 1.234375, -0.58984375, 0.5078125, 0.392578125, 0.80859375,
    1.2109375, -0.6171875, 1.46875, -1.3671875, 0.703125, -0.9609375, 0.35546875, 0.052978515625,
    0.050048828125, 0.703125, 0.5859375, 0.37890625, -0.48046875, 0.1376953125, 0.1787109375, 0.6015625,
    -0.16015625, -0.84375, 0.62109375, 0.7734375, -1.0390625, 0.359375, 0.828125, 0.326171875,
    1.078125, -1.0859375, -0.48828125, -0.236328125, 1.5859375, -0.171875, 0.3984375, 0.8984375,
    -0.671875, -0.09619140625, 0.048828125, 0.9296875, -0.1611328125, -1.203125, -0.365234375, -1.21875,
    1.2578125, -0.84375, 0.30078125, 0.79296875, 0.005584716796875, -0.283203125, -0.296875, -0.78125,
    0.6171875, 0.421875, 1.578125, 0.70703125, -1.2890625, -0.765625, -0.72265625, -0.453125,
    0.74609375, -0.54296875, 0.90625, -0.376953125, -1.109375, 2.171875, -0.60546875, -0.9921875,
    0.66015625, -0.56640625, 0.0208740234375, 0.421875, 0.6328125, 0.0439453125, 0.44921875, 0.296875,
    0.56640625, -0.4609375, -0.30078125, -0.046875, -0.5, -0.50390625, -0.70703125, -0.59375,
    -1.5859375, -0.8515625, -0.28515625, 0.3828125, 0.06884765625, -0.8984375, 0.349609375, -1.15625,
    -1.15625, -1.2578125, 0.35546875, 0.57421875, 0.48046875, 1.4296875, -0.59375, 0.796875,
};

/// Host F32 copy of `a`; the caller frees it.
fn hostF32(a: Arr) ![]f32 {
    const f = try api.astype(a, .float32);
    defer api.free(f);
    const c = try api.copyOwned(f);
    defer api.free(c);
    try api.eval(c);
    return testing.allocator.dupe(f32, (try api.data(f32, c))[0..api.size(a)]);
}

test "nemochonk vision: a tiny tower on a 4x6-patch image matches the pixtral.py oracle row for row" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const stream = api.stream();
    const scope = api.enter(stream);
    defer scope.end();

    var w = try tinyWeights();
    defer w.deinit();
    var tower = try Tower.init(testing.allocator, tinyConfig(), &w);
    defer tower.deinit();

    const hgt = 56;
    const wid = 84;
    var px: [3 * hgt * wid]f32 = undefined;
    for (&px, 0..) |*v, i| v.* = tinyVal(7, i, 2);
    const pa = try api.newData(&px, &.{ 3, hgt, wid }, .float32);
    defer api.free(pa);
    var o: Ops = .{ .s = stream };
    defer o.deinit();
    const out = try tower.encode(&o, pa);
    try testing.expectEqualSlices(c_int, &.{ 6, 48 }, api.getShape(out));
    try testing.expectEqual(api.Dtype.bfloat16, api.dtype(out));
    const got = try hostF32(out);
    defer testing.allocator.free(got);
    try testing.expectEqual(tiny_want.len, got.len);
    var top: f32 = 0;
    for (tiny_want) |x| top = @max(top, @abs(x));
    for (got, tiny_want) |g, x| try testing.expectApproxEqAbs(x, g, 1e-2 * top);
}

fn isTowerTensor(name: []const u8) bool {
    for ([_][]const u8{ "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter." }) |p| {
        if (std.mem.startsWith(u8, name, p)) return true;
    }
    return false;
}

/// The tower tensors of a consolidated checkpoint, read straight from its shards.
fn loadTower(io: std.Io, dir: std.Io.Dir) !model_weights.Weights {
    const gpa = testing.allocator;
    const index = try dir.readFileAlloc(io, "consolidated.safetensors.index.json", gpa, .limited(64 << 20));
    defer gpa.free(index);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, index, .{});
    defer parsed.deinit();
    var shards: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer shards.deinit(gpa);
    var it = parsed.value.object.get("weight_map").?.object.iterator();
    while (it.next()) |e| if (isTowerTensor(e.key_ptr.*)) try shards.put(gpa, e.value_ptr.string, {});

    var w = model_weights.Weights.init(gpa);
    errdefer w.deinit();
    for (shards.keys()) |shard| {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const f = try dir.openFile(io, shard, .{});
        defer f.close(io);
        const hdr = try safetensors.readHeaderFile(io, arena.allocator(), f);
        for (hdr.entries) |*e| {
            if (!isTowerTensor(e.key)) continue;
            const bytes = try gpa.alloc(u8, e.nbytes);
            defer gpa.free(bytes);
            if (try f.readPositionalAll(io, bytes, hdr.data_start + e.offset) != bytes.len) return error.SafetensorsUnexpectedEof;
            const a = try api.newData(bytes.ptr, e.shape, e.dtype);
            errdefer api.free(a);
            const key = try gpa.dupe(u8, e.key);
            errdefer gpa.free(key);
            try w.map.put(key, a);
        }
    }
    return w;
}

// `dump_nemochonk_vision.py real <ckpt>`, the F32 reference, on `synthImage(130, 70)` (140x84 pixels, 3x5 output rows):
// each row's L2 norm, then columns 0, 96, ..., 2976.
const real_want = [_][33]f32{
    .{ 3.2591614723205566, 0.030542129650712013, -0.014693192206323147, -0.04499759152531624, 0.06390061974525452, -0.010607481002807617, 0.059723369777202606, -0.02414085902273655, 0.03956230357289314, 0.03862076252698898, 0.029356608167290688, -0.07180523872375488, 0.1296135038137436, 0.08049511909484863, 0.034009113907814026, -0.044755719602108, -0.08694437146186829, -0.09312548488378525, -0.03278697282075882, -0.004676829557865858, 0.020000625401735306, 0.0035995852667838335, -0.004639122635126114, -0.01846655271947384, -0.0037735099904239178, -0.0008210684754885733, -0.01442316547036171, 0.03501758724451065, 0.0336981862783432, 0.0062105958350002766, 0.0155896982178092, 0.008988588117063046, 0.021303744986653328 },
    .{ 3.907343626022339, 0.014233769848942757, -0.06804634630680084, -0.02087710052728653, -0.07429207861423492, 0.05208982154726982, 0.025813106447458267, -0.07393326610326767, 0.03421999514102936, 0.07887247204780579, 0.0231996551156044, -0.11363290995359421, 0.17200753092765808, 0.07611570507287979, 0.0748973935842514, -0.0764680877327919, -0.08025680482387543, -0.09973087161779404, -0.04751639440655708, 0.008154460228979588, -0.02287682332098484, -0.018053345382213593, -0.002016481477767229, -0.0308783371001482, 0.03718140721321106, -0.01885593682527542, -0.021371211856603622, 0.00899373646825552, 0.018247488886117935, 0.09080693125724792, 0.020388163626194, -0.0033390559256076813, 0.028154412284493446 },
    .{ 3.894570827484131, -0.02400258556008339, -0.058628372848033905, -0.050203558057546616, -0.05235743895173073, 0.04579254984855652, 0.04587544873356819, -0.08118198812007904, 0.039701879024505615, 0.06882327049970627, 0.051794711500406265, -0.10726406425237656, 0.17293858528137207, 0.0247912909835577, 0.10477721691131592, 0.011772354133427143, -0.08976037800312042, -0.12063419073820114, -0.04104283079504967, -0.008818350732326508, 0.02024805173277855, -0.011867525056004524, 0.0002064153813989833, -0.01763737201690674, 0.05521518737077713, -0.012404397130012512, 0.01599632389843464, 0.011235549114644527, -0.010469485074281693, 0.07201101630926132, 0.03875729814171791, -0.07591845840215683, 0.009846877306699753 },
    .{ 4.330101013183594, -0.13138574361801147, -0.044450562447309494, -0.07101480662822723, -0.03224710375070572, 0.10442022979259491, 0.06123770400881767, -0.07110561430454254, 0.06459652632474899, 0.09371425211429596, 0.04110997915267944, -0.11735597997903824, 0.1991397887468338, -0.012225933372974396, 0.0727684274315834, 0.04989991337060928, -0.07732871174812317, -0.09381765872240067, 0.011193439364433289, 0.00517513370141387, 0.06958666443824768, 0.0004766471975017339, -0.03245466947555542, -0.0013411323307082057, 0.06746973842382431, -0.012192079797387123, 0.09788525849580765, -0.025888986885547638, -0.0071732401847839355, 0.04106081649661064, 0.045482341200113297, -0.1110549196600914, 0.009997542016208172 },
    .{ 5.021152496337891, 0.0196384247392416, -0.05924968421459198, -0.13213735818862915, 0.13999110460281372, -0.036035552620887756, 0.21301113069057465, -0.060306116938591, 0.06520608812570572, 0.011246093548834324, -0.010536445304751396, -0.0685783177614212, 0.11072029918432236, 0.10816869139671326, 0.1314576417207718, -0.008901487104594707, -0.08059198409318924, -0.07201794534921646, 0.004168391693383455, -0.04826192557811737, 0.05142706260085106, 0.02482982724905014, -0.08814790844917297, 0.00832500122487545, 0.011894444935023785, 0.00010740321886260062, 0.034556515514850616, 0.05356782674789429, 0.0839216336607933, -0.0048957993276417255, 0.02385767549276352, 0.0365169495344162, 0.04757959768176079 },
    .{ 5.419181823730469, -0.1092892736196518, -0.05578590929508209, -0.08268068730831146, 0.010556038469076157, 0.06002921611070633, 0.07561743259429932, -0.057054609060287476, 0.08095628768205643, 0.0748111754655838, 0.04132242500782013, -0.13524122536182404, 0.25997886061668396, 0.02093617245554924, 0.0819176435470581, 0.04510197788476944, -0.05254971608519554, -0.10718145966529846, -0.09389010071754456, -0.04614434018731117, 0.10980036854743958, -0.0058099860325455666, -0.028975993394851685, 0.02024746872484684, 0.1396191418170929, 0.00539443688467145, 0.05819698050618172, -0.04192411154508591, 0.05359053611755371, 0.14336927235126495, -0.006804413627833128, -0.17322659492492676, 0.027716629207134247 },
    .{ 5.520998954772949, -0.018598085269331932, -0.04611438885331154, -0.07920926809310913, -0.017435329034924507, 0.043267011642456055, 0.056460585445165634, -0.053575776517391205, 0.03604913502931595, 0.15499143302440643, 0.04700256511569023, -0.05383097007870674, 0.2517811059951782, -0.04646235704421997, 0.10320890694856644, 0.009281412698328495, -0.2199472039937973, -0.1283767819404602, -0.021122626960277557, 0.006213661283254623, 0.017430122941732407, -0.1218213140964508, -0.05638113245368004, -0.020274734124541283, 0.042361728847026825, -0.0013117347843945026, 0.054049018770456314, 0.03706701472401619, 0.011640255339443684, 0.08144025504589081, 0.041721586138010025, -0.08613865822553635, -0.014299791306257248 },
    .{ 4.549444675445557, 0.019629422575235367, -0.06891164183616638, -0.0384964719414711, -0.022682171314954758, 0.02205410599708557, 0.02651507779955864, -0.07175053656101227, 0.03712525963783264, 0.08582694828510284, 0.1027386263012886, -0.1386350691318512, 0.16484521329402924, 0.07867129892110825, 0.11799490451812744, -0.022837277501821518, -0.08813724666833878, -0.04701574891805649, -0.04833388701081276, 0.06262598931789398, 0.02477324567735195, -0.07257036119699478, 0.02626541256904602, -0.04037049785256386, 0.08612341433763504, 0.05066709965467453, 0.013894808478653431, -0.01877734623849392, 0.024947477504611015, 0.03499295562505722, 0.02654721587896347, -0.061681732535362244, 0.0013444272335618734 },
    .{ 3.3668837547302246, 0.03930727392435074, -0.06731521338224411, -0.03710778430104256, -0.012825935147702694, 0.02760683186352253, 0.05899932235479355, -0.04299278184771538, 0.02210739627480507, 0.050783030688762665, 0.015495424158871174, -0.05468647927045822, 0.15876248478889465, 0.03681048005819321, 0.038093652576208115, -0.10124465823173523, -0.1732426881790161, -0.025018075481057167, -0.04461555927991867, 0.011500779539346695, -0.009091964922845364, 0.014487722888588905, -0.060536324977874756, -0.054572414606809616, -0.026047348976135254, 0.00964819360524416, -0.07830676436424255, -0.02213490754365921, 0.025540314614772797, 0.03174935653805733, 0.07173407822847366, 0.02707318402826786, -0.02229142002761364 },
    .{ 6.0905303955078125, -0.010703698731958866, -0.047267768532037735, -0.11958538740873337, 0.06429038941860199, -0.059304509311914444, 0.20527417957782745, -0.027967020869255066, 0.04976503178477287, 0.11500471830368042, 0.08780227601528168, -0.06445059180259705, 0.21219377219676971, -0.023131629452109337, 0.11074726283550262, 0.004670839291065931, -0.24264565110206604, -0.10398178547620773, 0.04517316073179245, -0.028859667479991913, 0.019203312695026398, -0.11624155938625336, -0.12699072062969208, -0.05980502814054489, -0.03503115847706795, -0.07090284675359726, 0.04788537696003914, 0.021337710320949554, 0.06313463300466537, 0.07465440779924393, 0.12182064354419708, -0.05899037793278694, 0.05525485426187515 },
    .{ 2.9790518283843994, 0.009844902902841568, -0.06617258489131927, -0.04484274238348007, -0.000842754147015512, -0.013175690546631813, 0.050020791590213776, -0.06257370859384537, -0.0050779771991074085, -0.007865185849368572, -0.1043381616473198, -0.02886604517698288, -0.010333034209907055, 0.1264878809452057, 0.11958950012922287, 0.011066630482673645, -0.04689076915383339, 0.024778522551059723, -0.020197682082653046, 0.022005179896950722, 0.013248276896774769, 0.039300110191106796, -0.05438389256596565, -0.018145335838198662, 0.024620037525892258, -0.03632499650120735, -0.05394621938467026, 0.028567442670464516, 0.05091163143515587, -0.006728005595505238, -0.018751943483948708, -0.016743961721658707, -0.030020631849765778 },
    .{ 3.9018120765686035, -0.01828821934759617, -0.06483078002929688, -0.0322946161031723, -0.026667291298508644, 0.026402805000543594, 0.04951018840074539, -0.029350237920880318, 0.021273577585816383, 0.11948661506175995, 0.04028202220797539, -0.04527415707707405, 0.17155905067920685, 0.007317598443478346, 0.06613443046808243, -0.04667889326810837, -0.1782095730304718, -0.07654985785484314, -0.011391258798539639, 0.005448344629257917, -0.04695607349276543, -0.047511544078588486, -0.06110687553882599, -0.05512220412492752, -0.0005582646117545664, -0.05080578476190567, 0.004867742769420147, 0.01393389143049717, 0.014873722568154335, 0.03101411461830139, 0.0652364194393158, -0.02989928610622883, 0.012279105372726917 },
    .{ 3.108757495880127, -0.04704589024186134, -0.063578762114048, -0.039955928921699524, -0.015386744402348995, 0.028586434200406075, 0.05385667830705643, -0.0025604793336242437, 0.00962026882916689, 0.08148238807916641, 0.05343272164463997, -0.065823033452034, 0.14552687108516693, 0.020921984687447548, 0.062300488352775574, -0.02476135455071926, -0.10595718771219254, -0.06400338560342789, 0.010444295592606068, 0.013385389000177383, 0.0015979220625013113, -0.013924108818173409, -0.060601070523262024, -0.028204308822751045, -0.003999210428446531, -0.04509170353412628, 0.007826177403330803, 0.0019761158619076014, 0.01805242709815502, 0.03678230941295624, 0.07133262604475021, -0.04953736811876297, -0.00447225384414196 },
    .{ 2.4253945350646973, -0.009211373515427113, -0.08158337324857712, -0.03349171206355095, 0.0019112819572910666, 0.021917304024100304, 0.044738732278347015, -0.02392912283539772, 0.008326300419867039, 0.02511369064450264, 0.0006711053429171443, -0.02560565248131752, 0.0637122243642807, 0.062019623816013336, 0.06408210098743439, -0.004090902395546436, -0.0479443222284317, -0.04399080201983452, -0.006212400738149881, 0.020340759307146072, -0.017376432195305824, 0.0056126355193555355, -0.041595425456762314, -0.02189745008945465, 0.011162804439663887, -0.06111077219247818, -0.015822794288396835, 0.01733729988336563, 0.06207842379808426, 0.009037898853421211, 0.03946443274617195, 0.004944392014294863, -0.02025141380727291 },
    .{ 3.6078810691833496, -0.0022992133162915707, -0.08712785691022873, -0.06905236095190048, 0.015013146214187145, -0.03326822444796562, 0.054784663021564484, 0.011022505350410938, -0.02599227800965309, 0.021726783365011215, -0.11379305273294449, 0.028095200657844543, -0.015682240948081017, 0.14922654628753662, 0.07879529148340225, 0.011975826695561409, -0.06495430320501328, -0.04653262719511986, 0.010219309478998184, -0.01948087476193905, -0.0267576165497303, 0.020626487210392952, -0.11602143943309784, -0.045629676431417465, 0.04652205482125282, -0.07165481895208359, -0.05328861251473427, 0.03553987294435501, 0.03734639659523964, -0.06096983700990677, -0.057799480855464935, -0.01029531005769968, 0.045254871249198914 },
};
/// The 30-layer BF16 path's own drift from F32 (measured 2.1% and 1.2e-2; torch's BF16 run drifts 2.2% and 7.8e-3).
const real_norm_rel: f32 = 0.04;
const real_abs: f32 = 0.025;

test "nemochonk vision: the release tower encodes a 130x70 image within BF16 drift of the F32 reference (NEMOCHONK_VISION_REAL)" {
    const dir_z = std.c.getenv("NEMOCHONK_VISION_REAL") orelse return error.SkipZigTest;
    try api.requireGpu();
    const gpa = testing.allocator;
    const io = testing.io;
    var dir = try std.Io.Dir.openDirAbsolute(io, std.mem.span(dir_z), .{});
    defer dir.close(io);
    const params = try dir.readFileAlloc(io, "params.json", gpa, .limited(1 << 20));
    defer gpa.free(params);
    const c = try nemochonk_config.parseSlice(gpa, params);
    const v = c.vision.?;

    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const stream = api.stream();
    const scope = api.enter(stream);
    defer scope.end();
    var w = try loadTower(io, dir);
    defer w.deinit();
    var tower = try Tower.init(gpa, c, &w);
    defer tower.deinit();

    const mc: media_pre.Cfg = .{
        .patch_size = v.patch_size,
        .image_size = v.image_size,
        .spatial_merge_size = v.spatial_merge_size,
        .image_token_id = v.image_token_id,
        .image_break_token_id = v.image_break_token_id,
        .image_end_token_id = v.image_end_token_id,
    };
    const grid = try media_pre.plan(130, 70, mc);
    const rgb = try media_pre.synthImage(gpa, 130, 70);
    defer gpa.free(rgb);
    const px = try gpa.alloc(f32, grid.pixelCount());
    defer gpa.free(px);
    try media_pre.pixels(gpa, rgb, 130, 70, grid, px);
    const pa = try api.newData(px.ptr, &.{ 3, @intCast(grid.pixel_h), @intCast(grid.pixel_w) }, .float32);
    defer api.free(pa);
    var o: Ops = .{ .s = stream };
    defer o.deinit();
    const out = try tower.encode(&o, pa);
    try testing.expectEqualSlices(c_int, &.{ @intCast(real_want.len), @intCast(c.hidden_size) }, api.getShape(out));
    const got = try hostF32(out);
    defer gpa.free(got);
    const t = c.hidden_size;
    for (real_want, 0..) |want, r| {
        const row = got[r * t ..][0..t];
        var ss: f64 = 0;
        for (row) |x| ss += @as(f64, x) * x;
        try testing.expectApproxEqRel(want[0], @as(f32, @floatCast(@sqrt(ss))), real_norm_rel);
        for (want[1..], 0..) |x, j| try testing.expectApproxEqAbs(x, row[j * (t / 32)], real_abs);
    }
}
