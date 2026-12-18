//! NemoChonk feed-forward blocks on Cooler: the dense clamped-ReLU^2 FFN and the shortcut latent MoE.
//! - `relu2(x) = relu(s * tanh(x / s))^2` in f32 with one output cast (`mlp.py` `_clamped_relu2_kernel`).
//! - Latent MoE (`moe.py` `MistralLatentMoE`): the router reads the pre-mixer shortcut `x_s` in f32
//!   (`logits = x_s @ gate^T`), `nemochonk_route.pick` selects; the routed experts run on `down(x_s)` (latent),
//!   `w2(relu2(w1 latent))` each, summed in f32 with their weights, then `up(RMSNorm(sum))`; the shared expert runs
//!   on the post-mixer FFN read. The block's update is `routed + shared`, added in f32 by the wide write.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const exl3 = @import("sushi_exl3");
const route = @import("nemochonk_route.zig");
const norm = @import("nemochonk_norm.zig");
const fp8mm = @import("nemochonk_fp8mm.zig");
const Cache = @import("nemochonk_kcfg.zig").Cache;
const Arr = api.Arr;

/// A projection: BF16 `w [out, in]`; MXFP8, `w` e4m3 codes U8 with `scales` UE8M0 U8 (`nemochonk_fp8mm`); or STQ.
pub const Lin = struct {
    w: Arr = api.none,
    scales: Arr = api.none,
    stq: ?exl3.stq_bank.Bank = null,

    pub fn dense(w: Arr) Lin {
        return .{ .w = w };
    }

    pub fn mxfp8(w: Arr, scales: Arr) Lin {
        return .{ .w = w, .scales = scales };
    }
};

/// Rows a decode/verify product runs as row-wise gemv, so each verify row equals its one-row decode bit for bit.
pub const verify_rows_max: c_int = 4;

/// `a @ b` row by row for `2..=verify_rows_max` rows (each row its own gemv), else one product.
pub fn mmByRow(o: *Ops, a: Arr, b: Arr) !Arr {
    const t = api.getShape(a)[0];
    if (t < 2 or t > verify_rows_max) return o.binary(.mm, a, b);
    var rows: [verify_rows_max]Arr = undefined;
    const tu: usize = @intCast(t);
    for (0..tu) |r| {
        const ri: c_int = @intCast(r);
        rows[r] = try o.binary(.mm, try o.slice(a, 0, ri, ri + 1), b);
    }
    return o.concat(rows[0..tu], 0);
}

/// `x @ w^T` in BF16 (f32 accumulation): `x [T, in]` -> `[T, out]` BF16. Up to `verify_rows_max` rows run in one
/// `rowsLinear` launch, the weight read once and each row its one-row bits. An MXFP8 weight serves the same bits on
/// those rows (its gemv decodes each code to the snapped BF16 value); a wider input the BF16 product of the
/// dequantized weight, the snapped weight's bits.
pub fn linear(o: *Ops, x: Arr, lin: Lin) !Arr {
    if (lin.stq) |bank| return exl3.stq_bank.applyStored(o.s, x, bank, .{ .joined_rows_max = 32 });
    const xb = if (api.dtype(x) == .bfloat16) x else try o.cast(x, .bfloat16);
    if (lin.scales.ctx != null) {
        if (fp8mm.rowsApply(xb, lin.w)) return o.own(try fp8mm.rows(try o.contiguous(xb), lin.w, lin.scales));
        return mmByRow(o, xb, try o.transpose(try o.own(try fp8mm.dequant(lin.w, lin.scales)), &.{ 1, 0 }));
    }
    if (rowsApply(xb, lin.w)) return o.own(try rowsLinear(try o.contiguous(xb), lin.w));
    return mmByRow(o, xb, try o.transpose(lin.w, &.{ 1, 0 }));
}

/// Output rows a simdgroup sums, and simdgroups a threadgroup, of `rows_source`.
const rows_tm: c_int = 4;
const rows_nsg: c_int = 4;

/// `out [R, N] bf16 = x [R, K] bf16 @ w [N, K] bf16 ^T`, f32 sums rounded once. Lane `l` reads columns `l*8 + k*256`
/// (two bf16x4 loads) of each of its simdgroup's `TM` weight rows, an explicit fma chain per row and output, then the
/// simdgroup reduces the lanes: a row's sums never depend on how many rows share the launch, so a verify row is its
/// one-row decode's bits. Out-of-range rows of the last threadgroup read the last weight row and drop their sums.
pub const rows_source: [:0]const u8 =
    \\using B4 = metal::vec<bfloat16_t, 4>;
    \\constexpr int MAX_ROWS = 4;
    \\constexpr int TM = 4;
    \\constexpr int NSG = 4;
    \\constexpr int BLOCK = 32 * 8;
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const uint lane = thread_index_in_simdgroup;
    \\const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup)) * TM;
    \\if (n0 >= N) return;
    \\float acc[MAX_ROWS][TM];
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < MAX_ROWS; ++t) {
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) acc[t][m] = 0.0f;
    \\}
    \\const device bfloat16_t* wr[TM];
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < TM; ++m) wr[m] = w + size_t(metal::min(n0 + m, N - 1)) * size_t(K);
    \\for (int c = int(lane) * 8; c < K; c += BLOCK) {
    \\  float4 xa[MAX_ROWS], xb[MAX_ROWS];
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < MAX_ROWS; ++t) {
    \\    if (t >= ROWS) break;
    \\    const device bfloat16_t* xr = x + size_t(t) * size_t(K) + size_t(c);
    \\    xa[t] = float4(*(const device B4*)xr);
    \\    xb[t] = float4(*(const device B4*)(xr + 4));
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) {
    \\    const float4 wa = float4(*(const device B4*)(wr[m] + c));
    \\    const float4 wb = float4(*(const device B4*)(wr[m] + c + 4));
    \\    #pragma clang loop unroll(full)
    \\    for (int t = 0; t < MAX_ROWS; ++t) {
    \\      if (t >= ROWS) break;
    \\      float s = acc[t][m];
    \\      s = metal::fma(wa.x, xa[t].x, s);
    \\      s = metal::fma(wa.y, xa[t].y, s);
    \\      s = metal::fma(wa.z, xa[t].z, s);
    \\      s = metal::fma(wa.w, xa[t].w, s);
    \\      s = metal::fma(wb.x, xb[t].x, s);
    \\      s = metal::fma(wb.y, xb[t].y, s);
    \\      s = metal::fma(wb.z, xb[t].z, s);
    \\      s = metal::fma(wb.w, xb[t].w, s);
    \\      acc[t][m] = s;
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < MAX_ROWS; ++t) {
    \\  if (t >= ROWS) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) {
    \\    const float s = metal::simd_sum(acc[t][m]);
    \\    if (lane == 0u && n0 + m < N) out[size_t(t) * size_t(N) + size_t(n0 + m)] = bfloat16_t(s);
    \\  }
    \\}
;

var rows_kernel: ?api.Kernel = null;
const RowsKey = struct { rows: c_int, n: c_int, k: c_int };
var rows_cfgs: Cache(RowsKey) = .{};

fn buildRows(k: RowsKey) !*api.KernelConfig {
    const per_group = rows_tm * rows_nsg;
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.n }, .bfloat16);
    cfg.grid = .{ @divFloor(k.n + per_group - 1, per_group) * 32 * rows_nsg, 1, 1 };
    cfg.group = .{ 32 * rows_nsg, 1, 1 };
    try cfg.addTemplate("ROWS", .{ .int = k.rows });
    return cfg;
}

/// Makes the four `rowsLinear` pipelines (one a row count: sizes come from the shapes) before a load seals, so no
/// decode or verify width compiles one inside a request.
pub fn warmRows() !void {
    var r: c_int = 1;
    while (r <= verify_rows_max) : (r += 1) {
        const x = try api.zeros(&.{ r, 8 }, .bfloat16);
        defer api.free(x);
        const w = try api.zeros(&.{ 8, 8 }, .bfloat16);
        defer api.free(w);
        const y = try rowsLinear(x, w);
        defer api.free(y);
        try api.eval(y);
    }
}

/// Whether `rowsLinear` takes `x [T, K]` bf16 against `w [N, K]` bf16: 1 to `verify_rows_max` rows, `K` a multiple of 8.
/// Decided by the row count's range and the weight alone, so a decode row and a verify row take the same arm.
pub fn rowsApply(x: Arr, w: Arr) bool {
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    return xs.len == 2 and ws.len == 2 and xs[0] >= 1 and xs[0] <= verify_rows_max and xs[1] == ws[1] and
        @rem(ws[1], 8) == 0 and api.dtype(x) == .bfloat16 and api.dtype(w) == .bfloat16;
}

/// `x @ w^T` as BF16 `[T, N]` in one launch (`rows_source`); refuses what `rowsApply` refuses. Caller frees.
pub fn rowsLinear(x: Arr, w: Arr) !Arr {
    if (!rowsApply(x, w)) return error.NemochonkRowsShape;
    if (rows_kernel == null) rows_kernel = try api.createKernel("sushi_nemochonk_rows", &.{ "x", "w" }, &.{"out"}, rows_source, "", true, false);
    const xs = api.getShape(x);
    const cfg = try rows_cfgs.get(.{ .rows = xs[0], .n = api.getShape(w)[0], .k = xs[1] }, buildRows);
    return api.launch1(rows_kernel.?, &.{ x, w }, cfg);
}

/// The element count comes from the flat input's shape, so one pipeline serves every row count.
pub const relu2_source: [:0]const u8 =
    \\const size_t i = size_t(thread_position_in_grid.x);
    \\if (i >= size_t(x_in_shape[0])) return;
    \\const float s = as_type<float>(SCALE);
    \\float x = sushi_fc_ld(x_in, i, T_DT);
    \\if (s > 0.0f) x = s * metal::precise::tanh(x * (1.0f / s));
    \\const float r = metal::max(x, 0.0f);
    \\sushi_fc_st(out, i, r * r, T_DT);
;

const f32_bf16: []const custom.Dtype = &.{ .float32, .bfloat16 };

pub const specs: []const custom.KernelSpec = &.{ .{
    .name = "sushi_nemochonk_rows",
    .source = rows_source,
    .inputs = &.{
        .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "w", .ty = .{ .fixed = .bfloat16 } },
    },
    .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }},
    .params = &.{
        .{ .name = "ROWS", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4 } },
    },
}, .{
    .name = "sushi_nemochonk_relu2",
    .source = relu2_source,
    .inputs = &.{.{ .name = "x_in", .ty = .{ .param = "T" } }},
    .outputs = &.{.{ .name = "out", .ty = .{ .param = "T" } }},
    .params = &.{
        .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
        .{ .name = "SCALE", .kind = .fc_int },
    },
}};

var relu2_kernel: ?api.Kernel = null;
const Relu2Key = struct { n: c_int, dt: api.Dtype, scale: c_int };
var relu2_cfgs: Cache(Relu2Key) = .{};

fn buildRelu2(k: Relu2Key) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{k.n}, k.dt);
    cfg.grid = .{ k.n, 1, 1 };
    cfg.group = .{ @min(256, k.n), 1, 1 };
    try cfg.addTemplate("T", .{ .dtype = k.dt });
    try cfg.addTemplate("SCALE", .{ .int = k.scale });
    return cfg;
}

/// The tanh-clamped squared ReLU of `x`, same shape and dtype.
pub fn relu2(o: *Ops, x: Arr, scale: f32) !Arr {
    const n: c_int = @intCast(api.size(x));
    if (relu2_kernel == null) relu2_kernel = try api.createKernel("sushi_nemochonk_relu2", &.{"x_in"}, &.{"out"}, relu2_source, "", true, false);
    const cfg = try relu2_cfgs.get(.{ .n = n, .dt = api.dtype(x), .scale = @bitCast(scale) }, buildRelu2);
    const flat = try api.launch1(relu2_kernel.?, &.{try o.reshape(try o.contiguous(x), &.{n})}, cfg);
    return o.reshape(try o.own(flat), api.getShape(x));
}

pub const Dense = struct { w1: Lin, w2: Lin };

/// `w2(relu2(w1 x))` -> BF16.
pub fn dense(o: *Ops, x: Arr, d: Dense, scale: f32) !Arr {
    return linear(o, try relu2(o, try linear(o, x, d.w1), scale), d.w2);
}

/// Native MXFP4 routed banks: `w1 [E, inter, latent/8]` U32 codes with `[E, inter, latent/32]` UE8M0 scales, and
/// `w2 [E, latent, inter/8]` with `[E, latent, inter/32]`.
pub const Bank = struct { w1: Arr, s1: Arr, w2: Arr, s2: Arr };

pub const Moe = struct {
    /// `[E, H]` f32: the router runs in f32.
    gate: Arr,
    /// `[E]` f32 selection bias.
    bias: Arr,
    down: Lin,
    up: Lin,
    latent_norm: Arr,
    shared: Dense,
    bank: ?Bank = null,
    /// STQ routed banks (`nemochonk_stq`), in place of `bank` on an STQ pack.
    stq: ?@import("nemochonk_stq.zig").Bank = null,
};

pub const Geometry = struct { experts: u32, top_k: u32, routed_scale: f32, normalized: bool = true, logit_bias: bool = false, clamp: f32, eps: f32 };

pub const Out = struct {
    routed: Arr,
    shared: Arr,
    picks: Arr,
    weights: Arr,
    /// The routed experts' input `[T, L]` bf16: the shortcut read through the latent down projection.
    latent: Arr,
};

/// The router's picks and weights `[T, k]` for the pre-mixer shortcut read `[T, H]`.
pub fn routeOf(o: *Ops, g: Geometry, m: Moe, shortcut: Arr) !route.Picked {
    const logits = try mmByRow(o, try o.cast(shortcut, .float32), try o.transpose(m.gate, &.{ 1, 0 }));
    return route.pick(try o.contiguous(logits), m.bias, @intCast(g.top_k), g.normalized, g.logit_bias, g.routed_scale, null);
}

/// Routed experts over resident native banks: `latent [T, L]` BF16 with picks/weights `[T, k]` -> f32 sum `[T, L]`.
pub fn expertsNative(o: *Ops, g: Geometry, b: Bank, latent: Arr, picks: Arr, weights: Arr) !Arr {
    const t = api.getShape(latent)[0];
    const l = api.getShape(latent)[1];
    const k: c_int = @intCast(g.top_k);
    const rows = try o.own(try api.arange(0, @floatFromInt(t), 1, .uint32));
    const rep = try o.reshape(try o.broadcast(try o.reshape(rows, &.{ t, 1 }), &.{ t, k }), &.{t * k});
    const x = try o.reshape(try o.take(latent, rep, 0), &.{ t * k, 1, l });
    const ids = try o.reshape(try o.contiguous(picks), &.{t * k});
    const h = try o.own(try api.gatherQmm(x, b.w1, b.s1, api.none, api.none, ids, .mxfp4, false));
    const a = try relu2(o, h, g.clamp);
    const y = try o.own(try api.gatherQmm(a, b.w2, b.s2, api.none, api.none, ids, .mxfp4, false));
    const yk = try o.cast(try o.reshape(y, &.{ t, k, l }), .float32);
    const wk = try o.reshape(weights, &.{ t, k, 1 });
    return o.reduce(try o.binary(.mul, yk, wk), 1, false, false);
}

/// The latent MoE: router on `shortcut`, routed experts in the latent space, shared expert on `ffn_in`.
pub fn forward(o: *Ops, g: Geometry, m: Moe, ffn_in: Arr, shortcut: Arr) !Out {
    const picked = try routeOf(o, g, m, shortcut);
    const picks = try o.own(picked.picks);
    const weights = try o.own(picked.weights);
    const latent = try linear(o, shortcut, m.down);
    const sum = if (m.stq) |sb| try @import("nemochonk_stq.zig").experts(o, g, sb, latent, picks, weights) else blk: {
        const bank = m.bank orelse return error.NemochonkExpertBankMissing;
        // Decode and verify rows keep the per-pair gemv bits; a prefill sorts its pairs by expert into one GEMM each.
        break :blk if (api.getShape(latent)[0] > verify_rows_max)
            try @import("nemochonk_experts.zig").expertsSorted(o, g, bank, latent, picks, weights)
        else
            try expertsNative(o, g, bank, latent, picks, weights);
    };
    const normed = try o.own(try norm.rmsNorm(try o.cast(sum, .bfloat16), m.latent_norm, g.eps));
    const routed = try linear(o, normed, m.up);
    const shared = try dense(o, ffn_in, m.shared, g.clamp);
    return .{ .routed = routed, .shared = shared, .picks = picks, .weights = weights, .latent = latent };
}

const testing = std.testing;

fn e2m1(code: u4) f32 {
    const mag = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const v = mag[code & 7];
    return if (code & 8 != 0) -v else v;
}

fn bf16Round(v: f32) f32 {
    const b: u32 = @bitCast(v);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

fn relu2Host(x: f32, s: f32) f32 {
    const c = s * std.math.tanh(x / s);
    const r = @max(c, 0);
    return r * r;
}

test "nemochonk MoE: native MXFP4 experts and clamped ReLU^2 match a dequantized host reference" {
    try api.requireGpu();
    const e_n = 4;
    const inter = 64;
    const lat = 32;
    const t_n = 3;
    const k_n = 2;
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    var w1c: [e_n * inter * lat / 2]u8 = undefined;
    var w2c: [e_n * lat * inter / 2]u8 = undefined;
    var s1: [e_n * inter * lat / 32]u8 = undefined;
    var s2: [e_n * lat * inter / 32]u8 = undefined;
    rnd.bytes(&w1c);
    rnd.bytes(&w2c);
    for (&s1) |*v| v.* = 120 + rnd.uintLessThan(u8, 6);
    for (&s2) |*v| v.* = 120 + rnd.uintLessThan(u8, 6);
    var x: [t_n * lat]u16 = undefined;
    var xf: [t_n * lat]f32 = undefined;
    for (&x, &xf) |*v, *f| {
        f.* = bf16Round(rnd.floatNorm(f32));
        v.* = @intCast(@as(u32, @bitCast(f.*)) >> 16);
    }
    const picks = [_]u32{ 0, 3, 2, 1, 3, 0 };
    const wts = [_]f32{ 1.25, 0.5, 0.75, 2.0, 1.0, 0.25 };

    const b: Bank = .{
        .w1 = try api.newData(&w1c, &.{ e_n, inter, lat / 8 }, .uint32),
        .s1 = try api.newData(&s1, &.{ e_n, inter, lat / 32 }, .uint8),
        .w2 = try api.newData(&w2c, &.{ e_n, lat, inter / 8 }, .uint32),
        .s2 = try api.newData(&s2, &.{ e_n, lat, inter / 32 }, .uint8),
    };
    defer inline for (.{ b.w1, b.s1, b.w2, b.s2 }) |a| api.free(a);
    const xa = try api.newData(&x, &.{ t_n, lat }, .bfloat16);
    defer api.free(xa);
    const pa = try api.newData(&picks, &.{ t_n, k_n }, .uint32);
    defer api.free(pa);
    const wa = try api.newData(&wts, &.{ t_n, k_n }, .float32);
    defer api.free(wa);
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const stream = api.stream();
    const scope = api.enter(stream);
    defer scope.end();
    var o: Ops = .{ .s = stream };
    defer o.deinit();
    const g: Geometry = .{ .experts = e_n, .top_k = k_n, .routed_scale = 1, .clamp = 16, .eps = 1e-5 };
    const got = try expertsNative(&o, g, b, xa, pa, wa);
    try api.eval(got);
    const gv = try api.data(f32, got);

    const deq = struct {
        fn w(codes: []const u8, scales: []const u8, out: usize, in: usize, e: usize, r: usize, c: usize) f32 {
            const flat = (e * out + r) * in + c;
            const byte = codes[flat / 2];
            const code: u4 = @intCast(if (flat % 2 == 0) byte & 0xf else byte >> 4);
            const sc = scales[(e * out + r) * (in / 32) + c / 32];
            return e2m1(code) * std.math.pow(f32, 2, @as(f32, @floatFromInt(@as(i32, sc) - 127)));
        }
    };
    for (0..t_n) |t| {
        var acc: [lat]f32 = @splat(0);
        for (0..k_n) |j| {
            const e = picks[t * k_n + j];
            var h: [inter]f32 = undefined;
            for (0..inter) |r| {
                var s: f32 = 0;
                for (0..lat) |c| s += xf[t * lat + c] * deq.w(&w1c, &s1, inter, lat, e, r, c);
                h[r] = bf16Round(relu2Host(bf16Round(s), 16));
            }
            for (0..lat) |r| {
                var s: f32 = 0;
                for (0..inter) |c| s += h[c] * deq.w(&w2c, &s2, lat, inter, e, r, c);
                acc[r] += wts[t * k_n + j] * bf16Round(s);
            }
        }
        for (0..lat) |r| try testing.expectApproxEqAbs(acc[r], gv[t * lat + r], 2e-2 * @max(1.0, @abs(acc[r])));
    }
}

test "nemochonk MoE: a linear's 1..4 rows in one launch are each its one-row bits, near an f64 product, at tiny and release shapes" {
    try api.requireGpu();
    const a = testing.allocator;
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const stream = api.stream();
    const scope = api.enter(stream);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(41);
    const rnd = prng.random();
    // Tiny GDP out (32 -> 128), a latent down (3072 -> 768), a ragged N past a threadgroup (3072 -> 1000), K off 256.
    for ([_][2]usize{ .{ 128, 32 }, .{ 768, 3072 }, .{ 1000, 3072 }, .{ 96, 1544 } }) |shape| {
        const n = shape[0];
        const k = shape[1];
        var o: Ops = .{ .s = stream };
        defer o.deinit();
        const wv = try a.alloc(u16, n * k);
        defer a.free(wv);
        const xv = try a.alloc(u16, @as(usize, @intCast(verify_rows_max)) * k);
        defer a.free(xv);
        for (wv) |*e| e.* = @intCast(@as(u32, @bitCast(bf16Round(rnd.floatNorm(f32) * 0.05))) >> 16);
        for (xv) |*e| e.* = @intCast(@as(u32, @bitCast(bf16Round(rnd.floatNorm(f32)))) >> 16);
        const w = try o.own(try api.newData(wv.ptr, &.{ @intCast(n), @intCast(k) }, .bfloat16));
        const x_all = try o.own(try api.newData(xv.ptr, &.{ verify_rows_max, @intCast(k) }, .bfloat16));
        var r: c_int = 1;
        while (r <= verify_rows_max) : (r += 1) {
            const got = try linear(&o, try o.contiguous(try o.slice(x_all, 0, 0, r)), Lin.dense(w));
            try api.eval(got);
            const gv = try api.data(u16, got);
            for (0..@intCast(r)) |t| {
                const ti: c_int = @intCast(t);
                const one = try linear(&o, try o.contiguous(try o.slice(x_all, 0, ti, ti + 1)), Lin.dense(w));
                try api.eval(one);
                try testing.expectEqualSlices(u16, try api.data(u16, one), gv[t * n ..][0..n]);
                for (0..n) |j| {
                    var want: f64 = 0;
                    var mag: f64 = 0;
                    for (0..k) |c| {
                        const xf: f32 = @bitCast(@as(u32, xv[t * k + c]) << 16);
                        const wf: f32 = @bitCast(@as(u32, wv[j * k + c]) << 16);
                        const p = @as(f64, xf) * wf;
                        want += p;
                        mag += @abs(p);
                    }
                    const g: f64 = @as(f32, @bitCast(@as(u32, gv[t * n + j]) << 16));
                    try testing.expect(@abs(g - want) <= @abs(want) / 128 + mag * 1e-6);
                }
            }
        }
    }
}
