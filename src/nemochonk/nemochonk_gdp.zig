//! NemoChonk GDP (Gated DeltaProduct, Householder-3) linear-attention core on Sushi Cooler: the depthwise causal
//! conv + SiLU over raw `q | k | v`, the serial Householder recurrence with in-kernel F32 L2 normalization, and the
//! SiLU-gated per-head RMSNorm before `o_proj`. Projections are the caller's.
//!
//! Numerics follow the official reference (`gdp.py`, `gdp_decode_prep.py`, `gdp_log_decay.py`, FLA's
//! `fused_recurrent` and `layernorm_guard`): conv products and accumulation in F32, SiLU output rounded to the
//! activation dtype; `q`/`k` normalized in F32 as `x / sqrt(sum(x^2) + 1e-6)`, `q` then scaled by `Dk^-0.5`;
//! `log_g = max(-exp(A_log) * softplus(decay + dt_bias), lower_bound)` and `beta = sigmoid(beta_logits)` in F32;
//! per token `S *= exp(log_g)`, then for each update `S += k_r (x) (v_r - S k_r) * beta_r`, then `y = S q`; F32 state.
//! The core output rounds to BF16 (the reference's output buffer) before `RMSNormGated(norm_before_gate=False)`,
//! which computes `y * silu(gate)`, the RMS over `Dv` and the `o_norm` product in F32 with one BF16 cast.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const kcfg = @import("nemochonk_kcfg.zig");
const nemochonk_config = @import("nemochonk_config.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
const Arr = api.Arr;

/// The widest captured segment: a verify of the pending token and the deepest chain's drafts.
pub const capture_rows_max: u32 = 1 + nemochonk_config.max_mtp_depth;

pub const Geometry = struct {
    heads: u32,
    dk: u32,
    dv: u32,
    r: u32 = 3,
    kernel: u32 = 4,
    /// `rms_norm_eps` of the gated output norm.
    eps: f32,
    lower_bound: ?f32 = null,

    pub fn of(c: nemochonk_config.Gdp, eps: f32) Geometry {
        return .{
            .heads = c.n_qk_heads,
            .dk = c.qk_head_dim,
            .dv = c.v_head_dim,
            .r = c.num_householder,
            .kernel = c.conv_kernel_size,
            .eps = eps,
            .lower_bound = c.decay_lower_bound,
        };
    }

    /// Channels of `q[H,Dk] | k[R,H,Dk] | v[R,H,Dv]`.
    pub fn convDim(g: Geometry) u32 {
        return g.heads * g.dk + g.r * g.heads * (g.dk + g.dv);
    }

    pub fn vInner(g: Geometry) u32 {
        return g.heads * g.dv;
    }

    fn check(g: Geometry) !void {
        if (g.heads == 0 or g.dv == 0 or g.r == 0 or g.dk < 32 or g.dk > 256 or g.dk % 32 != 0 or
            g.kernel < 2 or g.kernel > max_kernel) return error.NemochonkGdpGeometry;
    }
};

pub const Weights = struct {
    /// `[conv_dim, K]` (any shape of that many elements) BF16, tap 0 the oldest row.
    conv_w: Arr,
    /// `[H]` F32.
    a_log: Arr,
    /// `[H]` F32.
    dt_bias: Arr,
    /// `[H * Dv]` BF16 or F32.
    o_norm: Arr,
};

/// One sequence's recurrent state. Null fields are a fresh sequence (zeros); `mix` fills and replaces them. Under a
/// plan (a dry recording or an arena execution) both are present and sole, and `mix` writes them in place.
pub const State = struct {
    /// `[K-1, conv_dim]` BF16: the last raw conv input rows.
    conv: ?Arr = null,
    /// `[H, Dv, Dk]` F32.
    ssm: ?Arr = null,

    pub fn deinit(self: *State) void {
        if (self.conv) |a| api.free(a);
        if (self.ssm) |a| api.free(a);
        self.* = .{};
    }
};

/// Rollback data of a verify segment of `T >= 2` rows: restoring `a` accepted drafts takes conv rows
/// `[a+1, a+K)` of `conv_in` and `states[a]`. Under a plan both are views of the fixed blocks, which a capture
/// writes in place and which outlive `deinit` (`release` frees them).
pub const Capture = struct {
    /// `[K-1+T, conv_dim]` BF16: the prior tail, then the segment's raw rows.
    conv_in: Arr = api.none,
    /// `[T-1, H, Dv, Dk]` F32: the state after each of the first `T-1` tokens.
    states: Arr = api.none,
    /// `[K-1+capture_rows_max, conv_dim]` BF16 and `[capture_rows_max-1, H, Dv, Dk]` F32 fixed blocks.
    conv_fixed: ?Arr = null,
    states_fixed: ?Arr = null,

    /// Drops the latest capture (the views or arrays it holds), keeping the fixed blocks.
    pub fn deinit(self: *Capture) void {
        api.free(self.conv_in);
        api.free(self.states);
        self.conv_in = api.none;
        self.states = api.none;
    }

    /// Drops the capture and its fixed blocks.
    pub fn release(self: *Capture) void {
        self.deinit();
        fixed_ring.freeOne(&self.conv_fixed);
        fixed_ring.freeOne(&self.states_fixed);
    }

    /// Makes the fixed blocks a planned capture writes in place.
    pub fn reserveFixed(self: *Capture, g: Geometry) !void {
        const s = api.stream();
        try fixed_ring.ensureShape(&self.conv_fixed, &.{ @intCast(g.kernel - 1 + capture_rows_max), @intCast(g.convDim()) }, .bfloat16, s);
        try fixed_ring.ensureShape(&self.states_fixed, &.{ @intCast(capture_rows_max - 1), @intCast(g.heads), @intCast(g.dv), @intCast(g.dk) }, .float32, s);
    }
};

pub const Seg = struct { len: usize, state: *State, capture: ?*Capture = null };

/// `qkv [sumT, conv_dim]` BF16 raw projections (update-major `k`/`v`), `decay [sumT, H]` and `beta [sumT, R*H]`
/// (`[R,H]` update-major) BF16 or F32 logits, `gate [sumT, H*Dv]` BF16. Returns `[sumT, H*Dv]` BF16, the input of
/// `o_proj`; the caller frees it. Each segment is one sequence in row order, its state replaced by the advanced one;
/// a segment with `capture` (at least two rows) also gets its rollback data, replacing what the capture held.
pub fn mix(g: Geometry, w: Weights, qkv: Arr, decay: Arr, beta: Arr, gate: Arr, segs: []const Seg) !Arr {
    try g.check();
    const c: c_int = @intCast(g.convDim());
    const h: c_int = @intCast(g.heads);
    const qs = api.getShape(qkv);
    if (qs.len != 2 or qs[1] != c or api.dtype(qkv) != .bfloat16 or segs.len == 0) return error.NemochonkGdpShape;
    const rows = qs[0];
    try expectRows(decay, rows, h, true);
    try expectRows(beta, rows, @intCast(g.r * g.heads), true);
    try expectRows(gate, rows, @intCast(g.vInner()), false);
    if (api.size(w.conv_w) != @as(usize, @intCast(c)) * g.kernel or api.dtype(w.conv_w) != .bfloat16) return error.NemochonkGdpShape;
    for ([_]Arr{ w.a_log, w.dt_bias }) |p| {
        if (api.size(p) != g.heads or api.dtype(p) != .float32) return error.NemochonkGdpShape;
    }
    var total: usize = 0;
    for (segs) |seg| {
        if (seg.len == 0 or (seg.capture != null and seg.len < 2)) return error.NemochonkGdpShape;
        total += seg.len;
    }
    if (total != @as(usize, @intCast(rows))) return error.NemochonkGdpShape;

    const ys = try std.heap.c_allocator.alloc(Arr, segs.len);
    defer std.heap.c_allocator.free(ys);
    var made: usize = 0;
    defer for (ys[0..made]) |y| api.free(y);
    var r0: c_int = 0;
    for (segs, ys) |seg, *y| {
        const r1 = r0 + @as(c_int, @intCast(seg.len));
        y.* = try segment(g, w, qkv, decay, beta, r0, r1, seg);
        made += 1;
        r0 = r1;
    }
    if (segs.len == 1) return gateNorm(g, ys[0], gate, w.o_norm);
    const y = try api.concat(ys, 0);
    defer api.free(y);
    return gateNorm(g, y, gate, w.o_norm);
}

fn expectRows(a: Arr, rows: c_int, cols: c_int, f32_ok: bool) !void {
    const s = api.getShape(a);
    const dt = api.dtype(a);
    if (s.len != 2 or s[0] != rows or s[1] != cols or !(dt == .bfloat16 or (f32_ok and dt == .float32))) return error.NemochonkGdpShape;
}

fn rowsOf(a: Arr, r0: c_int, r1: c_int) !Arr {
    return api.slice(a, &.{ r0, 0 }, &.{ r1, api.getShape(a)[1] }, &.{ 1, 1 });
}

/// Runs one sequence's conv and recurrence, replacing its state; returns its core output `[T, H*Dv]` BF16.
fn segment(g: Geometry, w: Weights, qkv: Arr, decay: Arr, beta: Arr, r0: c_int, r1: c_int, seg: Seg) !Arr {
    const c: c_int = @intCast(g.convDim());
    const tail: c_int = @intCast(g.kernel - 1);
    const st = seg.state;
    // A planned forward's state stays where its request reserved it: it never allocates past the plan.
    const planned = plan_api.planned();
    if (planned and (st.conv == null or st.ssm == null)) return error.NemochonkGdpStateUnreserved;
    if (st.conv == null) st.conv = try api.zeros(&.{ tail, c }, .bfloat16);
    if (st.ssm == null) st.ssm = try api.zeros(&.{ @intCast(g.heads), @intCast(g.dv), @intCast(g.dk) }, .float32);
    const cs = api.getShape(st.conv.?);
    const ss = api.getShape(st.ssm.?);
    if (cs.len != 2 or cs[0] != tail or cs[1] != c or api.dtype(st.conv.?) != .bfloat16 or
        ss.len != 3 or ss[0] != g.heads or ss[1] != g.dv or ss[2] != g.dk or api.dtype(st.ssm.?) != .float32) return error.NemochonkGdpShape;

    const x = try rowsOf(qkv, r0, r1);
    defer api.free(x);
    const dec = try rowsOf(decay, r0, r1);
    defer api.free(dec);
    const bet = try rowsOf(beta, r0, r1);
    defer api.free(bet);
    const conv_in: Arr = if (seg.capture != null) try api.concat(&.{ st.conv.?, x }, 0) else api.none;
    // Planned, every transient goes at the end; otherwise the results become the state.
    defer if (planned) api.free(conv_in);
    errdefer if (!planned) api.free(conv_in);

    const cv = try conv(g, x, st.conv.?, w.conv_w);
    defer api.free(cv.out);
    defer if (planned) api.free(cv.tail);
    errdefer if (!planned) api.free(cv.tail);
    const rec = if (seg.capture == null and seg.len > long_rows)
        try recurLong(g, cv.out, dec, bet, w.a_log, w.dt_bias, st.ssm.?, .bfloat16)
    else
        try recur(g, cv.out, dec, bet, w.a_log, w.dt_bias, st.ssm.?, seg.capture != null, .bfloat16);

    errdefer api.free(rec.y);
    defer if (planned) {
        api.free(rec.state);
        api.free(rec.seq);
    };
    if (!planned) {
        if (seg.capture) |cap| {
            cap.deinit();
            cap.conv_in = conv_in;
            cap.states = rec.seq;
        }
        api.free(st.conv.?);
        st.conv = cv.tail;
        api.free(st.ssm.?);
        st.ssm = rec.state;
        return rec.y;
    }
    // Planned: every result outlives the execution in a block written in place, the transients go with it.
    const s = api.stream();
    if (seg.capture) |cap| {
        cap.deinit();
        const t: c_int = @intCast(seg.len);
        const h: c_int = @intCast(g.heads);
        const dv: c_int = @intCast(g.dv);
        const dk: c_int = @intCast(g.dk);
        const rows_max: c_int = @intCast(capture_rows_max);
        if (t > rows_max) return error.NemochonkGdpShape;
        try fixed_ring.writeFixed(&cap.conv_fixed, conv_in, &.{ tail + rows_max, c }, s);
        try fixed_ring.writeFixed(&cap.states_fixed, rec.seq, &.{ rows_max - 1, h, dv, dk }, s);
        cap.conv_in = try api.slice(cap.conv_fixed.?, &.{ 0, 0 }, &.{ tail + t, c }, &.{ 1, 1 });
        cap.states = try api.slice(cap.states_fixed.?, &.{ 0, 0, 0, 0 }, &.{ t - 1, h, dv, dk }, &.{ 1, 1, 1, 1 });
    }
    try fixed_ring.writeFixed(&st.conv, cv.tail, &.{ tail, c }, s);
    try fixed_ring.writeFixed(&st.ssm, rec.state, &.{ @intCast(g.heads), @intCast(g.dv), @intCast(g.dk) }, s);
    return rec.y;
}

// ── Depthwise causal conv + SiLU (`sushi_nemochonk_gdp_conv`) ─────────────────────────────────────────────────────

/// Rows one conv thread walks: a prefill spreads over `ceil(T / conv_rows)` thread rows.
const conv_rows = 16;
const max_kernel = 8;

/// One thread per (channel, block of `RB` rows): F32 taps oldest first, SiLU, BF16 out; the thread holding the last
/// row also writes the new tail (the last `K-1` raw rows of `[tail | x]`).
pub const conv_source: []const u8 =
    \\constexpr int RB = 16;
    \\constexpr int KCAP = 8;
    \\const int c = int(thread_position_in_grid.x);
    \\const int T = x_shape[0];
    \\const int t0 = int(thread_position_in_grid.y) * RB;
    \\if (c >= C || t0 >= T) return;
    \\const int t1 = metal::min(t0 + RB, T);
    \\const size_t cs = size_t(C);
    \\float wt[KCAP];
    \\float win[KCAP];
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < KCAP; ++j) {
    \\  if (j >= K) break;
    \\  wt[j] = float(w[size_t(c) * size_t(K) + size_t(j)]);
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < KCAP - 1; ++j) {
    \\  if (j >= K - 1) break;
    \\  const int s = t0 - (K - 1) + j;
    \\  win[j] = s < 0 ? float(tail[size_t(K - 1 + s) * cs + size_t(c)]) : float(x[size_t(s) * cs + size_t(c)]);
    \\}
    \\for (int t = t0; t < t1; ++t) {
    \\  win[K - 1] = float(x[size_t(t) * cs + size_t(c)]);
    \\  float acc = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < KCAP; ++j) {
    \\    if (j >= K) break;
    \\    acc += win[j] * wt[j];
    \\  }
    \\  out[size_t(t) * cs + size_t(c)] = bfloat16_t(acc / (1.0f + metal::precise::exp(-acc)));
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < KCAP - 1; ++j) {
    \\    if (j >= K - 1) break;
    \\    win[j] = win[j + 1];
    \\  }
    \\}
    \\if (t1 == T) {
    \\  for (int j = 0; j < K - 1; ++j) {
    \\    const int s = T - (K - 1) + j;
    \\    tail_out[size_t(j) * cs + size_t(c)] = s < 0 ? tail[size_t(K - 1 + s) * cs + size_t(c)] : x[size_t(s) * cs + size_t(c)];
    \\  }
    \\}
;

var conv_kernel: ?api.Kernel = null;
const ConvKey = struct { t: c_int, c: c_int, k: c_int };
var conv_cfgs: kcfg.Cache(ConvKey) = .{};

fn buildConv(k: ConvKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.t, k.c }, .bfloat16);
    try cfg.addOutput(&.{ k.k - 1, k.c }, .bfloat16);
    cfg.grid = .{ k.c, @divFloor(k.t + conv_rows - 1, conv_rows), 1 };
    cfg.group = .{ @min(k.c, 256), 1, 1 };
    try cfg.addTemplate("C", .{ .int = k.c });
    try cfg.addTemplate("K", .{ .int = k.k });
    return cfg;
}

const ConvOut = struct { out: Arr, tail: Arr };

/// `x [T, C]` raw rows after `tail [K-1, C]` -> SiLU(conv) `[T, C]` and the new tail, both BF16.
fn conv(g: Geometry, x: Arr, tail: Arr, w: Arr) !ConvOut {
    const k = conv_kernel orelse blk: {
        const made = try api.createKernel("sushi_nemochonk_gdp_conv", &.{ "x", "tail", "w" }, &.{ "out", "tail_out" }, conv_source, "", true, false);
        conv_kernel = made;
        break :blk made;
    };
    const cfg = try conv_cfgs.get(.{ .t = api.getShape(x)[0], .c = @intCast(g.convDim()), .k = @intCast(g.kernel) }, buildConv);
    const o = try api.launch2(k, &.{ x, tail, w }, cfg);
    return .{ .out = o[0], .tail = o[1] };
}

// ── Householder recurrence (`sushi_nemochonk_gdp_recur`, `_seq`) ──────────────────────────────────────────────────

/// Ports the oMLX / mlx-lm `gdp_householder` kernel: 32 lanes over `Dk` hold one state row in registers, grid over
/// `Dv` rows and heads, tokens serial. Adds the reference's in-kernel F32 L2 norm and F32 gates; `_seq` also stores
/// the state after each of the first `T-1` tokens.
fn recurSource(comptime seq: bool) []const u8 {
    const snap = if (seq)
        \\  if (t + 1 < T) {
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < NCAP; ++i) {
        \\      if (i >= n_per_t) break;
        \\      state_seq[size_t(t) * snap + st + size_t(i)] = S[i];
        \\    }
        \\  }
        \\
    else
        "";
    return 
    \\constexpr int NCAP = 8;
    \\const int T = x_shape[0];
    \\const int n_per_t = DK / 32;
    \\const uint h = thread_position_in_grid.z;
    \\const uint dv = thread_position_in_grid.y;
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const size_t C = size_t(H) * size_t(DK) + size_t(R) * size_t(H) * size_t(DK + DV);
    \\const size_t k_base = size_t(H) * size_t(DK);
    \\const size_t v_base = k_base + size_t(R) * size_t(H) * size_t(DK);
    \\const size_t snap = size_t(H) * size_t(DV) * size_t(DK);
    \\const size_t st = (size_t(h) * size_t(DV) + size_t(dv)) * size_t(DK) + size_t(lane) * size_t(n_per_t);
    \\const size_t lo = size_t(lane) * size_t(n_per_t);
    \\const float neg_a = -metal::precise::exp(a_log[h]);
    \\const float bias = dt_bias[h];
    \\const float scale = as_type<float>(SCALE);
    \\float S[NCAP];
    \\float kr[NCAP];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < NCAP; ++i) {
    \\  if (i >= n_per_t) break;
    \\  S[i] = state_in[st + size_t(i)];
    \\}
    \\for (int t = 0; t < T; ++t) {
    \\  const device bfloat16_t* row = x + size_t(t) * C;
    \\  const float dx = sushi_fc_ld(decay, size_t(t) * size_t(H) + size_t(h), DT_DT) + bias;
    \\  const float sp = dx <= 20.0f ? metal::precise::log(1.0f + metal::precise::exp(dx)) : dx;
    \\  float lg = neg_a * sp;
    \\  if (HAS_LB) lg = metal::max(lg, as_type<float>(LB));
    \\  const float gd = metal::precise::exp(lg);
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < NCAP; ++i) {
    \\    if (i >= n_per_t) break;
    \\    S[i] *= gd;
    \\  }
    \\  for (int r = 0; r < R; ++r) {
    \\    const size_t hr = size_t(r) * size_t(H) + size_t(h);
    \\    const device bfloat16_t* kp = row + k_base + hr * size_t(DK) + lo;
    \\    float ss = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < NCAP; ++i) {
    \\      if (i >= n_per_t) break;
    \\      kr[i] = float(kp[i]);
    \\      ss += kr[i] * kr[i];
    \\    }
    \\    const float kn = metal::precise::sqrt(metal::simd_sum(ss) + 1e-6f);
    \\    float kv = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < NCAP; ++i) {
    \\      if (i >= n_per_t) break;
    \\      kr[i] = kr[i] / kn;
    \\      kv += S[i] * kr[i];
    \\    }
    \\    kv = metal::simd_sum(kv);
    \\    const float bl = sushi_fc_ld(beta, size_t(t) * size_t(R) * size_t(H) + hr, BT_DT);
    \\    const float bt = 1.0f / (1.0f + metal::precise::exp(-bl));
    \\    const float delta = (float(row[v_base + hr * size_t(DV) + size_t(dv)]) - kv) * bt;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < NCAP; ++i) {
    \\      if (i >= n_per_t) break;
    \\      S[i] += kr[i] * delta;
    \\    }
    \\  }
    \\  const device bfloat16_t* qp = row + size_t(h) * size_t(DK) + lo;
    \\  float qs = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < NCAP; ++i) {
    \\    if (i >= n_per_t) break;
    \\    kr[i] = float(qp[i]);
    \\    qs += kr[i] * kr[i];
    \\  }
    \\  const float qn = metal::precise::sqrt(metal::simd_sum(qs) + 1e-6f);
    \\  float o = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < NCAP; ++i) {
    \\    if (i >= n_per_t) break;
    \\    o += S[i] * (kr[i] / qn * scale);
    \\  }
    \\  o = metal::simd_sum(o);
    \\  if (lane == 0) sushi_fc_st(y, size_t(t) * size_t(H) * size_t(DV) + size_t(h) * size_t(DV) + size_t(dv), o, OT_DT);
    \\
    ++ snap ++
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < NCAP; ++i) {
        \\  if (i >= n_per_t) break;
        \\  state_out[st + size_t(i)] = S[i];
        \\}
    ;
}

pub const recur_source = recurSource(false);
pub const recur_seq_source = recurSource(true);

var recur_kernel: ?api.Kernel = null;
var recur_seq_kernel: ?api.Kernel = null;
const RecurKey = struct {
    t: c_int,
    h: c_int,
    dk: c_int,
    dv: c_int,
    r: c_int,
    lb: c_int,
    has_lb: bool,
    seq: bool,
    out_dt: api.Dtype,
};
var recur_cfgs: kcfg.Cache(RecurKey) = .{};

fn buildRecur(k: RecurKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.t, k.h * k.dv }, k.out_dt);
    try cfg.addOutput(&.{ k.h, k.dv, k.dk }, .float32);
    if (k.seq) try cfg.addOutput(&.{ k.t - 1, k.h, k.dv, k.dk }, .float32);
    cfg.grid = .{ 32, k.dv, k.h };
    cfg.group = .{ 32, 4, 1 };
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("DK", .{ .int = k.dk });
    try cfg.addTemplate("DV", .{ .int = k.dv });
    try cfg.addTemplate("R", .{ .int = k.r });
    try cfg.addTemplate("SCALE", .{ .int = invSqrt(k.dk) });
    try cfg.addTemplate("LB", .{ .int = k.lb });
    try cfg.addTemplate("HAS_LB", .{ .boolean = k.has_lb });
    return cfg;
}

const RecurOut = struct { y: Arr, state: Arr, seq: Arr };

/// SiLU(conv) rows `x [T, C]` from `state [H, Dv, Dk]` -> core output `[T, H*Dv]` in `out_dt`, the new state, and
/// with `seq` the `T-1` post-token states.
fn recur(g: Geometry, x: Arr, decay: Arr, beta: Arr, a_log: Arr, dt_bias: Arr, state: Arr, seq: bool, out_dt: api.Dtype) !RecurOut {
    const slot = if (seq) &recur_seq_kernel else &recur_kernel;
    const k = slot.* orelse blk: {
        const outs: []const []const u8 = if (seq) &.{ "y", "state_out", "state_seq" } else &.{ "y", "state_out" };
        const made = try api.createKernel(
            if (seq) "sushi_nemochonk_gdp_recur_seq" else "sushi_nemochonk_gdp_recur",
            &.{ "x", "decay", "beta", "a_log", "dt_bias", "state_in" },
            outs,
            if (seq) recur_seq_source else recur_source,
            "",
            true,
            false,
        );
        slot.* = made;
        break :blk made;
    };
    const cfg = try recur_cfgs.get(.{
        .t = api.getShape(x)[0],
        .h = @intCast(g.heads),
        .dk = @intCast(g.dk),
        .dv = @intCast(g.dv),
        .r = @intCast(g.r),
        .lb = @bitCast(g.lower_bound orelse 0),
        .has_lb = g.lower_bound != null,
        .seq = seq,
        .out_dt = out_dt,
    }, buildRecur);
    const ins = [_]Arr{ x, decay, beta, a_log, dt_bias, state };
    if (seq) {
        const o = try api.launch3(k, &ins, cfg);
        return .{ .y = o[0], .state = o[1], .seq = o[2] };
    }
    const o = try api.launch2(k, &ins, cfg);
    return .{ .y = o[0], .state = o[1], .seq = api.none };
}

// ── Long-segment recurrence (`sushi_nemochonk_gdp_prep`, `sushi_nemochonk_gdp_recur_long`) ────────────────────────

/// Rows above which a segment without capture takes the prep + pipelined recurrence; decode and verify keep `recur`.
const long_rows = 4;
/// Householder updates the pipelined recurrence holds in registers.
const max_r_long = 4;
/// Value rows one SIMD group of the pipelined recurrence carries (its source's `DVR`).
const long_dv_rows = 4;

/// One SIMD group per (row, vector) of the `(1+R)*H` vectors `q[h] | k[r,h]`: the vector over its L2 norm
/// `sqrt(sum(x^2) + 1e-6)` (`q` then times `Dk^-0.5`) in F32 and its gate (`exp(log_g)` for `q[h]`, `sigmoid(beta)`
/// for `k[r,h]`), the expressions `recur` evaluates per lane.
pub const prep_source: []const u8 =
    \\const uint t = thread_position_in_grid.z;
    \\const uint v = thread_position_in_grid.y;
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const int n_per_t = DK / 32;
    \\const size_t C = size_t(H) * size_t(DK) + size_t(R) * size_t(H) * size_t(DK + DV);
    \\const size_t VH = size_t(1 + R) * size_t(H);
    \\const device bfloat16_t* p = x + size_t(t) * C + size_t(v) * size_t(DK) + size_t(lane) * size_t(n_per_t);
    \\float ss = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 8; ++i) {
    \\  if (i >= n_per_t) break;
    \\  const float a = float(p[i]);
    \\  ss += a * a;
    \\}
    \\const float nv = metal::precise::sqrt(metal::simd_sum(ss) + 1e-6f);
    \\device float* o = kq + (size_t(t) * VH + size_t(v)) * size_t(DK) + size_t(lane) * size_t(n_per_t);
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 8; ++i) {
    \\  if (i >= n_per_t) break;
    \\  if (v < uint(H)) o[i] = float(p[i]) / nv * as_type<float>(SCALE);
    \\  else o[i] = float(p[i]) / nv;
    \\}
    \\if (lane != 0) return;
    \\float gv;
    \\if (v < uint(H)) {
    \\  const float neg_a = -metal::precise::exp(a_log[v]);
    \\  const float dx = sushi_fc_ld(decay, size_t(t) * size_t(H) + size_t(v), DT_DT) + dt_bias[v];
    \\  const float sp = dx <= 20.0f ? metal::precise::log(1.0f + metal::precise::exp(dx)) : dx;
    \\  float lg = neg_a * sp;
    \\  if (HAS_LB) lg = metal::max(lg, as_type<float>(LB));
    \\  gv = metal::precise::exp(lg);
    \\} else {
    \\  const float bl = sushi_fc_ld(beta, size_t(t) * size_t(R) * size_t(H) + size_t(v - uint(H)), BT_DT);
    \\  gv = 1.0f / (1.0f + metal::precise::exp(-bl));
    \\}
    \\gt[size_t(t) * VH + v] = gv;
;

/// Loads of token `tt` into the pending registers; `long_take` makes them the current token's operands.
const long_load =
    \\{
    \\  const device bfloat16_t* row = x + size_t(tt) * C;
    \\  const device float* kr = kq + size_t(tt) * VH * size_t(DK);
    \\  const device float* gr = gt + size_t(tt) * VH;
    \\  gd_n = gr[h];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < NCAP; ++i) {
    \\    if (i >= n_per_t) break;
    \\    q_n[i] = kr[size_t(h) * size_t(DK) + lo + size_t(i)];
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RCAP; ++r) {
    \\    if (r >= R) break;
    \\    const size_t hr = size_t(r) * size_t(H) + size_t(h);
    \\    bt_n[r] = gr[size_t(H) + hr];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < DVR; ++j) v_n[r * DVR + j] = float(row[v_base + hr * size_t(DV) + size_t(dv0 + j)]);
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < NCAP; ++i) {
    \\      if (i >= n_per_t) break;
    \\      k_n[r * NCAP + i] = kr[(size_t(H) + hr) * size_t(DK) + lo + size_t(i)];
    \\    }
    \\  }
    \\}
    \\
;

const long_take =
    \\{
    \\  gd_c = gd_n;
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < NCAP; ++i) q_c[i] = q_n[i];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RCAP; ++r) {
    \\    bt_c[r] = bt_n[r];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < DVR; ++j) v_c[r * DVR + j] = v_n[r * DVR + j];
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < NCAP; ++i) k_c[r * NCAP + i] = k_n[r * NCAP + i];
    \\  }
    \\}
    \\
;

/// `recur` over the prep's normalized vectors and gates for `DVR` value rows per SIMD group, with token `t+1`'s loads
/// issued before token `t`'s state chain; every row's arithmetic is `recur`'s, so the two give the same bits.
pub const recur_long_source: []const u8 =
    \\constexpr int NCAP = 8;
    \\constexpr int RCAP = 4;
    \\constexpr int DVR = 4;
    \\const int T = x_shape[0];
    \\const int n_per_t = DK / 32;
    \\const uint h = thread_position_in_grid.z;
    \\const uint dv0 = thread_position_in_grid.y * DVR;
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const size_t C = size_t(H) * size_t(DK) + size_t(R) * size_t(H) * size_t(DK + DV);
    \\const size_t VH = size_t(1 + R) * size_t(H);
    \\const size_t v_base = size_t(H) * size_t(DK) + size_t(R) * size_t(H) * size_t(DK);
    \\const size_t lo = size_t(lane) * size_t(n_per_t);
    \\const size_t st = (size_t(h) * size_t(DV) + size_t(dv0)) * size_t(DK) + lo;
    \\float S[DVR * NCAP];
    \\float k_n[RCAP * NCAP], q_n[NCAP], v_n[RCAP * DVR], bt_n[RCAP];
    \\float gd_n = 1.0f;
    \\float k_c[RCAP * NCAP], q_c[NCAP], v_c[RCAP * DVR], bt_c[RCAP];
    \\float gd_c = 1.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < DVR; ++j) {
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < NCAP; ++i) {
    \\    if (i >= n_per_t) break;
    \\    S[j * NCAP + i] = state_in[st + size_t(j) * size_t(DK) + size_t(i)];
    \\  }
    \\}
    \\if (T > 0) {
    \\const int tt = 0;
++ long_load ++ long_take ++
    \\}
    \\for (int t = 0; t < T; ++t) {
    \\  if (t + 1 < T) {
    \\    const int tt = t + 1;
++ long_load ++
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < DVR; ++j) {
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < NCAP; ++i) {
    \\      if (i >= n_per_t) break;
    \\      S[j * NCAP + i] *= gd_c;
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RCAP; ++r) {
    \\    if (r >= R) break;
    \\    float kv[DVR];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < DVR; ++j) {
    \\      kv[j] = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < NCAP; ++i) {
    \\        if (i >= n_per_t) break;
    \\        kv[j] += S[j * NCAP + i] * k_c[r * NCAP + i];
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < DVR; ++j) kv[j] = metal::simd_sum(kv[j]);
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < DVR; ++j) {
    \\      const float delta = (v_c[r * DVR + j] - kv[j]) * bt_c[r];
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < NCAP; ++i) {
    \\        if (i >= n_per_t) break;
    \\        S[j * NCAP + i] += k_c[r * NCAP + i] * delta;
    \\      }
    \\    }
    \\  }
    \\  float o[DVR];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < DVR; ++j) {
    \\    o[j] = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < NCAP; ++i) {
    \\      if (i >= n_per_t) break;
    \\      o[j] += S[j * NCAP + i] * q_c[i];
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < DVR; ++j) o[j] = metal::simd_sum(o[j]);
    \\  if (lane < uint(DVR)) {
    \\    float ov = o[0];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 1; j < DVR; ++j) if (int(lane) == j) ov = o[j];
    \\    sushi_fc_st(y, size_t(t) * size_t(H) * size_t(DV) + size_t(h) * size_t(DV) + size_t(dv0 + lane), ov, OT_DT);
    \\  }
    \\  if (t + 1 < T)
++ long_take ++
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < DVR; ++j) {
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < NCAP; ++i) {
    \\    if (i >= n_per_t) break;
    \\    state_out[st + size_t(j) * size_t(DK) + size_t(i)] = S[j * NCAP + i];
    \\  }
    \\}
;

var prep_kernel: ?api.Kernel = null;
var recur_long_kernel: ?api.Kernel = null;
const PrepKey = struct { t: c_int, h: c_int, dk: c_int, dv: c_int, r: c_int, lb: c_int, has_lb: bool };
var prep_cfgs: kcfg.Cache(PrepKey) = .{};
var long_cfgs: kcfg.Cache(RecurKey) = .{};

fn invSqrt(dk: c_int) c_int {
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(dk))));
    return @bitCast(scale);
}

fn buildPrep(k: PrepKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const vh = (1 + k.r) * k.h;
    try cfg.addOutput(&.{ k.t, vh * k.dk }, .float32);
    try cfg.addOutput(&.{ k.t, vh }, .float32);
    cfg.grid = .{ 32, vh, k.t };
    cfg.group = .{ 32, 4, 1 };
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("DK", .{ .int = k.dk });
    try cfg.addTemplate("DV", .{ .int = k.dv });
    try cfg.addTemplate("R", .{ .int = k.r });
    try cfg.addTemplate("SCALE", .{ .int = invSqrt(k.dk) });
    try cfg.addTemplate("LB", .{ .int = k.lb });
    try cfg.addTemplate("HAS_LB", .{ .boolean = k.has_lb });
    return cfg;
}

fn buildLong(k: RecurKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.t, k.h * k.dv }, k.out_dt);
    try cfg.addOutput(&.{ k.h, k.dv, k.dk }, .float32);
    cfg.grid = .{ 32, @divExact(k.dv, long_dv_rows), k.h };
    cfg.group = .{ 32, 4, 1 };
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("DK", .{ .int = k.dk });
    try cfg.addTemplate("DV", .{ .int = k.dv });
    try cfg.addTemplate("R", .{ .int = k.r });
    return cfg;
}

/// Rows of one prep + recurrence pass: bounds the F32 workspace to `long_block * (1+R) * H * (Dk+1)` floats.
const long_block = 512;

/// `recur` without capture for a long segment, `long_block` rows at a time: the parallel prep, then the pipelined
/// recurrence carrying the state.
fn recurLong(g: Geometry, x: Arr, decay: Arr, beta: Arr, a_log: Arr, dt_bias: Arr, state: Arr, out_dt: api.Dtype) !RecurOut {
    if (g.r > max_r_long or g.dv % long_dv_rows != 0) return recur(g, x, decay, beta, a_log, dt_bias, state, false, out_dt);
    const pk = prep_kernel orelse blk: {
        const made = try api.createKernel("sushi_nemochonk_gdp_prep", &.{ "x", "decay", "beta", "a_log", "dt_bias" }, &.{ "kq", "gt" }, prep_source, "", true, false);
        prep_kernel = made;
        break :blk made;
    };
    const lk = recur_long_kernel orelse blk: {
        const made = try api.createKernel("sushi_nemochonk_gdp_recur_long", &.{ "x", "kq", "gt", "state_in" }, &.{ "y", "state_out" }, recur_long_source, "", true, false);
        recur_long_kernel = made;
        break :blk made;
    };
    const rows = api.getShape(x)[0];
    const blocks: usize = @intCast(@divFloor(rows + long_block - 1, long_block));
    const ys = try std.heap.c_allocator.alloc(Arr, blocks);
    defer std.heap.c_allocator.free(ys);
    var made: usize = 0;
    defer for (ys[0..made]) |y| api.free(y);
    var st = try api.retain(state);
    errdefer api.free(st);
    for (ys, 0..) |*y, b| {
        const r0: c_int = @intCast(b * long_block);
        const r1 = @min(r0 + long_block, rows);
        const xs = try rowsOf(x, r0, r1);
        defer api.free(xs);
        const ds = try rowsOf(decay, r0, r1);
        defer api.free(ds);
        const bs = try rowsOf(beta, r0, r1);
        defer api.free(bs);
        const pcfg = try prep_cfgs.get(.{
            .t = r1 - r0,
            .h = @intCast(g.heads),
            .dk = @intCast(g.dk),
            .dv = @intCast(g.dv),
            .r = @intCast(g.r),
            .lb = @bitCast(g.lower_bound orelse 0),
            .has_lb = g.lower_bound != null,
        }, buildPrep);
        const pre = try api.launch2(pk, &.{ xs, ds, bs, a_log, dt_bias }, pcfg);
        defer for (pre) |a| api.free(a);
        const lcfg = try long_cfgs.get(.{
            .t = r1 - r0,
            .h = @intCast(g.heads),
            .dk = @intCast(g.dk),
            .dv = @intCast(g.dv),
            .r = @intCast(g.r),
            .lb = 0,
            .has_lb = false,
            .seq = false,
            .out_dt = out_dt,
        }, buildLong);
        const o = try api.launch2(lk, &.{ xs, pre[0], pre[1], st }, lcfg);
        y.* = o[0];
        made += 1;
        api.free(st);
        st = o[1];
    }
    if (blocks == 1) {
        made = 0;
        return .{ .y = ys[0], .state = st, .seq = api.none };
    }
    return .{ .y = try api.concat(ys, 0), .state = st, .seq = api.none };
}

// ── SiLU-gated per-head RMSNorm (`sushi_nemochonk_gdp_gate_norm`) ─────────────────────────────────────────────────

/// One SIMD group per (row, head): `v = y * (z * sigmoid(z))`, `v * rsqrt(mean(v^2) + eps) * w`, all F32.
pub const gate_norm_source: []const u8 =
    \\const uint h = thread_position_in_grid.y;
    \\const uint n = thread_position_in_grid.z;
    \\const int lane = int(thread_position_in_threadgroup.x);
    \\const size_t base = (size_t(n) * size_t(H) + size_t(h)) * size_t(DV);
    \\float ss = 0.0f;
    \\for (int c = lane; c < DV; c += 32) {
    \\  const float z = float(gate[base + size_t(c)]);
    \\  const float v = float(y[base + size_t(c)]) * (z * (1.0f / (1.0f + metal::precise::exp(-z))));
    \\  ss += v * v;
    \\}
    \\const float rstd = metal::precise::rsqrt(metal::simd_sum(ss) / float(DV) + as_type<float>(EPS));
    \\for (int c = lane; c < DV; c += 32) {
    \\  const float z = float(gate[base + size_t(c)]);
    \\  const float v = float(y[base + size_t(c)]) * (z * (1.0f / (1.0f + metal::precise::exp(-z))));
    \\  out[base + size_t(c)] = bfloat16_t(v * rstd * sushi_fc_ld(w, size_t(h) * size_t(DV) + size_t(c), WT_DT));
    \\}
;

var norm_kernel: ?api.Kernel = null;
const NormKey = struct { n: c_int, h: c_int, dv: c_int, eps: c_int };
var norm_cfgs: kcfg.Cache(NormKey) = .{};

fn buildNorm(k: NormKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.n, k.h * k.dv }, .bfloat16);
    cfg.grid = .{ 32, k.h, k.n };
    cfg.group = .{ 32, 4, 1 };
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("DV", .{ .int = k.dv });
    try cfg.addTemplate("EPS", .{ .int = k.eps });
    return cfg;
}

/// Core output `y [N, H*Dv]` BF16, `gate [N, H*Dv]` BF16 -> `[N, H*Dv]` BF16.
fn gateNorm(g: Geometry, y: Arr, gate: Arr, o_norm: Arr) !Arr {
    const ws = api.size(o_norm);
    const wdt = api.dtype(o_norm);
    if (ws != g.vInner() or (wdt != .bfloat16 and wdt != .float32)) return error.NemochonkGdpShape;
    const k = norm_kernel orelse blk: {
        const made = try api.createKernel("sushi_nemochonk_gdp_gate_norm", &.{ "y", "gate", "w" }, &.{"out"}, gate_norm_source, "", true, false);
        norm_kernel = made;
        break :blk made;
    };
    const cfg = try norm_cfgs.get(.{
        .n = api.getShape(y)[0],
        .h = @intCast(g.heads),
        .dv = @intCast(g.dv),
        .eps = @bitCast(g.eps),
    }, buildNorm);
    return api.launch1(k, &.{ y, gate, o_norm }, cfg);
}

// ── Kernel catalog ────────────────────────────────────────────────────────────────────────────────────────────────

const f32_bf16: []const custom.Dtype = &.{ .float32, .bfloat16 };

fn intArg(targs: []const custom.RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| {
        if (std.mem.eql(u8, ta.name, name)) return switch (ta.value) {
            .int => |v| v,
            else => null,
        };
    }
    return null;
}

fn convFilter(targs: []const custom.RuntimeTarg) bool {
    const c = intArg(targs, "C") orelse return false;
    const k = intArg(targs, "K") orelse return false;
    return c >= 1 and k >= 2 and k <= max_kernel;
}

fn recurFilter(targs: []const custom.RuntimeTarg) bool {
    const h = intArg(targs, "H") orelse return false;
    const dk = intArg(targs, "DK") orelse return false;
    const dv = intArg(targs, "DV") orelse return false;
    const r = intArg(targs, "R") orelse return false;
    return h >= 1 and dv >= 1 and r >= 1 and dk >= 32 and dk <= 256 and @rem(dk, 32) == 0;
}

fn longFilter(targs: []const custom.RuntimeTarg) bool {
    const r = intArg(targs, "R") orelse return false;
    const dv = intArg(targs, "DV") orelse return false;
    return recurFilter(targs) and r <= max_r_long and @rem(dv, long_dv_rows) == 0;
}

fn normFilter(targs: []const custom.RuntimeTarg) bool {
    const h = intArg(targs, "H") orelse return false;
    const dv = intArg(targs, "DV") orelse return false;
    return h >= 1 and dv >= 1;
}

const recur_inputs = [_]custom.InputSlot{
    .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
    .{ .name = "decay", .ty = .{ .param = "DT" } },
    .{ .name = "beta", .ty = .{ .param = "BT" } },
    .{ .name = "a_log", .ty = .{ .fixed = .float32 } },
    .{ .name = "dt_bias", .ty = .{ .fixed = .float32 } },
    .{ .name = "state_in", .ty = .{ .fixed = .float32 } },
};

const recur_params = [_]custom.ParamSpec{
    .{ .name = "DT", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
    .{ .name = "BT", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
    .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
    .{ .name = "H", .kind = .fc_int },
    .{ .name = "DK", .kind = .fc_int },
    .{ .name = "DV", .kind = .fc_int },
    .{ .name = "R", .kind = .fc_int },
    .{ .name = "SCALE", .kind = .fc_int },
    .{ .name = "LB", .kind = .fc_int },
    .{ .name = "HAS_LB", .kind = .fc_bool },
};

/// The Cooler kernels this module launches (`metallib.zig` lists them).
pub const specs: []const custom.KernelSpec = &.{
    .{
        .name = "sushi_nemochonk_gdp_conv",
        .source = if (custom.is_codegen) conv_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "tail", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "w", .ty = .{ .fixed = .bfloat16 } },
        },
        .outputs = &.{
            .{ .name = "out", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "tail_out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "C", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
        },
        .fc_filter = convFilter,
    },
    .{
        .name = "sushi_nemochonk_gdp_recur",
        .source = if (custom.is_codegen) recur_source else "",
        .inputs = &recur_inputs,
        .outputs = &.{
            .{ .name = "y", .ty = .{ .param = "OT" } },
            .{ .name = "state_out", .ty = .{ .fixed = .float32 } },
        },
        .params = &recur_params,
        .fc_filter = recurFilter,
    },
    .{
        .name = "sushi_nemochonk_gdp_recur_seq",
        .source = if (custom.is_codegen) recur_seq_source else "",
        .inputs = &recur_inputs,
        .outputs = &.{
            .{ .name = "y", .ty = .{ .param = "OT" } },
            .{ .name = "state_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "state_seq", .ty = .{ .fixed = .float32 } },
        },
        .params = &recur_params,
        .fc_filter = recurFilter,
    },
    .{
        .name = "sushi_nemochonk_gdp_prep",
        .source = if (custom.is_codegen) prep_source else "",
        .inputs = recur_inputs[0..5],
        .outputs = &.{
            .{ .name = "kq", .ty = .{ .fixed = .float32 } },
            .{ .name = "gt", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "DT", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "BT", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "SCALE", .kind = .fc_int },
            .{ .name = "LB", .kind = .fc_int },
            .{ .name = "HAS_LB", .kind = .fc_bool },
        },
        .fc_filter = recurFilter,
    },
    .{
        .name = "sushi_nemochonk_gdp_recur_long",
        .source = if (custom.is_codegen) recur_long_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "kq", .ty = .{ .fixed = .float32 } },
            .{ .name = "gt", .ty = .{ .fixed = .float32 } },
            .{ .name = "state_in", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{
            .{ .name = "y", .ty = .{ .param = "OT" } },
            .{ .name = "state_out", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "DK", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
        },
        .fc_filter = longFilter,
    },
    .{
        .name = "sushi_nemochonk_gdp_gate_norm",
        .source = if (custom.is_codegen) gate_norm_source else "",
        .inputs = &.{
            .{ .name = "y", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "gate", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "w", .ty = .{ .param = "WT" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }},
        .params = &.{
            .{ .name = "WT", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
            .{ .name = "H", .kind = .fc_int },
            .{ .name = "DV", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
        },
        .fc_filter = normFilter,
    },
};

// ── Tests ─────────────────────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @intCast((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

fn bf16Round(x: f32) f32 {
    return @bitCast(@as(u32, bf16Bits(x)) << 16);
}

fn bf16Arr(vals: []const f32, dims: []const c_int) !Arr {
    const bits = try testing.allocator.alloc(u16, vals.len);
    defer testing.allocator.free(bits);
    for (vals, bits) |v, *b| b.* = bf16Bits(v);
    return api.newData(bits.ptr, dims, .bfloat16);
}

fn f32Arr(vals: []const f32, dims: []const c_int) !Arr {
    return api.newData(vals.ptr, dims, .float32);
}

/// `a`'s values widened to F32; the caller frees the slice.
fn hostF32(a: Arr) ![]f32 {
    const f = try api.astype(a, .float32);
    defer api.free(f);
    const c = try api.copyOwned(f);
    defer api.free(c);
    try api.eval(c);
    return testing.allocator.dupe(f32, (try api.data(f32, c))[0..api.size(a)]);
}

fn expectSameBits(a: Arr, b: Arr) !void {
    try testing.expectEqualSlices(c_int, api.getShape(a), api.getShape(b));
    try testing.expectEqual(api.dtype(a), api.dtype(b));
    const x = try hostF32(a);
    defer testing.allocator.free(x);
    const y = try hostF32(b);
    defer testing.allocator.free(y);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
}

/// Every element within `rel` of the reference's largest magnitude.
fn expectScaled(got: []const f32, want: []const f64, rel: f64) !void {
    try testing.expectEqual(want.len, got.len);
    var top: f64 = 0;
    for (want) |v| top = @max(top, @abs(v));
    for (got, want) |g, w| try testing.expectApproxEqAbs(w, @as(f64, g), rel * top);
}

/// A BF16 result within one BF16 step of the unrounded reference.
fn expectBf16(got: []const f32, want: []const f64) !void {
    try testing.expectEqual(want.len, got.len);
    for (got, want) |g, w| try testing.expectApproxEqAbs(w, @as(f64, g), @abs(w) / 128.0 + 1e-6);
}

/// One sequence's host inputs, BF16 values held exactly as F32.
const Case = struct {
    g: Geometry,
    t: usize,
    qkv: []f32,
    decay: []f32,
    beta: []f32,
    gate: []f32,
    conv_w: []f32,
    a_log: []f32,
    dt_bias: []f32,
    o_norm: []f32,
    tail: []f32,
    ssm: []f32,

    fn init(rnd: std.Random, g: Geometry, t: usize) !Case {
        const a = testing.allocator;
        const c = g.convDim();
        const fill = struct {
            fn f(r: std.Random, n: usize, mean: f32, sd: f32, round: bool) ![]f32 {
                const out = try testing.allocator.alloc(f32, n);
                for (out) |*v| {
                    const x = mean + r.floatNorm(f32) * sd;
                    v.* = if (round) bf16Round(x) else x;
                }
                return out;
            }
        }.f;
        const a_log = try a.alloc(f32, g.heads);
        for (a_log) |*v| v.* = -3.0 + 3.0 * rnd.float(f32);
        return .{
            .g = g,
            .t = t,
            .qkv = try fill(rnd, t * c, 0, 1, true),
            .decay = try fill(rnd, t * g.heads, 0, 1, true),
            .beta = try fill(rnd, t * g.r * g.heads, 0, 1.5, true),
            .gate = try fill(rnd, t * g.vInner(), 0, 1, true),
            .conv_w = try fill(rnd, c * g.kernel, 0, 0.5, true),
            .a_log = a_log,
            .dt_bias = try fill(rnd, g.heads, 0, 0.5, false),
            .o_norm = try fill(rnd, g.vInner(), 1, 0.1, true),
            .tail = try fill(rnd, (g.kernel - 1) * c, 0, 1, true),
            .ssm = try fill(rnd, g.heads * g.dv * g.dk, 0, 0.3, false),
        };
    }

    fn deinit(self: *Case) void {
        inline for (.{ "qkv", "decay", "beta", "gate", "conv_w", "a_log", "dt_bias", "o_norm", "tail", "ssm" }) |f|
            testing.allocator.free(@field(self, f));
    }

    fn dims(self: Case, cols: u32) [2]c_int {
        return .{ @intCast(self.t), @intCast(cols) };
    }
};

/// The device copies of a `Case`; `state` holds its own handles on the prior tail and state.
const Dev = struct {
    qkv: Arr,
    decay: Arr,
    beta: Arr,
    gate: Arr,
    w: Weights,
    tail: Arr,
    ssm: Arr,

    fn init(h: Case) !Dev {
        const g = h.g;
        return .{
            .qkv = try bf16Arr(h.qkv, &h.dims(g.convDim())),
            .decay = try bf16Arr(h.decay, &h.dims(g.heads)),
            .beta = try bf16Arr(h.beta, &h.dims(g.r * g.heads)),
            .gate = try bf16Arr(h.gate, &h.dims(g.vInner())),
            .w = .{
                .conv_w = try bf16Arr(h.conv_w, &.{ @intCast(g.convDim()), @intCast(g.kernel) }),
                .a_log = try f32Arr(h.a_log, &.{@intCast(g.heads)}),
                .dt_bias = try f32Arr(h.dt_bias, &.{@intCast(g.heads)}),
                .o_norm = try bf16Arr(h.o_norm, &.{@intCast(g.vInner())}),
            },
            .tail = try bf16Arr(h.tail, &.{ @intCast(g.kernel - 1), @intCast(g.convDim()) }),
            .ssm = try f32Arr(h.ssm, &.{ @intCast(g.heads), @intCast(g.dv), @intCast(g.dk) }),
        };
    }

    fn deinit(self: *Dev) void {
        for ([_]Arr{ self.qkv, self.decay, self.beta, self.gate, self.w.conv_w, self.w.a_log, self.w.dt_bias, self.w.o_norm, self.tail, self.ssm }) |a| api.free(a);
    }

    fn prior(self: Dev) !State {
        return .{ .conv = try api.retain(self.tail), .ssm = try api.retain(self.ssm) };
    }
};

fn refConv(h: Case) ![]f64 {
    const g = h.g;
    const c = g.convDim();
    const k = g.kernel;
    const out = try testing.allocator.alloc(f64, h.t * c);
    for (0..h.t) |t| for (0..c) |ch| {
        var acc: f64 = 0;
        for (0..k) |j| {
            const s = @as(isize, @intCast(t + j)) - @as(isize, @intCast(k - 1));
            const v = if (s < 0) h.tail[@as(usize, @intCast(@as(isize, @intCast(k - 1)) + s)) * c + ch] else h.qkv[@as(usize, @intCast(s)) * c + ch];
            acc += @as(f64, h.conv_w[ch * k + j]) * v;
        }
        out[t * c + ch] = acc / (1 + @exp(-acc));
    };
    return out;
}

const RefRecur = struct {
    y: []f64,
    state: []f64,
    seq: []f64,

    fn deinit(self: RefRecur) void {
        testing.allocator.free(self.y);
        testing.allocator.free(self.state);
        testing.allocator.free(self.seq);
    }
};

/// The f64 recurrence over the device's SiLU(conv) rows `co`.
fn refRecur(h: Case, co: []const f32) !RefRecur {
    const g = h.g;
    const c = g.convDim();
    const nh = g.heads;
    const dk = g.dk;
    const dv = g.dv;
    const snap = nh * dv * dk;
    const a = testing.allocator;
    const y = try a.alloc(f64, h.t * nh * dv);
    errdefer a.free(y);
    const s = try a.alloc(f64, snap);
    errdefer a.free(s);
    const seq = try a.alloc(f64, (h.t -| 1) * snap);
    for (s, h.ssm) |*d, v| d.* = v;
    var kn: [256]f64 = undefined;
    for (0..h.t) |t| {
        const row = co[t * c ..][0..c];
        for (0..nh) |hd| {
            const dx = @as(f64, h.decay[t * nh + hd]) + h.dt_bias[hd];
            const sp = if (dx <= 20) @log(1 + @exp(dx)) else dx;
            var lg = -@exp(@as(f64, h.a_log[hd])) * sp;
            if (g.lower_bound) |lb| lg = @max(lg, lb);
            const gd = @exp(lg);
            const sh = s[hd * dv * dk ..][0 .. dv * dk];
            for (sh) |*v| v.* *= gd;
            for (0..g.r) |r| {
                const hr = r * nh + hd;
                const kp = row[nh * dk + hr * dk ..][0..dk];
                var ss: f64 = 0;
                for (kp) |v| ss += @as(f64, v) * v;
                const n = @sqrt(ss + 1e-6);
                for (kp, kn[0..dk]) |v, *o| o.* = v / n;
                const beta = 1 / (1 + @exp(-@as(f64, h.beta[t * g.r * nh + hr])));
                for (0..dv) |j| {
                    const sr = sh[j * dk ..][0..dk];
                    var kv: f64 = 0;
                    for (sr, kn[0..dk]) |sv, kv_| kv += sv * kv_;
                    const delta = (@as(f64, row[nh * dk + g.r * nh * dk + hr * dv + j]) - kv) * beta;
                    for (sr, kn[0..dk]) |*sv, kv_| sv.* += kv_ * delta;
                }
            }
            const qp = row[hd * dk ..][0..dk];
            var qs: f64 = 0;
            for (qp) |v| qs += @as(f64, v) * v;
            const qn = @sqrt(qs + 1e-6);
            const scale = 1 / @sqrt(@as(f64, @floatFromInt(dk)));
            for (0..dv) |j| {
                var o: f64 = 0;
                for (sh[j * dk ..][0..dk], qp) |sv, qv| o += sv * (qv / qn * scale);
                y[t * nh * dv + hd * dv + j] = o;
            }
        }
        if (t + 1 < h.t) @memcpy(seq[t * snap ..][0..snap], s);
    }
    return .{ .y = y, .state = s, .seq = seq };
}

/// The f64 gated norm over the core output `y` (BF16 values).
fn refNorm(h: Case, y: []const f32) ![]f64 {
    const g = h.g;
    const out = try testing.allocator.alloc(f64, y.len);
    const rows = y.len / g.vInner();
    for (0..rows) |n| for (0..g.heads) |hd| {
        const base = (n * g.heads + hd) * g.dv;
        var ss: f64 = 0;
        for (0..g.dv) |j| {
            const z: f64 = h.gate[base + j];
            const v = y[base + j] * (z * (1 / (1 + @exp(-z))));
            out[base + j] = v;
            ss += v * v;
        }
        const rstd = 1 / @sqrt(ss / @as(f64, @floatFromInt(g.dv)) + g.eps);
        for (0..g.dv) |j| out[base + j] = out[base + j] * rstd * h.o_norm[hd * g.dv + j];
    };
    return out;
}

const tiny: Geometry = .{ .heads = 2, .dk = 32, .dv = 16, .eps = 1e-5 };

/// Each stage against its f64 oracle fed the device's previous stage, then `mix` end to end.
fn stageCase(rnd: std.Random, g: Geometry, t: usize) !void {
    var h = try Case.init(rnd, g, t);
    defer h.deinit();
    var d = try Dev.init(h);
    defer d.deinit();
    const c = g.convDim();

    const cv = try conv(g, d.qkv, d.tail, d.w.conv_w);
    defer api.free(cv.out);
    defer api.free(cv.tail);
    const co = try hostF32(cv.out);
    defer testing.allocator.free(co);
    const want_co = try refConv(h);
    defer testing.allocator.free(want_co);
    try expectBf16(co, want_co);
    const tail_got = try hostF32(cv.tail);
    defer testing.allocator.free(tail_got);
    const tail_rows = g.kernel - 1;
    for (0..tail_rows) |j| {
        const s = @as(isize, @intCast(t + j)) - @as(isize, @intCast(tail_rows));
        const want = if (s < 0) h.tail[@as(usize, @intCast(@as(isize, @intCast(tail_rows)) + s)) * c ..][0..c] else h.qkv[@as(usize, @intCast(s)) * c ..][0..c];
        try testing.expectEqualSlices(f32, want, tail_got[j * c ..][0..c]);
    }

    const rec = try recur(g, cv.out, d.decay, d.beta, d.w.a_log, d.w.dt_bias, d.ssm, t >= 2, .float32);
    defer for ([_]Arr{ rec.y, rec.state, rec.seq }) |a| api.free(a);
    const want = try refRecur(h, co);
    defer want.deinit();
    const y = try hostF32(rec.y);
    defer testing.allocator.free(y);
    try expectScaled(y, want.y, 2e-5);
    const st = try hostF32(rec.state);
    defer testing.allocator.free(st);
    try expectScaled(st, want.state, 2e-5);
    if (t >= 2) {
        const seq = try hostF32(rec.seq);
        defer testing.allocator.free(seq);
        try expectScaled(seq, want.seq, 2e-5);
    }
    if (t > long_rows) {
        const long = try recurLong(g, cv.out, d.decay, d.beta, d.w.a_log, d.w.dt_bias, d.ssm, .float32);
        defer for ([_]Arr{ long.y, long.state }) |a| api.free(a);
        try expectSameBits(long.y, rec.y);
        try expectSameBits(long.state, rec.state);
    }

    for (y) |*v| v.* = bf16Round(v.*);
    const want_out = try refNorm(h, y);
    defer testing.allocator.free(want_out);
    var state = try d.prior();
    defer state.deinit();
    const out = try mix(g, d.w, d.qkv, d.decay, d.beta, d.gate, &.{.{ .len = t, .state = &state }});
    defer api.free(out);
    const got = try hostF32(out);
    defer testing.allocator.free(got);
    try expectBf16(got, want_out);
    try expectSameBits(state.ssm.?, rec.state);
    try expectSameBits(state.conv.?, cv.tail);
}

test "nemochonk GDP: conv, Householder recurrence and gated norm match the f64 oracle at 1, 4 and 700 rows and one release row" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x6d70);
    const rnd = prng.random();
    for ([_]usize{ 1, 4, 700 }) |t| try stageCase(rnd, tiny, t);
    try stageCase(rnd, .{ .heads = 24, .dk = 128, .dv = 64, .eps = 1e-5, .lower_bound = -0.3 }, 1);
}

/// `rows` of `a` as a fresh array.
fn rowSlice(a: Arr, r0: usize, r1: usize) !Arr {
    return rowsOf(a, @intCast(r0), @intCast(r1));
}

test "nemochonk GDP: chunks of 1, 2, 3 and 7 rows through one State equal the 13-row prefill bit for bit" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x6d71);
    const g: Geometry = .{ .heads = 2, .dk = 32, .dv = 16, .eps = 1e-5, .lower_bound = -0.2 };
    var h = try Case.init(prng.random(), g, 13);
    defer h.deinit();
    var d = try Dev.init(h);
    defer d.deinit();

    var full = try d.prior();
    defer full.deinit();
    const want = try mix(g, d.w, d.qkv, d.decay, d.beta, d.gate, &.{.{ .len = 13, .state = &full }});
    defer api.free(want);

    var chunked = try d.prior();
    defer chunked.deinit();
    var outs: [4]Arr = undefined;
    var made: usize = 0;
    defer for (outs[0..made]) |a| api.free(a);
    var r0: usize = 0;
    for ([_]usize{ 1, 2, 3, 7 }) |n| {
        var parts: [4]Arr = undefined;
        var taken: usize = 0;
        defer for (parts[0..taken]) |a| api.free(a);
        for ([_]Arr{ d.qkv, d.decay, d.beta, d.gate }) |a| {
            parts[taken] = try rowSlice(a, r0, r0 + n);
            taken += 1;
        }
        outs[made] = try mix(g, d.w, parts[0], parts[1], parts[2], parts[3], &.{.{ .len = n, .state = &chunked }});
        made += 1;
        r0 += n;
    }
    const got = try api.concat(&outs, 0);
    defer api.free(got);
    try expectSameBits(got, want);
    try expectSameBits(chunked.conv.?, full.conv.?);
    try expectSameBits(chunked.ssm.?, full.ssm.?);
}

test "nemochonk GDP: a four-row capture holds each post-token state of a fresh run and the raw conv rows" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x6d72);
    var h = try Case.init(prng.random(), tiny, 4);
    defer h.deinit();
    var d = try Dev.init(h);
    defer d.deinit();
    const c = tiny.convDim();

    var live = try d.prior();
    defer live.deinit();
    var cap: Capture = .{};
    defer cap.deinit();
    const y = try mix(tiny, d.w, d.qkv, d.decay, d.beta, d.gate, &.{.{ .len = 4, .state = &live, .capture = &cap }});
    defer api.free(y);
    try testing.expectEqualSlices(c_int, &.{ 3, 2, 16, 32 }, api.getShape(cap.states));

    var plain = try d.prior();
    defer plain.deinit();
    const y_plain = try mix(tiny, d.w, d.qkv, d.decay, d.beta, d.gate, &.{.{ .len = 4, .state = &plain }});
    defer api.free(y_plain);
    try expectSameBits(y, y_plain);
    try expectSameBits(live.ssm.?, plain.ssm.?);

    for (0..3) |i| {
        var fresh = try d.prior();
        defer fresh.deinit();
        var parts: [4]Arr = undefined;
        var taken: usize = 0;
        defer for (parts[0..taken]) |a| api.free(a);
        for ([_]Arr{ d.qkv, d.decay, d.beta, d.gate }) |a| {
            parts[taken] = try rowSlice(a, 0, i + 1);
            taken += 1;
        }
        const yi = try mix(tiny, d.w, parts[0], parts[1], parts[2], parts[3], &.{.{ .len = i + 1, .state = &fresh }});
        api.free(yi);
        const snap = try api.slice(cap.states, &.{ @intCast(i), 0, 0, 0 }, &.{ @intCast(i + 1), 2, 16, 32 }, &.{ 1, 1, 1, 1 });
        defer api.free(snap);
        const snap3 = try api.reshape(snap, &.{ 2, 16, 32 });
        defer api.free(snap3);
        try expectSameBits(snap3, fresh.ssm.?);
    }

    const conv_in = try hostF32(cap.conv_in);
    defer testing.allocator.free(conv_in);
    try testing.expectEqualSlices(c_int, &.{ 7, @intCast(c) }, api.getShape(cap.conv_in));
    try testing.expectEqualSlices(f32, h.tail, conv_in[0 .. 3 * c]);
    try testing.expectEqualSlices(f32, h.qkv, conv_in[3 * c ..]);
}

test "nemochonk GDP: two sequences in one call, one fresh, equal each alone from its prior, rows, conv tails and states bit for bit" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x6d73);
    const rnd = prng.random();
    var h = try Case.init(rnd, tiny, 8);
    defer h.deinit();
    var d = try Dev.init(h);
    defer d.deinit();
    var zero = try Case.init(rnd, tiny, 1);
    defer zero.deinit();
    @memset(zero.tail, 0);
    @memset(zero.ssm, 0);
    var od = try Dev.init(zero);
    defer od.deinit();

    var a = try d.prior();
    defer a.deinit();
    var b: State = .{};
    defer b.deinit();
    const joint = try mix(tiny, d.w, d.qkv, d.decay, d.beta, d.gate, &.{ .{ .len = 3, .state = &a }, .{ .len = 5, .state = &b } });
    defer api.free(joint);

    const lens = [_][2]usize{ .{ 0, 3 }, .{ 3, 8 } };
    const priors = [_]*Dev{ &d, &od };
    const joints = [_]*State{ &a, &b };
    for (lens, priors, joints) |rng, p, js| {
        var solo = try p.prior();
        defer solo.deinit();
        var parts: [4]Arr = undefined;
        var taken: usize = 0;
        defer for (parts[0..taken]) |x| api.free(x);
        for ([_]Arr{ d.qkv, d.decay, d.beta, d.gate }) |x| {
            parts[taken] = try rowSlice(x, rng[0], rng[1]);
            taken += 1;
        }
        const ys = try mix(tiny, d.w, parts[0], parts[1], parts[2], parts[3], &.{.{ .len = rng[1] - rng[0], .state = &solo }});
        defer api.free(ys);
        const yj = try rowSlice(joint, rng[0], rng[1]);
        defer api.free(yj);
        try expectSameBits(yj, ys);
        try expectSameBits(js.conv.?, solo.conv.?);
        try expectSameBits(js.ssm.?, solo.ssm.?);
    }
}
