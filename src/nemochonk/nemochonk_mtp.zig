//! NemoChonk's MTP head (`mtp.py` `MistralLarge5MTP`, `norm_strategy = megatron`) and the trunk-level drafter face
//! (`arch.zig` `drafter`; kept free of `generate.zig`, whose rounds live in `nemochonk_drafter.zig`).
//!
//! One physical module chained to `mtp.depth` (3): a row pairs the token after a position with that position's
//! hidden, `x = linear(cat(norm_e(embed(token)), norm_h(hidden)))`, then one single-stream layer: RMSNorm, NoPE DSA
//! (always indexed, BF16 K/V, the head's own `mtp.dsa`), the fused add-RMSNorm, the shortcut latent MoE (router and
//! latent down on `shortcut_norm(x)`, the shared expert on the post-attention norm), and `out_norm(ffn + residual)`.
//! The draft logits are the trunk's f32 LM head over that output. The first step's hidden is the trunk's post-readout
//! final normed hidden (`target_activation_layers = -1`: what the target's forward returns); each further step's is
//! the head's own previous output, with the token it drafted (vLLM's EAGLE chain).
//!
//! The head keeps one DSA cache whose row `p` pairs the token at `p + 1` with the trunk's hidden at `p`, so it stays a
//! row behind the trunk. Rows the trunk committed but the head has not run wait in `Request` (at most
//! `max_pending`, run with the next draft's first step); a round's draft rows sit past `Request.mark` until the
//! verify settles and they are cut.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const nemochonk_config = @import("nemochonk_config.zig");
const nemochonk_model = @import("nemochonk_model.zig");
const dsa = @import("nemochonk_dsa.zig");
const moe = @import("nemochonk_moe.zig");
const norm = @import("nemochonk_norm.zig");
const drafter_rows = @import("../drafter_rows.zig");
const spec_kind = @import("../spec_kind.zig");
const Trunk = @import("../trunk.zig").Trunk;
const Arr = api.Arr;
const Model = nemochonk_model.Model;
const Config = nemochonk_config.Config;

/// The widest verify a round runs: the pending token and the deepest chain's drafts.
pub const max_rows: usize = 1 + nemochonk_config.max_mtp_depth;
/// Committed rows the head holds back for the next draft's first step, which then runs `max_pending + 1` rows at most.
pub const max_pending: usize = max_rows - 1;

// ── Drafter face (`arch.zig` `drafter`) ─────────────────────────────────────────────────────────────────────────────

pub const kinds = [_]spec_kind.Kind{.mtp};
pub const head_kind: spec_kind.Kind = .mtp;
pub const uses_drafter_rounds = true;
pub const diag_env: [:0]const u8 = "SUSHI_NEMOCHONK_MTP_ROWS";

/// The head drafts over the model's own embedding and request state, so a request drafting with it holds the model.
pub const Head = *Trunk;

pub fn headOf(xfm: *Trunk, mtp_enabled: bool, _: ?*anyopaque) ?Head {
    if (!mtp_enabled) return null;
    const st = &xfm.arch_state.nemochonk;
    return if (st.model != null and st.drafter != null) xfm else null;
}

pub fn drafterDiag() drafter_rows.Diag {
    const raw = std.c.getenv(diag_env) orelse return .off;
    return drafter_rows.parseDiag(std.mem.span(raw), @intCast(max_rows));
}

/// Drafts a round's chain runs: the checkpoint's depth.
pub fn stageBlock(xfm: *const Trunk) u32 {
    if (xfm.arch_state.nemochonk.drafter) |d| return d.depth;
    return nemochonk_config.max_mtp_depth;
}

/// Round-cost priors of a resident load before rounds are measured (release, M2 Max): a plain decode step
/// ~29 ms, each further verify row ~4.8 ms (a 4-row verify ~44 ms reads every weight once), each draft step ~5.8 ms.
/// A load not marked `expert_resident` keeps the shared defaults and learns its costs from measured rounds.
pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
    if (!xfm.config.expert_resident) return null;
    return drafter_rows.CostPriors{ .plain_ms = 29.0, .step_ms = 4.8, .draft_ms = 5.8 };
}

// ── The head ────────────────────────────────────────────────────────────────────────────────────────────────────────

pub const Weights = struct {
    linear: moe.Lin,
    norm_e: Arr,
    norm_h: Arr,
    out_norm: Arr,
    in_norm: Arr,
    post_norm: Arr,
    shortcut_norm: Arr,
    attn: nemochonk_model.DsaMixer,
    moe: moe.Moe,

    pub fn of(w: *const model_weights.Weights) !Weights {
        const need = nemochonk_model.need;
        return .{
            .linear = try nemochonk_model.linOf(w, "mtp.linear.weight"),
            .norm_e = try need(w, "mtp.norm_e.weight"),
            .norm_h = try need(w, "mtp.norm_h.weight"),
            .out_norm = try need(w, "mtp.out_norm.weight"),
            .in_norm = try need(w, "mtp.layer.input_layernorm.weight"),
            .post_norm = try need(w, "mtp.layer.post_attention_layernorm.weight"),
            .shortcut_norm = try need(w, "mtp.layer.shortcut_pre_norm.weight"),
            .attn = try nemochonk_model.dsaMixerOf(w, "mtp.layer.", .{}, true),
            // The MTP head's experts stay native MXFP4 beside an STQ backbone.
            .moe = try nemochonk_model.moeOf(w, "mtp.layer.", .{}, null),
        };
    }
};

/// One drafted block: `ids = [t1, d_1, ..., d_n]` and each draft's confidence logit `log(p / (1 - p))` of its
/// softmax probability (`drafter_rows.Policy` reads it through a sigmoid).
pub const Draft = struct {
    gpa: std.mem.Allocator,
    ids: []u32,
    conf: []f32,

    pub fn deinit(self: *Draft) void {
        self.gpa.free(self.ids);
        self.gpa.free(self.conf);
        self.* = undefined;
    }
};

/// One request's head state.
pub const Request = struct {
    cache: dsa.Cache,
    /// The trunk's hidden rows `[n + 1, H]` bf16 the head has not run: row `j < n` pairs with `ids[j]`, the last
    /// awaits the next token. None when nothing awaits (a fresh request, or a draft just took them).
    hs: Arr = api.none,
    ids: [max_pending]u32 = undefined,
    n: u32 = 0,
    /// The cache's committed length while a round's draft rows sit past it.
    mark: ?u32 = null,
    /// Under a plan `hs` is a view of one of these `[max_rows, H]` bf16 blocks, written in place.
    hs_fixed: [2]?Arr = .{ null, null },
    hs_turn: u1 = 0,

    fn dropPending(self: *Request) void {
        if (self.hs.ctx != null) api.free(self.hs);
        self.hs = api.none;
        self.n = 0;
    }
};

/// A trunk verify a round holds open until `finish`: its first position and rows.
pub const Verify = struct { pos0: u32, ids: [max_rows]u32 = undefined, n: usize };

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    w: Weights,
    geom: dsa.Geometry,
    index_eps: f32,
    depth: u32,
    req: Request,
    verify: ?Verify = null,

    pub fn init(gpa: std.mem.Allocator, c: *const Config, w: *const model_weights.Weights) !*Drafter {
        if (c.mtpDepth() == 0) return error.NemochonkMtpMissing;
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        const geom = dsa.Geometry.of(c, c.mtp.dsa);
        d.* = .{
            .gpa = gpa,
            .w = try Weights.of(w),
            .geom = geom,
            .index_eps = c.mtp.dsa.norm_eps,
            .depth = c.mtpDepth(),
            .req = .{ .cache = try dsa.Cache.init(geom, true, 256) },
        };
        return d;
    }

    pub fn deinit(self: *Drafter) void {
        self.req.dropPending();
        @import("../tensor/plan/fixed_ring.zig").freeSlice(&self.req.hs_fixed);
        self.req.cache.deinit();
        self.gpa.destroy(self);
    }

    /// The blocks a planned head keeps its pending rows in (`nemochonk_plan`).
    pub fn makeFixed(self: *Drafter, m: *const Model) !void {
        try @import("../tensor/plan/fixed_ring.zig").ensureShapeSlice(&self.req.hs_fixed, &.{ @intCast(max_rows), @intCast(m.config.hidden_size) }, .bfloat16, m.s);
    }

    /// Before a planned step toward `reach` trunk tokens, outside its arena: the head's cache holds a row a trunk
    /// token and a round's drafts.
    pub fn prepareRequest(self: *Drafter, reach: u32) !void {
        const want: u32 = reach + @as(u32, @intCast(max_rows));
        if (self.req.cache.cap >= want) return;
        const owned = api.engine.widePhase();
        defer owned.end();
        try self.req.cache.reserve(want);
    }

    /// The head of a trunk `n` rows deep with room for `reach`, holding `pending` committed rows and the hidden
    /// awaiting the next token (so its cache a row behind them), for a dry probe: the request it replaces is returned
    /// for `undoDry`.
    pub fn dryState(self: *Drafter, m: *const Model, n: u32, reach: u32, pending: u32) !Request {
        const saved = self.req;
        var cache = try dsa.Cache.init(self.geom, true, reach + @as(u32, @intCast(max_rows)));
        errdefer cache.deinit();
        cache.len = n -| (pending + 1);
        self.req = .{ .cache = cache };
        errdefer {
            @import("../tensor/plan/fixed_ring.zig").freeSlice(&self.req.hs_fixed);
            self.req = saved;
        }
        try self.makeFixed(m);
        const rows = try api.zeros(&.{ @intCast(pending + 1), @intCast(m.config.hidden_size) }, .bfloat16);
        defer api.free(rows);
        self.req.hs = try self.keepRows(m, rows);
        self.req.n = pending;
        @memset(self.req.ids[0..pending], 0);
        return saved;
    }

    pub fn undoDry(self: *Drafter, saved: Request) void {
        self.req.dropPending();
        @import("../tensor/plan/fixed_ring.zig").freeSlice(&self.req.hs_fixed);
        self.req.cache.deinit();
        self.req = saved;
        self.verify = null;
    }

    /// `rows [k <= max_rows, H]` as the pending rows' handle: under a plan a view of a fixed block it is copied into.
    fn keepRows(self: *Drafter, m: *const Model, rows: Arr) !Arr {
        if (!@import("../tensor/plan/plan_api.zig").planned()) return api.copyOwned(rows);
        const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
        const sh = api.getShape(rows);
        if (sh[0] > max_rows) return error.NemochonkMtpShape;
        const turn = try fixed_ring.pickSolePair(&self.req.hs_fixed, &self.req.hs_turn, m.s, true);
        try fixed_ring.writeFixed(&self.req.hs_fixed[turn], rows, &.{ @intCast(max_rows), sh[1] }, m.s);
        return api.slice(self.req.hs_fixed[turn].?, &.{ 0, 0 }, &.{ sh[0], sh[1] }, &.{ 1, 1 });
    }

    pub fn reset(self: *Drafter) void {
        self.req.dropPending();
        self.req.cache.truncate(0);
        self.req.mark = null;
        self.verify = null;
    }

    fn reserve(self: *Drafter, rows: u32) !void {
        const c = &self.req.cache;
        const need_cap = c.len + rows;
        if (c.cap >= need_cap) return;
        // A planned step finds its rows reserved (`prepareRequest`).
        if (@import("../tensor/plan/plan_api.zig").planned()) return error.NemochonkCacheUnreserved;
        var cap = @max(c.cap, 256);
        while (cap < need_cap) cap *= 2;
        try c.reserve(cap);
    }

    /// Runs the head over rows pairing `ids [n]` with `hidden [n, H]` bf16, appending them to its cache; returns the
    /// head's output `[n, H]` bf16 (the caller frees it). The caller has entered the model's stream.
    pub fn forward(self: *Drafter, m: *const Model, ids: []const u32, hidden: Arr) !Arr {
        const t: c_int = @intCast(ids.len);
        if (ids.len == 0 or api.getShape(hidden)[0] != t) return error.NemochonkMtpShape;
        try self.reserve(@intCast(ids.len));
        const eps = m.config.rms_norm_eps;
        const w = &self.w;
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        const idx = try o.own(try api.newData(ids.ptr, &.{t}, .uint32));
        const e = try o.own(try norm.rmsNorm(try o.take(m.embed, idx, 0), w.norm_e, eps));
        const h = try o.own(try norm.rmsNorm(try o.contiguous(hidden), w.norm_h, eps));
        const x = try o.contiguous(try moe.linear(&o, try o.concat(&.{ e, h }, 1), w.linear));
        const na = try o.own(try norm.rmsNorm(x, w.in_norm, eps));
        var sel: dsa.Selection = .{};
        defer sel.deinit();
        const attn = try nemochonk_model.attendDsa(&o, w.attn, na, self.index_eps, &self.req.cache, .full, &sel);
        // vLLM's fused add-RMSNorm: the f32 sum normalized, the residual kept in bf16.
        const s = try o.contiguous(try o.binary(.add, try o.cast(attn, .float32), try o.cast(x, .float32)));
        const resid = try o.cast(s, .bfloat16);
        const ffn_in = try o.own(try norm.rmsNorm(s, w.post_norm, eps));
        const routed_in = try o.own(try norm.rmsNorm(x, w.shortcut_norm, eps));
        const out = try moe.forward(&o, m.moe_geom, w.moe, ffn_in, routed_in);
        const ffn = try o.cast(try o.binary(.add, try o.cast(out.routed, .float32), try o.cast(out.shared, .float32)), .bfloat16);
        const y = try o.contiguous(try o.binary(.add, try o.cast(ffn, .float32), try o.cast(resid, .float32)));
        return norm.rmsNorm(y, w.out_norm, eps);
    }

    /// The trunk committed `ids` (the request's next tokens, in order) with their final normed hiddens `h [k, H]`:
    /// pairs each token with the hidden before it and holds the rows back, or runs them once more than `max_pending`
    /// wait. Draft rows of an open round are cut first. The caller has entered the model's stream.
    pub fn commit(self: *Drafter, m: *const Model, ids: []const u32, h: Arr) !void {
        const r = &self.req;
        if (r.mark) |mk| r.cache.truncate(mk);
        r.mark = null;
        if (ids.len == 0) return;
        const k: c_int = @intCast(ids.len);
        if (api.getShape(h)[0] != k) return error.NemochonkMtpShape;
        // The tokens with a hidden before them: a fresh request's first token has none.
        const first: usize = if (r.hs.ctx == null) 1 else 0;
        const hs = if (r.hs.ctx == null) try api.copy(h) else try api.concat(&.{ r.hs, h }, 0);
        errdefer api.free(hs);
        const n: usize = r.n + ids.len - first;
        if (n <= max_pending) {
            const planned = @import("../tensor/plan/plan_api.zig").planned();
            const kept = if (planned) try self.keepRows(m, hs) else hs;
            if (planned) api.free(hs);
            @memcpy(r.ids[r.n..n], ids[first..]);
            r.dropPending();
            r.hs = kept;
            r.n = @intCast(n);
            return;
        }
        const row_ids = try self.gpa.alloc(u32, n);
        defer self.gpa.free(row_ids);
        @memcpy(row_ids[0..r.n], r.ids[0..r.n]);
        @memcpy(row_ids[r.n..], ids[first..]);
        const ni: c_int = @intCast(n);
        const hc = api.getShape(hs)[1];
        const rows_h = try api.slice(hs, &.{ 0, 0 }, &.{ ni, hc }, &.{ 1, 1 });
        defer api.free(rows_h);
        const last_view = try api.slice(hs, &.{ ni, 0 }, &.{ ni + 1, hc }, &.{ 1, 1 });
        defer api.free(last_view);
        const last = try self.keepRows(m, last_view);
        errdefer api.free(last);
        const out = try self.forward(m, row_ids, rows_h);
        api.free(out);
        api.free(hs);
        r.dropPending();
        r.hs = last;
    }

    /// Drafts up to `limit` tokens after the pending token `t1` (the request's next, not yet run by the trunk). The
    /// first step runs the held rows and `t1`'s; each further step the previous draft over the previous output. A
    /// request with no hidden awaiting `t1` drafts nothing. The caller has entered the model's stream.
    pub fn draft(self: *Drafter, m: *const Model, t1: u32, limit: usize) !Draft {
        const r = &self.req;
        const lim: usize = if (r.hs.ctx == null) 0 else @min(limit, self.depth);
        const ids = try self.gpa.alloc(u32, 1 + lim);
        errdefer self.gpa.free(ids);
        const conf = try self.gpa.alloc(f32, lim);
        errdefer self.gpa.free(conf);
        ids[0] = t1;
        if (lim == 0) return .{ .gpa = self.gpa, .ids = ids, .conf = conf };

        var row_ids: [max_pending + 1]u32 = undefined;
        @memcpy(row_ids[0..r.n], r.ids[0..r.n]);
        row_ids[r.n] = t1;
        var out = try self.forward(m, row_ids[0 .. r.n + 1], r.hs);
        defer api.free(out);
        r.dropPending();
        r.mark = r.cache.len;
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        for (0..lim) |i| {
            const rows = api.getShape(out)[0];
            const last = try o.contiguous(try o.slice(out, 0, rows - 1, rows));
            const logits = try m.logitsOf(&o, last);
            const pick = try o.own(try api.argmaxAxis(logits, 1, false));
            const pmax = try o.own(try api.maxAxis(try o.softmax(logits, 1), 1, false));
            try api.evalAll(&.{ pick, pmax });
            // Readbacks that steer no shape: a dry probe reads made-up ids and confidences.
            const id: u32 = @intCast((try api.hostResult(u32, pick, m.config.vocab_size))[0]);
            const p = std.math.clamp((try api.hostResult(f32, pmax, null))[0], 1e-6, 1 - 1e-6);
            ids[1 + i] = id;
            conf[i] = @log(p / (1 - p));
            if (i + 1 == lim) break;
            const next = try self.forward(m, &.{id}, last);
            api.free(out);
            out = next;
        }
        return .{ .gpa = self.gpa, .ids = ids, .conf = conf };
    }
};

const testing = std.testing;
const mlx = @import("../mlx.zig");

/// The tiny raw fixture (`NEMOCHONK_BF16_TINY`) loaded with its MTP head, beside its oracle.
const Tiny = struct {
    c: Config,
    w: model_weights.Weights,
    oracle: model_weights.Weights,
    m: *Model,
    d: *Drafter,

    fn open(a: std.mem.Allocator, s: api.Stream) !Tiny {
        const dir = std.mem.span(std.c.getenv("NEMOCHONK_BF16_TINY") orelse return error.SkipZigTest);
        const io = std.Io.Threaded.global_single_threaded.io();
        var dd = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer dd.close(io);
        const params = try dd.readFileAlloc(io, "params.json", a, .limited(1 << 20));
        defer a.free(params);
        const text = (try nemochonk_config.canonicalFromParams(a, params)).?;
        defer a.free(text);
        const c = try nemochonk_config.parseSlice(a, text);
        var cat = try @import("../checkpoint_catalog.zig").CheckpointCatalog.open(a, io, dir);
        defer cat.deinit();
        var w = try @import("nemochonk_load.zig").rawWeightsFromCatalog(a, &cat, &c, false, true);
        errdefer w.deinit();
        var oracle = model_weights.Weights.init(a);
        errdefer oracle.deinit();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/oracle.safetensors", .{dir}, 0);
        defer a.free(path);
        try model_weights.loadSafetensorsFile(a, &oracle, path.ptr, s, true);
        return .{ .c = c, .w = w, .oracle = oracle, .m = undefined, .d = undefined };
    }

    /// Builds the model and head over `self.w`, which must stay put from here on.
    fn build(self: *Tiny, a: std.mem.Allocator, s: api.Stream) !void {
        self.m = try Model.init(a, self.c, &self.w, s);
        errdefer self.m.deinit();
        self.m.keep_hidden = true;
        self.d = try Drafter.init(a, &self.c, &self.w);
    }

    fn deinit(self: *Tiny) void {
        self.d.deinit();
        self.m.deinit();
        self.oracle.deinit();
        self.w.deinit();
    }

    fn ids(self: *Tiny, a: std.mem.Allocator, key: []const u8) ![]u32 {
        const v = try api.data(i32, self.oracle.get(key) orelse return error.NemochonkOracleIds);
        const out = try a.alloc(u32, v.len);
        for (out, v) |*o, x| o.* = @intCast(x);
        return out;
    }
};

/// Each row of `got` within 2e-2 of `want`'s scale, and its argmax `want`'s wherever `want`'s top two stand apart.
fn expectDraftRows(got: []const f32, want: []const f32, vocab: usize, row0: usize, what: []const u8) !void {
    var bad = false;
    for (0..want.len / vocab) |r| {
        const g = got[r * vocab ..][0..vocab];
        const w = want[r * vocab ..][0..vocab];
        var worst: f32 = 0;
        var scale: f32 = 1;
        for (g, w) |x, y| {
            worst = @max(worst, @abs(x - y));
            scale = @max(scale, @abs(y));
        }
        const top = std.mem.indexOfMax(f32, w);
        var second: f32 = -std.math.inf(f32);
        for (w, 0..) |y, i| if (i != top) {
            second = @max(second, y);
        };
        const tol = 2e-2 * scale;
        const decided = w[top] - second > 2 * tol;
        if (worst > tol or (decided and std.mem.indexOfMax(f32, g) != top)) {
            std.debug.print("nemochonk MTP {s}: row {d} max diff {d} of {d}, argmax {d} vs {d}\n", .{ what, row0 + r, worst, scale, std.mem.indexOfMax(f32, g), top });
            bad = true;
        }
    }
    if (bad) return error.TestExpectedApproxEqAbs;
}

test "nemochonk MTP: the head's teacher-forced rows and its depth-3 chain follow the official reference" {
    try api.requireGpu();
    const a = testing.allocator;
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const was_own = mlx.engine.own_weights;
    mlx.engine.own_weights = true;
    defer mlx.engine.own_weights = was_own;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var tiny = try Tiny.open(a, s);
    try tiny.build(a, s);
    defer tiny.deinit();
    const m = tiny.m;
    const d = tiny.d;
    const vocab: usize = tiny.c.vocab_size;
    for ([_][]const u8{ "short", "long" }) |name| {
        var buf: [64]u8 = undefined;
        const ids = try tiny.ids(a, try std.fmt.bufPrint(&buf, "{s}.ids", .{name}));
        defer a.free(ids);
        const next = try tiny.ids(a, try std.fmt.bufPrint(&buf, "{s}.mtp.ids", .{name}));
        defer a.free(next);
        const want = try api.data(f32, tiny.oracle.get(try std.fmt.bufPrint(&buf, "{s}.mtp.logits", .{name})).?);
        const t = ids.len;
        try testing.expectEqual(t + d.depth - 1, next.len);

        m.reset();
        d.reset();
        const trunk_logits = try m.forward(ids, null, .last);
        api.free(trunk_logits);
        var out = try d.forward(m, next[0..t], m.hidden);
        defer api.free(out);
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const rows = try m.logitsOf(&o, out);
        try api.eval(rows);
        try expectDraftRows(try api.data(f32, rows), want[0 .. t * vocab], vocab, 0, name);
        for (1..d.depth) |step| {
            const n: c_int = @intCast(api.getShape(out)[0]);
            const last = try o.contiguous(try o.slice(out, 0, n - 1, n));
            const nxt = try d.forward(m, next[t + step - 1 ..][0..1], last);
            api.free(out);
            out = nxt;
            const l = try m.logitsOf(&o, out);
            try api.eval(l);
            try expectDraftRows(try api.data(f32, l), want[(t + step - 1) * vocab ..][0..vocab], vocab, t + step - 1, name);
        }
    }
}

/// Logits `[1, vocab]` of one more row, copied out.
fn stepLogits(a: std.mem.Allocator, m: *Model, id: u32) ![]f32 {
    const l = try m.forward(&.{id}, null, .last);
    defer api.free(l);
    try api.eval(l);
    return a.dupe(f32, try api.data(f32, l));
}

test "nemochonk MTP: a verify cut back to its accepted rows is bit for bit a request that never saw the rest" {
    try api.requireGpu();
    const a = testing.allocator;
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const was_own = mlx.engine.own_weights;
    mlx.engine.own_weights = true;
    defer mlx.engine.own_weights = was_own;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var tiny = try Tiny.open(a, s);
    try tiny.build(a, s);
    defer tiny.deinit();
    const m = tiny.m;
    const d = tiny.d;
    const vocab: usize = tiny.c.vocab_size;
    const prompt = try tiny.ids(a, "long.ids");
    defer a.free(prompt);
    // The verify block: a pending token and three drafts, then two tokens after whatever it keeps.
    const block = [_]u32{ 77, 301, 5, 940 };
    const after = [_]u32{ 412, 18 };

    for (1..block.len + 1) |keep| {
        // Serial: the kept rows one at a time.
        m.reset();
        d.reset();
        api.free(try m.forward(prompt, null, .last));
        try d.commit(m, prompt, m.hidden);
        var serial: std.ArrayList([]f32) = .empty;
        defer {
            for (serial.items) |x| a.free(x);
            serial.deinit(a);
        }
        for (block[0..keep]) |id| {
            try serial.append(a, try stepLogits(a, m, id));
            try d.commit(m, &.{id}, m.hidden);
        }
        for (after) |id| {
            try serial.append(a, try stepLogits(a, m, id));
            try d.commit(m, &.{id}, m.hidden);
        }
        var serial_draft = try d.draft(m, 9, d.depth);
        defer serial_draft.deinit();

        // Verify: every row of the block in one captured forward, cut back to `keep`.
        m.reset();
        d.reset();
        api.free(try m.forward(prompt, null, .last));
        try d.commit(m, prompt, m.hidden);
        const pos0 = m.req.pos;
        m.capture = true;
        const all = try m.forward(&block, null, .all);
        m.capture = false;
        defer api.free(all);
        try api.eval(all);
        const rows = try api.data(f32, all);
        for (0..keep) |r| try testing.expectEqualSlices(f32, serial.items[r], rows[r * vocab ..][0..vocab]);
        try m.keepRows(pos0, @intCast(keep));
        try testing.expectEqual(pos0 + @as(u32, @intCast(keep)), m.req.pos);
        const hc = api.getShape(m.hidden)[1];
        const kept = try api.slice(m.hidden, &.{ 0, 0 }, &.{ @intCast(keep), hc }, &.{ 1, 1 });
        defer api.free(kept);
        try d.commit(m, block[0..keep], kept);
        for (after, 0..) |id, i| {
            const got = try stepLogits(a, m, id);
            defer a.free(got);
            try testing.expectEqualSlices(f32, serial.items[keep + i], got);
            try d.commit(m, &.{id}, m.hidden);
        }
        var draft_after = try d.draft(m, 9, d.depth);
        defer draft_after.deinit();
        try testing.expectEqualSlices(u32, serial_draft.ids, draft_after.ids);
        try testing.expectEqualSlices(f32, serial_draft.conf, draft_after.conf);
    }
}

test "nemochonk MTP: speculative greedy rounds say plain greedy decode's tokens at every round width" {
    try api.requireGpu();
    const dir = std.mem.span(std.c.getenv("NEMOCHONK_BF16_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const contract = @import("../cooler_contract_test.zig");
    const C = @import("nemochonk_contract.zig");
    const arch_handle = @import("../arch/handle.zig");
    const ld = try contract.heldLoad(C, dir);
    try testing.expect(C.headLoaded(ld.xfm));
    const prompt = try C.prompt(a, dir);
    defer a.free(prompt);
    const n: u32 = 24;

    var plain: std.ArrayList(u32) = .empty;
    defer plain.deinit(a);
    {
        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        defer @import("../arch/sched.zig").endRequest(&ld.config);
        var tok = @import("../text/tokenizer.zig").Tokenizer.initEmpty(a);
        defer tok.deinit();
        try ld.xfm.resetCache();
        var gen = try @import("../prefill_job.zig").initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, ld.xfm, &tok, prompt, n, .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(a);
        while (try gen.next(a)) |t| try plain.append(a, t);
    }
    try testing.expectEqual(@as(usize, n), plain.items.len);
    for ([_]u32{ 0, 1, 2, 3 }) |depth| {
        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        defer @import("../arch/sched.zig").endRequest(&ld.config);
        var tok = @import("../text/tokenizer.zig").Tokenizer.initEmpty(a);
        defer tok.deinit();
        try ld.xfm.resetCache();
        var gen = try @import("../prefill_job.zig").initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, ld.xfm, &tok, prompt, n, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = if (depth == 0) .sweep else @import("../arch/contract_util.zig").drafterDiagForDepth(depth);
        var spec: std.ArrayList(u32) = .empty;
        defer spec.deinit(a);
        while (try @import("nemochonk_drafter.zig").nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try spec.appendSlice(a, r.tokens);
        }
        errdefer std.debug.print("nemochonk MTP: depth {d} rounds said {any}, plain {any}; {d} drafted, {d} accepted\n", .{ depth, spec.items, plain.items, gen.drafter_stats.drafted, gen.drafter_stats.accepted });
        try testing.expectEqualSlices(u32, plain.items, spec.items);
        // The tiny head's weights are random, so its drafts are refused: every round cuts its verify back to `t1`.
        if (depth != 0) try testing.expect(gen.drafter_stats.drafted > 0);
    }

    // Rounds whose drafts the trunk takes: the head's drafts replaced by plain decode's next tokens, the first `right`
    // of them right and the rest wrong, so every cut (refuse all, keep some, keep all) runs through the round hooks.
    const Hooks = @import("nemochonk_drafter.zig").Hooks;
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer @import("../arch/sched.zig").endRequest(&ld.config);
    try ld.xfm.resetCache();
    // The rounds below are driven by hand: this test's own reads of their logits ask the pool, which a load on the
    // ledger keeps closed past its plans (a wide phase, as a capture's).
    const owned = api.engine.widePhase();
    defer owned.end();
    var kv = try @import("../kv_cache.zig").KVCache.init(a, 0);
    defer kv.deinit();
    var off: usize = 0;
    var ctx = @import("../trunk.zig").ForwardCtx{ .cache = &kv, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const vocab: u32 = ld.xfm.arch_state.nemochonk.model.?.config.vocab_size;
    {
        const ids_arr = try api.newData(prompt.ptr, &.{ 1, @intCast(prompt.len) }, .uint32);
        defer api.free(ids_arr);
        const l = try @import("arch.zig").forward(ld.xfm, &ctx, ids_arr);
        defer api.free(l);
        const pick = try api.argmaxAxis(l, 2, false);
        defer api.free(pick);
        try api.eval(pick);
        try testing.expectEqual(plain.items[0], (try api.data(u32, pick))[0]);
    }
    var i: usize = 0;
    var round: usize = 0;
    var seen: [max_rows]bool = @splat(false);
    while (i + 1 < plain.items.len) : (round += 1) {
        var dr = try Hooks.draftMeasured(ld.xfm, &ctx, plain.items[i], null, null);
        defer dr.deinit();
        const drafts = @min(dr.ids.len - 1, plain.items.len - 1 - i);
        const right = round % (drafts + 1);
        var ids: [max_rows]u32 = undefined;
        ids[0] = plain.items[i];
        for (0..drafts) |j| ids[1 + j] = if (j < right) plain.items[i + 1 + j] else (plain.items[i + 1 + j] + 1) % vocab;
        const rows = 1 + drafts;
        const logits = try Hooks.verify(ld.xfm, &ctx, ids[0..rows]);
        defer api.free(logits);
        const picks = try api.argmaxAxis(logits, 2, false);
        defer api.free(picks);
        try api.eval(picks);
        const pv = try api.data(u32, picks);
        var accepted: usize = 0;
        while (accepted < drafts and pv[accepted] == ids[1 + accepted]) accepted += 1;
        try testing.expectEqual(right, accepted);
        try testing.expectEqual(plain.items[i + 1 + accepted], pv[accepted]);
        try Hooks.finish(ld.xfm, &ctx, accepted);
        try testing.expectEqual(kv.step, ld.xfm.arch_state.nemochonk.model.?.req.pos);
        seen[accepted] = true;
        i += accepted + 1;
    }
    for (seen[0 .. ld.xfm.arch_state.nemochonk.drafter.?.depth + 1]) |s| try testing.expect(s);
}
