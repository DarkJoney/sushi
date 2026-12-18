//! NemoChonk text model on Sushi Cooler: embedding repeated into the wide residual's streams, 40 blocks of a GDP or
//! NoPE-DSA mixer with an optional dense or latent-MoE FFN, each read and written through its wide connection, then
//! the readout read, final RMSNorm and f32 logits. Weights are the canonical tensors `nemochonk_load` builds.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const nemochonk_config = @import("nemochonk_config.zig");
const wide = @import("nemochonk_wide.zig");
const gdp = @import("nemochonk_gdp.zig");
const dsa = @import("nemochonk_dsa.zig");
const norm = @import("nemochonk_norm.zig");
const moe = @import("nemochonk_moe.zig");
const media = @import("nemochonk_media.zig");
const head_kernel = @import("nemochonk_head.zig");
const Arr = api.Arr;
const Config = nemochonk_config.Config;
const Lin = moe.Lin;

pub const Conn = struct { read: Arr, write: Arr, retain: Arr };

pub const GdpMixer = struct { qkv: Lin, gate: Lin, decay: Lin, beta: Lin, o: Lin, w: gdp.Weights };

pub const DsaMixer = struct {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    iq_norm_w: Arr,
    iq_norm_b: Arr,
    wq_b: Lin,
    wk: Lin,
    k_norm_w: Arr,
    k_norm_b: Arr,
    weights_proj: Lin,
};

pub const Ffn = union(enum) {
    none,
    dense: moe.Dense,
    moe: struct { m: moe.Moe, shortcut_norm: Arr, shortcut_read: Arr },
};

pub const Block = struct {
    spec: nemochonk_config.BlockSpec,
    in_norm: Arr,
    attn: Conn,
    mixer: union(enum) { gdp: GdpMixer, dsa: DsaMixer },
    ffn_norm: Arr = api.none,
    ffn_conn: Conn = .{ .read = api.none, .write = api.none, .retain = api.none },
    ffn: Ffn = .none,
};

/// One request's recurrent and attention state.
pub const Request = struct {
    gdp: []gdp.State,
    dsa: []dsa.Cache,
    /// Each GDP layer's rollback data of the latest captured forward (`Model.capture`), released by `keepRows`.
    caps: []gdp.Capture,
    pos: u32 = 0,

    pub fn deinit(self: *Request, gpa: std.mem.Allocator) void {
        for (self.gdp) |*s| s.deinit();
        for (self.dsa) |*c| c.deinit();
        for (self.caps) |*c| c.release();
        gpa.free(self.gdp);
        gpa.free(self.dsa);
        gpa.free(self.caps);
    }

    /// A request `n` rows deep with room for `reach`, for a dry probe (`nemochonk_plan`): every array it holds is the
    /// dry recording's, its GDP state and capture blocks present as a planned forward finds them.
    pub fn initDry(gpa: std.mem.Allocator, m: *const Model, n: u32, reach: u32) !Request {
        const c = &m.config;
        var r: Request = .{
            .gdp = try gpa.alloc(gdp.State, c.countMixer(.gdp)),
            .dsa = &.{},
            .caps = &.{},
        };
        @memset(r.gdp, .{});
        errdefer {
            for (r.gdp) |*s| s.deinit();
            gpa.free(r.gdp);
        }
        r.caps = try gpa.alloc(gdp.Capture, r.gdp.len);
        @memset(r.caps, .{});
        errdefer {
            for (r.caps) |*cap| cap.release();
            gpa.free(r.caps);
        }
        const dsa_caches = try gpa.alloc(dsa.Cache, c.countMixer(.dsa));
        var made: usize = 0;
        errdefer {
            for (dsa_caches[0..made]) |*cache| cache.deinit();
            gpa.free(dsa_caches);
        }
        for (dsa_caches, 0..) |*cache, i| {
            cache.* = try dsa.Cache.init(m.dsa_geom, c.blocks[nthMixer(c, .dsa, i)].sharing == .full, @max(reach, 1));
            cache.len = n;
            made += 1;
        }
        r.dsa = dsa_caches;
        for (r.gdp) |*s| try m.zeroState(s);
        if (m.keep_hidden) for (r.caps) |*cap| try cap.reserveFixed(m.gdp_geom);
        r.pos = n;
        return r;
    }

    pub fn reset(self: *Request) void {
        for (self.gdp) |*s| s.deinit();
        for (self.dsa) |*c| c.truncate(0);
        for (self.caps) |*c| c.deinit();
        self.pos = 0;
    }
};

pub const Want = enum { last, all, hidden_last };

/// An offline calibration capture's view of each MoE block an unplanned forward runs (`nemochonk_calib`): the block,
/// its routed experts' input `latent [T, L]` bf16 and picks `[T, k]` u32, while both are live.
pub const ExpertTap = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, block: usize, latent: Arr, picks: Arr) anyerror!void,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    config: Config,
    s: api.Stream,
    weights: *model_weights.Weights,
    embed: Arr,
    head: Arr,
    head_read: Arr,
    final_norm: Arr,
    blocks: []Block,
    gdp_geom: gdp.Geometry,
    dsa_geom: dsa.Geometry,
    moe_geom: moe.Geometry,
    req: Request,
    /// Whether a forward keeps every row's final normed hidden in `hidden` (the MTP head reads them).
    keep_hidden: bool = false,
    /// The latest forward's final normed hidden `[T, H]` bf16 when `keep_hidden`, else none; the model owns it.
    hidden: Arr = api.none,
    /// Whether the next forward of two or more rows captures each GDP layer's rollback data (a verify).
    capture: bool = false,
    /// Offline calibration capture only: sees every MoE block of an unplanned forward.
    expert_tap: ?ExpertTap = null,

    // ── The static bill (D97, `nemochonk_plan`): what a planned forward leaves past its arena execution ──
    /// The load's plans once built, and its recorded ones until then.
    plans: ?*@import("nemochonk_plan.zig").Plans = null,
    recorded: ?*@import("nemochonk_plan.zig").Plans = null,
    /// Logits `[max_rows, vocab]` f32, two so the sampler may hold one while the next forward writes the other.
    logits_fixed: [2]?Arr = .{ null, null },
    logits_turn: u1 = 0,
    /// Rows the sampler reads from a logits block (`nemochonk_sample_plan`).
    logits_rows: c_int = 1,
    /// A planned forward's final normed hidden `[max_rows, H]` bf16 (`keep_hidden`).
    hidden_fixed: ?Arr = null,
    /// A planned `.hidden_last` forward's row `[1, H]` bf16, two for the same reason as the logits.
    last_fixed: [2]?Arr = .{ null, null },
    last_turn: u1 = 0,
    /// The prompt ids block `[1, ids_rows]` u32 (`forwardIds`).
    ids_fixed: ?Arr = null,

    pub fn init(gpa: std.mem.Allocator, c: Config, w: *model_weights.Weights, s: api.Stream) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = .{
            .gpa = gpa,
            .config = c,
            .s = s,
            .weights = w,
            .embed = try need(w, "model.embed_tokens.weight"),
            .head = try need(w, "lm_head.weight"),
            .head_read = try need(w, "model.head_read_weight"),
            .final_norm = try need(w, "model.norm.weight"),
            .blocks = try gpa.alloc(Block, c.num_hidden_layers),
            .gdp_geom = gdp.Geometry.of(c.gdp, c.rms_norm_eps),
            .dsa_geom = dsa.Geometry.of(&c, c.dsa),
            .moe_geom = .{
                .experts = c.moe.num_experts,
                .top_k = c.moe.top_k,
                .routed_scale = c.moe.routed_scale,
                .normalized = c.moe.normalized,
                .logit_bias = c.moe.bias_space == .logit,
                .clamp = c.clamp_scale,
                .eps = c.rms_norm_eps,
            },
            .req = undefined,
        };
        errdefer gpa.free(m.blocks);
        for (m.blocks, 0..) |*b, i| b.* = try blockOf(w, &c, i);
        const gdp_states = try gpa.alloc(gdp.State, c.countMixer(.gdp));
        errdefer gpa.free(gdp_states);
        const dsa_caches = try gpa.alloc(dsa.Cache, c.countMixer(.dsa));
        errdefer gpa.free(dsa_caches);
        const caps = try gpa.alloc(gdp.Capture, c.countMixer(.gdp));
        errdefer gpa.free(caps);
        m.req = .{ .gdp = gdp_states, .dsa = dsa_caches, .caps = caps };
        for (m.req.gdp) |*st| st.* = .{};
        for (m.req.caps) |*cap| cap.* = .{};
        var made: usize = 0;
        errdefer for (m.req.dsa[0..made]) |*cache| cache.deinit();
        for (m.req.dsa, 0..) |*cache, i| {
            const b = nthMixer(&c, .dsa, i);
            cache.* = try dsa.Cache.init(m.dsa_geom, c.blocks[b].sharing == .full, 256);
            made += 1;
        }
        return m;
    }

    pub fn deinit(self: *Model) void {
        self.dropHidden();
        self.dropPlans();
        self.freeFixed();
        self.req.deinit(self.gpa);
        self.gpa.free(self.blocks);
        self.gpa.destroy(self);
    }

    pub fn dropPlans(self: *Model) void {
        if (self.recorded) |p| p.destroy(self.gpa);
        if (self.plans) |p| p.destroy(self.gpa);
        self.recorded = null;
        self.plans = null;
    }

    /// The widest forward a planned narrow execution runs: a verify of the pending token and the head's chain.
    pub const fixed_rows: c_int = @intCast(gdp.capture_rows_max);
    pub const ids_rows: c_int = @import("../billing/policy.zig").PREFILL_CHUNK_LADDER[0];

    /// The blocks a planned forward writes its outputs into, made once beside the load's weights.
    pub fn makeFixed(self: *Model) !void {
        const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
        const v: c_int = @intCast(self.config.vocab_size);
        const h: c_int = @intCast(self.config.hidden_size);
        try fixed_ring.ensureShapeSlice(&self.logits_fixed, &.{ fixed_rows, v }, .float32, self.s);
        try fixed_ring.ensureShapeSlice(&self.last_fixed, &.{ 1, h }, .bfloat16, self.s);
        try fixed_ring.ensureShape(&self.ids_fixed, &.{ 1, ids_rows }, .uint32, self.s);
        if (self.keep_hidden) {
            try fixed_ring.ensureShape(&self.hidden_fixed, &.{ fixed_rows, h }, .bfloat16, self.s);
            for (self.req.caps) |*cap| try cap.reserveFixed(self.gdp_geom);
        }
    }

    /// The model's own blocks, held aside while a dry probe runs on dry ones (`nemochonk_plan`).
    pub const Blocks = struct { logits: [2]?Arr, last: [2]?Arr, hidden: ?Arr, ids: ?Arr };

    pub fn takeBlocks(self: *Model) Blocks {
        const b: Blocks = .{ .logits = self.logits_fixed, .last = self.last_fixed, .hidden = self.hidden_fixed, .ids = self.ids_fixed };
        self.logits_fixed = .{ null, null };
        self.last_fixed = .{ null, null };
        self.hidden_fixed = null;
        self.ids_fixed = null;
        return b;
    }

    /// Frees the blocks in place (a probe's dry ones) and puts `b` back.
    pub fn putBlocks(self: *Model, b: Blocks) void {
        const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
        fixed_ring.freeSlice(&self.logits_fixed);
        fixed_ring.freeSlice(&self.last_fixed);
        fixed_ring.freeOne(&self.hidden_fixed);
        fixed_ring.freeOne(&self.ids_fixed);
        self.logits_fixed = b.logits;
        self.last_fixed = b.last;
        self.hidden_fixed = b.hidden;
        self.ids_fixed = b.ids;
    }

    /// The logits blocks alone (`sample_binding`).
    pub fn makeLogitsBlocks(self: *Model) !void {
        try @import("../tensor/plan/fixed_ring.zig").ensureShapeSlice(&self.logits_fixed, &.{ fixed_rows, @intCast(self.config.vocab_size) }, .float32, self.s);
    }

    pub fn freeFixed(self: *Model) void {
        const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
        fixed_ring.freeSlice(&self.logits_fixed);
        fixed_ring.freeSlice(&self.last_fixed);
        fixed_ring.freeOne(&self.ids_fixed);
        fixed_ring.freeOne(&self.hidden_fixed);
        for (self.req.caps) |*cap| cap.release();
    }

    /// `ids` written into the ids block, as the `[1, n]` view a planned forward reads.
    pub fn idsInput(self: *Model, ids: []const i32) !Arr {
        if (ids.len > ids_rows) return error.NemochonkIdsPastBlock;
        const ids_block = self.ids_fixed orelse return error.NemochonkIdsBlockMissing;
        return @import("../tensor/plan/fixed_ring.zig").idsInputU32(ids_block, ids, self.s);
    }

    /// Fresh GDP state: zeros where the request keeps it.
    fn zeroState(self: *const Model, st: *gdp.State) !void {
        const g = self.gdp_geom;
        st.deinit();
        st.conv = try api.zeros(&.{ @intCast(g.kernel - 1), @intCast(g.convDim()) }, .bfloat16);
        errdefer st.deinit();
        st.ssm = try api.zeros(&.{ @intCast(g.heads), @intCast(g.dv), @intCast(g.dk) }, .float32);
    }

    /// Before a planned forward of the request toward `reach` tokens, outside its arena: every DSA cache holds `reach`
    /// rows (exactly, so the bill's rows are the cache's), and every GDP state is present and the request's alone (a
    /// restore point shares the arrays it took; the forward writes them in place). What this makes is the request's
    /// state, the pool's past the seal by design.
    pub fn prepareRequest(self: *Model, reach: u32) !void {
        const owned = api.engine.widePhase();
        defer owned.end();
        const want = @max(reach, self.req.pos + 1);
        for (self.req.dsa) |*cache| if (cache.cap < want) try cache.reserve(want);
        for (self.req.gdp) |*st| {
            if (st.conv == null or st.ssm == null) {
                try self.zeroState(st);
                continue;
            }
            inline for (.{ &st.conv, &st.ssm }) |slot| if (!try api.engine.sole(slot.*.?)) {
                const own = try api.copyOwned(slot.*.?);
                api.free(slot.*.?);
                slot.* = own;
            };
        }
    }

    pub fn reset(self: *Model) void {
        self.dropHidden();
        self.capture = false;
        self.req.reset();
    }

    pub fn dropHidden(self: *Model) void {
        if (self.hidden.ctx != null) api.free(self.hidden);
        self.hidden = api.none;
    }

    /// Keeps the first `keep` rows of the latest forward, a captured one of the rows from `pos0` on: each GDP layer
    /// takes its conv tail and recurrent state after row `keep - 1` from its capture, each DSA cache forgets the rows
    /// past it. No row runs again. Keeping every row leaves the live state. Either way the captures are released.
    pub fn keepRows(self: *Model, pos0: u32, keep: u32) !void {
        const rows = self.req.pos -| pos0;
        defer for (self.req.caps) |*cap| cap.deinit();
        if (keep == 0 or pos0 + rows != self.req.pos or keep > rows) return error.NemochonkKeepRows;
        if (keep == rows) return;
        const g = self.gdp_geom;
        const tail: c_int = @intCast(g.kernel - 1);
        const k: c_int = @intCast(keep);
        // Planned, the kept state is written over the live one in place (`nemochonk_plan.runFinish`).
        const planned = @import("../tensor/plan/plan_api.zig").planned();
        const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
        for (self.req.gdp, self.req.caps) |*st, *cap| {
            if (cap.conv_in.ctx == null or api.getShape(cap.states)[0] != @as(c_int, @intCast(rows - 1))) return error.NemochonkKeepRows;
            const c = api.getShape(cap.conv_in)[1];
            const conv_view = try api.slice(cap.conv_in, &.{ k, 0 }, &.{ k + tail, c }, &.{ 1, 1 });
            defer api.free(conv_view);
            const hs: c_int = @intCast(g.heads);
            const dv: c_int = @intCast(g.dv);
            const dk: c_int = @intCast(g.dk);
            const st_view = try api.slice(cap.states, &.{ k - 1, 0, 0, 0 }, &.{ k, hs, dv, dk }, &.{ 1, 1, 1, 1 });
            defer api.free(st_view);
            const flat = try api.reshape(st_view, &.{ hs, dv, dk });
            defer api.free(flat);
            if (planned) {
                try fixed_ring.writeFixed(&st.conv, conv_view, &.{ tail, c }, self.s);
                try fixed_ring.writeFixed(&st.ssm, flat, &.{ hs, dv, dk }, self.s);
                continue;
            }
            const conv = try api.copyOwned(conv_view);
            errdefer api.free(conv);
            const ssm = try api.copyOwned(flat);
            st.deinit();
            st.* = .{ .conv = conv, .ssm = ssm };
        }
        for (self.req.dsa) |*cache| cache.truncate(pos0 + keep);
        self.req.pos = pos0 + keep;
    }

    fn reserve(self: *Model, rows: u32) !void {
        const need_cap = self.req.pos + rows;
        // A planned forward finds its rows reserved (`prepareRequest`): it never grows a cache past its plan.
        if (@import("../tensor/plan/plan_api.zig").planned()) {
            for (self.req.dsa) |*cache| if (cache.cap < need_cap) return error.NemochonkCacheUnreserved;
            return;
        }
        for (self.req.dsa) |*cache| if (cache.cap < need_cap) {
            var cap = @max(cache.cap, 256);
            while (cap < need_cap) cap *= 2;
            try cache.reserve(cap);
        };
    }

    /// Runs `ids` after the request's prefix: logits `[rows, vocab]` f32 (`.last` one row), or the final normed
    /// hidden `[1, H]` for `.hidden_last`. Each `[IMG]` of `ids` embeds as the next row of `image`. The caller frees
    /// the result. With `keep_hidden` every row's final normed hidden stays in `hidden`; with `capture` a forward of
    /// two or more rows also keeps what `keepRows` cuts it back with.
    pub fn forward(self: *Model, ids: []const u32, image: ?media.VisionRows, want: Want) !Arr {
        const t: c_int = @intCast(ids.len);
        try self.reserve(@intCast(ids.len));
        const c = &self.config;
        const r: c_int = @intCast(c.num_residuals);
        const h: c_int = @intCast(c.hidden_size);

        var streams: Arr = blk: {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const idx = try o.own(try api.newData(ids.ptr, &.{t}, .uint32));
            const text = try o.take(self.embed, idx, 0);
            const image_id = if (c.vision) |v| v.image_token_id else 0;
            const x = if (media.splices(ids, image_id, c.hidden_size, image))
                try media.splice(&o, self.gpa, text, ids, image_id, image.?)
            else
                text;
            const wide_x = try o.contiguous(try o.broadcast(try o.reshape(x, &.{ t, 1, h }), &.{ t, r, h }));
            break :blk try Ops.share(wide_x);
        };
        defer api.free(streams);

        var sel: dsa.Selection = .{};
        defer sel.deinit();
        var gi: usize = 0;
        var di: usize = 0;
        const captures = self.capture and ids.len >= 2;
        for (self.blocks) |*b| {
            const next = try self.block(b, streams, &gi, &di, &sel, captures);
            api.free(streams);
            streams = next;
        }

        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const every = want == .all or self.keep_hidden;
        const read_rows = if (every) streams else try o.slice(streams, 0, t - 1, t);
        const all_hidden = try o.own(try wide.read(try o.contiguous(read_rows), self.head_read, self.final_norm, c.rms_norm_eps));
        self.req.pos += @intCast(ids.len);
        // Planned, what outlives the execution is written into the load's blocks (`makeFixed`): a narrow forward's
        // kept hidden, its logits or last row. A wide one's hidden lives only through its step (`nemochonk_plan.step`).
        const planned = @import("../tensor/plan/plan_api.zig").planned();
        if (self.keep_hidden) {
            self.dropHidden();
            if (planned and t <= fixed_rows) {
                try @import("../tensor/plan/fixed_ring.zig").writeFixed(&self.hidden_fixed, all_hidden, &.{ fixed_rows, h }, self.s);
                self.hidden = try api.slice(self.hidden_fixed.?, &.{ 0, 0 }, &.{ t, h }, &.{ 1, 1 });
            } else self.hidden = try Ops.share(all_hidden);
        }
        const hidden = if (every and want != .all) try o.slice(all_hidden, 0, t - 1, t) else all_hidden;
        if (want == .hidden_last) {
            const row = try o.contiguous(hidden);
            if (!planned) return Ops.share(row);
            return self.keepIn(&self.last_fixed, &self.last_turn, row, &.{ 1, h });
        }
        const logits = try self.logitsOf(&o, hidden);
        if (!planned) return Ops.share(logits);
        if (api.getShape(logits)[0] > fixed_rows) return error.NemochonkReadoutPastBlock;
        return self.keepIn(&self.logits_fixed, &self.logits_turn, logits, &.{ fixed_rows, @intCast(c.vocab_size) });
    }

    /// `value` copied into the sole block of `pair` (`[full]`), as a view of its shape there.
    fn keepIn(self: *Model, pair: *[2]?Arr, turn_ptr: *u1, value: Arr, full: []const c_int) !Arr {
        const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
        const turn = try fixed_ring.pickSolePair(pair, turn_ptr, self.s, true);
        try fixed_ring.writeFixed(&pair[turn], value, full, self.s);
        const sh = api.getShape(value);
        return api.slice(pair[turn].?, &.{ 0, 0 }, &.{ sh[0], sh[1] }, &.{ 1, 1 });
    }

    /// Makes the pipelines a decode or verify width picks by its row count (the BF16 linears' and the head's, 1 to
    /// `moe.verify_rows_max` rows) before the load seals.
    pub fn warmRows(self: *const Model) !void {
        try moe.warmRows();
        try @import("nemochonk_fp8mm.zig").warm();
        if (api.dtype(self.head) != .bfloat16) return;
        var r: c_int = 1;
        while (r <= head_kernel.max_rows) : (r += 1) {
            const x = try api.zeros(&.{ r, api.getShape(self.head)[1] }, .bfloat16);
            defer api.free(x);
            const l = try head_kernel.logits(x, self.head);
            defer api.free(l);
            try api.eval(l);
        }
    }

    /// The f32 logits `[T, vocab]` of final normed hidden rows `[T, H]` bf16, each row its one-row bits: a BF16 head
    /// takes four rows a launch, one read of it each (`nemochonk_head`); a widened f32 head one product a row.
    pub fn logitsOf(self: *const Model, o: *Ops, hidden: Arr) !Arr {
        if (api.dtype(self.head) != .bfloat16) return moe.mmByRow(o, try o.cast(hidden, .float32), try o.transpose(self.head, &.{ 1, 0 }));
        const t = api.getShape(hidden)[0];
        const step = head_kernel.max_rows;
        if (t <= step) return o.own(try head_kernel.logits(try o.contiguous(hidden), self.head));
        var parts: std.ArrayList(Arr) = .empty;
        defer {
            for (parts.items) |p| api.free(p);
            parts.deinit(self.gpa);
        }
        const h = api.getShape(hidden)[1];
        var r0: c_int = 0;
        while (r0 < t) : (r0 += step) {
            const view = try api.slice(hidden, &.{ r0, 0 }, &.{ @min(t, r0 + step), h }, &.{ 1, 1 });
            defer api.free(view);
            const rows = try api.contiguous(view);
            defer api.free(rows);
            const l = try head_kernel.logits(rows, self.head);
            parts.append(self.gpa, l) catch |e| {
                api.free(l);
                return e;
            };
        }
        return o.own(try api.concat(parts.items, 0));
    }

    fn block(self: *Model, b: *const Block, streams: Arr, gi: *usize, di: *usize, sel: *dsa.Selection, captures: bool) !Arr {
        const c = &self.config;
        const eps = c.rms_norm_eps;
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const x = try o.own(try wide.read(streams, b.attn.read, b.in_norm, eps));
        const shortcut: Arr = switch (b.ffn) {
            .moe => |m| try o.own(try wide.read(streams, m.shortcut_read, m.shortcut_norm, eps)),
            else => api.none,
        };
        const upd = switch (b.mixer) {
            .gdp => |g| blk: {
                const qkv = try moe.linear(&o, x, g.qkv);
                const gate = try moe.linear(&o, x, g.gate);
                const decay = try moe.linear(&o, x, g.decay);
                const beta = try moe.linear(&o, x, g.beta);
                const segs = [_]gdp.Seg{.{
                    .len = @intCast(api.getShape(x)[0]),
                    .state = &self.req.gdp[gi.*],
                    .capture = if (captures) &self.req.caps[gi.*] else null,
                }};
                gi.* += 1;
                const y = try o.own(try gdp.mix(self.gdp_geom, g.w, qkv, decay, beta, gate, &segs));
                break :blk try moe.linear(&o, y, g.o);
            },
            .dsa => |a| blk: {
                const att = try attendDsa(&o, a, x, c.dsa.norm_eps, &self.req.dsa[di.*], b.spec.sharing, sel);
                di.* += 1;
                break :blk att;
            },
        };
        const mid = try o.own(try wide.write(streams, upd, null, b.attn.write, b.attn.retain));
        switch (b.ffn) {
            .none => return Ops.share(mid),
            .dense => |d| {
                const fin = try o.own(try wide.read(mid, b.ffn_conn.read, b.ffn_norm, eps));
                const f = try moe.dense(&o, fin, d, c.clamp_scale);
                return wide.write(mid, f, null, b.ffn_conn.write, b.ffn_conn.retain);
            },
            .moe => |m| {
                const fin = try o.own(try wide.read(mid, b.ffn_conn.read, b.ffn_norm, eps));
                const out = try moe.forward(&o, self.moe_geom, m.m, fin, shortcut);
                if (self.expert_tap) |t| try t.f(t.ctx, (@intFromPtr(b) - @intFromPtr(self.blocks.ptr)) / @sizeOf(Block), out.latent, out.picks);
                return wide.write(mid, out.routed, out.shared, b.ffn_conn.write, b.ffn_conn.retain);
            },
        }
    }
};

/// A DSA mixer's output projection `[T, H]` bf16 for its normed input `x [T, H]`: Q/K/V, on a `full` layer the
/// lightning indexer's inputs, the cached sparse (or dense) MQA over `cache`, then `o_proj`. The MTP head's layer runs
/// the same.
pub fn attendDsa(o: *Ops, a: DsaMixer, x: Arr, index_eps: f32, cache: *dsa.Cache, sharing: dsa.Sharing, sel: *dsa.Selection) !Arr {
    const q = try moe.linear(o, x, a.q);
    const k = try moe.linear(o, x, a.k);
    const v = try moe.linear(o, x, a.v);
    var iq: Arr = api.none;
    var ik: Arr = api.none;
    var iw: Arr = api.none;
    if (sharing == .full) {
        iq = try moe.linear(o, try o.own(try norm.layerNorm(x, a.iq_norm_w, a.iq_norm_b, index_eps)), a.wq_b);
        ik = try o.own(try norm.layerNorm(try moe.linear(o, x, a.wk), a.k_norm_w, a.k_norm_b, index_eps));
        iw = try moe.linear(o, x, a.weights_proj);
    }
    const att = try o.own(try dsa.attend(q, k, v, iq, ik, iw, cache, sharing, sel));
    return moe.linear(o, att, a.o);
}

fn nthMixer(c: *const Config, m: nemochonk_config.Mixer, n: usize) usize {
    var seen: usize = 0;
    for (c.blocks[0..c.num_hidden_layers], 0..) |s, b| if (s.mixer == m) {
        if (seen == n) return b;
        seen += 1;
    };
    unreachable;
}

pub fn need(w: *const model_weights.Weights, name: []const u8) !Arr {
    return w.get(name) orelse {
        @import("../log.zig").err("nemochonk: the checkpoint lacks {s}\n", .{name});
        return error.NemochonkTensorMissing;
    };
}

fn needAt(w: *const model_weights.Weights, b: usize, leaf: []const u8) !Arr {
    var buf: [160]u8 = undefined;
    return need(w, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ b, leaf }));
}

fn lin(w: *const model_weights.Weights, b: usize, leaf: []const u8) !Lin {
    var buf: [160]u8 = undefined;
    return linOf(w, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ b, leaf }));
}

/// The projection `name` (`<stem>.weight`): MXFP8 codes with their `<stem>.scales` exponents when stored U8 (an
/// FP8-grid weight of a raw checkpoint or a pack), else BF16.
pub fn linOf(w: *const model_weights.Weights, name: []const u8) !Lin {
    const wt = try need(w, name);
    if (api.dtype(wt) != .uint8) return Lin.dense(wt);
    var buf: [192]u8 = undefined;
    return Lin.mxfp8(wt, try need(w, try std.fmt.bufPrint(&buf, "{s}scales", .{name[0 .. name.len - "weight".len]})));
}

fn connOf(w: *const model_weights.Weights, b: usize, comptime pre: []const u8) !Conn {
    return .{
        .read = try needAt(w, b, pre ++ ".read_weight"),
        .write = try needAt(w, b, pre ++ ".write_weight"),
        .retain = try needAt(w, b, pre ++ ".retain_weight"),
    };
}

/// A DSA mixer's weights under `pre` (`model.layers.<b>.` or `mtp.layer.`), the indexer's when `indexed`.
pub fn dsaMixerOf(w: *const model_weights.Weights, comptime pre_fmt: []const u8, pre_args: anytype, indexed: bool) !DsaMixer {
    const P = struct {
        fn get(ww: *const model_weights.Weights, comptime leaf: []const u8, args: anytype) !Arr {
            var buf: [160]u8 = undefined;
            return need(ww, try std.fmt.bufPrint(&buf, pre_fmt ++ leaf, args));
        }
        fn lin(ww: *const model_weights.Weights, comptime leaf: []const u8, args: anytype) !Lin {
            var buf: [160]u8 = undefined;
            return linOf(ww, try std.fmt.bufPrint(&buf, pre_fmt ++ leaf, args));
        }
    };
    return .{
        .q = try P.lin(w, "self_attn.q_proj.weight", pre_args),
        .k = try P.lin(w, "self_attn.k_proj.weight", pre_args),
        .v = try P.lin(w, "self_attn.v_proj.weight", pre_args),
        .o = try P.lin(w, "self_attn.o_proj.weight", pre_args),
        .iq_norm_w = if (indexed) try P.get(w, "self_attn.indexer.q_input_norm.weight", pre_args) else api.none,
        .iq_norm_b = if (indexed) try P.get(w, "self_attn.indexer.q_input_norm.bias", pre_args) else api.none,
        .wq_b = if (indexed) try P.lin(w, "self_attn.indexer.wq_b.weight", pre_args) else .{},
        .wk = if (indexed) try P.lin(w, "self_attn.indexer.wk.weight", pre_args) else .{},
        .k_norm_w = if (indexed) try P.get(w, "self_attn.indexer.k_norm.weight", pre_args) else api.none,
        .k_norm_b = if (indexed) try P.get(w, "self_attn.indexer.k_norm.bias", pre_args) else api.none,
        .weights_proj = if (indexed) try P.lin(w, "self_attn.indexer.weights_proj.weight", pre_args) else .{},
    };
}

/// A latent MoE's weights under `pre`: STQ routed banks when the pack's experts are STQ (`dec`), else native MXFP4.
pub fn moeOf(w: *const model_weights.Weights, comptime pre_fmt: []const u8, pre_args: anytype, dec: ?@import("sushi_exl3").format.Decode) !moe.Moe {
    const stq = try @import("nemochonk_stq.zig").bankOf(w, pre_fmt, pre_args, dec);
    const P = struct {
        fn get(ww: *const model_weights.Weights, comptime leaf: []const u8, args: anytype) !Arr {
            var buf: [160]u8 = undefined;
            return need(ww, try std.fmt.bufPrint(&buf, pre_fmt ++ leaf, args));
        }
        fn lin(ww: *const model_weights.Weights, comptime leaf: []const u8, args: anytype) !Lin {
            var buf: [160]u8 = undefined;
            return linOf(ww, try std.fmt.bufPrint(&buf, pre_fmt ++ leaf, args));
        }
    };
    return .{
        .gate = try P.get(w, "mlp.gate.weight", pre_args),
        .bias = try P.get(w, "mlp.router_biases", pre_args),
        .down = try P.lin(w, "mlp.routed_expert_down_proj.weight", pre_args),
        .up = try P.lin(w, "mlp.routed_expert_up_proj.weight", pre_args),
        .latent_norm = try P.get(w, "mlp.routed_expert_norm.weight", pre_args),
        .shared = .{
            .w1 = try P.lin(w, "mlp.shared_experts.w1.weight", pre_args),
            .w2 = try P.lin(w, "mlp.shared_experts.w2.weight", pre_args),
        },
        .bank = if (stq != null) null else .{
            .w1 = try P.get(w, "mlp.switch_mlp.gate_proj.weight", pre_args),
            .s1 = try P.get(w, "mlp.switch_mlp.gate_proj.scales", pre_args),
            .w2 = try P.get(w, "mlp.switch_mlp.down_proj.weight", pre_args),
            .s2 = try P.get(w, "mlp.switch_mlp.down_proj.scales", pre_args),
        },
        .stq = stq,
    };
}

fn blockOf(w: *const model_weights.Weights, c: *const Config, b: usize) !Block {
    const spec = c.blocks[b];
    var out: Block = .{
        .spec = spec,
        .in_norm = try needAt(w, b, "input_layernorm.weight"),
        .attn = try connOf(w, b, "attn_conn"),
        .mixer = switch (spec.mixer) {
            .gdp => .{ .gdp = .{
                .qkv = try lin(w, b, "linear_attn.qkv_proj.weight"),
                .gate = try lin(w, b, "linear_attn.o_gate.weight"),
                .decay = try lin(w, b, "linear_attn.decay_proj.weight"),
                .beta = try lin(w, b, "linear_attn.beta_proj.weight"),
                .o = try lin(w, b, "linear_attn.o_proj.weight"),
                .w = .{
                    .conv_w = try needAt(w, b, "linear_attn.conv1d.weight"),
                    .a_log = try needAt(w, b, "linear_attn.A_log"),
                    .dt_bias = try needAt(w, b, "linear_attn.dt_bias"),
                    .o_norm = try needAt(w, b, "linear_attn.o_norm"),
                },
            } },
            .dsa => .{ .dsa = try dsaMixerOf(w, "model.layers.{d}.", .{b}, spec.sharing == .full) },
        },
    };
    if (spec.ffn == .none) return out;
    out.ffn_norm = try needAt(w, b, "post_attention_layernorm.weight");
    out.ffn_conn = try connOf(w, b, "ffn_conn");
    out.ffn = switch (spec.ffn) {
        .none => unreachable,
        .dense => .{ .dense = .{ .w1 = try lin(w, b, "mlp.w1.weight"), .w2 = try lin(w, b, "mlp.w2.weight") } },
        .moe => .{ .moe = .{
            .shortcut_norm = try needAt(w, b, "shortcut_pre_norm.weight"),
            .shortcut_read = try needAt(w, b, "shortcut_read_weight"),
            .m = try moeOf(w, "model.layers.{d}.", .{b}, c.expert_dec),
        } },
    };
    return out;
}

