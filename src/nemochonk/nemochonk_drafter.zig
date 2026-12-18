//! NemoChonk's MTP rounds (`arch.zig` `spec_rounds`, `drafter_round.Rounds(Hooks)`): the head (`nemochonk_mtp`) drafts
//! up to its depth after the pending token, the trunk verifies `[t1, drafts]` in one forward that captures every GDP
//! layer's rollback data, and `finish` keeps the first `accepted + 1` rows without running any again: each GDP layer
//! takes its conv tail and state after the last kept row from the capture, each DSA cache forgets the rest
//! (`Model.keepRows`). The head then drops its draft rows and holds the kept tokens' target hiddens for its next step.
//! Greedy and sampled acceptance are the shared rounds'; a draft is the head's argmax.
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const sampler = @import("../sampler.zig");
const spec_types = @import("../spec_types.zig");
const drafter_round = @import("../drafter_round.zig");
const round_meter = @import("../round_meter.zig");
const trunk_mod = @import("../trunk.zig");
const mtp = @import("nemochonk_mtp.zig");
const nemochonk_model = @import("nemochonk_model.zig");
const nemochonk_plan = @import("nemochonk_plan.zig");
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;

const Parts = struct { m: *nemochonk_model.Model, d: *mtp.Drafter };

fn parts(xfm: *Trunk) !Parts {
    const st = &xfm.arch_state.nemochonk;
    return .{ .m = st.model orelse return error.NemochonkModelMissing, .d = st.drafter orelse return error.NemochonkMtpMissing };
}

pub const Hooks = struct {
    pub const Draft = mtp.Draft;
    pub const row_grammar = @import("../text/row_grammar.zig");
    pub const max_verify_rows: u8 = mtp.max_rows;
    pub const diag_env = mtp.diag_env;
    pub const copy_narrow: usize = mtp.max_rows - 1;

    pub fn draft(xfm: *Trunk, ctx: *ForwardCtx, t1: u32) !Draft {
        return draftMeasured(xfm, ctx, t1, null, null);
    }

    /// Drafts up to `limit` (`--mtp-max-depth`, the budget, a forced width) and the head's depth.
    pub fn draftMeasured(xfm: *Trunk, ctx: *ForwardCtx, t1: u32, limit: ?u32, meter: ?*round_meter.RoundMeter) !Draft {
        _ = meter;
        const p = try parts(xfm);
        if (p.m.req.pos != ctx.cache.step) return error.NemochonkCachePositionMismatch;
        const scope = api.enter(p.m.s);
        defer scope.end();
        if (p.m.plans != null) try p.d.prepareRequest(p.m.req.pos + 1);
        return nemochonk_plan.runDraft(p.m, p.d, t1, if (limit) |l| l else p.d.depth);
    }

    /// The trunk's f32 logits `[1, rows, vocab]` over `ids`, its rollback data captured until `finish`.
    pub fn verify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !mlx.mlx_array {
        const p = try parts(xfm);
        if (p.m.req.pos != ctx.cache.step) return error.NemochonkCachePositionMismatch;
        if (ids.len == 0 or ids.len > mtp.max_rows) return error.SpecDecodeUnsupported;
        if (p.d.verify != null) return error.NemochonkVerifyOpen;
        const scope = api.enter(p.m.s);
        defer scope.end();
        var v: mtp.Verify = .{ .pos0 = p.m.req.pos, .n = ids.len };
        @memcpy(v.ids[0..ids.len], ids);
        if (p.m.plans != null) {
            const reach: u32 = @intCast(@max(ctx.cache.end_tokens, p.m.req.pos + ids.len));
            try p.m.prepareRequest(reach);
            try p.d.prepareRequest(reach);
        }
        const logits = try nemochonk_plan.runVerify(p.m, ids);
        defer api.free(logits);
        const out = try api.reshape(logits, &.{ 1, @intCast(ids.len), api.getShape(logits)[1] });
        p.d.verify = v;
        ctx.cache.step = p.m.req.pos;
        return out;
    }

    /// Keeps the verify's first `accepted + 1` rows and hands their target hiddens to the head.
    pub fn finish(xfm: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
        const p = try parts(xfm);
        const v = p.d.verify orelse return error.NemochonkVerifyNotOpen;
        const keep = 1 + accepted;
        if (keep > v.n) return error.SpecDecodeUnsupported;
        const scope = api.enter(p.m.s);
        defer scope.end();
        p.d.verify = null;
        try nemochonk_plan.runFinish(p.m, p.d, v.pos0, v.ids[0..keep]);
        ctx.cache.step = p.m.req.pos;
    }

    /// A round that failed before `finish`: the request starts over.
    pub fn abort(xfm: *Trunk, ctx: *ForwardCtx) void {
        const st = &xfm.arch_state.nemochonk;
        if (st.drafter) |d| d.reset();
        if (st.model) |m| m.reset();
        ctx.cache.step = 0;
    }

    /// Whether a verify row is its one-row decode's bytes: every product of up to four rows runs row by row
    /// (`moe.mmByRow`) and the GDP, DSA, norm and wide kernels compute each row alone.
    pub fn widthExact(xfm: *Trunk) bool {
        const m = xfm.arch_state.nemochonk.model orelse return false;
        return api.isStream(m.s) and api.streamIsGpu(m.s);
    }

    pub fn verdictStream(_: *Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
        return s;
    }

    pub fn sampledDraws(sampling: sampler.SamplingParams, logits: mlx.mlx_array, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        const host = mlx.engine.enter(s);
        defer host.end();
        if (rows == 0 or rows > mtp.max_rows or !host.own) return error.SpecDecodeUnsupported;
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        if (sampling.suppress_mask) |mk| try sampler.applySuppressMask(&masked, logits, mk, s);
        const rows2d = try spec_types.verifyRows2d(if (sampling.suppress_mask != null) masked else logits, @intCast(rows - 1), s);
        defer _ = mlx.mlx_array_free(rows2d);
        return sampler.engineDraws(rows2d, sampling, s);
    }

    pub fn vocab(xfm: *Trunk) usize {
        return if (xfm.arch_state.nemochonk.model) |m| m.config.vocab_size else 0;
    }

    pub fn stageBlock(xfm: *const Trunk) u32 {
        return mtp.stageBlock(xfm);
    }

    /// No copy rounds: the verify is never wider than the head's chain.
    pub fn copyArm(_: *Trunk) ?drafter_round.CopyArm {
        return null;
    }
};

pub const rounds = drafter_round.Rounds(Hooks);
pub const nextDrafterRound = rounds.nextDrafterRound;
pub const drafterResumeAfterForced = rounds.drafterResumeAfterForced;
