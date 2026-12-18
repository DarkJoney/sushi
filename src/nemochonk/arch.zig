//! NemoChonk (Mistral 5 Nano, `nemochonk`) public arch face (`arch/registry.zig`).
const std = @import("std");
const trunk = @import("../trunk.zig");
const traits = @import("../arch/traits.zig");
const arch_config = @import("../arch/config.zig");
const config_file = @import("nemochonk_config.zig");
const nemochonk_model = @import("nemochonk_model.zig");
const nemochonk_mtp = @import("nemochonk_mtp.zig");
const nemochonk_plan = @import("nemochonk_plan.zig");
const sample_plan = @import("nemochonk_sample_plan.zig");
const arch_host = @import("../arch/host.zig");
const api = @import("../tensor/api.zig");
const Trunk = trunk.Trunk;

pub const chat = @import("nemochonk_chat.zig");
pub const model_types = chat.model_types;
pub const Config = @import("../model.zig").ModelConfig;
pub const Model = *Trunk;
pub const nemochonk_config = config_file;
pub const nemochonk_census = @import("nemochonk_census.zig");

pub const packs = struct { // slot:packs
    pub const product = "NemoChonk";
    pub const published: bool = false;
    pub const aliases = [_]arch_config.Alias{};
};

pub const flags = @import("nemochonk_flags.zig");
pub const sched = struct {
    pub fn coolerRows(config: *const Config) @import("../arch/sched.zig").CoolerRows {
        _ = config;
        return .{ .rows = 1, .why = "NemoChonk forwards one request at a time" };
    }

    /// A lookup restores into the load's model state (`nemochonk_prefix`).
    pub fn restoreTarget(slot: anytype, xfm: *Trunk) ?@import("../arch/sched.zig").RestoreTarget {
        _ = slot;
        const st = &xfm.arch_state.nemochonk;
        if (st.model == null) return null;
        return .{ .rec = @import("../arch/prefix.zig").recurrent("nemochonk", st), .log_tag = "[nemochonk-prefix]" };
    }
};
pub const bill = @import("nemochonk_bill.zig");

pub fn kvBytesPerToken(config: *const Config) ?u64 {
    const c = config.nemochonk orelse return null;
    return bill.kvBytesPerToken(&c);
}
pub const prefix = @import("nemochonk_prefix.zig");
/// The forward context's arch slot: the widest verify the MTP rounds run, the pending token and the head's chain
/// (`mtp.depth` of one physical module, at most 3), so the engine's depth range and warm verify cap stop there.
pub const Ctx = struct {
    pub fn verifyRowsMax(config: *const Config) usize {
        const c = config.nemochonk orelse return nemochonk_mtp.max_rows;
        return 1 + @as(usize, if (c.mtpDepth() > 0) c.mtpDepth() else config_file.max_mtp_depth);
    }
};

pub const State = struct {
    model: ?*nemochonk_model.Model = null,
    weights: ?*trunk.Weights = null,
    /// The MTP head when the load drafts with it (`drafterOn`).
    drafter: ?*nemochonk_mtp.Drafter = null,

    /// Whether a served request may draft: the MTP head is loaded and a verify cuts the model back to its kept rows
    /// (`nemochonk_drafter.Hooks.finish`).
    pub fn specRollsBack(self: *const State) bool {
        return self.model != null and self.drafter != null;
    }

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        _ = allocator;
        if (self.drafter) |d| d.deinit();
        if (self.model) |m| m.deinit();
        self.* = .{};
    }
};
pub const media = @import("nemochonk_media.zig");

pub const config_types = chat.config_types;
pub const discovery_types = config_types;
pub const samplingDefaults = config_file.samplingDefaults;

pub const load = @import("nemochonk_load.zig");
pub const kld = @import("nemochonk_kld.zig");
/// Whether this load keeps the MTP head: MTP resolved on for a checkpoint that ships it.
pub const drafterOn = load.drafterOn;
pub const drafter = nemochonk_mtp;
pub const spec_rounds = @import("nemochonk_drafter.zig");
pub const configFromParams = config_file.canonicalFromParams;

pub const config_facts: arch_config.Facts = .{
    .interleave_chunk = config_file.interleave_chunk,
    .prefill_start_width = config_file.prefill_start,
    .static_chunk_max = config_file.widest_chunk,
    .static_chunk_default = config_file.default_chunk,
    .thinks_by_default = true,
    .renders_own_chat_template = true,
    .state_beside_kv = true,
};

pub const OwnConfig = config_file.Config;
pub const serveDefaults = config_file.Config.serveDefaults;

pub fn parseConfig(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    _ = cfg_obj;
    try config_file.parseFamily(config, root);
}

pub fn releaseOwn() !OwnConfig {
    return config_file.parseText(chat.fixtures.config);
}

/// Every NemoChonk load runs on Sushi Cooler.
pub const cooler: arch_config.Cooler = .{ .opt_out = null };
pub const cooler_contract = @import("nemochonk_contract.zig");
pub const ubench = @import("ubench.zig");

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: api.Stream) !Trunk {
    _ = io;
    const own = config.nemochonk orelse return error.NemochonkConfigMissing;
    const model_stream = @import("../cooler_side.zig").stream(&config) orelse s;
    var shell = try arch_host.initHost(allocator, config, model_stream);
    errdefer arch_host.deinitHost(&shell);
    const st = &shell.arch_state.nemochonk;
    errdefer st.deinit(allocator);
    st.weights = weights;
    st.model = try nemochonk_model.Model.init(allocator, own, weights, model_stream);
    if (drafterOn(&config)) {
        st.drafter = try nemochonk_mtp.Drafter.init(allocator, &own, weights);
        st.model.?.keep_hidden = true;
    }
    arch_host.finishCoolerBoot(&config);
    return shell;
}

pub fn deinit(xfm: Model) void {
    xfm.arch_state.nemochonk.deinit(xfm.allocator);
    arch_host.deinitHost(xfm);
}

pub fn resetCache(xfm: Model) !void {
    if (xfm.arch_state.nemochonk.model) |m| m.reset();
    if (xfm.arch_state.nemochonk.drafter) |d| d.reset();
    return arch_host.resetHost(xfm);
}

/// What a load's pipeline manifest is keyed by: the facts that decide which kernels its forwards compile (the trunk,
/// GDP, DSA, MoE and vision geometry, the block pattern, the cache precisions, the expert layout and the MTP head).
pub fn coolerPipelineScope(config: *const Config) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const c = config.nemochonk orelse return @splat('0');
    const v: config_file.Vision = c.vision orelse .{ .hidden_size = 0, .num_hidden_layers = 0, .num_attention_heads = 1, .intermediate_size = 0, .patch_size = 0 };
    var d: manifest.Digest = .{};
    d.add("model type", config.model_type);
    for ([_]struct { []const u8, u64 }{
        .{ "layers", c.num_hidden_layers },                      .{ "dim", c.hidden_size },
        .{ "vocab", c.vocab_size },                              .{ "dense inter", c.intermediate_size },
        .{ "heads", c.num_attention_heads },                     .{ "kv heads", c.num_key_value_heads },
        .{ "head dim", c.head_dim },                             .{ "residuals", c.num_residuals },
        .{ "residual f32", @intFromBool(c.residual_in_fp32) },   .{ "unembed f32", @intFromBool(c.unemb_fp32) },
        .{ "rms eps", @as(u32, @bitCast(c.rms_norm_eps)) },      .{ "max forget", @as(u32, @bitCast(c.max_forget)) },
        .{ "clamp", @as(u32, @bitCast(c.clamp_scale)) },         .{ "gdp qk heads", c.gdp.n_qk_heads },
        .{ "gdp v heads", c.gdp.n_v_heads },                     .{ "gdp dk", c.gdp.qk_head_dim },
        .{ "gdp dv", c.gdp.v_head_dim },                         .{ "gdp conv", c.gdp.conv_kernel_size },
        .{ "gdp householder", c.gdp.num_householder },           .{ "gdp bound", if (c.gdp.decay_lower_bound) |b| @as(u64, @as(u32, @bitCast(b))) | 1 << 32 else 0 },
        .{ "dsa topk", c.dsa.topk },                             .{ "dsa heads", c.dsa.n_heads },
        .{ "dsa dim", c.dsa.head_dim },                          .{ "dsa fp8 index", @intFromBool(c.dsa.fp8_indexer) },
        .{ "dsa fp8 kv", @intFromBool(c.dsa.fp8_kv_cache) },     .{ "experts", c.moe.num_experts },
        .{ "top k", c.moe.top_k },                               .{ "expert hidden", c.moe.expert_hidden },
        .{ "latent", c.moe.latent },                             .{ "shared experts", c.moe.num_shared },
        .{ "routed scale", @as(u32, @bitCast(c.moe.routed_scale)) }, .{ "normalized", @intFromBool(c.moe.normalized) },
        .{ "bias space", @backingInt(c.moe.bias_space) },        .{ "stq experts", @intFromBool(c.expert_dec != null) },
        .{ "mtp", @intFromBool(drafterOn(config)) },             .{ "mtp depth", if (drafterOn(config)) c.mtpDepth() else 0 },
        .{ "mtp fp8 index", @intFromBool(c.mtp.dsa.fp8_indexer) }, .{ "mtp fp8 kv", @intFromBool(c.mtp.dsa.fp8_kv_cache) },
        .{ "vision layers", v.num_hidden_layers },               .{ "vision width", v.hidden_size },
        .{ "vision heads", v.num_attention_heads },              .{ "vision inter", v.intermediate_size },
        .{ "vision patch", v.patch_size },                       .{ "expert layout", @backingInt(config.expert_layout) },
        .{ "tile order", @backingInt(config.expert_tile_order) }, .{ "streamed", @intFromBool(config.expert_streaming) },
        .{ "expert resident", @intFromBool(config.expert_resident) }, .{ "start width", config.prefillStartWidth() },
    }) |f| d.addInt(f[0], f[1]);
    for (c.blocks[0..c.num_hidden_layers]) |b| {
        d.addInt("mixer", @backingInt(b.mixer));
        d.addInt("ffn", @backingInt(b.ffn));
        d.addInt("sharing", @backingInt(b.sharing));
    }
    cooler_pipelines.addQuantConfigDigest(&d, config);
    cooler_pipelines.addRecipeEnv(&d);
    return d.hex();
}

/// What the arch warm's kernels follow beside the scope: the KV width (FP8 or BF16 rows), the tower, the expert
/// residency and the MTP head.
pub fn archWarmMarker(scope: [16]u8, config: *const Config, engine: ?*const @import("../expert_stream.zig").Engine, kv: @import("../kv_quant.zig").KVQuantConfig) [16]u8 {
    const manifest = @import("../pipeline_manifest.zig");
    var d: manifest.Digest = .{};
    @import("../arch/cooler_pipelines.zig").addCommonWarmScope(&d, "scope", scope, 1, kv, engine, config);
    d.addInt("mtp", @intFromBool(drafterOn(config)));
    return d.hex();
}

pub fn warmup(xfm: Model) !void {
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const kv = @import("../billing/policy.zig").configuredKvQuantFor(&xfm.config);
    const marker: ?[16]u8 = if (cooler_pipelines.settledScope()) |scope| archWarmMarker(scope, &xfm.config, xfm.expert_stream, kv) else null;
    if (cooler_pipelines.takeWarmMarker(marker, "[warm] nemochonk arch warmup skipped: the manifest holds its row pipelines\n")) return;
    const m = xfm.arch_state.nemochonk.model orelse return;
    {
        const scope = api.enter(m.s);
        defer scope.end();
        try m.warmRows();
    }
    cooler_pipelines.recordWarmMarker("nemochonk arch warm", marker);
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: api.Arr) !api.Arr {
    const m = xfm.arch_state.nemochonk.model orelse return error.NemochonkModelMissing;
    const head = xfm.arch_state.nemochonk.drafter;
    if (ctx.cache.step == 0) {
        m.reset();
        if (head) |d| d.reset();
    }
    if (m.req.pos != ctx.cache.step) return error.NemochonkCachePositionMismatch;
    const shape = api.getShape(ids);
    if (shape.len != 2 or shape[0] != 1) return error.InvalidNemochonkInput;
    const n: usize = @intCast(shape[1]);
    // A planned load's ids come in its ids block (`forwardIds`), already the u32 the host reads.
    const flat = if (api.dtype(ids) == .uint32) try api.retain(ids) else try api.astype(ids, .uint32);
    defer api.free(flat);
    try api.eval(flat);
    const host = (try api.data(u32, flat))[0..n];
    const scope = api.enter(m.s);
    defer scope.end();
    if (m.plans != null) {
        const reach: u32 = @intCast(@max(ctx.cache.end_tokens, m.req.pos + n));
        try m.prepareRequest(reach);
        if (head) |d| try d.prepareRequest(reach);
    }
    const image: ?media.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const out = try nemochonk_plan.runStep(m, head, host, image, if (ctx.skip_lm_head) .hidden_last else .last);
    ctx.cache.step = m.req.pos;
    if (image != null) if (m.config.vision) |v| {
        ctx.vision_splice_offset += std.mem.count(u32, host, &.{v.image_token_id});
    };
    if (ctx.skip_lm_head) return out;
    defer api.free(out);
    return api.reshape(out, &.{ 1, 1, api.getShape(out)[1] });
}

pub fn lmHeadForDraft(xfm: Model, x: api.Arr) !api.Arr {
    _ = .{ xfm, x };
    return error.DraftHeadUnsupported;
}

// ── The static bill (D97, `nemochonk_plan`) ──────────────────────────────────────────────────────────────────────

/// The load's plans, recorded before its warm: its blocks made, every narrow unit probed dry, its samples' arena.
pub fn planRecord(xfm: Model, tower: ?*@import("../arch/media.zig").Tower) !void {
    _ = tower;
    const st = &xfm.arch_state.nemochonk;
    const m = st.model orelse return error.NemochonkModelMissing;
    if (m.plans != null or m.recorded != null) return;
    const scope = api.enter(m.s);
    defer scope.end();
    try m.makeFixed();
    if (st.drafter) |d| try d.makeFixed(m);
    const reach = @import("../billing/ledger_plan.zig").recordReach(&xfm.config);
    const kv = @import("../billing/policy.zig").configuredKvQuantFor(&xfm.config);
    const p = try nemochonk_plan.record(m, st.drafter, xfm.allocator, reach, kv);
    errdefer p.destroy(xfm.allocator);
    try sample_plan.record(m, p, .{ .suppress = xfm.suppress_mask });
    m.recorded = p;
}

/// The arena the plans hold with prefill chunks of `chunk` rows.
pub fn planArena(xfm: Model, chunk: u32) !?u64 {
    const m = xfm.arch_state.nemochonk.model orelse return null;
    const p = m.recorded orelse m.plans orelse return null;
    const scope = api.enter(m.s);
    defer scope.end();
    return p.billedArenaBytesWith(try nemochonk_plan.regionAt(m, p, @min(chunk, p.reach)));
}

/// The load's arena, made at its widest prefill chunk.
pub fn planBuild(xfm: Model) !void {
    const m = xfm.arch_state.nemochonk.model orelse return error.NemochonkModelMissing;
    if (m.plans != null) return;
    try planRecord(xfm, null);
    const p = m.recorded.?;
    const scope = api.enter(m.s);
    defer scope.end();
    try nemochonk_plan.makeArena(m, p, @min(@import("../prefill_plan.zig").widestPrefillWidth(&xfm.config), p.reach));
    m.recorded = null;
    m.plans = p;
}

pub fn sampleBegin(xfm: Model, mix: @import("../sampler.zig").Mix) !bool {
    const m = xfm.arch_state.nemochonk.model orelse return false;
    return sample_plan.begin(m, mix);
}

pub fn sampleToken(xfm: Model, lazy: api.Arr) !api.Arr {
    return sample_plan.token(xfm.arch_state.nemochonk.model.?, lazy);
}

pub fn sampleForced(xfm: Model, id: u32) !?api.Arr {
    const m = xfm.arch_state.nemochonk.model orelse return null;
    return sample_plan.forced(m, id);
}

pub fn sampleEnd(xfm: Model) !void {
    return sample_plan.end(xfm.arch_state.nemochonk.model.?);
}

pub fn sampleFail(xfm: Model) void {
    sample_plan.fail(xfm.arch_state.nemochonk.model.?);
}

/// A planned load's ids, written into its ids block.
pub fn forwardIds(xfm: Model, ids: []const i32) !?api.Arr {
    const m = xfm.arch_state.nemochonk.model orelse return null;
    if (m.plans == null) return null;
    return try m.idsInput(ids);
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    _ = xfm;
    return true;
}

pub fn expertStream(config: *const Config) arch_config.ExpertStreamTraits {
    _ = config;
    return .{};
}

pub const billing_traits: traits.BillingTraits = traits.make(traits.BillingTraits, .{
    .load_ships_head = load.shipsHead,
    .cooler_pipeline_scope = coolerPipelineScope,
    .ledger_terms = bill.ledgerTerms,
    .checkpoints_required = prefix.checkpointsRequired,
});
pub const kernel_traits: traits.KernelTraits = .{};
pub const runtime_traits: traits.RuntimeTraits = traits.make(traits.RuntimeTraits, .{
    .init = init,
    .deinit = deinit,
    .reset_cache = resetCache,
    .warmup = warmup,
    .forward = forward,
    .lm_head_for_draft = lmHeadForDraft,
    .owns_module_decode_state = ownsModuleDecodeState,
    .load_weights = load.weights,
    .load_resident_bytes = load.residentLoadBytes,
    .plan_record = planRecord,
    .plan_arena = planArena,
    .plan_build = planBuild,
    .sample_begin = sampleBegin,
    .sample_token = sampleToken,
    .sample_forced = sampleForced,
    .sample_end = sampleEnd,
    .sample_fail = sampleFail,
    .forward_ids = forwardIds,
    // Every forward emits f32 logits (`nemochonk_head`).
    .warm_logits_dtypes = &[_]api.Dtype{.float32},
});
pub const PrefixTypes = traits.PrefixTraits(prefix.State, void, void);
pub const prefix_traits: PrefixTypes = traits.make(PrefixTypes, .{
    .restore_point_model = prefix.restorePointModel,
    .capture_checkpoint = prefix.captureCheckpoint,
    .checkpoint_max = prefix.checkpointMax,
    .disk_checkpoint_cap = prefix.disk_checkpoint_cap,
    .set_disk_grown_spec = prefix.setDiskGrownSpec,
    .disk_layout_key = prefix.diskLayoutKey,
    .reset = prefix.reset,
    .state_digest = prefix.stateDigest,
    .restore_entry = prefix.restoreEntry,
    .restore_disk = prefix.restoreDisk,
});
pub const SpecTypes = traits.SpecTraits(drafter.Head, void);
pub const spec_traits: SpecTypes = traits.make(SpecTypes, .{
    .kinds = &drafter.kinds,
    .head_kind = drafter.head_kind,
    .uses_drafter_rounds = drafter.uses_drafter_rounds,
    .head_of = drafter.headOf,
    .drafter_diag = drafter.drafterDiag,
    .stage_block = drafter.stageBlock,
    .solo_cost_priors = drafter.soloCostPriors,
});
pub const spec_round_traits: traits.SpecRoundTraits = traits.make(traits.SpecRoundTraits, .{
    .next_drafter_round = spec_rounds.nextDrafterRound,
    .drafter_resume_after_forced = spec_rounds.drafterResumeAfterForced,
});
