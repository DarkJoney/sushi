//! NemoChonk tensor census: the one raw-to-canonical name mapper and role classifier the loader, encoder, fixture
//! inventory and resident-byte bills share. Strictly MLX-free. A raw consolidated name (`layers.<sublayer>.*`,
//! `mtp_layers.0.*`) maps to its canonical block name (`model.layers.<block>.*`, `mtp.layer.*`) and the transform its
//! value takes on the way; a canonical name maps to itself.
const std = @import("std");
const cfg_mod = @import("nemochonk_config.zig");
const Config = cfg_mod.Config;

pub const Role = enum {
    embed,
    head,
    final_norm,
    head_read,
    /// RMSNorm weights (attention/ffn/shortcut pre-norms, GDP `o_norm`, latent norm, MTP norms).
    norm,
    /// A wide-residual read/write/retain weight.
    wide,
    gdp_proj,
    gdp_conv,
    gdp_param,
    dsa_proj,
    indexer_proj,
    indexer_norm,
    dense_ffn,
    router,
    router_bias,
    latent_proj,
    shared_ffn,
    expert,
    mtp_linear,
    vision,
    /// A BF16 weight's FP8 grid (`.qscale_weight`): consumed by snapping, never stored.
    qscale,
};

/// What a raw value becomes on the way to its canonical tensor.
pub const Transform = enum {
    none,
    /// `sigmoid(logit)` in f32: a read weight.
    sigmoid,
    /// `2 * sigmoid(logit)` in f32: a write weight.
    write_gate,
    /// `1 - max_forget * sigmoid(-logit)` in f32: a retain weight.
    retain,
    /// Head-major `[H,R,...]` rows reordered update-major `[R,H,...]`.
    gdp_updates,
    /// Widened to f32 (`A_log`, `dt_bias`, router bias).
    f32,
};

/// Which slice of the canonical conv a raw `q|k|v_conv1d` fills.
pub const ConvPart = enum { q, k, v };

pub const Entry = struct {
    role: Role,
    transform: Transform = .none,
    /// Canonical block (null: not a trunk block tensor).
    block: ?u16 = null,
    /// Routed expert index of an individual raw expert tensor.
    expert: ?u16 = null,
    mtp: bool = false,
    conv: ?ConvPart = null,
    /// The canonical name, a slice of the caller's buffer.
    name: []const u8,
};

pub const Error = error{ NemochonkTensorUnknown, NoSpaceLeft };

fn conn(rest: []const u8) ?struct { []const u8, Transform } {
    const table = [_]struct { []const u8, []const u8, Transform }{
        .{ "attention_connection.reader.read_logit", "attn_conn.read_weight", .sigmoid },
        .{ "attention_connection.writer.write_logit", "attn_conn.write_weight", .write_gate },
        .{ "attention_connection.writer.discount.retention_logit", "attn_conn.retain_weight", .retain },
        .{ "ffn_connection.reader.read_logit", "ffn_conn.read_weight", .sigmoid },
        .{ "ffn_connection.writer.write_logit", "ffn_conn.write_weight", .write_gate },
        .{ "ffn_connection.writer.discount.retention_logit", "ffn_conn.retain_weight", .retain },
        .{ "shortcut_moe_reader.read_logit", "shortcut_read_weight", .sigmoid },
    };
    for (table) |t| if (std.mem.eql(u8, rest, t[0])) return .{ t[1], t[2] };
    return null;
}

/// The canonical leaf of a raw per-layer rest (`attention.wq.weight`, ...) and its role; `mixer` picks GDP or DSA
/// names for the shared `attention.w*` spellings.
fn layerLeaf(rest: []const u8, mixer: cfg_mod.Mixer, buf: []u8) Error!?struct { []const u8, Role, Transform, ?ConvPart, ?u16 } {
    if (std.mem.eql(u8, rest, "attention_norm.weight")) return .{ "input_layernorm.weight", .norm, .none, null, null };
    if (std.mem.eql(u8, rest, "ffn_norm.weight")) return .{ "post_attention_layernorm.weight", .norm, .none, null, null };
    if (std.mem.eql(u8, rest, "shortcut_moe_pre_norm.weight")) return .{ "shortcut_pre_norm.weight", .norm, .none, null, null };
    if (conn(rest)) |c| return .{ c[0], .wide, c[1], null, null };
    if (std.mem.startsWith(u8, rest, "attention.")) {
        const a = rest["attention.".len..];
        if (mixer == .gdp) {
            const gdp = [_]struct { []const u8, []const u8, Role, Transform }{
                .{ "wq.weight", "linear_attn.q_proj.weight", .gdp_proj, .none },
                .{ "wk.weight", "linear_attn.k_proj.weight", .gdp_proj, .gdp_updates },
                .{ "wv.weight", "linear_attn.v_proj.weight", .gdp_proj, .gdp_updates },
                .{ "w_beta.weight", "linear_attn.beta_proj.weight", .gdp_proj, .gdp_updates },
                .{ "w_decay.weight", "linear_attn.decay_proj.weight", .gdp_proj, .none },
                .{ "wo_gate.weight", "linear_attn.o_gate.weight", .gdp_proj, .none },
                .{ "wo.weight", "linear_attn.o_proj.weight", .gdp_proj, .none },
                .{ "decay.A_log", "linear_attn.A_log", .gdp_param, .f32 },
                .{ "decay.dt_bias", "linear_attn.dt_bias", .gdp_param, .f32 },
                .{ "o_norm.weight", "linear_attn.o_norm", .norm, .none },
            };
            for (gdp) |g| if (std.mem.eql(u8, a, g[0])) return .{ g[1], g[2], g[3], null, null };
            const convs = [_]struct { []const u8, ConvPart, Transform }{
                .{ "q_conv1d.weight", .q, .none },
                .{ "k_conv1d.weight", .k, .gdp_updates },
                .{ "v_conv1d.weight", .v, .gdp_updates },
            };
            for (convs) |cv| if (std.mem.eql(u8, a, cv[0])) return .{ "linear_attn.conv1d.weight", .gdp_conv, cv[2], cv[1], null };
            if (std.mem.endsWith(u8, a, ".qscale_weight")) return null;
            return error.NemochonkTensorUnknown;
        }
        const dsa = [_]struct { []const u8, []const u8, Role }{
            .{ "wq.weight", "self_attn.q_proj.weight", .dsa_proj },
            .{ "wk.weight", "self_attn.k_proj.weight", .dsa_proj },
            .{ "wv.weight", "self_attn.v_proj.weight", .dsa_proj },
            .{ "wo.weight", "self_attn.o_proj.weight", .dsa_proj },
            .{ "wq.qscale_weight", "self_attn.q_proj.qscale_weight", .qscale },
            .{ "wk.qscale_weight", "self_attn.k_proj.qscale_weight", .qscale },
            .{ "wv.qscale_weight", "self_attn.v_proj.qscale_weight", .qscale },
            .{ "wo.qscale_weight", "self_attn.o_proj.qscale_weight", .qscale },
            .{ "indexer.wq_b.weight", "self_attn.indexer.wq_b.weight", .indexer_proj },
            .{ "indexer.wq_b.qscale_weight", "self_attn.indexer.wq_b.qscale_weight", .qscale },
            .{ "indexer.wk.weight", "self_attn.indexer.wk.weight", .indexer_proj },
            .{ "indexer.weights_proj.weight", "self_attn.indexer.weights_proj.weight", .indexer_proj },
            .{ "indexer.q_input_norm.weight", "self_attn.indexer.q_input_norm.weight", .indexer_norm },
            .{ "indexer.q_input_norm.bias", "self_attn.indexer.q_input_norm.bias", .indexer_norm },
            .{ "indexer.k_norm.weight", "self_attn.indexer.k_norm.weight", .indexer_norm },
            .{ "indexer.k_norm.bias", "self_attn.indexer.k_norm.bias", .indexer_norm },
        };
        for (dsa) |d| if (std.mem.eql(u8, a, d[0])) return .{ d[1], d[2], .none, null, null };
        return error.NemochonkTensorUnknown;
    }
    const ffn = [_]struct { []const u8, []const u8, Role, Transform }{
        .{ "ffn.ffn.w1.weight", "mlp.w1.weight", .dense_ffn, .none },
        .{ "ffn.ffn.w2.weight", "mlp.w2.weight", .dense_ffn, .none },
        .{ "ffn.ffn.w1.qscale_weight", "mlp.w1.qscale_weight", .qscale, .none },
        .{ "ffn.ffn.w2.qscale_weight", "mlp.w2.qscale_weight", .qscale, .none },
        .{ "gate.weight", "mlp.gate.weight", .router, .none },
        .{ "router_biases", "mlp.router_biases", .router_bias, .f32 },
        .{ "routed_expert_down_proj.weight", "mlp.routed_expert_down_proj.weight", .latent_proj, .none },
        .{ "routed_expert_up_proj.weight", "mlp.routed_expert_up_proj.weight", .latent_proj, .none },
        .{ "routed_expert_norm.weight", "mlp.routed_expert_norm.weight", .norm, .none },
        .{ "shared_experts.w1.weight", "mlp.shared_experts.w1.weight", .shared_ffn, .none },
        .{ "shared_experts.w2.weight", "mlp.shared_experts.w2.weight", .shared_ffn, .none },
        .{ "shared_experts.w1.qscale_weight", "mlp.shared_experts.w1.qscale_weight", .qscale, .none },
        .{ "shared_experts.w2.qscale_weight", "mlp.shared_experts.w2.qscale_weight", .qscale, .none },
    };
    for (ffn) |f| if (std.mem.eql(u8, rest, f[0])) return .{ f[1], f[2], f[3], null, null };
    // `experts.<e>.w1|w2.weight|weight_scale`: the native bank's gate (w1) and down (w2), `.scales` for the scale.
    if (std.mem.startsWith(u8, rest, "experts.")) {
        var parts = std.mem.splitScalar(u8, rest["experts.".len..], '.');
        const e = std.fmt.parseInt(u16, parts.next() orelse return error.NemochonkTensorUnknown, 10) catch return error.NemochonkTensorUnknown;
        const w = parts.next() orelse return error.NemochonkTensorUnknown;
        const proj = if (std.mem.eql(u8, w, "w1")) "gate_proj" else if (std.mem.eql(u8, w, "w2")) "down_proj" else return error.NemochonkTensorUnknown;
        const leaf = parts.next() orelse return error.NemochonkTensorUnknown;
        const part = if (std.mem.eql(u8, leaf, "weight") and parts.peek() == null)
            "weight"
        else if (std.mem.eql(u8, leaf, "weight_scale") and parts.peek() == null)
            "scales"
        else
            return error.NemochonkTensorUnknown;
        const name = try std.fmt.bufPrint(buf, "mlp.switch_mlp.{s}.{s}", .{ proj, part });
        return .{ name, .expert, .none, null, e };
    }
    return error.NemochonkTensorUnknown;
}

/// Maps a raw consolidated tensor name to its canonical entry; null for a raw name the canonical form drops (a GDP
/// `.qscale_weight`, which the release never ships). Unknown names are refused.
pub fn mapRaw(c: *const Config, raw: []const u8, buf: []u8) Error!?Entry {
    const globals = [_]struct { []const u8, []const u8, Role, Transform }{
        .{ "tok_embeddings.weight", "model.embed_tokens.weight", .embed, .none },
        .{ "norm.weight", "model.norm.weight", .final_norm, .none },
        .{ "output.weight", "lm_head.weight", .head, .none },
        .{ "wide_residual_readout.read_logit", "model.head_read_weight", .head_read, .sigmoid },
        .{ "mtp_linear.weight", "mtp.linear.weight", .mtp_linear, .none },
        .{ "mtp_linear.qscale_weight", "mtp.linear.qscale_weight", .qscale, .none },
        .{ "mtp_norm_e.weight", "mtp.norm_e.weight", .norm, .none },
        .{ "mtp_norm_h.weight", "mtp.norm_h.weight", .norm, .none },
        .{ "mtp_norm.weight", "mtp.out_norm.weight", .norm, .none },
    };
    for (globals) |g| if (std.mem.eql(u8, raw, g[0])) return .{ .role = g[2], .transform = g[3], .mtp = std.mem.startsWith(u8, g[1], "mtp."), .name = try copyName(buf, g[1]) };
    if (isVision(raw)) return .{ .role = .vision, .name = try copyName(buf, raw) };

    var leaf_buf: [96]u8 = undefined;
    if (std.mem.startsWith(u8, raw, "mtp_layers.0.")) {
        const rest = raw["mtp_layers.0.".len..];
        const leaf = (try layerLeaf(rest, .dsa, &leaf_buf)) orelse return null;
        if (leaf[1] == .wide) return error.NemochonkTensorUnknown;
        const name = try std.fmt.bufPrint(buf, "mtp.layer.{s}", .{leaf[0]});
        return .{ .role = leaf[1], .transform = leaf[2], .mtp = true, .expert = leaf[4], .name = name };
    }
    if (!std.mem.startsWith(u8, raw, "layers.")) return error.NemochonkTensorUnknown;
    const after = raw["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, after, '.') orelse return error.NemochonkTensorUnknown;
    const sub = std.fmt.parseInt(u32, after[0..dot], 10) catch return error.NemochonkTensorUnknown;
    const b = c.blockOfSublayer(sub) orelse return error.NemochonkTensorUnknown;
    const spec = c.blocks[b];
    const rest = after[dot + 1 ..];
    const leaf = (try layerLeaf(rest, spec.mixer, &leaf_buf)) orelse return null;
    // A tensor must sit at the raw index its kind lives at: mixer leaves at the mixer's, FFN leaves at the FFN's.
    const at_ffn = isFfnRole(leaf[1], rest);
    const want: u16 = if (at_ffn) spec.ffn_sublayer else spec.mixer_sublayer;
    if (want != sub) return error.NemochonkTensorUnknown;
    if (at_ffn and !ffnFits(spec.ffn, leaf[1], rest)) return error.NemochonkTensorUnknown;
    const name = try std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ b, leaf[0] });
    return .{ .role = leaf[1], .transform = leaf[2], .block = @intCast(b), .conv = leaf[3], .expert = leaf[4], .name = name };
}

fn isFfnRole(role: Role, rest: []const u8) bool {
    return switch (role) {
        .dense_ffn, .router, .router_bias, .latent_proj, .shared_ffn, .expert => true,
        .qscale => !std.mem.startsWith(u8, rest, "attention."),
        .norm => std.mem.startsWith(u8, rest, "ffn_norm") or std.mem.startsWith(u8, rest, "shortcut_moe_pre_norm") or std.mem.startsWith(u8, rest, "routed_expert_norm"),
        .wide => std.mem.startsWith(u8, rest, "ffn_connection") or std.mem.startsWith(u8, rest, "shortcut_moe_reader"),
        else => false,
    };
}

fn ffnFits(ffn: cfg_mod.Ffn, role: Role, rest: []const u8) bool {
    return switch (ffn) {
        .none => false,
        .dense => role == .dense_ffn or std.mem.startsWith(u8, rest, "ffn.ffn.") or std.mem.startsWith(u8, rest, "ffn_norm") or std.mem.startsWith(u8, rest, "ffn_connection"),
        .moe => role != .dense_ffn and !std.mem.startsWith(u8, rest, "ffn.ffn."),
    };
}

fn isVision(name: []const u8) bool {
    for ([_][]const u8{ "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter." }) |p| {
        if (std.mem.startsWith(u8, name, p)) return true;
    }
    return false;
}

fn copyName(buf: []u8, name: []const u8) Error![]const u8 {
    if (name.len > buf.len) return error.NoSpaceLeft;
    @memcpy(buf[0..name.len], name);
    return buf[0..name.len];
}

/// Classifies a canonical tensor name (a converted checkpoint or a Sushi pack). STQ trellis leaves (`.g<N>.trellis_pm`
/// and their sign vectors) classify as their projection's role.
pub fn classify(c: *const Config, name: []const u8) Error!Entry {
    const globals = [_]struct { []const u8, Role }{
        .{ "model.embed_tokens.weight", .embed },
        .{ "model.norm.weight", .final_norm },
        .{ "lm_head.weight", .head },
        .{ "model.head_read_weight", .head_read },
        .{ "mtp.linear.weight", .mtp_linear },
        .{ "mtp.norm_e.weight", .norm },
        .{ "mtp.norm_h.weight", .norm },
        .{ "mtp.out_norm.weight", .norm },
    };
    for (globals) |g| if (std.mem.eql(u8, name, g[0])) return .{ .role = g[1], .mtp = std.mem.startsWith(u8, name, "mtp."), .name = name };
    if (isVision(name)) return .{ .role = .vision, .name = name };
    if (std.mem.startsWith(u8, name, "lm_head.") or std.mem.startsWith(u8, name, "model.embed_tokens.")) return .{ .role = if (name[0] == 'l') .head else .embed, .name = name };
    if (std.mem.startsWith(u8, name, "mtp.linear.")) return .{ .role = .mtp_linear, .mtp = true, .name = name };
    var block: ?u16 = null;
    var rest: []const u8 = undefined;
    var mtp = false;
    if (std.mem.startsWith(u8, name, "mtp.layer.")) {
        rest = name["mtp.layer.".len..];
        mtp = true;
    } else if (std.mem.startsWith(u8, name, "model.layers.")) {
        const after = name["model.layers.".len..];
        const dot = std.mem.indexOfScalar(u8, after, '.') orelse return error.NemochonkTensorUnknown;
        const b = std.fmt.parseInt(u16, after[0..dot], 10) catch return error.NemochonkTensorUnknown;
        if (b >= c.num_hidden_layers) return error.NemochonkTensorUnknown;
        block = b;
        rest = after[dot + 1 ..];
    } else return error.NemochonkTensorUnknown;
    const role = canonicalRole(rest) orelse return error.NemochonkTensorUnknown;
    if (block) |b| {
        const spec = c.blocks[b];
        const ok = switch (role) {
            .gdp_proj, .gdp_conv, .gdp_param => spec.mixer == .gdp,
            .dsa_proj, .indexer_proj, .indexer_norm => spec.mixer == .dsa,
            .dense_ffn => spec.ffn == .dense,
            .router, .router_bias, .latent_proj, .shared_ffn, .expert => spec.ffn == .moe,
            else => true,
        };
        if (!ok) return error.NemochonkTensorUnknown;
    }
    return .{ .role = role, .block = block, .mtp = mtp, .name = name };
}

fn canonicalRole(rest: []const u8) ?Role {
    const prefixes = [_]struct { []const u8, Role }{
        .{ "linear_attn.conv1d.", .gdp_conv },
        .{ "linear_attn.A_log", .gdp_param },
        .{ "linear_attn.dt_bias", .gdp_param },
        .{ "linear_attn.o_norm", .norm },
        .{ "linear_attn.", .gdp_proj },
        .{ "self_attn.indexer.q_input_norm.", .indexer_norm },
        .{ "self_attn.indexer.k_norm.", .indexer_norm },
        .{ "self_attn.indexer.", .indexer_proj },
        .{ "self_attn.", .dsa_proj },
        .{ "attn_conn.", .wide },
        .{ "ffn_conn.", .wide },
        .{ "shortcut_read_weight", .wide },
        .{ "input_layernorm.", .norm },
        .{ "post_attention_layernorm.", .norm },
        .{ "shortcut_pre_norm.", .norm },
        .{ "mlp.routed_expert_norm.", .norm },
        .{ "mlp.w1.", .dense_ffn },
        .{ "mlp.w2.", .dense_ffn },
        .{ "mlp.gate.", .router },
        .{ "mlp.router_biases", .router_bias },
        .{ "mlp.routed_expert_down_proj.", .latent_proj },
        .{ "mlp.routed_expert_up_proj.", .latent_proj },
        .{ "mlp.shared_experts.", .shared_ffn },
        .{ "mlp.switch_mlp.", .expert },
    };
    for (prefixes) |p| if (std.mem.startsWith(u8, rest, p[0])) return p[1];
    return null;
}

/// Raw name of block `b`'s tensor `leaf` (a raw per-layer rest like `attention.wq.weight`) at the sublayer that kind
/// lives at.
pub fn rawLayerName(c: *const Config, b: usize, leaf: []const u8, buf: []u8) Error![]const u8 {
    const spec = c.blocks[b];
    const role_probe = (try layerLeaf(leaf, spec.mixer, buf)) orelse return error.NemochonkTensorUnknown;
    const sub = if (isFfnRole(role_probe[1], leaf)) spec.ffn_sublayer else spec.mixer_sublayer;
    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ sub, leaf });
}

/// Raw name of routed expert `e`'s `w1`/`w2` `weight`/`weight_scale` in block `b` (or the MTP layer when `b` is null).
pub fn rawExpertName(c: *const Config, b: ?usize, e: usize, down: bool, scale: bool, buf: []u8) Error![]const u8 {
    const w: u8 = if (down) '2' else '1';
    const leaf = if (scale) "weight_scale" else "weight";
    if (b) |blk| return std.fmt.bufPrint(buf, "layers.{d}.experts.{d}.w{c}.{s}", .{ c.blocks[blk].ffn_sublayer, e, w, leaf });
    return std.fmt.bufPrint(buf, "mtp_layers.0.experts.{d}.w{c}.{s}", .{ e, w, leaf });
}

const testing = std.testing;
const fixtures = @import("nemochonk_fixtures.zig");

fn expectRaw(c: *const Config, raw: []const u8, name: []const u8, role: Role, transform: Transform) !void {
    var buf: [160]u8 = undefined;
    const e = (try mapRaw(c, raw, &buf)).?;
    try testing.expectEqualStrings(name, e.name);
    try testing.expectEqual(role, e.role);
    try testing.expectEqual(transform, e.transform);
}

test "nemochonk census: every raw role maps to its canonical block name" {
    const c = try cfg_mod.parseText(fixtures.params);
    try expectRaw(&c, "tok_embeddings.weight", "model.embed_tokens.weight", .embed, .none);
    try expectRaw(&c, "output.weight", "lm_head.weight", .head, .none);
    try expectRaw(&c, "norm.weight", "model.norm.weight", .final_norm, .none);
    try expectRaw(&c, "wide_residual_readout.read_logit", "model.head_read_weight", .head_read, .sigmoid);
    try expectRaw(&c, "layers.0.attention.wk.weight", "model.layers.0.linear_attn.k_proj.weight", .gdp_proj, .gdp_updates);
    try expectRaw(&c, "layers.0.attention.w_beta.weight", "model.layers.0.linear_attn.beta_proj.weight", .gdp_proj, .gdp_updates);
    try expectRaw(&c, "layers.0.attention.wq.weight", "model.layers.0.linear_attn.q_proj.weight", .gdp_proj, .none);
    try expectRaw(&c, "layers.0.attention.k_conv1d.weight", "model.layers.0.linear_attn.conv1d.weight", .gdp_conv, .gdp_updates);
    try expectRaw(&c, "layers.0.attention.decay.A_log", "model.layers.0.linear_attn.A_log", .gdp_param, .f32);
    try expectRaw(&c, "layers.0.attention.o_norm.weight", "model.layers.0.linear_attn.o_norm", .norm, .none);
    try expectRaw(&c, "layers.0.attention_connection.writer.write_logit", "model.layers.0.attn_conn.write_weight", .wide, .write_gate);
    try expectRaw(&c, "layers.1.ffn.ffn.w1.weight", "model.layers.0.mlp.w1.weight", .dense_ffn, .none);
    try expectRaw(&c, "layers.1.ffn.ffn.w1.qscale_weight", "model.layers.0.mlp.w1.qscale_weight", .qscale, .none);
    try expectRaw(&c, "layers.1.ffn_connection.writer.discount.retention_logit", "model.layers.0.ffn_conn.retain_weight", .wide, .retain);
    try expectRaw(&c, "layers.5.attention.wq.weight", "model.layers.3.self_attn.q_proj.weight", .dsa_proj, .none);
    try expectRaw(&c, "layers.5.attention.indexer.wq_b.weight", "model.layers.3.self_attn.indexer.wq_b.weight", .indexer_proj, .none);
    try expectRaw(&c, "layers.5.attention.indexer.k_norm.bias", "model.layers.3.self_attn.indexer.k_norm.bias", .indexer_norm, .none);
    try expectRaw(&c, "layers.5.gate.weight", "model.layers.3.mlp.gate.weight", .router, .none);
    try expectRaw(&c, "layers.5.router_biases", "model.layers.3.mlp.router_biases", .router_bias, .f32);
    try expectRaw(&c, "layers.5.shortcut_moe_reader.read_logit", "model.layers.3.shortcut_read_weight", .wide, .sigmoid);
    try expectRaw(&c, "layers.5.shortcut_moe_pre_norm.weight", "model.layers.3.shortcut_pre_norm.weight", .norm, .none);
    try expectRaw(&c, "layers.5.routed_expert_up_proj.weight", "model.layers.3.mlp.routed_expert_up_proj.weight", .latent_proj, .none);
    try expectRaw(&c, "layers.5.experts.511.w2.weight_scale", "model.layers.3.mlp.switch_mlp.down_proj.scales", .expert, .none);
    try expectRaw(&c, "layers.71.ffn.ffn.w2.weight", "model.layers.39.mlp.w2.weight", .dense_ffn, .none);
    try expectRaw(&c, "mtp_linear.weight", "mtp.linear.weight", .mtp_linear, .none);
    try expectRaw(&c, "mtp_norm.weight", "mtp.out_norm.weight", .norm, .none);
    try expectRaw(&c, "mtp_layers.0.attention.wq.weight", "mtp.layer.self_attn.q_proj.weight", .dsa_proj, .none);
    try expectRaw(&c, "mtp_layers.0.experts.7.w1.weight", "mtp.layer.mlp.switch_mlp.gate_proj.weight", .expert, .none);
    try expectRaw(&c, "vision_encoder.transformer.layers.3.attention.wq.weight", "vision_encoder.transformer.layers.3.attention.wq.weight", .vision, .none);
    var buf: [160]u8 = undefined;
    var e = (try mapRaw(&c, "layers.5.experts.42.w1.weight", &buf)).?;
    try testing.expectEqual(@as(?u16, 42), e.expert);
    try testing.expectEqual(@as(?u16, 3), e.block);
    e = (try mapRaw(&c, "layers.0.attention.v_conv1d.weight", &buf)).?;
    try testing.expectEqual(@as(?ConvPart, .v), e.conv);
    // A tensor at a sublayer that cannot hold it is refused: raw 6 is block 3's `E`, raw 4 a GDP with no FFN.
    try testing.expectError(error.NemochonkTensorUnknown, mapRaw(&c, "layers.6.gate.weight", &buf));
    try testing.expectError(error.NemochonkTensorUnknown, mapRaw(&c, "layers.4.ffn_norm.weight", &buf));
    try testing.expectError(error.NemochonkTensorUnknown, mapRaw(&c, "layers.1.gate.weight", &buf));
    try testing.expectError(error.NemochonkTensorUnknown, mapRaw(&c, "layers.0.attention.indexer.wk.weight", &buf));
    try testing.expectError(error.NemochonkTensorUnknown, mapRaw(&c, "layers.72.attention.wq.weight", &buf));
}

test "nemochonk census: the release tensor inventory maps whole, and canonical names classify to the same roles" {
    const c = try cfg_mod.parseText(fixtures.params);
    var counts = std.EnumArray(Role, u32).initFill(0);
    var lines = std.mem.tokenizeScalar(u8, fixtures.tensors, '\n');
    var n: usize = 0;
    while (lines.next()) |line| {
        const name = line[0 .. std.mem.indexOfScalar(u8, line, ' ') orelse line.len];
        var buf: [160]u8 = undefined;
        const e = (try mapRaw(&c, name, &buf)).?;
        counts.getPtr(e.role).* += 1;
        if (e.role != .qscale and e.role != .vision) {
            const back = try classify(&c, e.name);
            try testing.expectEqual(e.role, back.role);
            try testing.expectEqual(e.block, back.block);
        }
        n += 1;
    }
    // The fixture leaves the 59,392 routed expert tensors out; they are rebuilt from the blocks.
    try testing.expectEqual(@as(usize, 1469), n);
    for (0..c.num_hidden_layers + 1) |b| {
        const blk: ?usize = if (b < c.num_hidden_layers) b else null;
        if (blk != null and !c.isMoeLayer(b)) continue;
        for (0..c.moe.num_experts) |e| for ([_]bool{ false, true }) |down| for ([_]bool{ false, true }) |scale| {
            var raw_buf: [96]u8 = undefined;
            var buf: [160]u8 = undefined;
            const entry = (try mapRaw(&c, try rawExpertName(&c, blk, e, down, scale, &raw_buf), &buf)).?;
            try testing.expectEqual(Role.expert, entry.role);
            counts.getPtr(.expert).* += 1;
        };
    }
    try testing.expectEqual(@as(u32, 4 * 28 * 512 + 4 * 512), counts.get(.expert));
    try testing.expectEqual(@as(u32, 28 + 1), counts.get(.router));
    try testing.expectEqual(@as(u32, 32 * 7), counts.get(.gdp_proj));
    try testing.expectEqual(@as(u32, 32 * 3), counts.get(.gdp_conv));
    try testing.expectEqual(@as(u32, 8 * 4 + 4), counts.get(.dsa_proj));
    try testing.expectEqual(@as(u32, 4 * 2), counts.get(.dense_ffn));
    try testing.expectEqual(@as(u32, 40 * 3 + 32 * 3 + 28), counts.get(.wide));
    try testing.expectEqual(@as(u32, 1), counts.get(.head_read));
}

test "nemochonk census: raw names are rebuilt from blocks" {
    const c = try cfg_mod.parseText(fixtures.params);
    var buf: [96]u8 = undefined;
    try testing.expectEqualStrings("layers.1.ffn.ffn.w1.weight", try rawLayerName(&c, 0, "ffn.ffn.w1.weight", &buf));
    try testing.expectEqualStrings("layers.5.gate.weight", try rawLayerName(&c, 3, "gate.weight", &buf));
    try testing.expectEqualStrings("layers.5.attention.wq.weight", try rawLayerName(&c, 3, "attention.wq.weight", &buf));
    try testing.expectEqualStrings("layers.5.experts.9.w2.weight_scale", try rawExpertName(&c, 3, 9, true, true, &buf));
    try testing.expectEqualStrings("mtp_layers.0.experts.0.w1.weight", try rawExpertName(&c, null, 0, false, false, &buf));
}
