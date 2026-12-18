//! NemoChonk (Mistral 5 Nano, `nemochonk`): the raw Mistral `params.json` and the canonical `config.json` parsed and
//! validated into the geometry the Cooler forward, loader, census, encoder and static bills consume. Strictly
//! MLX-free (`std`, `log` and the pure STQ quant-block parser of `sushi_exl3`) so `bento` reads it. A shape outside
//! the served contract is refused by name.
const std = @import("std");
const log = @import("../log.zig");
const exl3 = @import("sushi_exl3");

pub const max_blocks = 128;
pub const max_sublayers = 256;
pub const max_eos = 8;
/// One physical MTP module, chained to this depth.
pub const max_mtp_depth: u32 = 3;
pub const widest_chunk: u32 = 16384;
pub const default_chunk: u32 = 2048;
pub const prefill_start: u32 = 2048;
pub const interleave_chunk: u32 = 2048;

pub const Mixer = enum(u1) { gdp, dsa };
pub const Ffn = enum(u2) { none, dense, moe };
/// DSA top-k selection: `off` attends dense, `full` selects with its own indexer, `shared` reuses the latest `full`.
pub const Sharing = enum(u2) { off, full, shared };
pub const no_sublayer: u16 = std.math.maxInt(u16);

pub const BlockSpec = struct {
    mixer: Mixer = .gdp,
    ffn: Ffn = .none,
    /// Raw `layers.<N>` index of the mixer's tensors.
    mixer_sublayer: u16 = 0,
    /// Raw `layers.<N>` index of the FFN's tensors (`no_sublayer` when the block has none). A dense FFN owns the
    /// next raw index; a MoE FFN shares its mixer's.
    ffn_sublayer: u16 = no_sublayer,
    sharing: Sharing = .off,

    pub fn hasFfn(self: BlockSpec) bool {
        return self.ffn != .none;
    }
};

pub const Gdp = struct {
    n_qk_heads: u32 = 24,
    n_v_heads: u32 = 24,
    qk_head_dim: u32 = 128,
    v_head_dim: u32 = 64,
    conv_kernel_size: u32 = 4,
    num_householder: u32 = 3,
    /// Lower bound on the log decay; null: unbounded.
    decay_lower_bound: ?f32 = null,

    pub fn qDim(self: Gdp) u32 {
        return self.n_qk_heads * self.qk_head_dim;
    }
    pub fn kDim(self: Gdp) u32 {
        return self.n_qk_heads * self.qk_head_dim * self.num_householder;
    }
    pub fn vDim(self: Gdp) u32 {
        return self.n_v_heads * self.v_head_dim * self.num_householder;
    }
    /// Channels of the causal conv: `q[H,Dk] | k[R,H,Dk] | v[R,H,Dv]` (16896 at release).
    pub fn convDim(self: Gdp) u32 {
        return self.qDim() + self.kDim() + self.vDim();
    }
    /// Width of the gated output before `o_proj`.
    pub fn vInner(self: Gdp) u32 {
        return self.n_v_heads * self.v_head_dim;
    }
    /// Rows of raw conv input a request keeps (`conv_kernel_size - 1`).
    pub fn convTail(self: Gdp) u32 {
        return self.conv_kernel_size - 1;
    }
    /// F32 bytes of one sequence's recurrent state `[Hv, Dv, Dk]`.
    pub fn stateBytes(self: Gdp) u64 {
        return @as(u64, self.n_v_heads) * self.v_head_dim * self.qk_head_dim * 4;
    }
};

pub const Dsa = struct {
    topk: u32 = 2048,
    n_heads: u32 = 4,
    head_dim: u32 = 128,
    norm_eps: f32 = 1e-6,
    fp8_indexer: bool = true,
    fp8_kv_cache: bool = true,
    q_amax_floor: f32 = 0.0,
    k_amax_floor: f32 = 0.0,
    kv_scale_floor: f32 = 0.0,

    /// Indexer logits scale `1/sqrt(index_dim * index_heads)`.
    pub fn weightScale(self: Dsa) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim * self.n_heads)));
    }
};

pub const RouterBiasSpace = enum(u1) { score, logit };

pub const Moe = struct {
    num_experts: u32 = 512,
    top_k: u32 = 10,
    expert_hidden: u32 = 4096,
    latent: u32 = 768,
    num_shared: u32 = 1,
    routed_scale: f32 = 3.16,
    normalized: bool = true,
    bias_space: RouterBiasSpace = .score,
};

pub const Mtp = struct {
    /// Physical modules the checkpoint ships (0: none).
    n_layers: u32 = 0,
    /// Draft chain length one module runs.
    depth: u32 = 0,
    dsa: Dsa = .{ .fp8_kv_cache = false },
};

pub const Vision = struct {
    hidden_size: u32 = 2048,
    num_hidden_layers: u32 = 30,
    num_attention_heads: u32 = 16,
    intermediate_size: u32 = 6144,
    patch_size: u32 = 14,
    image_size: u32 = 1540,
    num_channels: u32 = 3,
    spatial_merge_size: u32 = 2,
    rope_theta: f32 = 10000.0,
    image_token_id: u32 = 10,
    image_break_token_id: u32 = 12,
    image_end_token_id: u32 = 13,
    pre_projector_norm: bool = true,
    adapter_bias: bool = false,
    gelu_tanh: bool = true,

    pub fn headDim(self: Vision) u32 {
        return self.hidden_size / self.num_attention_heads;
    }
};

pub const Config = struct {
    /// Default serving posture when no flag or model setting overrides it.
    pub fn serveDefaults(comptime D: type) D {
        return .{ .ram_budget = true, .max_tokens = 65_536 };
    }

    vocab_size: u32 = 262144,
    hidden_size: u32 = 3072,
    intermediate_size: u32 = 12288,
    /// Canonical blocks (mixer + optional FFN): 40 at release.
    num_hidden_layers: u32 = 0,
    /// Raw sublayers of the pattern: 72 at release.
    num_source_sublayers: u32 = 0,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 1,
    head_dim: u32 = 256,
    max_position_embeddings: u32 = 1_048_576,
    rms_norm_eps: f32 = 1e-5,
    bos_token_id: u32 = 1,
    eos_token_ids: [max_eos]u32 = @splat(0),
    num_eos_tokens: u32 = 0,

    num_residuals: u32 = 3,
    max_forget: f32 = 0.1,
    residual_in_fp32: bool = false,
    clamp_scale: f32 = 16.0,
    unemb_fp32: bool = true,

    gdp: Gdp = .{},
    dsa: Dsa = .{},
    moe: Moe = .{},
    mtp: Mtp = .{},
    vision: ?Vision = null,
    /// A Sushi STQ pack's routed-expert codec (`expert_quant`, two projections: `expert_layout = "w12"`); null for the
    /// checkpoint's native MXFP4 experts.
    expert_dec: ?exl3.format.Decode = null,

    blocks: [max_blocks]BlockSpec = @splat(.{}),
    /// Canonical blocks holding routed experts, as a bitmask (`ModelConfig.moe_layer_mask`).
    moe_mask: [2]u64 = .{ 0, 0 },

    pub fn block(self: *const Config, b: usize) BlockSpec {
        return self.blocks[b];
    }
    pub fn isGdp(self: *const Config, b: usize) bool {
        return self.blocks[b].mixer == .gdp;
    }
    pub fn isDsa(self: *const Config, b: usize) bool {
        return self.blocks[b].mixer == .dsa;
    }
    pub fn isMoeLayer(self: *const Config, b: usize) bool {
        return b < max_blocks and (self.moe_mask[b / 64] >> @intCast(b % 64)) & 1 == 1;
    }
    pub fn countMixer(self: *const Config, m: Mixer) u32 {
        var n: u32 = 0;
        for (self.blocks[0..self.num_hidden_layers]) |s| n += @intFromBool(s.mixer == m);
        return n;
    }
    pub fn countFfn(self: *const Config, f: Ffn) u32 {
        var n: u32 = 0;
        for (self.blocks[0..self.num_hidden_layers]) |s| n += @intFromBool(s.ffn == f);
        return n;
    }
    pub fn moeLayerCount(self: *const Config) u32 {
        return @popCount(self.moe_mask[0]) + @popCount(self.moe_mask[1]);
    }
    pub fn firstMoeLayer(self: *const Config) u32 {
        for (0..self.num_hidden_layers) |b| if (self.isMoeLayer(b)) return @intCast(b);
        return self.num_hidden_layers;
    }
    pub fn moeLayerEndExcl(self: *const Config) u32 {
        var b = self.num_hidden_layers;
        while (b > 0) : (b -= 1) if (self.isMoeLayer(b - 1)) return b;
        return 0;
    }
    /// The ordinal of block `b` among the GDP (or DSA) blocks: its state slot.
    pub fn mixerOrdinal(self: *const Config, b: usize) u32 {
        const m = self.blocks[b].mixer;
        var n: u32 = 0;
        for (self.blocks[0..b]) |s| n += @intFromBool(s.mixer == m);
        return n;
    }
    /// The block a raw sublayer's tensors belong to; null for a raw index past the pattern or one holding none
    /// (the `E` character, whose tensors sit at its mixer's index).
    pub fn blockOfSublayer(self: *const Config, sub: u32) ?u32 {
        for (self.blocks[0..self.num_hidden_layers], 0..) |s, b| {
            if (s.mixer_sublayer == sub or s.ffn_sublayer == sub) return @intCast(b);
        }
        return null;
    }
    pub fn qDim(self: *const Config) u32 {
        return self.num_attention_heads * self.head_dim;
    }
    pub fn kvDim(self: *const Config) u32 {
        return self.num_key_value_heads * self.head_dim;
    }
    pub fn mtpDepth(self: *const Config) u32 {
        return if (self.mtp.n_layers == 0) 0 else @min(self.mtp.depth, max_mtp_depth);
    }
    pub fn eosSlice(self: *const Config) []const u32 {
        return self.eos_token_ids[0..self.num_eos_tokens];
    }
};

pub const Error = error{UnsupportedNemochonkConfig};

/// Splits `pattern` with the reference grammar `[M*][-E]?` into `c.blocks`, requiring exact reconstruction.
pub fn parsePattern(pattern: []const u8, c: *Config) Error!void {
    if (pattern.len == 0 or pattern.len > max_sublayers) return refuse("hybrid_layer_pattern length {d}", .{pattern.len});
    var i: usize = 0;
    var b: u32 = 0;
    c.moe_mask = .{ 0, 0 };
    while (i < pattern.len) {
        if (b >= max_blocks) return refuse("hybrid_layer_pattern has more than {d} blocks", .{max_blocks});
        const mixer: Mixer = switch (pattern[i]) {
            'M' => .gdp,
            '*' => .dsa,
            else => return refuse("hybrid_layer_pattern[{d}] '{c}' is not a mixer", .{ i, pattern[i] }),
        };
        var spec: BlockSpec = .{ .mixer = mixer, .mixer_sublayer = @intCast(i) };
        if (i + 1 < pattern.len) switch (pattern[i + 1]) {
            '-' => spec = .{ .mixer = mixer, .mixer_sublayer = @intCast(i), .ffn = .dense, .ffn_sublayer = @intCast(i + 1) },
            'E' => spec = .{ .mixer = mixer, .mixer_sublayer = @intCast(i), .ffn = .moe, .ffn_sublayer = @intCast(i) },
            'M', '*' => {},
            else => return refuse("hybrid_layer_pattern[{d}] '{c}' is not a mixer or an FFN", .{ i + 1, pattern[i + 1] }),
        };
        i += if (spec.ffn == .none) 1 else 2;
        if (spec.ffn == .moe) c.moe_mask[b / 64] |= @as(u64, 1) << @intCast(b % 64);
        c.blocks[b] = spec;
        b += 1;
    }
    c.num_hidden_layers = b;
    c.num_source_sublayers = @intCast(pattern.len);
}

/// Applies `dsa.sharing` (one CSV item per pattern character) to the DSA blocks.
fn parseSharing(text: []const u8, pattern: []const u8, c: *Config) Error!void {
    var items: [max_sublayers][]const u8 = undefined;
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |raw| {
        if (n >= max_sublayers) return refuse("dsa.sharing has more than {d} items", .{max_sublayers});
        items[n] = std.mem.trim(u8, raw, " ");
        n += 1;
    }
    if (n != 1 and n != pattern.len and (n == 0 or pattern.len % n != 0))
        return refuse("dsa.sharing has {d} items for a {d}-character pattern", .{ n, pattern.len });
    var seen_full = false;
    for (c.blocks[0..c.num_hidden_layers], 0..) |*s, b| {
        const raw = items[s.mixer_sublayer % n];
        const mode: Sharing = if (std.mem.eql(u8, raw, "off"))
            .off
        else if (std.mem.eql(u8, raw, "full"))
            .full
        else if (std.mem.eql(u8, raw, "shared"))
            .shared
        else
            return refuse("dsa.sharing item '{s}' at block {d}", .{ raw, b });
        if (s.mixer == .gdp) {
            if (mode != .off) return refuse("dsa.sharing '{s}' at GDP block {d}", .{ raw, b });
            continue;
        }
        if (mode == .shared and !seen_full) return refuse("dsa.sharing 'shared' at block {d} with no prior 'full'", .{b});
        if (mode == .full) seen_full = true;
        s.sharing = mode;
    }
    // The first DSA block that selects must be `full`.
    for (c.blocks[0..c.num_hidden_layers], 0..) |s, b| if (s.mixer == .dsa and s.sharing != .off) {
        if (s.sharing != .full) return refuse("the first selecting DSA block {d} is not 'full'", .{b});
        break;
    };
}

fn parseDsa(o: std.json.ObjectMap, base: Dsa) Error!Dsa {
    var d = base;
    if (field(o, "topk") != null) d.topk = try uint(u32, o, "topk");
    if (field(o, "n_heads") != null) d.n_heads = try uint(u32, o, "n_heads");
    if (field(o, "head_dim") != null) d.head_dim = try uint(u32, o, "head_dim");
    if (field(o, "rope_head_dim") != null and try uint(u32, o, "rope_head_dim") != 0) return refuse("dsa.rope_head_dim is not 0 (NoPE only)", .{});
    if (field(o, "ssmax_scaling") != null and try optBool(o, "ssmax_scaling", false)) return refuse("dsa.ssmax_scaling is on", .{});
    if (field(o, "norm_eps") != null) d.norm_eps = @floatCast(try num(o, "norm_eps"));
    d.fp8_indexer = try optBool(o, "fp8_indexer", d.fp8_indexer);
    d.fp8_kv_cache = try optBool(o, "fp8_kv_cache", d.fp8_kv_cache);
    d.q_amax_floor = try optFloor(o, "fp8_indexer_q_amax_floor");
    d.k_amax_floor = try optFloor(o, "fp8_indexer_k_amax_floor");
    d.kv_scale_floor = try optFloor(o, "fp8_kv_cache_scale_floor");
    if (d.topk == 0 or d.n_heads == 0 or d.head_dim == 0 or d.head_dim % 32 != 0 or !(d.norm_eps > 0))
        return refuse("dsa geometry (topk {d}, heads {d}, head_dim {d})", .{ d.topk, d.n_heads, d.head_dim });
    return d;
}

fn optFloor(o: std.json.ObjectMap, key: []const u8) Error!f32 {
    const v = field(o, key) orelse return 0.0;
    const f = try numVal(v, key);
    if (!std.math.isFinite(f) or f < 0) return refuse("{s} {d}", .{ key, f });
    return @floatCast(f);
}

/// Either spelling of a key: the canonical HF name or the Mistral `params.json` alias.
fn either(o: std.json.ObjectMap, canonical: []const u8, alias: []const u8) ?[]const u8 {
    if (field(o, canonical) != null) return canonical;
    if (field(o, alias) != null) return alias;
    return null;
}

fn eitherUint(o: std.json.ObjectMap, canonical: []const u8, alias: []const u8) Error!u32 {
    const key = either(o, canonical, alias) orelse return refuse("missing {s}", .{canonical});
    return uint(u32, o, key);
}

fn requireStr(o: std.json.ObjectMap, key: []const u8, want: []const u8) Error!void {
    const v = field(o, key) orelse return;
    if (v != .string or !std.mem.eql(u8, v.string, want)) return refuse("{s} is not '{s}'", .{ key, want });
}

fn requireBool(o: std.json.ObjectMap, key: []const u8, want: bool) Error!void {
    const v = field(o, key) orelse return;
    if (v != .bool or v.bool != want) return refuse("{s} is not {}", .{ key, want });
}

/// Parses a raw `params.json` or canonical `config.json` object.
pub fn parse(root: std.json.ObjectMap) Error!Config {
    var c: Config = .{};
    const pattern = try str(root, "hybrid_layer_pattern");
    try parsePattern(pattern, &c);

    c.hidden_size = try eitherUint(root, "hidden_size", "dim");
    c.intermediate_size = try eitherUint(root, "intermediate_size", "hidden_dim");
    c.num_attention_heads = try eitherUint(root, "num_attention_heads", "n_heads");
    c.num_key_value_heads = try eitherUint(root, "num_key_value_heads", "n_kv_heads");
    c.head_dim = try uint(u32, root, "head_dim");
    c.vocab_size = try uint(u32, root, "vocab_size");
    if (either(root, "rms_norm_eps", "norm_eps")) |k| c.rms_norm_eps = @floatCast(try num(root, k));
    if (field(root, "max_position_embeddings") != null)
        c.max_position_embeddings = try uint(u32, root, "max_position_embeddings")
    else if (field(root, "max_seq_len") != null)
        c.max_position_embeddings = try uint(u32, root, "max_seq_len");
    if (either(root, "tie_word_embeddings", "tied_embeddings")) |k| if (try optBool(root, k, false)) return refuse("tied embeddings", .{});

    // A raw params.json counts raw sublayers; a canonical config may count either.
    const declared = try eitherUint(root, "num_hidden_layers", "n_layers");
    const is_raw = field(root, "num_hidden_layers") == null;
    if (is_raw and declared != pattern.len) return refuse("n_layers {d} is not the pattern's {d} sublayers", .{ declared, pattern.len });
    if (!is_raw and declared != pattern.len and declared != c.num_hidden_layers)
        return refuse("num_hidden_layers {d} is neither {d} sublayers nor {d} blocks", .{ declared, pattern.len, c.num_hidden_layers });

    if (c.vocab_size == 0 or c.hidden_size == 0 or c.hidden_size % 32 != 0 or c.intermediate_size == 0 or c.intermediate_size % 32 != 0)
        return refuse("core geometry (vocab {d}, hidden {d}, inter {d})", .{ c.vocab_size, c.hidden_size, c.intermediate_size });
    if (c.num_attention_heads == 0 or c.num_key_value_heads == 0 or c.num_attention_heads % c.num_key_value_heads != 0 or c.head_dim == 0 or c.head_dim % 32 != 0)
        return refuse("attention geometry (heads {d}, kv heads {d}, head_dim {d})", .{ c.num_attention_heads, c.num_key_value_heads, c.head_dim });
    if (!std.math.isFinite(c.rms_norm_eps) or !(c.rms_norm_eps > 0)) return refuse("rms_norm_eps {d}", .{c.rms_norm_eps});
    if (c.max_position_embeddings == 0) return refuse("max_position_embeddings is 0", .{});

    try requireStr(root, "layer_naming_convention", "megatron");
    try requireStr(root, "ffn_type", "squared_relu");
    try requireStr(root, "nope", "nope");
    if (field(root, "squared_relu_tanh_clamp_scale") != null) c.clamp_scale = @floatCast(try num(root, "squared_relu_tanh_clamp_scale"));
    if (!(c.clamp_scale >= 0) or !std.math.isFinite(c.clamp_scale)) return refuse("squared_relu_tanh_clamp_scale {d}", .{c.clamp_scale});
    c.unemb_fp32 = try optBool(root, "unemb_logits_in_fp32", true);
    c.residual_in_fp32 = try optBool(root, "residual_in_fp32", false);

    c.bos_token_id = if (field(root, "bos_token_id") != null) try uint(u32, root, "bos_token_id") else 1;
    if (field(root, "eos_token_id")) |v| switch (v) {
        .integer => |i| {
            c.eos_token_ids[0] = std.math.cast(u32, i) orelse return refuse("eos_token_id {d}", .{i});
            c.num_eos_tokens = 1;
        },
        .array => |a| {
            if (a.items.len > max_eos) return refuse("eos_token_id lists {d} ids", .{a.items.len});
            for (a.items, 0..) |e, i| {
                if (e != .integer) return refuse("eos_token_id[{d}] is not an integer", .{i});
                c.eos_token_ids[i] = std.math.cast(u32, e.integer) orelse return refuse("eos_token_id[{d}]", .{i});
            }
            c.num_eos_tokens = @intCast(a.items.len);
        },
        else => return refuse("eos_token_id is not an integer or list", .{}),
    } else {
        c.eos_token_ids[0] = 2;
        c.num_eos_tokens = 1;
    }
    if (c.bos_token_id >= c.vocab_size) return refuse("bos_token_id {d} past vocab", .{c.bos_token_id});
    for (c.eosSlice()) |e| if (e >= c.vocab_size) return refuse("eos_token_id {d} past vocab", .{e});

    // Wide residual.
    if (field(root, "residual")) |r| {
        if (r != .object) return refuse("residual is not an object", .{});
        if (field(r.object, "residual_discount") != null) return refuse("residual.residual_discount is set", .{});
        const wr = field(r.object, "wide_residual") orelse return refuse("missing residual.wide_residual", .{});
        if (wr != .object) return refuse("residual.wide_residual is not an object", .{});
        c.num_residuals = try uint(u32, wr.object, "num_residuals");
        if (try optBool(wr.object, "wide_embedding", false)) return refuse("residual.wide_residual.wide_embedding is on", .{});
        if (field(wr.object, "retention")) |ret| {
            if (ret != .object) return refuse("retention is not an object", .{});
            if (field(ret.object, "max_forget") != null) c.max_forget = @floatCast(try num(ret.object, "max_forget"));
        }
    } else return refuse("missing residual", .{});
    if (c.num_residuals == 0 or c.num_residuals > 8 or !(c.max_forget >= 0 and c.max_forget <= 1))
        return refuse("wide residual (streams {d}, max_forget {d})", .{ c.num_residuals, c.max_forget });

    // GDP.
    const gdp = field(root, "gdp") orelse return refuse("missing gdp", .{});
    if (gdp != .object) return refuse("gdp is not an object", .{});
    {
        const g = gdp.object;
        c.gdp.n_qk_heads = try uint(u32, g, "n_qk_heads");
        c.gdp.n_v_heads = try uint(u32, g, "n_v_heads");
        c.gdp.qk_head_dim = try uint(u32, g, "qk_head_dim");
        c.gdp.v_head_dim = try uint(u32, g, "v_head_dim");
        if (field(g, "conv_kernel_size") != null) c.gdp.conv_kernel_size = try uint(u32, g, "conv_kernel_size");
        if (field(g, "num_householder") != null) c.gdp.num_householder = try uint(u32, g, "num_householder");
        try requireStr(g, "output_gate", "mamba2");
        if (field(g, "decay")) |d| {
            if (d != .object) return refuse("gdp.decay is not an object", .{});
            try requireStr(d.object, "activation", "softplus");
            if (field(d.object, "lower_bound")) |lb| c.gdp.decay_lower_bound = @floatCast(try numVal(lb, "gdp.decay.lower_bound"));
        } else if (field(g, "decay_lower_bound")) |lb| c.gdp.decay_lower_bound = @floatCast(try numVal(lb, "gdp.decay_lower_bound"));
        const gg = c.gdp;
        if (gg.num_householder != 3) return refuse("gdp.num_householder {d} is not 3", .{gg.num_householder});
        if (gg.n_qk_heads == 0 or gg.n_v_heads != gg.n_qk_heads) return refuse("gdp heads (qk {d}, v {d})", .{ gg.n_qk_heads, gg.n_v_heads });
        if (gg.qk_head_dim == 0 or gg.qk_head_dim % 32 != 0 or gg.qk_head_dim > 256) return refuse("gdp.qk_head_dim {d}", .{gg.qk_head_dim});
        if (gg.v_head_dim == 0 or gg.v_head_dim % 4 != 0) return refuse("gdp.v_head_dim {d}", .{gg.v_head_dim});
        if (gg.conv_kernel_size < 2 or gg.conv_kernel_size > 8) return refuse("gdp.conv_kernel_size {d}", .{gg.conv_kernel_size});
    }

    // DSA.
    if (field(root, "dsa")) |d| {
        if (d != .object) return refuse("dsa is not an object", .{});
        c.dsa = try parseDsa(d.object, .{});
        if (field(d.object, "sharing")) |sh| {
            if (sh != .string) return refuse("dsa.sharing is not a string", .{});
            try parseSharing(sh.string, pattern, &c);
        } else for (c.blocks[0..c.num_hidden_layers]) |*s| if (s.mixer == .dsa) {
            s.sharing = .full;
        };
    } else if (c.countMixer(.dsa) > 0) return refuse("DSA blocks without a dsa block", .{});

    // Latent MoE.
    if (field(root, "moe")) |m| {
        if (m != .object) return refuse("moe is not an object", .{});
        const o = m.object;
        c.moe.num_experts = try uint(u32, o, "num_experts");
        c.moe.top_k = try uint(u32, o, "num_experts_per_tok");
        c.moe.expert_hidden = try uint(u32, o, "expert_hidden_dim");
        c.moe.latent = try uint(u32, o, "expert_latent_dim");
        if (field(o, "num_shared_experts") != null) c.moe.num_shared = try uint(u32, o, "num_shared_experts");
        if (field(o, "routed_scale") != null) c.moe.routed_scale = @floatCast(try num(o, "routed_scale"));
        try requireBool(o, "shortcut_moe_pos1", true);
        try requireBool(o, "expert_latent_rms_norm", true);
        if (field(o, "renorm_strategy")) |rs| {
            if (rs != .string or !std.mem.eql(u8, rs.string, "NORMALIZED_SIGMOID")) return refuse("moe.renorm_strategy is not NORMALIZED_SIGMOID", .{});
        }
        if (field(o, "router_bias_space")) |bs| {
            if (bs != .string) return refuse("moe.router_bias_space is not a string", .{});
            c.moe.bias_space = if (std.mem.eql(u8, bs.string, "score")) .score else if (std.mem.eql(u8, bs.string, "logit")) .logit else return refuse("moe.router_bias_space '{s}'", .{bs.string});
        }
        if (field(o, "route_every_n") != null and try uint(u32, o, "route_every_n") != 1) return refuse("moe.route_every_n is not 1", .{});
        if (field(o, "first_k_dense_replace") != null and try uint(u32, o, "first_k_dense_replace") != 0) return refuse("moe.first_k_dense_replace is not 0", .{});
        if (field(o, "num_expert_groups") != null and try uint(u32, o, "num_expert_groups") != 1) return refuse("moe.num_expert_groups is not 1", .{});
        const mm = c.moe;
        if (mm.num_experts == 0 or mm.top_k == 0 or mm.top_k > mm.num_experts or mm.num_experts > 1024)
            return refuse("moe routing (experts {d}, top_k {d})", .{ mm.num_experts, mm.top_k });
        if (mm.expert_hidden == 0 or mm.expert_hidden % 32 != 0 or mm.latent == 0 or mm.latent % 32 != 0 or mm.num_shared > 1)
            return refuse("moe geometry (hidden {d}, latent {d}, shared {d})", .{ mm.expert_hidden, mm.latent, mm.num_shared });
        if (!std.math.isFinite(mm.routed_scale) or !(mm.routed_scale > 0)) return refuse("moe.routed_scale {d}", .{mm.routed_scale});
    } else if (c.moeLayerCount() > 0) return refuse("MoE blocks without a moe block", .{});

    // MTP: one module chained to `depth`.
    if (field(root, "mtp")) |m| if (m == .object) {
        const o = m.object;
        if (try optBool(o, "index_share_for_mtp_iteration", false)) return refuse("mtp.index_share_for_mtp_iteration is on", .{});
        c.mtp.n_layers = if (field(o, "n_layers") != null) try uint(u32, o, "n_layers") else 0;
        c.mtp.depth = if (field(o, "depth") != null) try uint(u32, o, "depth") else c.mtp.n_layers;
        if (c.mtp.n_layers > 1) return refuse("mtp.n_layers {d}: one physical module is served", .{c.mtp.n_layers});
        if (c.mtp.n_layers == 1 and (c.mtp.depth == 0 or c.mtp.depth > max_mtp_depth)) return refuse("mtp.depth {d}", .{c.mtp.depth});
        try requireStr(o, "norm_strategy", "megatron");
        try requireStr(o, "nope", "nope");
        if (field(o, "is_moe") != null) try requireBool(o, "is_moe", true);
        if (field(o, "shortcut_moe") != null) try requireBool(o, "shortcut_moe", true);
        if (field(o, "target_activation_layers")) |t| {
            if (t != .string or !std.mem.eql(u8, t.string, "-1")) return refuse("mtp.target_activation_layers is not '-1'", .{});
        }
        c.mtp.dsa = if (field(o, "dsa")) |d| blk: {
            if (d != .object) return refuse("mtp.dsa is not an object", .{});
            break :blk try parseDsa(d.object, .{ .fp8_kv_cache = false });
        } else .{ .fp8_kv_cache = false };
    };

    // Vision tower.
    if (field(root, "vision_encoder")) |v| if (v == .object) {
        c.vision = try parseVision(v.object, &c);
    };
    if (field(root, "expert_quant")) |b| c.expert_dec = try expertQuant(root, b);
    return c;
}

/// The routed experts' STQ codec of a pack's `expert_quant` block: two projections (`expert_layout = "w12"`), a tabled
/// STQ codebook.
fn expertQuant(root: std.json.ObjectMap, block: std.json.Value) Error!exl3.format.Decode {
    const layout = field(root, "expert_layout") orelse return refuse("expert_quant without expert_layout \"w12\"", .{});
    if (layout != .string or !std.mem.eql(u8, layout.string, "w12")) return refuse("expert_layout is not \"w12\"", .{});
    const spec = exl3.parseQuantBlock(block) catch return refuse("expert_quant is not an STQ block", .{});
    if (!spec.codebook.hasTable()) return refuse("expert_quant names a codebook without a table", .{});
    return .{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
}

fn parseVision(o: std.json.ObjectMap, c: *const Config) Error!Vision {
    var v: Vision = .{};
    v.hidden_size = try uint(u32, o, "hidden_size");
    v.num_hidden_layers = try uint(u32, o, "num_hidden_layers");
    v.num_attention_heads = try uint(u32, o, "num_attention_heads");
    v.intermediate_size = try uint(u32, o, "intermediate_size");
    v.patch_size = try uint(u32, o, "patch_size");
    if (field(o, "max_image_size") != null) v.image_size = try uint(u32, o, "max_image_size") else if (field(o, "image_size") != null) v.image_size = try uint(u32, o, "image_size");
    if (field(o, "num_channels") != null) v.num_channels = try uint(u32, o, "num_channels");
    if (field(o, "spatial_merge_size") != null) v.spatial_merge_size = try uint(u32, o, "spatial_merge_size");
    if (field(o, "rope_theta") != null) v.rope_theta = @floatCast(try num(o, "rope_theta"));
    if (field(o, "image_token_id") != null) v.image_token_id = try uint(u32, o, "image_token_id");
    if (field(o, "image_break_token_id") != null) v.image_break_token_id = try uint(u32, o, "image_break_token_id");
    if (field(o, "image_end_token_id") != null) v.image_end_token_id = try uint(u32, o, "image_end_token_id");
    v.pre_projector_norm = try optBool(o, "add_pre_mm_projector_layer_norm", true);
    v.adapter_bias = try optBool(o, "adapter_bias", false);
    v.gelu_tanh = try optBool(o, "projector_gelu_tanh_approximate", true);
    if (field(o, "mm_projector_id")) |p| if (p != .string or !std.mem.eql(u8, p.string, "patch_merge")) return refuse("vision mm_projector_id is not patch_merge", .{});
    if (v.hidden_size == 0 or v.num_attention_heads == 0 or v.hidden_size % v.num_attention_heads != 0 or v.headDim() % 4 != 0 or
        v.num_hidden_layers == 0 or v.intermediate_size == 0 or v.patch_size == 0 or v.num_channels != 3 or v.spatial_merge_size != 2 or v.adapter_bias)
        return refuse("vision geometry (hidden {d}, heads {d}, layers {d}, patch {d})", .{ v.hidden_size, v.num_attention_heads, v.num_hidden_layers, v.patch_size });
    for ([_]u32{ v.image_token_id, v.image_break_token_id, v.image_end_token_id }) |id| if (id >= c.vocab_size) return refuse("vision token id {d} past vocab", .{id});
    return v;
}

/// Parses a complete `config.json` / `params.json` document.
pub fn parseSlice(allocator: std.mem.Allocator, json: []const u8) (Error || std.json.ParseError(std.json.Scanner) || error{OutOfMemory})!Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse("config is not an object", .{});
    return parse(parsed.value.object);
}

pub fn parseText(json: []const u8) !Config {
    return parseSlice(std.testing.allocator, json);
}

/// Whether a JSON object is a raw NemoChonk `params.json`: the hybrid pattern with GDP, DSA, MoE and wide residuals.
pub fn isRawParams(root: std.json.ObjectMap) bool {
    if (field(root, "model_type") != null) return false;
    if (field(root, "hybrid_layer_pattern") == null or field(root, "gdp") == null or field(root, "dsa") == null or field(root, "moe") == null) return false;
    const r = field(root, "residual") orelse return false;
    return r == .object and field(r.object, "wide_residual") != null;
}

/// The canonical `config.json` text of a raw `params.json`: the same document stamped `model_type = "nemochonk"`, with
/// the Mistral aliases given their canonical names and the upstream activation-quant block kept aside (`quantization`
/// is the MLX weight-quant key). Null when `raw` is not a NemoChonk `params.json`. Caller owns the bytes.
pub fn canonicalFromParams(allocator: std.mem.Allocator, raw: []const u8) !?[]u8 {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object or !isRawParams(parsed.value.object)) return null;
    const src = parsed.value.object;
    _ = try parse(src);
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
    try jw.beginObject();
    try jw.objectField("model_type");
    try jw.write("nemochonk");
    const aliases = [_][2][]const u8{
        .{ "dim", "hidden_size" },
        .{ "hidden_dim", "intermediate_size" },
        .{ "n_layers", "num_hidden_layers" },
        .{ "n_heads", "num_attention_heads" },
        .{ "n_kv_heads", "num_key_value_heads" },
        .{ "norm_eps", "rms_norm_eps" },
        .{ "tied_embeddings", "tie_word_embeddings" },
        .{ "quantization", "source_quantization" },
    };
    var it = src.iterator();
    while (it.next()) |e| {
        var name = e.key_ptr.*;
        for (aliases) |a| if (std.mem.eql(u8, name, a[0])) {
            name = a[1];
        };
        try jw.objectField(name);
        try jw.write(e.value_ptr.*);
    }
    try jw.objectField("bos_token_id");
    try jw.write(@as(u32, 1));
    try jw.objectField("eos_token_id");
    try jw.write(@as(u32, 2));
    try jw.endObject();
    return try out.toOwnedSlice();
}

/// Populates the shared `ModelConfig` fields; the Cooler forward reads `config.nemochonk`.
pub fn parseFamily(config: anytype, root: std.json.ObjectMap) !void {
    const c = try parse(root);
    config.model_type = "nemochonk";
    config.weight_prefix = "model";
    config.vocab_size = c.vocab_size;
    config.hidden_size = c.hidden_size;
    config.intermediate_size = c.intermediate_size;
    config.num_hidden_layers = c.num_hidden_layers;
    config.num_attention_heads = c.num_attention_heads;
    config.num_key_value_heads = c.num_key_value_heads;
    config.head_dim = c.head_dim;
    config.rms_norm_eps = c.rms_norm_eps;
    config.max_position_embeddings = c.max_position_embeddings;
    config.tie_word_embeddings = false;
    config.has_sliding_window = false;
    config.bos_token_id = c.bos_token_id;
    config.text_prompt_bos = c.bos_token_id;
    config.first_k_dense_replace = 0;
    config.last_moe_layer_excl = @intCast(c.num_hidden_layers);
    config.moe_layer_count = c.moeLayerCount();
    config.moe_layer_mask = c.moe_mask;
    config.num_experts = c.moe.num_experts;
    config.num_experts_per_tok = c.moe.top_k;
    config.moe_intermediate_size = c.moe.expert_hidden;
    config.expert_hidden = c.moe.latent;
    config.shared_expert_intermediate_size = c.moe.expert_hidden * c.moe.num_shared;
    config.moe_sigmoid_router = true;
    config.moe_route_norm = c.moe.normalized;
    config.router_scaling_factor = c.moe.routed_scale;
    config.linear_num_key_heads = c.gdp.n_qk_heads;
    config.linear_num_value_heads = c.gdp.n_v_heads;
    config.linear_key_head_dim = c.gdp.qk_head_dim;
    config.linear_value_head_dim = c.gdp.v_head_dim;
    config.linear_conv_kernel_dim = c.gdp.conv_kernel_size;
    config.mtp_layers = c.mtp.n_layers;
    config.expert_layout = .mxfp4_w12;
    config.expert_key_prefix = "model.layers.";
    config.has_vision = c.vision != null;
    if (c.vision) |v| {
        config.qv_depth = v.num_hidden_layers;
        config.qv_hidden = v.hidden_size;
        config.qv_heads = v.num_attention_heads;
        config.qv_head_dim = v.headDim();
        config.qv_intermediate = v.intermediate_size;
        config.qv_out_hidden = c.hidden_size;
        config.qv_patch = v.patch_size;
        config.qv_merge = v.spatial_merge_size;
        config.qv_temporal_patch = 1;
        config.image_token_id = v.image_token_id;
    }
    config.mergeEosTokens(c.eosSlice());
    config.nemochonk = c;
    config.serve_defaults = Config.serveDefaults(@TypeOf(config.serve_defaults));
}

/// Mistral's recommended sampling (model card): temperature 1.0, top-p 1.0, min-p 0.005.
pub fn samplingDefaults(config: anytype) void {
    if (config.gen_temperature == null) config.gen_temperature = 1.0;
    if (config.gen_top_p == null) config.gen_top_p = 1.0;
    if (config.gen_min_p == null) config.gen_min_p = 0.005;
}

fn refuse(comptime fmt: []const u8, args: anytype) Error {
    if (!@import("builtin").is_test) log.err("nemochonk: " ++ fmt ++ "\n", args);
    return error.UnsupportedNemochonkConfig;
}

fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn optBool(o: std.json.ObjectMap, key: []const u8, default: bool) Error!bool {
    const v = field(o, key) orelse return default;
    if (v != .bool) return refuse("{s} is not a bool", .{key});
    return v.bool;
}

fn uint(comptime T: type, o: std.json.ObjectMap, key: []const u8) Error!T {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .integer) return refuse("{s} is not an integer", .{key});
    return std.math.cast(T, v.integer) orelse refuse("{s} is out of range", .{key});
}

fn numVal(v: std.json.Value, key: []const u8) Error!f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => refuse("{s} is not a number", .{key}),
    };
}

fn num(o: std.json.ObjectMap, key: []const u8) Error!f64 {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    return numVal(v, key);
}

fn str(o: std.json.ObjectMap, key: []const u8) Error![]const u8 {
    const v = field(o, key) orelse return refuse("missing {s}", .{key});
    if (v != .string) return refuse("{s} is not a string", .{key});
    return v.string;
}

/// An expert calibration capture (`nemochonk_calib`, read by `bento pack --capture`): per MoE block `BB`,
/// `route-BB.u16` (each token's top-k picks) and `mlp-in-BB.bf16` (each token's routed experts' input, the latent
/// `down(shortcut)` row), beside this manifest, written last.
pub const calib = struct {
    pub const schema = "nemochonk-calib-v1";
    pub const manifest_file = "nemochonk-calib.json";

    pub const Manifest = struct {
        schema: []const u8 = calib.schema,
        /// SHA-256 (hex) of the raw checkpoint's `params.json` the capture ran.
        params_sha256: []const u8,
        experts: u32,
        top_k: u32,
        latent: u32,
        /// Tokens every MoE block's files hold rows of.
        tokens: u64,
        prompts: []const u8,
        prompt_count: usize,
    };

    pub fn paramsSha256(params: []const u8) [64]u8 {
        var d: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(params, &d, .{});
        return std.fmt.bytesToHex(d, .lower);
    }

    pub fn routesFile(buf: []u8, block: usize) ![]const u8 {
        return std.fmt.bufPrint(buf, "route-{d:0>2}.u16", .{block});
    }

    pub fn rowsFile(buf: []u8, block: usize) ![]const u8 {
        return std.fmt.bufPrint(buf, "mlp-in-{d:0>2}.bf16", .{block});
    }
};

const testing = std.testing;
const fixtures = @import("nemochonk_fixtures.zig");

/// A tiny raw geometry crossing every block kind: GDP+dense, DSA+MoE, GDP+MoE, GDP, DSA.
pub const tiny_params =
    \\{"dim":128,"n_layers":8,"head_dim":64,"hidden_dim":256,"n_heads":4,"n_kv_heads":1,"norm_eps":1e-05,
    \\ "vocab_size":512,"tied_embeddings":false,"max_position_embeddings":4096,"nope":"nope",
    \\ "dsa":{"topk":4,"n_heads":2,"head_dim":32,"rope_head_dim":0,"norm_eps":1e-06,"sharing":"off,off,full,off,off,off,off,full","fp8_indexer":true,"fp8_kv_cache":true},
    \\ "moe":{"num_experts":8,"num_experts_per_tok":2,"routed_scale":3.16,"expert_hidden_dim":64,"num_shared_experts":1,"expert_latent_dim":32,
    \\  "expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID","router_bias_space":"score"},
    \\ "mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"nope":"nope","shortcut_moe":true,
    \\  "dsa":{"topk":4,"n_heads":2,"head_dim":32,"rope_head_dim":0,"norm_eps":1e-06,"sharing":null,"fp8_indexer":true,"fp8_kv_cache":false}},
    \\ "hybrid_layer_pattern":"M-*EMEM*","layer_naming_convention":"megatron","ffn_type":"squared_relu",
    \\ "squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,
    \\ "gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":32,"v_head_dim":16,"conv_kernel_size":4,"output_gate":"mamba2",
    \\  "decay":{"activation":"softplus","lower_bound":null},"num_householder":3},
    \\ "residual":{"residual_discount":null,"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"init":0.999,"max_forget":0.1}}}}
;

test "nemochonk config: the release params parse to 40 blocks over 72 sublayers" {
    const c = try parseText(fixtures.params);
    try testing.expectEqual(@as(u32, 40), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 72), c.num_source_sublayers);
    try testing.expectEqual(@as(u32, 32), c.countMixer(.gdp));
    try testing.expectEqual(@as(u32, 8), c.countMixer(.dsa));
    try testing.expectEqual(@as(u32, 28), c.countFfn(.moe));
    try testing.expectEqual(@as(u32, 4), c.countFfn(.dense));
    try testing.expectEqual(@as(u32, 8), c.countFfn(.none));
    try testing.expectEqual(@as(u32, 28), c.moeLayerCount());
    try testing.expectEqual(@as(u32, 3072), c.hidden_size);
    try testing.expectEqual(@as(u32, 12288), c.intermediate_size);
    try testing.expectEqual(@as(u32, 16896), c.gdp.convDim());
    try testing.expectEqual(@as(u32, 768), c.moe.latent);
    try testing.expectEqual(@as(u32, 4096), c.moe.expert_hidden);
    try testing.expectEqual(@as(u32, 512), c.moe.num_experts);
    try testing.expectEqual(@as(u32, 10), c.moe.top_k);
    try testing.expectEqual(@as(u32, 3), c.mtpDepth());
    try testing.expect(c.dsa.fp8_kv_cache and c.dsa.fp8_indexer);
    try testing.expect(!c.mtp.dsa.fp8_kv_cache and c.mtp.dsa.fp8_indexer);
    try testing.expectEqual(@as(f32, 0.0), c.dsa.kv_scale_floor);
    try testing.expect(c.vision != null);
    try testing.expectEqual(@as(u32, 30), c.vision.?.num_hidden_layers);
    // Block 0 is `M-`: raw 0 mixes, raw 1 is its dense FFN. Block 3 is `*E`: raw 5 holds both.
    try testing.expectEqual(BlockSpec{ .mixer = .gdp, .ffn = .dense, .mixer_sublayer = 0, .ffn_sublayer = 1 }, c.blocks[0]);
    try testing.expectEqual(BlockSpec{ .mixer = .gdp, .ffn = .none, .mixer_sublayer = 4, .ffn_sublayer = no_sublayer }, c.blocks[2]);
    try testing.expectEqual(BlockSpec{ .mixer = .dsa, .ffn = .moe, .mixer_sublayer = 5, .ffn_sublayer = 5, .sharing = .full }, c.blocks[3]);
    try testing.expectEqual(@as(?u32, 3), c.blockOfSublayer(5));
    try testing.expectEqual(@as(?u32, null), c.blockOfSublayer(6));
    try testing.expectEqual(@as(?u32, 39), c.blockOfSublayer(71));
    for (c.blocks[0..c.num_hidden_layers], 0..) |s, b| {
        try testing.expectEqual(s.ffn == .moe, c.isMoeLayer(b));
        if (s.mixer == .dsa) try testing.expectEqual(Sharing.full, s.sharing);
    }
}

test "nemochonk config: a canonical config may count blocks or sublayers, and raw params must count sublayers" {
    const canon = try canonicalFromParams(testing.allocator, tiny_params);
    defer testing.allocator.free(canon.?);
    const c = try parseText(canon.?);
    try testing.expectEqual(@as(u32, 5), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 8), c.num_source_sublayers);
    const blocks = try std.mem.replaceOwned(u8, testing.allocator, canon.?, "\"num_hidden_layers\":8", "\"num_hidden_layers\":5");
    defer testing.allocator.free(blocks);
    _ = try parseText(blocks);
    const wrong = try std.mem.replaceOwned(u8, testing.allocator, canon.?, "\"num_hidden_layers\":8", "\"num_hidden_layers\":6");
    defer testing.allocator.free(wrong);
    try testing.expectError(error.UnsupportedNemochonkConfig, parseText(wrong));
    const raw_blocks = try std.mem.replaceOwned(u8, testing.allocator, tiny_params, "\"n_layers\":8", "\"n_layers\":5");
    defer testing.allocator.free(raw_blocks);
    try testing.expectError(error.UnsupportedNemochonkConfig, parseText(raw_blocks));
}

test "nemochonk config: refusals are by name" {
    _ = try parseText(tiny_params);
    const cases = [_][2][]const u8{
        .{ "\"num_householder\":3", "\"num_householder\":2" },
        .{ "\"n_v_heads\":2", "\"n_v_heads\":3" },
        .{ "\"qk_head_dim\":32", "\"qk_head_dim\":48" },
        .{ "\"output_gate\":\"mamba2\"", "\"output_gate\":\"sigmoid\"" },
        .{ "\"activation\":\"softplus\"", "\"activation\":\"exp\"" },
        .{ "\"layer_naming_convention\":\"megatron\"", "\"layer_naming_convention\":\"hf\"" },
        .{ "\"ffn_type\":\"squared_relu\"", "\"ffn_type\":\"swiglu\"" },
        .{ "\"shortcut_moe_pos1\":true", "\"shortcut_moe_pos1\":false" },
        .{ "\"expert_latent_rms_norm\":true", "\"expert_latent_rms_norm\":false" },
        .{ "\"num_experts_per_tok\":2", "\"num_experts_per_tok\":9" },
        .{ "\"hybrid_layer_pattern\":\"M-*EMEM*\"", "\"hybrid_layer_pattern\":\"M-*EME-*\"" },
        .{ "\"sharing\":\"off,off,full,off,off,off,off,full\"", "\"sharing\":\"off,off,shared,off,off,off,off,full\"" },
        .{ "\"sharing\":\"off,off,full,off,off,off,off,full\"", "\"sharing\":\"full,off,full,off,off,off,off,full\"" },
        .{ "\"rope_head_dim\":0,\"norm_eps\":1e-06,\"sharing\":\"off", "\"rope_head_dim\":64,\"norm_eps\":1e-06,\"sharing\":\"off" },
        .{ "\"norm_strategy\":\"megatron\"", "\"norm_strategy\":\"pre\"" },
        .{ "\"n_layers\":1,\"depth\":3", "\"n_layers\":1,\"depth\":4" },
        .{ "\"tied_embeddings\":false", "\"tied_embeddings\":true" },
        .{ "\"wide_embedding\":false", "\"wide_embedding\":true" },
        .{ "\"n_layers\":1,\"depth\":3", "\"n_layers\":1,\"depth\":3,\"index_share_for_mtp_iteration\":true" },
    };
    for (cases) |case| {
        const bad = try std.mem.replaceOwned(u8, testing.allocator, tiny_params, case[0], case[1]);
        defer testing.allocator.free(bad);
        try testing.expect(!std.mem.eql(u8, bad, tiny_params));
        try testing.expectError(error.UnsupportedNemochonkConfig, parseText(bad));
    }
}

test "nemochonk config: shared DSA selection reuses a prior full one" {
    const shared = try std.mem.replaceOwned(u8, testing.allocator, tiny_params, "off,off,full,off,off,off,off,full", "off,off,full,off,off,off,off,shared");
    defer testing.allocator.free(shared);
    const c = try parseText(shared);
    try testing.expectEqual(Sharing.full, c.blocks[1].sharing);
    try testing.expectEqual(Sharing.shared, c.blocks[4].sharing);
    // An `E` FFN shares its mixer's raw index; a dense one owns the next.
    try testing.expectEqual(@as(u16, 2), c.blocks[1].ffn_sublayer);
    try testing.expectEqual(@as(u16, 1), c.blocks[0].ffn_sublayer);
    try testing.expectEqual(@as(u64, 0b0110), c.moe_mask[0]);
}

test "nemochonk config: raw params become a canonical config stamped nemochonk" {
    const canon = (try canonicalFromParams(testing.allocator, fixtures.params)).?;
    defer testing.allocator.free(canon);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, canon, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try testing.expectEqualStrings("nemochonk", o.get("model_type").?.string);
    try testing.expectEqual(@as(i64, 3072), o.get("hidden_size").?.integer);
    try testing.expect(o.get("dim") == null and o.get("quantization") == null and o.get("source_quantization") != null);
    try testing.expect(try canonicalFromParams(testing.allocator, canon) == null);
    try testing.expect(try canonicalFromParams(testing.allocator, "{\"model_type\":\"qwen4_exp\"}") == null);
}

test "nemochonk config: an STQ pack's expert_quant names the experts' codec, only beside the w12 layout" {
    const a = testing.allocator;
    const canon = (try canonicalFromParams(a, tiny_params)).?;
    defer a.free(canon);
    try testing.expect((try parseSlice(a, canon)).expert_dec == null);
    const eq =
        \\"expert_quant":{"tile_order":"pair_major","format":"stq","k":2.5,"codebook":"pair1","window":16,"codebook_table":"pair1-w16-v1","codebook_digest":"c089b4eb"}
    ;
    const stq = try std.fmt.allocPrint(a, "{s},\"expert_layout\":\"w12\",{s}}}", .{ canon[0 .. canon.len - 1], eq });
    defer a.free(stq);
    const d = (try parseSlice(a, stq)).expert_dec.?;
    try testing.expectEqual(exl3.format.Codebook.pair1, d.codebook);
    try testing.expectEqual(exl3.format.Window.w16, d.window);
    const no_layout = try std.fmt.allocPrint(a, "{s},{s}}}", .{ canon[0 .. canon.len - 1], eq });
    defer a.free(no_layout);
    try testing.expectError(error.UnsupportedNemochonkConfig, parseSlice(a, no_layout));
    const exl3_cb = try std.fmt.allocPrint(a, "{s},\"expert_layout\":\"w12\",\"expert_quant\":{{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":16}}}}", .{canon[0 .. canon.len - 1]});
    defer a.free(exl3_cb);
    try testing.expectError(error.UnsupportedNemochonkConfig, parseSlice(a, exl3_cb));
}
