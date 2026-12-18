//! NemoChonk's memory terms (MLX-free): the bytes one cached token keeps (the DSA layers' K/V rows and the indexed
//! layers' index rows) and the fixed recurrent state one request holds (each GDP layer's conv tail and f32 state).
const std = @import("std");
const nemochonk_config = @import("nemochonk_config.zig");
const Config = nemochonk_config.Config;
const model_mod = @import("../model.zig");
const ledger = @import("../billing/ledger.zig");
const pool_class = @import("../tensor/pool_class.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");

/// Bytes of one K/V row: FP8 K|V and one f32 scale per 128 values, or BF16 K|V.
pub fn kvRowBytes(dsa: nemochonk_config.Dsa, head_dim: u32) u64 {
    if (!dsa.fp8_kv_cache) return 4 * @as(u64, head_dim);
    const groups = (head_dim + 127) / 128;
    return 2 * @as(u64, head_dim) + 2 * 4 * @as(u64, groups);
}

/// Bytes of one indexer key row: FP8 codes and one f32 scale, or BF16.
pub fn indexRowBytes(dsa: nemochonk_config.Dsa) u64 {
    return if (dsa.fp8_indexer) @as(u64, dsa.head_dim) + 4 else 2 * @as(u64, dsa.head_dim);
}

/// Bytes one cached token keeps across the trunk's DSA layers.
pub fn kvBytesPerToken(c: *const Config) u64 {
    var n: u64 = 0;
    for (c.blocks[0..c.num_hidden_layers]) |b| {
        if (b.mixer != .dsa) continue;
        n += kvRowBytes(c.dsa, c.head_dim);
        if (b.sharing == .full) n += indexRowBytes(c.dsa);
    }
    return n;
}

/// Bytes of one request's GDP state: per layer the `[K-1, conv_dim]` BF16 conv tail and the `[H, Dv, Dk]` f32 state.
pub fn gdpStateBytes(c: *const Config) u64 {
    const g = c.gdp;
    const per: u64 = @as(u64, g.conv_kernel_size - 1) * g.convDim() * 2 + @as(u64, g.n_v_heads) * g.v_head_dim * g.qk_head_dim * 4;
    return per * c.countMixer(.gdp);
}

/// The rows the MTP head's cache keeps beyond the trunk's: a round's drafts and the verify's pending token.
pub const head_extra_rows: u64 = 1 + nemochonk_config.max_mtp_depth;

/// Bytes one cached token keeps in the MTP head's own DSA cache (BF16 K/V and an indexer row).
pub fn headBytesPerToken(c: *const Config) u64 {
    return kvRowBytes(c.mtp.dsa, c.head_dim) + indexRowBytes(c.mtp.dsa);
}

/// Per-token rate as the engine pool holds an array of that many bytes a token (one size-class step of slack).
pub fn heldRate(rate: u64) u64 {
    return rate +| (std.math.divCeil(u64, rate, pool_class.steps) catch unreachable);
}

/// A request's terms on the static ledger (`ledger.RequestTerms`): each DSA cache (the trunk's and the head's)
/// reserves exactly the request's tokens, a token's rows the per-token rate at the pool's class slack; beside it the
/// request holds its GDP state (`Model.prepareRequest`) and one page of class slack a cache buffer. Every other
/// block a request writes (logits, hiddens, captures, the head's pending rows) is the load's, made before its seal.
pub fn ledgerTerms(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?ledger.RequestTerms {
    _ = .{ kv_bits, chunk };
    const c = config.nemochonk orelse return null;
    const mtp_on = config.stream_mtp_head and c.mtpDepth() > 0;
    const dsa_layers: u64 = c.countMixer(.dsa);
    const head_rate: u64 = if (mtp_on) headBytesPerToken(&c) else 0;
    const rate = heldRate(kvBytesPerToken(&c) +| head_rate);
    const g = c.gdp;
    const gdp_layers: u64 = c.countMixer(.gdp);
    const conv: u64 = pool_class.poolBytes(@as(usize, g.convTail()) * g.convDim() * 2);
    const ssm: u64 = pool_class.poolBytes(@intCast(g.stateBytes()));
    // Two buffers a DSA cache (K/V and index rows, a placeholder on an unindexed layer), the head's two.
    const buffers: u64 = 2 * dsa_layers + if (mtp_on) @as(u64, 2) else 0;
    const gdp_state = gdp_layers *| (conv +| ssm);
    return .{
        .per_token = rate,
        .fixed = gdp_state +| buffers *| pool_class.page_bytes +| head_extra_rows *| heldRate(head_rate),
        // A prefill restore point (`nemochonk_prefix.capture`) copies the DSA rows written so far and keeps the GDP
        // arrays it shares, which the next planned forward then copies (`Model.prepareRequest`): a request holds a
        // copy of its state beside it, and the GDP state of each point it keeps.
        .points = @as(u64, prefix_controller.default_checkpoint_cap) *| gdp_state,
        .copy_cap = std.math.maxInt(u64),
    };
}

const testing = std.testing;

test "nemochonk bill: release rows are 528 + 132 bytes on each of the 8 DSA layers and the GDP state is fixed" {
    const c = try nemochonk_config.parseText(@import("nemochonk_fixtures.zig").config);
    try testing.expectEqual(@as(u64, 528), kvRowBytes(c.dsa, c.head_dim));
    try testing.expectEqual(@as(u64, 132), indexRowBytes(c.dsa));
    try testing.expectEqual(@as(u64, 8 * (528 + 132)), kvBytesPerToken(&c));
    // 32 layers of (3 * 16896 * 2 + 24 * 64 * 128 * 4) bytes.
    try testing.expectEqual(@as(u64, 32 * (3 * 16896 * 2 + 24 * 64 * 128 * 4)), gdpStateBytes(&c));
}
