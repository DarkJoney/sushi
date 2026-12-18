//! What the shared Sushi Cooler contract (`src/cooler_contract_test.zig`) asks of a NemoChonk load: its tiny raw
//! fixture (`NEMOCHONK_BF16_TINY`, written by `tests/dump_nemochonk_fixtures.py tiny`), oracle prompt, and region
//! ownership audit.
const std = @import("std");
const model_mod = @import("../model.zig");
const Trunk = @import("../trunk.zig").Trunk;
const contract_util = @import("../arch/contract_util.zig");

pub const fixtures = [_][:0]const u8{"NEMOCHONK_BF16_TINY"};

pub const openTurn = @import("../test_support.zig").openTurn;

/// Every NemoChonk load runs on Sushi Cooler: there is no MLX arm to opt out to.
pub const mlx_arm = false;

/// A forward reads out its last row alone (`nemochonk_model.Want.last`).
pub const reads_out_last_row_only = true;

/// A test load keeps its experts resident, and the MTP head where the fixture ships it.
pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
    config.expert_streaming = false;
    config.stream_mtp_head = @import("nemochonk_load.zig").shipsHead(std.Io.Threaded.global_single_threaded.io(), a, dir);
}

/// The oracle prompt ids (allocated with `a`), read before any load; falls back to seeded ids when no oracle exists.
pub fn prompt(a: std.mem.Allocator, dir: []const u8) ![]u32 {
    return contract_util.oraclePrompt(a, dir, null, 32, 0x4e3c, error.NemochonkOracleIds);
}

/// Counts model weights held outside an owned region: must be zero on a Cooler load.
pub fn weightsOutsideRegions(xfm: *Trunk) !usize {
    const w = xfm.arch_state.nemochonk.weights orelse return error.NemochonkModelMissing;
    return contract_util.weightsMapOutsideRegions(w);
}

/// Whether the load holds the MTP head.
pub fn headLoaded(xfm: *Trunk) bool {
    return xfm.arch_state.nemochonk.drafter != null;
}

/// Whether a verify row is its serial step's bytes, so a greedy round says greedy's tokens: every verify row runs
/// alone (`nemochonk_drafter.Hooks.widthExact`).
pub fn specIsGreedy(config: *const model_mod.ModelConfig) bool {
    _ = config;
    return true;
}

/// `n` greedy tokens over `ids` in MTP rounds, every round width swept: the spec path a request takes.
pub fn specTokens(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32) !std.ArrayList(u32) {
    return specTokensWith(a, xfm, ids, n, .{ .temperature = 0.0 });
}

/// `specTokens` under `sampling`.
pub fn specTokensWith(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams) !std.ArrayList(u32) {
    return specRounds(a, xfm, ids, n, sampling, .sweep);
}

/// `specTokensWith`, every round verifying `depth` drafts. A depth past the head's chain clamps to it, as a served
/// `--mtp-max-depth` does (`drafter_rows.Range.of`): no verify is wider than the chain.
pub fn specTokensAt(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams, depth: u32) !std.ArrayList(u32) {
    const chain = @import("nemochonk_mtp.zig").stageBlock(xfm);
    return specRounds(a, xfm, ids, n, sampling, contract_util.drafterDiagForDepth(@min(depth, chain)));
}

fn specRounds(a: std.mem.Allocator, xfm: *Trunk, ids: []const u32, n: u32, sampling: @import("../sampler.zig").SamplingParams, diag: @import("../drafter_rows.zig").Diag) !std.ArrayList(u32) {
    if (xfm.arch_state.nemochonk.drafter == null) return error.SkipZigTest;
    return contract_util.collectSpecTokens(a, xfm, ids, n, sampling, .{ .drafter_enabled = true }, diag, @import("nemochonk_drafter.zig").nextDrafterRound);
}
