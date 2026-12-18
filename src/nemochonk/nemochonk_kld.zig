//! What `sushi kld` asks of NemoChonk (`arch.zig` `kld`, reached through `src/arch/offline.zig`). `capture` and
//! `compare` run the generic path over the Cooler forward; the teacher is the torch reference of the upstream math
//! (`tests/nemochonk_kld_teacher.py`), scored with the checkpoint's own cache width. Options the forward cannot honor
//! are refused by name before load instead of producing a fixture that silently lacks them.
const std = @import("std");
const kld = @import("../kld.zig");
const kv_quant = @import("../kv_quant.zig");
const model = @import("../model.zig");
const nemochonk_flags = @import("nemochonk_flags.zig");

/// `sushi kld capture --layer-major`: the experts' calibration capture `bento pack --capture` rounds against.
pub const tryRun = @import("nemochonk_calib.zig").tryRun;

/// Launch options NemoChonk cannot honor, refused by name before load.
pub fn refuse(config: *const model.ModelConfig, opts: kld.Options) !void {
    _ = config;
    // The cache keeps the checkpoint's width; a named one would be stamped into the fixture but never stored.
    if (opts.kv_quant_given and !nemochonk_flags.storesKv(opts.kv_quant_config)) return error.NemoChonkKvQuantUnsupported;
    if (!opts.qwen_gdn_f32) return error.NemoChonkHasNoQwenGdnState;
    // The forward does not report its block boundaries (three residual streams), nor expert activations.
    if (opts.hidden_out.len > 0) return error.NemoChonkHiddenCaptureUnsupported;
    if (opts.imatrix_out.len > 0) return error.NemoChonkImatrixCaptureUnsupported;
}

const testing = std.testing;

test "kld: nemochonk scores at the checkpoint cache width and refuses what its forward cannot honor by name" {
    const config = model.ModelConfig{ .model_type = "nemochonk" };
    try refuse(&config, .{});
    try refuse(&config, .{ .command = .compare });
    // `off` and the engine default leave the cache at the checkpoint's width; any other width is refused.
    for ([_][]const u8{ "off", "8" }) |spelling| {
        const kv = kv_quant.KVQuantConfig.fromJsonValue(.{ .string = spelling }).?;
        try refuse(&config, .{ .kv_quant_config = kv, .kv_quant_given = true });
    }
    for ([_][]const u8{ "6", "4" }) |spelling| {
        const kv = kv_quant.KVQuantConfig.fromJsonValue(.{ .string = spelling }).?;
        try testing.expectError(error.NemoChonkKvQuantUnsupported, refuse(&config, .{ .kv_quant_config = kv, .kv_quant_given = true }));
    }
    try testing.expectError(error.NemoChonkHasNoQwenGdnState, refuse(&config, .{ .qwen_gdn_f32 = false }));
    try testing.expectError(error.NemoChonkHiddenCaptureUnsupported, refuse(&config, .{ .hidden_out = "/x" }));
    try testing.expectError(error.NemoChonkImatrixCaptureUnsupported, refuse(&config, .{ .imatrix_out = "/x.safetensors" }));
}
