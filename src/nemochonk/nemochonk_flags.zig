//! NemoChonk's launch face (the `flags` slot of `arch.zig`): its words for `--think`, the KV widths it takes, and the
//! MTP chain's depth cap. The sparse-attention cache keeps the width the checkpoint declares (`dsa.fp8_kv_cache`: FP8
//! rows with power-of-two block scales, as the reference); `--kv-quant` does not change it.
const std = @import("std");
const kv_quant = @import("../kv_quant.zig");
const model = @import("../model.zig");
const arch_flags = @import("../arch/flags.zig");

pub const think_rank = 4;
pub const think_help = "NemoChonk low|high|max;\n";
pub const think_refusal = "NemoChonk low|high|max";

/// The MTP head's chain is the checkpoint's depth (3): a deeper `--mtp-max-depth`/`--mtp-min-depth` is refused.
pub fn mtpDepthCap(config: *const model.ModelConfig) ?arch_flags.MtpDepthCap {
    const c = config.nemochonk orelse return null;
    if (c.mtpDepth() == 0) return null;
    return .{ .max_depth = c.mtpDepth(), .label = "NemoChonk's MTP chain" };
}

/// The `kv_quant` spellings the settings page may keep for NemoChonk: off and the engine default, both of which
/// leave the cache at the checkpoint's width.
pub const kv_quant_choices = [_][]const u8{ "off", "0", "16", "8" };

/// Whether NemoChonk takes `kv`: off or the engine default (the cache keeps the checkpoint's width either way).
pub fn storesKv(kv: kv_quant.KVQuantConfig) bool {
    return kv.scheme == .off or std.meta.eql(kv, kv_quant.KVQuantConfig.engine_default);
}

/// A saved width is ignored with this line; a launch flag naming one is refused with it.
pub fn kvQuantRequestRefusal(kv: kv_quant.KVQuantConfig) ?[]const u8 {
    if (storesKv(kv)) return null;
    return "NemoChonk's sparse-attention cache keeps the width its checkpoint declares (FP8 at release); --kv-quant does not apply.";
}

test "nemochonk flags: kv_quant_choices are exactly the spellings the cache takes, others are refused by name" {
    for ([_][]const u8{ "off", "0", "16", "4", "6", "8" }) |spelling| {
        const kv = kv_quant.KVQuantConfig.fromJsonValue(.{ .string = spelling }).?;
        var listed = false;
        for (kv_quant_choices) |c| listed = listed or std.mem.eql(u8, c, spelling);
        try std.testing.expectEqual(storesKv(kv), listed);
        try std.testing.expectEqual(storesKv(kv), kvQuantRequestRefusal(kv) == null);
    }
}
