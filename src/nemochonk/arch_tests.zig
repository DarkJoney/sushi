//! The test files of `src/nemochonk/`, read by `src/tests_nemochonk.zig` and `src/tests_host_bills.zig`. One
//! `@import("<file>.zig"),` a line: build.zig reads `host_tests` as text.

/// The test files the MLX root runs for this arch.
pub const tests = .{
    @import("arch.zig"),
    @import("nemochonk_wide.zig"),
    @import("nemochonk_gdp.zig"),
    @import("nemochonk_dsa.zig"),
    @import("nemochonk_norm.zig"),
    @import("nemochonk_fp8mm.zig"),
    @import("nemochonk_route.zig"),
    @import("nemochonk_moe.zig"),
    @import("nemochonk_load.zig"),
    @import("nemochonk_model.zig"),
    @import("nemochonk_contract.zig"),
    @import("nemochonk_oracle_test.zig"),
    @import("nemochonk_kld.zig"),
    @import("nemochonk_mtp.zig"),
    @import("nemochonk_vision.zig"),
    @import("nemochonk_media.zig"),
    @import("nemochonk_prefix.zig"),
    @import("nemochonk_head.zig"),
    @import("nemochonk_experts.zig"),
    @import("nemochonk_stq.zig"),
    @import("nemochonk_calib.zig"),
};

/// The MLX-free test files `src/tests_host_bills.zig` runs for this arch.
pub const host_tests = .{
    @import("nemochonk_config.zig"),
    @import("nemochonk_census.zig"),
    @import("nemochonk_chat.zig"),
    @import("nemochonk_canon.zig"),
    @import("nemochonk_bill.zig"),
    @import("nemochonk_flags.zig"),
    @import("nemochonk_media_pre.zig"),
};
