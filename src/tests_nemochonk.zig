// Test root for the `nemochonk` domain (`test-nemochonk`).
// Run with: zig build test -Dmodel=nemochonk -Dtest-step=test-nemochonk

// src/exl3 and src/encoder reach these through `mlx_host`.
pub const mlx = @import("mlx.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const has_nemochonk = true;
pub const nemochonk_config = @import("nemochonk/nemochonk_config.zig");
pub const nemochonk_census = @import("nemochonk/nemochonk_census.zig");

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    inline for (@import("nemochonk/arch_tests.zig").tests) |file| _ = file;
}
