//! NemoChonk precompiled custom kernels catalog (`sushi.metallib`).
//!
//! Pure Zig: imports no MLX, Metal, or Apple framework symbols so `gen-metallib` compiles it directly.
//! Function-constant-first: tiny and release geometries share the same precompiled functions.
const custom = @import("../tensor/metallib_custom.zig");

pub const specs: []const custom.KernelSpec = @import("nemochonk_wide.zig").specs ++
    @import("nemochonk_gdp.zig").specs ++
    @import("nemochonk_dsa.zig").specs ++
    @import("nemochonk_norm.zig").specs ++
    @import("nemochonk_fp8mm.zig").specs ++
    @import("nemochonk_route.zig").specs ++
    @import("nemochonk_moe.zig").specs ++
    @import("nemochonk_vision.zig").specs ++
    @import("nemochonk_head.zig").specs ++
    @import("nemochonk_experts.zig").specs;
