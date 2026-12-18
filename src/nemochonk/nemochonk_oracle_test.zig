//! NemoChonk's tiny raw checkpoint (`NEMOCHONK_BF16_TINY`, `tests/dump_nemochonk_fixtures.py tiny`) against the
//! official PyTorch reference's logits: whole prompts and row by row through one request's state. The same reference
//! checks `bento pack` packs: the tiny's native pack (`NEMOCHONK_NATIVE_TINY`) to the raw checkpoint's tolerance, and
//! the STQ pack of a tiny whose experts sit on the STQ grid (`--expert-dim 128`, `NEMOCHONK_STQ_TINY`) to its rounding.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const model_weights = @import("../model_weights.zig");
const Model = @import("nemochonk_model.zig").Model;

const testing = std.testing;

fn tinyOracle(a: std.mem.Allocator, dir: []const u8) !model_weights.Weights {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/oracle.safetensors", .{dir}, 0);
    defer a.free(path);
    var w = model_weights.Weights.init(a);
    errdefer w.deinit();
    try model_weights.loadSafetensorsFile(a, &w, path.ptr, api.stream(), true);
    return w;
}

fn expectRowsNear(got: []const f32, want: []const f32, vocab: usize, what: []const u8) !void {
    const rows = want.len / vocab;
    var bad = false;
    for (0..rows) |r| {
        const g = got[r * vocab ..][0..vocab];
        const w = want[r * vocab ..][0..vocab];
        var worst: f32 = 0;
        var scale: f32 = 1;
        for (g, w) |x, y| {
            worst = @max(worst, @abs(x - y));
            scale = @max(scale, @abs(y));
        }
        if (worst > 2e-2 * scale or std.mem.indexOfMax(f32, g) != std.mem.indexOfMax(f32, w)) {
            std.debug.print("nemochonk tiny {s}: row {d} max diff {d} of {d}, argmax {d} vs {d}\n", .{ what, r, worst, scale, std.mem.indexOfMax(f32, g), std.mem.indexOfMax(f32, w) });
            bad = true;
        }
    }
    if (bad) return error.TestExpectedApproxEqAbs;
}

/// Relative RMS error of each row of `got` against `want`, the worst row's.
fn worstRowRms(got: []const f32, want: []const f32, vocab: usize) f64 {
    var worst: f64 = 0;
    for (0..want.len / vocab) |r| {
        var num: f64 = 0;
        var den: f64 = 0;
        for (got[r * vocab ..][0..vocab], want[r * vocab ..][0..vocab]) |x, y| {
            num += (@as(f64, x) - y) * (@as(f64, x) - y);
            den += @as(f64, y) * y;
        }
        worst = @max(worst, @sqrt(num / @max(den, 1e-30)));
    }
    return worst;
}

const Source = enum { raw, pack };
const Bar = enum { reference, stq };

fn checkTiny(dir: []const u8, source: Source, bar: Bar) !void {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const was_own = mlx.engine.own_weights;
    mlx.engine.own_weights = true;
    defer mlx.engine.own_weights = was_own;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const catalog_mod = @import("../checkpoint_catalog.zig");
    var cat = try catalog_mod.CheckpointCatalog.open(a, io, dir);
    defer cat.deinit();
    var mcfg = try @import("../model_parse.zig").parseConfig(io, a, dir);
    defer mcfg.deinit(a);
    const c = mcfg.nemochonk orelse return error.NemochonkConfigMissing;
    try testing.expectEqual(bar == .stq, c.expert_dec != null);
    var w = switch (source) {
        .raw => try @import("nemochonk_load.zig").rawWeightsFromCatalog(a, &cat, &c, false, false),
        .pack => try @import("nemochonk_load.zig").weightsFromCatalog(a, &cat, &mcfg, false),
    };
    defer w.deinit();
    var oracle = try tinyOracle(a, dir);
    defer oracle.deinit();

    const m = try Model.init(a, c, &w, s);
    defer m.deinit();
    const vocab: usize = c.vocab_size;
    for ([_][]const u8{ "short", "long" }) |name| {
        var buf: [64]u8 = undefined;
        const ids_arr = oracle.get(try std.fmt.bufPrint(&buf, "{s}.ids", .{name})).?;
        const ids_i = try api.data(i32, ids_arr);
        const ids = try a.alloc(u32, ids_i.len);
        defer a.free(ids);
        for (ids, ids_i) |*o, i| o.* = @intCast(i);
        const want_arr = oracle.get(try std.fmt.bufPrint(&buf, "{s}.fp8kv.logits", .{name})).?;
        const want = try api.data(f32, want_arr);

        m.reset();
        const all = try m.forward(ids, null, .all);
        defer api.free(all);
        try api.eval(all);
        const whole = try api.data(f32, all);
        switch (bar) {
            .reference => try expectRowsNear(whole, want, vocab, name),
            // The tiny's random K4 experts, rounded against an identity Hessian, move each row's logits by about a
            // third of their RMS (routed scale 3.16 through eight blocks); a swapped, transposed or misdecoded bank
            // leaves logits unrelated to the reference's, a relative error near or above one.
            .stq => {
                const err = worstRowRms(whole, want, vocab);
                if (!(err < 0.5)) std.debug.print("nemochonk tiny STQ {s}: worst row relative RMS {d}\n", .{ name, err });
                try testing.expect(err < 0.5);
            },
        }

        m.reset();
        const rows = try a.alloc(f32, want.len);
        defer a.free(rows);
        for (ids, 0..) |_, r| {
            const one = try m.forward(ids[r .. r + 1], null, .last);
            defer api.free(one);
            try api.eval(one);
            @memcpy(rows[r * vocab ..][0..vocab], try api.data(f32, one));
        }
        // Row by row follows the whole prompt (the STQ pack's own logits, the reference's otherwise).
        try expectRowsNear(rows, if (bar == .stq) whole else want, vocab, name);
    }
}

test "nemochonk model: the tiny raw checkpoint's logits follow the official reference, whole and row by row" {
    try api.requireGpu();
    try checkTiny(std.mem.span(std.c.getenv("NEMOCHONK_BF16_TINY") orelse return error.SkipZigTest), .raw, .reference);
}

test "nemochonk model: the tiny native pack's logits follow the official reference, whole and row by row" {
    try api.requireGpu();
    try checkTiny(std.mem.span(std.c.getenv("NEMOCHONK_NATIVE_TINY") orelse return error.SkipZigTest), .pack, .reference);
}

test "nemochonk model: the tiny STQ pack serves its rounded experts near the official reference, whole and row by row" {
    try api.requireGpu();
    try checkTiny(std.mem.span(std.c.getenv("NEMOCHONK_STQ_TINY") orelse return error.SkipZigTest), .pack, .stq);
}
