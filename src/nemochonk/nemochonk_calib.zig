//! NemoChonk's expert calibration capture (`sushi kld capture --layer-major`, through `arch.zig` `kld.tryRun`): every
//! prompt runs through the eager forward in serving-width chunks, and each MoE block's routed experts' input (the
//! latent `down(shortcut)` row, bf16, as the experts read it) and each token's top-k picks are appended to
//! `<out>/calib/` (`nemochonk_config.calib`). `bento pack --experts-mode stq --capture <out>/calib` rounds each expert's
//! `w1` against the Gram of the latent rows routed to it and its `w2` against the Gram of `relu(c tanh(w1 x / c))^2`
//! over the same rows. NemoChonk's latent rows are 768 wide, so the capture runs window by window over the served
//! load (its experts streamed as a request streams them) rather than layer by layer: no window's residual streams
//! are carried between layers. The capture is written to `calib.partial/` and renamed to `calib/` once its manifest
//! is down, so a `calib/` is always whole; an interrupted capture starts over.
const std = @import("std");
const kld = @import("../kld.zig");
const fixture_mod = @import("../kld_fixture.zig");
const model_parse = @import("../model_parse.zig");
const api = @import("../tensor/api.zig");
const nemochonk_config = @import("nemochonk_config.zig");
const nemochonk_model = @import("nemochonk_model.zig");

const calib = nemochonk_config.calib;
const Model = nemochonk_model.Model;

/// Appends each MoE block's latent rows and picks of an unplanned forward to that block's two files.
pub const Writer = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    top_k: usize,
    latent: usize,
    /// Per canonical block: its open `route-BB.u16` and `mlp-in-BB.bf16`, null where the block has no MoE.
    files: [nemochonk_config.max_blocks]?[2]std.Io.File = @splat(null),
    routes: std.ArrayList(u16) = .empty,
    /// Rows written to the first MoE block (every block sees the same tokens).
    tokens: u64 = 0,
    first_moe: usize,

    /// Creates the files of every MoE block of `c` in `dir`.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const nemochonk_config.Config) !Writer {
        if (c.moeLayerCount() == 0) return error.NemochonkCalibNoMoe;
        var w: Writer = .{ .io = io, .gpa = gpa, .top_k = c.moe.top_k, .latent = c.moe.latent, .first_moe = c.firstMoeLayer() };
        errdefer w.deinit();
        for (0..c.num_hidden_layers) |b| {
            if (!c.isMoeLayer(b)) continue;
            var nb: [2][32]u8 = undefined;
            const routes = try dir.createFile(io, try calib.routesFile(&nb[0], b), .{});
            errdefer routes.close(io);
            const rows = try dir.createFile(io, try calib.rowsFile(&nb[1], b), .{});
            w.files[b] = .{ routes, rows };
        }
        return w;
    }

    pub fn deinit(self: *Writer) void {
        for (&self.files) |*f| if (f.*) |pair| {
            for (pair) |file| file.close(self.io);
            f.* = null;
        };
        self.routes.deinit(self.gpa);
    }

    /// Syncs every file to the disk.
    pub fn sync(self: *Writer) !void {
        for (self.files) |f| if (f) |pair| for (pair) |file| try file.sync(self.io);
    }

    pub fn tap(self: *Writer) nemochonk_model.ExpertTap {
        return .{ .ctx = self, .f = onBlock };
    }

    fn onBlock(ctx: *anyopaque, block: usize, latent: api.Arr, picks: api.Arr) anyerror!void {
        const self: *Writer = @ptrCast(@alignCast(ctx));
        const pair = self.files[block] orelse return error.NemochonkCalibBlock;
        const x = try api.copyOwned(latent);
        defer api.free(x);
        const p = try api.copyOwned(picks);
        defer api.free(p);
        if (api.dtype(x) != .bfloat16 or api.dtype(p) != .uint32) return error.NemochonkCalibDtype;
        try api.evalAll(&.{ x, p });
        const rows = try api.data(u16, x);
        const ids = try api.data(u32, p);
        const t = ids.len / self.top_k;
        if (ids.len != t * self.top_k or rows.len != t * self.latent) return error.NemochonkCalibShape;
        try self.routes.resize(self.gpa, ids.len);
        for (self.routes.items, ids) |*o, id| o.* = std.math.cast(u16, id) orelse return error.NemochonkCalibShape;
        try pair[0].writeStreamingAll(self.io, std.mem.sliceAsBytes(self.routes.items));
        try pair[1].writeStreamingAll(self.io, std.mem.sliceAsBytes(rows));
        if (block == self.first_moe) self.tokens += t;
    }
};

/// Runs every prompt of `prompts` from a fresh request in chunks of `chunk` tokens, with `w` tapping each MoE block.
pub fn capture(m: *Model, w: *Writer, prompts: []const []const u32, chunk: usize) !void {
    const scope = api.enter(m.s);
    defer scope.end();
    m.expert_tap = w.tap();
    defer m.expert_tap = null;
    for (prompts) |ids| {
        if (ids.len == 0) return error.EmptyPrompt;
        m.reset();
        var at: usize = 0;
        while (at < ids.len) {
            const end = @min(ids.len, at + chunk);
            const logits = try m.forward(ids[at..end], null, .last);
            api.free(logits);
            at = end;
        }
    }
    m.reset();
}

/// `sushi kld capture --layer-major` on a raw NemoChonk checkpoint; false for any other model or command.
pub fn tryRun(a: std.mem.Allocator, io: std.Io, opts: kld.Options, out: *kld.Out) !bool {
    if (opts.command != .capture or !opts.layer_major) return false;
    {
        var cfg = try model_parse.parseConfig(io, a, opts.model_dir);
        defer cfg.deinit(a);
        if (cfg.nemochonk == null) return false;
    }
    // Layer-major batching, imatrix and head rows belong to the trunk-tap captures; this one has neither.
    if (opts.batch_windows != 0 or opts.imatrix_windows != 0 or opts.pause_file.len != 0 or opts.no_head_rows) return error.NemoChonkCalibFlagUnsupported;
    if (opts.mtp orelse false) return error.NemoChonkCalibMtpUnsupported;
    var src_dir = try std.Io.Dir.cwd().openDir(io, opts.model_dir, .{});
    defer src_dir.close(io);
    // The encoder rounds the raw checkpoint's experts, so the capture runs that checkpoint.
    const params = src_dir.readFileAlloc(io, "params.json", a, .limited(16 << 20)) catch |err|
        return if (err == error.FileNotFound) error.NemoChonkCalibNeedsRawCheckpoint else err;
    defer a.free(params);
    const sha = calib.paramsSha256(params);

    try @import("../io_util.zig").makeDirPath(io, opts.out_dir);
    var out_dir = try std.Io.Dir.cwd().openDir(io, opts.out_dir, .{});
    defer out_dir.close(io);
    if (out_dir.statFile(io, "calib", .{})) |_| return error.NemoChonkCalibExists else |err| if (err != error.FileNotFound) return err;
    out_dir.deleteTree(io, "calib.partial") catch {};
    try out_dir.createDirPath(io, "calib.partial");
    var dir = try out_dir.openDir(io, "calib.partial", .{});
    defer dir.close(io);

    const loaded = try kld.loadModel(io, a, opts);
    defer loaded.deinit();
    const m = loaded.xfm.arch_state.nemochonk.model orelse return error.NemochonkModelMissing;
    const c = &m.config;

    var prompts = try fixture_mod.loadPrompts(a, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    const ids = try a.alloc([]u32, prompts.items.len);
    var made: usize = 0;
    defer {
        for (ids[0..made]) |x| a.free(x);
        a.free(ids);
    }
    for (prompts.items, ids) |p, *x| {
        x.* = try kld.promptIds(a, loaded, opts, p);
        made += 1;
    }

    var w = try Writer.init(a, io, dir, c);
    defer w.deinit();
    const started = std.Io.Timestamp.now(io, .awake);
    try capture(m, &w, ids, kld.promptChunk(&loaded.config));
    try w.sync();

    const manifest = try std.json.Stringify.valueAlloc(a, calib.Manifest{
        .params_sha256 = &sha,
        .experts = c.moe.num_experts,
        .top_k = c.moe.top_k,
        .latent = c.moe.latent,
        .tokens = w.tokens,
        .prompts = opts.prompts,
        .prompt_count = ids.len,
    }, .{ .whitespace = .indent_2 });
    defer a.free(manifest);
    try dir.writeFile(io, .{ .sub_path = calib.manifest_file, .data = manifest });
    try out_dir.rename("calib.partial", out_dir, "calib", io);
    const secs = @as(f64, @floatFromInt(started.untilNow(io, .awake).nanoseconds)) / 1e9;
    out.print("nemochonk calibration: {d} prompts, {d} tokens, {d} MoE blocks into {s}/calib in {d:.1} s\n", .{ ids.len, w.tokens, c.moeLayerCount(), opts.out_dir, secs });
    return true;
}

const testing = std.testing;

/// The capture of `prompts` from the tiny raw fixture into `dir`: its token count.
fn captureTiny(a: std.mem.Allocator, io: std.Io, m: *Model, dir: std.Io.Dir, prompts: []const []const u32, chunk: usize) !u64 {
    var w = try Writer.init(a, io, dir, &m.config);
    defer w.deinit();
    try capture(m, &w, prompts, chunk);
    return w.tokens;
}

test "nemochonk calib: every MoE block holds each token's distinct in-range picks and latent row, and a prompt's rows do not depend on the prompt before it" {
    try api.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const fixture = std.mem.span(std.c.getenv("NEMOCHONK_BF16_TINY") orelse return error.SkipZigTest);
    // An eager forward runs outside any load's plan: a served load an earlier test holds would close the pool to it.
    @import("../test_rest.zig").releaseHeld();
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const was_own = api.engine.own_weights;
    api.engine.own_weights = true;
    defer api.engine.own_weights = was_own;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var fd = try std.Io.Dir.openDirAbsolute(io, fixture, .{});
    defer fd.close(io);
    const params = try fd.readFileAlloc(io, "params.json", a, .limited(1 << 20));
    defer a.free(params);
    const text = (try nemochonk_config.canonicalFromParams(a, params)).?;
    defer a.free(text);
    const c = try nemochonk_config.parseSlice(a, text);
    var cat = try @import("../checkpoint_catalog.zig").CheckpointCatalog.open(a, io, fixture);
    defer cat.deinit();
    var weights = try @import("nemochonk_load.zig").rawWeightsFromCatalog(a, &cat, &c, false, false);
    defer weights.deinit();
    const m = try Model.init(a, c, &weights, s);
    defer m.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "ab");
    try tmp.dir.createDirPath(io, "b");
    var ab = try tmp.dir.openDir(io, "ab", .{});
    defer ab.close(io);
    var b_dir = try tmp.dir.openDir(io, "b", .{});
    defer b_dir.close(io);
    const p_a = [_]u32{ 1, 17, 40, 41, 18, 3, 900, 901, 4 };
    const p_b = [_]u32{ 1, 57, 94, 131, 168, 205, 242, 279, 316, 353, 390 };
    // Chunks of 4 rows keep each forward on the decode-width expert path, so both captures run the same kernels.
    try testing.expectEqual(@as(u64, p_a.len + p_b.len), try captureTiny(a, io, m, ab, &.{ &p_a, &p_b }, 4));
    try testing.expectEqual(@as(u64, p_b.len), try captureTiny(a, io, m, b_dir, &.{&p_b}, 4));

    const k = c.moe.top_k;
    const lat = c.moe.latent;
    var blocks: usize = 0;
    for (0..c.num_hidden_layers) |blk| {
        if (!c.isMoeLayer(blk)) continue;
        blocks += 1;
        var nb: [2][32]u8 = undefined;
        const routes = try ab.readFileAlloc(io, try calib.routesFile(&nb[0], blk), a, .limited(1 << 20));
        defer a.free(routes);
        const rows = try ab.readFileAlloc(io, try calib.rowsFile(&nb[1], blk), a, .limited(1 << 24));
        defer a.free(rows);
        const n = p_a.len + p_b.len;
        try testing.expectEqual(n * k * 2, routes.len);
        try testing.expectEqual(n * lat * 2, rows.len);
        const ids = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(routes)));
        for (0..n) |t| {
            const pick = ids[t * k ..][0..k];
            for (pick, 0..) |e, i| {
                try testing.expect(e < c.moe.num_experts);
                try testing.expect(std.mem.indexOfScalar(u16, pick[i + 1 ..], e) == null);
            }
        }
        var nonzero = false;
        for (std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(rows)))) |v| {
            const f: f32 = @bitCast(@as(u32, v) << 16);
            try testing.expect(std.math.isFinite(f));
            nonzero = nonzero or f != 0;
        }
        try testing.expect(nonzero);
        // The second prompt's rows are those it writes alone: each prompt starts from a fresh request.
        const routes_b = try b_dir.readFileAlloc(io, try calib.routesFile(&nb[0], blk), a, .limited(1 << 20));
        defer a.free(routes_b);
        const rows_b = try b_dir.readFileAlloc(io, try calib.rowsFile(&nb[1], blk), a, .limited(1 << 24));
        defer a.free(rows_b);
        try testing.expectEqualSlices(u8, routes_b, routes[p_a.len * k * 2 ..]);
        try testing.expectEqualSlices(u8, rows_b, rows[p_a.len * lat * 2 ..]);
    }
    try testing.expectEqual(@as(usize, c.moeLayerCount()), blocks);
}
