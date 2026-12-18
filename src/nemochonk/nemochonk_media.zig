//! NemoChonk media slot (`arch/media.zig`): the Pixtral tower (`nemochonk_vision.zig`) and mistral_common's image
//! processor (`nemochonk_media_pre.zig`). An image decodes itself into a normalized CHW F32 plane of whole merged cells
//! (`decodeImage`); its template `[IMG]` expands to `rows` rows of `cols` `[IMG]` ids, `[IMG_BREAK]` closing each row
//! and `[IMG_END]` the last (`expandImage`). The tower writes one BF16 row per `[IMG]` into the request's media buffer
//! (`encodeInto`); the model replaces the embedding of every `[IMG]` id, in prompt order, by the next row (`splice`),
//! while the delimiters stay text. A config without a `vision_encoder` claims no media.
const std = @import("std");
const api = @import("../tensor/api.zig");
const chat = @import("../chat.zig");
const log = @import("../log.zig");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const arch_media = @import("../arch/media.zig");
const encode_media = @import("../tensor/plan/plan_api.zig").encode_media;
const Ops = @import("../mlx_ops.zig").Ops;
const nemochonk_config = @import("nemochonk_config.zig");
const nemochonk_vision = @import("nemochonk_vision.zig");
const media_pre = @import("nemochonk_media_pre.zig");
const Arr = api.Arr;

pub const mode = .nemochonk;

pub const Tower = struct {
    tower: nemochonk_vision.Tower,

    pub fn deinit(self: *Tower) void {
        self.tower.deinit();
    }

    /// The tower runs on the Sushi Cooler engine stream.
    pub fn ownStream(_: *const Tower) ?api.Stream {
        return api.stream();
    }

    /// A request's `[1, rows, text_hidden]` BF16 media buffer, one row per `[IMG]` id of its images.
    pub fn makeMedia(self: *Tower, rows: usize) !Arr {
        return encode_media.makeMedia(self.tower.text_hidden, rows, .bfloat16);
    }

    /// Encodes one image, `pixels` the CHW F32 bytes `decodeImage` made over a `grid_h` x `grid_w` patch grid, into
    /// `media` from row `row0`.
    pub fn encodeInto(self: *Tower, _: *@import("../trunk.zig").Trunk, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        return encode_media.runInto(*const Tower, null, "[nemochonk-vision]", self, media, row0, pixels, grid_h, grid_w, encodeRows);
    }

    /// CHW F32 pixels `[3, H, W]` (or any shape of that many values) of a `grid_h` x `grid_w` patch grid ->
    /// `[1, rows, text_hidden]` BF16; the caller owns it.
    pub fn forward(self: *Tower, patches: Arr, grid_h: u32, grid_w: u32) !Arr {
        const s = api.stream();
        const scope = api.enter(s);
        defer scope.end();
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const rows = try self.encodeArr(&o, patches, grid_h, grid_w);
        const out = try o.result(rows);
        errdefer api.free(out);
        try api.eval(out);
        return out;
    }

    fn encodeArr(self: *const Tower, o: *Ops, pixels: Arr, grid_h: u32, grid_w: u32) !Arr {
        const p = self.tower.v.patch_size;
        const px = try o.reshape(pixels, &.{ 3, @intCast(grid_h * p), @intCast(grid_w * p) });
        const rows = try self.tower.encode(o, px);
        const rs = api.getShape(rows);
        return o.reshape(rows, &.{ 1, rs[0], rs[1] });
    }

    fn encodeRows(self: *const Tower, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const p: usize = self.tower.v.patch_size;
        if (pixels.len != 3 * @as(usize, grid_h) * p * grid_w * p * @sizeOf(f32)) return error.NemochonkVisionShape;
        const s = api.stream();
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const pa = try o.own(try api.newData(pixels.ptr, &.{@intCast(pixels.len / @sizeOf(f32))}, .float32));
        try encode_media.writeRows(media, row0, try self.encodeArr(&o, pa, grid_h, grid_w), self.tower.text_hidden, s);
    }

    /// Makes every pipeline an image encode launches before the load seals: the smallest image and one whose
    /// patches span two attention steps at an unaligned count.
    fn warm(self: *const Tower, gpa: std.mem.Allocator) !void {
        const v = self.tower.v;
        var key_buf: [96]u8 = undefined;
        const key = std.fmt.bufPrint(&key_buf, "nemochonk/bf16/{d}.{d}.{d}.{d}.{d}/w1", .{ v.hidden_size, v.num_attention_heads, v.intermediate_size, v.patch_size, self.tower.text_hidden }) catch unreachable;
        const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
        if (cooler_pipelines.takeVisionWarmMarker(key)) return;
        const making = @import("../arch/handle.zig").making(true).?;
        defer making.end();
        const cell = v.patch_size * v.spatial_merge_size;
        const s = api.stream();
        for ([_][2]u32{ .{ 1, 1 }, .{ 8, 9 } }) |g| {
            const ph = g[0] * cell;
            const pw = g[1] * cell;
            const zeros = try gpa.alloc(f32, 3 * @as(usize, ph) * pw);
            defer gpa.free(zeros);
            @memset(zeros, 0);
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const pa = try o.own(try api.newData(zeros.ptr, &.{ 3, @intCast(ph), @intCast(pw) }, .float32));
            try api.eval(try self.tower.encode(&o, pa));
        }
        api.engine.trim();
        cooler_pipelines.recordVisionWarmMarker(key);
    }
};

fn ownOf(config: *const model.ModelConfig) ?nemochonk_config.Config {
    const c = config.nemochonk orelse return null;
    return if (c.vision != null) c else null;
}

pub fn claims(config: *const model.ModelConfig) bool {
    return ownOf(config) != null;
}

/// `max_pixels` carries the longest side as its square (`image_size^2`).
pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    const v = (ownOf(config) orelse return .{}).vision.?;
    return .{
        .mode = .nemochonk,
        .patch = v.patch_size,
        .tps = 1,
        .merge = v.spatial_merge_size,
        .max_pixels = v.image_size * v.image_size,
    };
}

pub fn initTower(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
    const c = ownOf(&config) orelse return error.MissingVisionWeights;
    if (weights.get("vision_encoder.patch_conv.weight") == null) return error.MissingVisionWeights;
    var t: Tower = .{ .tower = try nemochonk_vision.Tower.init(allocator, c, weights) };
    errdefer t.deinit();
    try t.warm(allocator);
    const v = c.vision.?;
    log.info("Vision encoder: NemoChonk Pixtral ViT (depth={d}, width={d}, heads={d}, patch={d}, max side={d}, out_hidden={d})\n", .{
        v.num_hidden_layers, v.hidden_size, v.num_attention_heads, v.patch_size, v.image_size, c.hidden_size,
    });
    return t;
}

/// Peak GPU bytes one encode of `patches` patches holds: a layer's activations (its scratch `Ops` keeps them to the
/// layer's end), one attention step's F32 scores, softmax and BF16 probabilities, the rotary table and the merged
/// adapter rows, plus the bill margin.
pub fn scratchBytes(config: *const model.ModelConfig, patches: u64) u64 {
    const c = ownOf(config) orelse return 0;
    if (patches == 0) return 0;
    const v = c.vision.?;
    const d: u64 = v.hidden_size;
    const inter: u64 = v.intermediate_size;
    const heads: u64 = v.num_attention_heads;
    const t: u64 = c.hidden_size;
    const q_rows = @min(patches, nemochonk_vision.attn_query_rows);
    // x, h, q/kt (F32), v, context, out-proj, y, h2, down-proj, sum: 24 bytes per patch and channel.
    const layer = patches * d * 24 + patches * inter * 2 * 3;
    const attn = heads * q_rows * patches * (4 + 4 + 2);
    const table = patches * v.headDim() * 4;
    const merged = patches / 4 * (4 * d * 2 + t * 2 * 3);
    return layer + attn + table + merged + @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}

fn cfgOf(vp: chat.VisionPreproc) media_pre.Cfg {
    return .{ .patch_size = vp.patch, .image_size = std.math.sqrt(vp.max_pixels), .spatial_merge_size = vp.merge };
}

/// Patches of the largest image: both sides at `image_size` rounded up to whole cells.
pub fn maxImagePatches(vp: chat.VisionPreproc) u64 {
    const side = std.math.sqrt(vp.max_pixels);
    const cell = vp.patch * vp.merge;
    if (cell == 0 or side == 0) return 0;
    const per_side: u64 = (side + cell - 1) / cell * vp.merge;
    return per_side * per_side;
}

pub fn planImage(vp: chat.VisionPreproc, src_w: u32, src_h: u32) ?arch_media.ImagePlan {
    const g = media_pre.plan(src_w, src_h, cfgOf(vp)) catch return null;
    return .{ .width = g.pixel_w, .height = g.pixel_h, .grid_h = g.pixel_h / vp.patch, .grid_w = g.pixel_w / vp.patch };
}

/// Resizes and normalizes RGB8 `rgb` into the CHW F32 bytes `Tower.encodeInto` reads.
pub fn decodeImage(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, vp: chat.VisionPreproc) ?chat.ImageData {
    const g = media_pre.plan(src_w, src_h, cfgOf(vp)) catch return null;
    const bytes = allocator.alloc(u8, g.pixelCount() * @sizeOf(f32)) catch return null;
    const floats = @as([*]align(1) f32, @ptrCast(bytes.ptr))[0..g.pixelCount()];
    media_pre.pixels(allocator, rgb, src_w, src_h, g, floats) catch {
        allocator.free(bytes);
        return null;
    };
    log.info("  Decoded {d}x{d} image → nemochonk {d}x{d} cells ({d} tokens, resized {d}x{d})\n", .{ src_w, src_h, g.rows, g.cols, g.tokenCount(), g.pixel_w, g.pixel_h });
    return .{ .pixels = bytes, .width = g.pixel_w, .height = g.pixel_h, .grid_h = g.pixel_h / vp.patch, .grid_w = g.pixel_w / vp.patch };
}

/// Expands the template's one `[IMG]` into the image's rows (mistral_common `ImageEncoder`); one placed item spans
/// them, `rows` its `[IMG]` count and `token_len` the delimiters too. Returns the tower rows the image takes.
pub fn expandImage(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u32),
    items: anytype,
    config: *const model.ModelConfig,
    _: anytype,
    im: chat.ImageData,
    _: u32,
) !usize {
    const v = (ownOf(config) orelse return error.MediaLayoutUnsupported).vision.?;
    const m = v.spatial_merge_size;
    if (im.grid_h == 0 or im.grid_w == 0 or im.grid_h % m != 0 or im.grid_w % m != 0) return error.MediaLayoutUnsupported;
    const cell = v.patch_size * m;
    const g: media_pre.Grid = .{ .rows = im.grid_h / m, .cols = im.grid_w / m, .pixel_w = im.grid_w / m * cell, .pixel_h = im.grid_h / m * cell };
    const cfg: media_pre.Cfg = .{
        .patch_size = v.patch_size,
        .image_size = v.image_size,
        .spatial_merge_size = m,
        .image_token_id = v.image_token_id,
        .image_break_token_id = v.image_break_token_id,
        .image_end_token_id = v.image_end_token_id,
    };
    try items.append(allocator, .{ .kind = .image, .start = out.items.len, .rows = g.embedRows(), .token_len = g.tokenCount() });
    try media_pre.tokenIds(cfg, g, try out.addManyAsSlice(allocator, g.tokenCount()));
    return g.embedRows();
}

/// Image rows a forward over `ids` splices from `rows` (`[1, R, hidden]` or `[R, hidden]`) starting at row `offset`.
pub const VisionRows = struct { rows: Arr, offset: usize = 0 };

/// Whether `ids` holds an `[IMG]` with a row left in `image`.
pub fn splices(ids: []const u32, image_token_id: u32, hidden: usize, image: ?VisionRows) bool {
    const vr = image orelse return false;
    return vr.offset < api.size(vr.rows) / hidden and std.mem.indexOfScalar(u32, ids, image_token_id) != null;
}

/// `text [ids.len, hidden]` (the token embeddings) with the k-th `[IMG]` of `ids` replaced by row `offset + k` of
/// `image.rows`, cast to `text`'s dtype; owned by `o`. Refuses a chunk with more `[IMG]` ids than rows left.
pub fn splice(o: *Ops, gpa: std.mem.Allocator, text: Arr, ids: []const u32, image_token_id: u32, image: VisionRows) !Arr {
    const ts = api.getShape(text);
    if (ts.len != 2 or ts[0] != ids.len) return error.NemochonkImageSplice;
    const hidden: usize = @intCast(ts[1]);
    if (api.size(image.rows) % hidden != 0) return error.NemochonkImageSplice;
    const total = api.size(image.rows) / hidden;
    const count = std.mem.count(u32, ids, &.{image_token_id});
    if (count == 0) return text;
    if (image.offset + count > total) return error.NemochonkImageSplice;
    const flat = try o.reshape(image.rows, &.{ @intCast(total), @intCast(hidden) });
    const picked = try o.cast(try o.slice(flat, 0, @intCast(image.offset), @intCast(image.offset + count)), api.dtype(text));
    const idx = try gpa.alloc(u32, ids.len);
    defer gpa.free(idx);
    var k: u32 = 0;
    for (ids, idx, 0..) |id, *dst, i| {
        if (id == image_token_id) {
            dst.* = @intCast(ids.len + k);
            k += 1;
        } else dst.* = @intCast(i);
    }
    const idx_arr = try o.own(try api.newData(idx.ptr, &.{@intCast(ids.len)}, .uint32));
    return o.take(try o.concat(&.{ text, picked }, 0), idx_arr, 0);
}

pub fn testConfig() model.ModelConfig {
    return model_parse.parseConfigFromJson(std.testing.allocator, @import("nemochonk_fixtures.zig").config) catch unreachable;
}

// ── Tests ─────────────────────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

const Placed = struct { kind: chat.MediaPart.Kind, start: usize, rows: usize, token_len: usize = 0 };

test "nemochonk media: a 100x37 image plans 2x4 cells and expands to [IMG] rows closed by [IMG_BREAK] and [IMG_END]" {
    const a = testing.allocator;
    const config = testConfig();
    try testing.expect(claims(&config));
    const vp = preproc(&config);
    try testing.expectEqual(arch_media.Mode.nemochonk, vp.mode);
    try testing.expectEqual(@as(u64, 110 * 110), maxImagePatches(vp));
    try testing.expectEqual(@as(usize, 55 * 55), arch_media.maxImageRows(vp));

    const plan = planImage(vp, 100, 37).?;
    try testing.expectEqual(arch_media.ImagePlan{ .width = 112, .height = 56, .grid_h = 4, .grid_w = 8 }, plan);
    try testing.expectEqual(@as(usize, 8), arch_media.imageRows(&config, vp.merge, plan.grid_h, plan.grid_w));

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    var items: std.ArrayList(Placed) = .empty;
    defer items.deinit(a);
    try out.appendSlice(a, &.{ 1, 3 });
    const im: chat.ImageData = .{ .pixels = &.{}, .width = plan.width, .height = plan.height, .grid_h = plan.grid_h, .grid_w = plan.grid_w };
    try testing.expectEqual(@as(usize, 8), try expandImage(a, &out, &items, &config, null, im, 10));
    try testing.expectEqualSlices(u32, &.{ 1, 3, 10, 10, 10, 10, 12, 10, 10, 10, 10, 13 }, out.items);
    try testing.expectEqual(@as(usize, 1), items.items.len);
    try testing.expectEqual(Placed{ .kind = .image, .start = 2, .rows = 8, .token_len = 10 }, items.items[0]);
}

test "nemochonk media: decodeImage writes mistral_common's pixels and the patch grid the tower reads" {
    const a = testing.allocator;
    const config = testConfig();
    const vp = preproc(&config);
    const rgb = try media_pre.synthImage(a, 100, 37);
    defer a.free(rgb);
    const im = decodeImage(a, rgb, 37, 100, vp).?;
    defer a.free(im.pixels);
    try testing.expectEqual(@as(u32, 4), im.grid_h);
    try testing.expectEqual(@as(u32, 8), im.grid_w);
    const g = try media_pre.plan(100, 37, .{});
    const want = try a.alloc(f32, g.pixelCount());
    defer a.free(want);
    try media_pre.pixels(a, rgb, 100, 37, g, want);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), im.pixels);
}

test "nemochonk media: encodeInto writes an image's tower rows into the request buffer at its row offset" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var w = try nemochonk_vision.tinyWeights();
    defer w.deinit();
    var t: Tower = .{ .tower = try nemochonk_vision.Tower.init(testing.allocator, nemochonk_vision.tinyConfig(), &w) };
    defer t.deinit();

    var px: [3 * 56 * 84]f32 = undefined;
    for (&px, 0..) |*x, i| x.* = nemochonk_vision.tinyVal(7, i, 2);
    const pa = try api.newData(&px, &.{px.len}, .float32);
    defer api.free(pa);
    const want = try t.forward(pa, 4, 6);
    defer api.free(want);

    var media = try t.makeMedia(8);
    defer api.free(media);
    try t.encodeInto(undefined, &media, 1, std.mem.sliceAsBytes(&px), 4, 6);
    try testing.expectEqualSlices(c_int, &.{ 1, 8, 48 }, api.getShape(media));
    const got = try api.astype(media, .float32);
    defer api.free(got);
    const wf = try api.astype(want, .float32);
    defer api.free(wf);
    try api.evalAll(&.{ got, wf });
    const gv = try api.data(f32, got);
    try testing.expectEqualSlices(f32, try api.data(f32, wf), gv[48 .. 7 * 48]);
}

test "nemochonk media: splice puts the next tower rows at [IMG] ids only, across chunks" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    const a = testing.allocator;
    const hidden = 4;
    var text_v: [5 * hidden]f32 = undefined;
    for (&text_v, 0..) |*x, i| x.* = @floatFromInt(i);
    var rows_v: [3 * hidden]f32 = undefined;
    for (&rows_v, 0..) |*x, i| x.* = -1 - @as(f32, @floatFromInt(i));
    const text = try api.newData(&text_v, &.{ 5, hidden }, .float32);
    defer api.free(text);
    const rows = try api.newData(&rows_v, &.{ 1, 3, hidden }, .float32);
    defer api.free(rows);
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const ids = [_]u32{ 7, 10, 12, 10, 13 };
    try testing.expect(splices(&ids, 10, hidden, .{ .rows = rows, .offset = 1 }));
    try testing.expect(!splices(&ids, 10, hidden, .{ .rows = rows, .offset = 3 }));
    const got = try splice(&o, a, text, &ids, 10, .{ .rows = rows, .offset = 1 });
    try api.eval(got);
    const gv = try api.data(f32, got);
    const rv = rows_v[hidden..];
    try testing.expectEqualSlices(f32, text_v[0..hidden], gv[0..hidden]);
    try testing.expectEqualSlices(f32, rv[0..hidden], gv[hidden .. 2 * hidden]);
    try testing.expectEqualSlices(f32, text_v[2 * hidden .. 3 * hidden], gv[2 * hidden .. 3 * hidden]);
    try testing.expectEqualSlices(f32, rv[hidden .. 2 * hidden], gv[3 * hidden .. 4 * hidden]);
    try testing.expectEqualSlices(f32, text_v[4 * hidden ..], gv[4 * hidden ..]);
    try testing.expectError(error.NemochonkImageSplice, splice(&o, a, text, &ids, 10, .{ .rows = rows, .offset = 2 }));
}
