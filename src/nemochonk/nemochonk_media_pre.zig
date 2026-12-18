//! NemoChonk image preprocessing and image-token layout, as `mistral_common` `ImageEncoder` (`tokens/tokenizers/image.py`)
//! does it for the Tekken tokenizer: an aspect-preserving shrink so the longer side fits `image_size` (Python
//! `round`, ties to even), each side rounded up to whole `patch * merge` cells, OpenCV `INTER_CUBIC` resampling of the
//! F32 RGB image, CLIP mean/std normalization to CHW F32, and `rows` rows of `cols` `[IMG]` ids each closed by
//! `[IMG_BREAK]`, the last by `[IMG_END]`. MLX-free (std only).
//!
//! The resampler is OpenCV's generic separable cubic (`imgproc/src/resize.cpp`, `A = -0.75`, replicated border) with
//! the floating-point contractions its arm64 build makes: FMA-fused coefficients, the horizontal taps summed
//! first-to-last as an FMA chain and the vertical taps last-to-first, so the pixels equal `cv2.resize` bit for bit.
const std = @import("std");

pub const Cfg = struct {
    patch_size: u32 = 14,
    /// Longest side after the shrink (`max_image_size`).
    image_size: u32 = 1540,
    spatial_merge_size: u32 = 2,
    image_token_id: u32 = 10,
    image_break_token_id: u32 = 12,
    image_end_token_id: u32 = 13,

    fn cell(c: Cfg) u32 {
        return c.patch_size * c.spatial_merge_size;
    }
};

/// One image's token grid (`rows` x `cols` merged cells) and the resized pixel size the tower reads.
pub const Grid = struct {
    rows: u32,
    cols: u32,
    pixel_w: u32,
    pixel_h: u32,

    /// `[IMG]`, `[IMG_BREAK]` and `[IMG_END]` ids the image spans in the prompt.
    pub fn tokenCount(g: Grid) usize {
        return @as(usize, g.rows) * (g.cols + 1);
    }

    /// Tower output rows, one per `[IMG]` id.
    pub fn embedRows(g: Grid) usize {
        return @as(usize, g.rows) * g.cols;
    }

    /// F32 values `pixels` writes: `[3, pixel_h, pixel_w]`.
    pub fn pixelCount(g: Grid) usize {
        return 3 * @as(usize, g.pixel_h) * g.pixel_w;
    }
};

pub const Error = error{ NemochonkImageShape, OutOfMemory };

/// Grid of a `w` x `h` source image.
pub fn plan(w: u32, h: u32, cfg: Cfg) Error!Grid {
    if (w == 0 or h == 0 or cfg.patch_size == 0 or cfg.spatial_merge_size == 0 or cfg.image_size == 0) return error.NemochonkImageShape;
    var sw: u64 = w;
    var sh: u64 = h;
    const max: f64 = @floatFromInt(cfg.image_size);
    const ratio = @max(@as(f64, @floatFromInt(h)) / max, @as(f64, @floatFromInt(w)) / max);
    if (ratio > 1) {
        sw = @max(roundHalfEven(@as(f64, @floatFromInt(w)) / ratio), 1);
        sh = @max(roundHalfEven(@as(f64, @floatFromInt(h)) / ratio), 1);
    }
    const cell = cfg.cell();
    const cols: u32 = @intCast((sw - 1) / cell + 1);
    const rows: u32 = @intCast((sh - 1) / cell + 1);
    return .{ .rows = rows, .cols = cols, .pixel_w = cols * cell, .pixel_h = rows * cell };
}

/// Python's `round` of a non-negative double: nearest, ties to even.
fn roundHalfEven(x: f64) u64 {
    const f = @floor(x);
    const r: u64 = @intFromFloat(f);
    const d = x - f;
    if (d > 0.5 or (d == 0.5 and r % 2 == 1)) return r + 1;
    return r;
}

/// Writes the image's `grid.tokenCount()` prompt ids into `out`.
pub fn tokenIds(cfg: Cfg, grid: Grid, out: []u32) Error!void {
    if (out.len != grid.tokenCount()) return error.NemochonkImageShape;
    var i: usize = 0;
    for (0..grid.rows) |_| {
        @memset(out[i..][0..grid.cols], cfg.image_token_id);
        i += grid.cols;
        out[i] = cfg.image_break_token_id;
        i += 1;
    }
    out[out.len - 1] = cfg.image_end_token_id;
}

const mean = [3]f32{ f32Of(0.48145466), f32Of(0.4578275), f32Of(0.40821073) };
const stdev = [3]f32{ f32Of(0.26862954), f32Of(0.26130258), f32Of(0.27577711) };

/// NumPy's `float32` of a Python float: the decimal rounds to F64 first.
fn f32Of(comptime x: f64) f32 {
    return @floatCast(x);
}

/// Resizes the `w` x `h` interleaved RGB8 `rgb` to the grid's pixel size and writes it normalized, CHW F32, into
/// `out` (`grid.pixelCount()` values, any alignment). `gpa` holds the resampler's tables and four source rows.
pub fn pixels(gpa: std.mem.Allocator, rgb: []const u8, w: u32, h: u32, grid: Grid, out: []align(1) f32) Error!void {
    if (w == 0 or h == 0 or rgb.len != @as(usize, w) * h * 3 or out.len != grid.pixelCount()) return error.NemochonkImageShape;
    const dw: usize = grid.pixel_w;
    const dh: usize = grid.pixel_h;
    const plane = dw * dh;
    if (dw == w and dh == h) {
        // `cv2.resize` copies an image already at the target size.
        for (0..plane) |p| {
            for (0..3) |c| out[c * plane + p] = normalize(@floatFromInt(rgb[p * 3 + c]), c);
        }
        return;
    }
    const xt = try Taps.init(gpa, w, dw);
    defer xt.deinit(gpa);
    const yt = try Taps.init(gpa, h, dh);
    defer yt.deinit(gpa);

    // Horizontally resized source rows, slot `row % 4`: the four rows one output row reads are distinct mod 4.
    const ring = try gpa.alloc(f32, 4 * dw * 3);
    defer gpa.free(ring);
    var held: [4]i64 = @splat(-1);
    for (0..dh) |y| {
        var rows: [4][]const f32 = undefined;
        for (&rows, yt.idx[y * 4 ..][0..4]) |*r, sy| {
            const slot = sy % 4;
            const dst = ring[slot * dw * 3 ..][0 .. dw * 3];
            if (held[slot] != sy) {
                horizontal(rgb[@as(usize, sy) * w * 3 ..][0 .. @as(usize, w) * 3], xt, dst);
                held[slot] = sy;
            }
            r.* = dst;
        }
        const b = yt.alpha[y * 4 ..][0..4];
        for (0..dw) |x| {
            for (0..3) |c| {
                const i = x * 3 + c;
                var v = rows[3][i] * b[3];
                v = @mulAdd(f32, rows[2][i], b[2], v);
                v = @mulAdd(f32, rows[1][i], b[1], v);
                v = @mulAdd(f32, rows[0][i], b[0], v);
                out[c * plane + y * dw + x] = normalize(v, c);
            }
        }
    }
}

fn normalize(v: f32, c: usize) f32 {
    return (v / 255.0 - mean[c]) / stdev[c];
}

fn horizontal(src: []const u8, xt: Taps, dst: []f32) void {
    const dw = dst.len / 3;
    for (0..dw) |x| {
        const ix = xt.idx[x * 4 ..][0..4];
        const a = xt.alpha[x * 4 ..][0..4];
        for (0..3) |c| {
            var v = px(src, ix[0], c) * a[0];
            v = @mulAdd(f32, px(src, ix[1], c), a[1], v);
            v = @mulAdd(f32, px(src, ix[2], c), a[2], v);
            v = @mulAdd(f32, px(src, ix[3], c), a[3], v);
            dst[x * 3 + c] = v;
        }
    }
}

fn px(src: []const u8, col: u32, c: usize) f32 {
    return @floatFromInt(src[@as(usize, col) * 3 + c]);
}

/// Per output index, the four clamped source indices and their cubic weights.
const Taps = struct {
    idx: []u32,
    alpha: []f32,

    fn init(gpa: std.mem.Allocator, src_n: u32, dst_n: usize) Error!Taps {
        const idx = try gpa.alloc(u32, dst_n * 4);
        errdefer gpa.free(idx);
        const alpha = try gpa.alloc(f32, dst_n * 4);
        const scale = 1.0 / (@as(f64, @floatFromInt(dst_n)) / @as(f64, @floatFromInt(src_n)));
        const last: i64 = @as(i64, src_n) - 1;
        for (0..dst_n) |d| {
            const fx: f32 = @floatCast((@as(f64, @floatFromInt(d)) + 0.5) * scale - 0.5);
            const fl = @floor(fx);
            const sx: i64 = @intFromFloat(fl);
            cubic(fx - fl, alpha[d * 4 ..][0..4]);
            for (0..4) |k| idx[d * 4 + k] = @intCast(std.math.clamp(sx - 1 + @as(i64, @intCast(k)), 0, last));
        }
        return .{ .idx = idx, .alpha = alpha };
    }

    fn deinit(t: Taps, gpa: std.mem.Allocator) void {
        gpa.free(t.idx);
        gpa.free(t.alpha);
    }
};

/// OpenCV `interpolateCubic` (`A = -0.75`) as its arm64 build contracts it.
fn cubic(x: f32, c: *[4]f32) void {
    const x1 = x + 1;
    const y = 1 - x;
    c[0] = @mulAdd(f32, @mulAdd(f32, @mulAdd(f32, -0.75, x1, 3.75), x1, -6), x1, 3);
    c[1] = @mulAdd(f32, @mulAdd(f32, 1.25, x, -2.25) * x, x, 1);
    c[2] = @mulAdd(f32, @mulAdd(f32, 1.25, y, -2.25) * y, y, 1);
    c[3] = 1 - c[0] - c[1] - c[2];
}

// ── Tests ─────────────────────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

/// The synthetic RGB8 image `tests/dump_nemochonk_vision.py` (`synth`) also builds.
pub fn synthImage(gpa: std.mem.Allocator, w: u32, h: u32) ![]u8 {
    const out = try gpa.alloc(u8, @as(usize, w) * h * 3);
    for (0..h) |y| {
        for (0..w) |x| {
            for (0..3) |c| {
                var v: u32 = @as(u32, @intCast(x)) *% 2654435761 ^ @as(u32, @intCast(y)) *% 40503 ^ @as(u32, @intCast(c + 1)) *% 0x9E3779B1;
                v = (v ^ (v >> 15)) *% 0x2c1b3c6d;
                out[(y * w + x) * 3 + c] = @intCast(v >> 24);
            }
        }
    }
    return out;
}

fn fnv(bytes: []const u8) u64 {
    var hsh: u64 = 0xcbf29ce484222325;
    for (bytes) |b| hsh = (hsh ^ b) *% 0x100000001b3;
    return hsh;
}

const Want = struct {
    w: u32,
    h: u32,
    rows: u32,
    cols: u32,
    px_hash: u64,
    tok_hash: u64,
    /// Values at `[0,0,0]`, `[1, H/2, W/3]` and `[2, H-1, W-1]`.
    samples: [3]f32,
};

// `mistral_common` 1.13.1 `ImageEncoder` (OpenCV 5.1.0) on `synthImage`: FNV-1a 64 of the CHW F32 and u32 id bytes.
const wants = [_]Want{
    .{ .w = 100, .h = 37, .rows = 2, .cols = 4, .px_hash = 0xc595e3afcaf0dcea, .tok_hash = 0xdf8a2f5497df7774, .samples = .{ 1.3426282405853271, 1.9296298027038574, 0.9277970790863037 } },
    .{ .w = 1600, .h = 900, .rows = 31, .cols = 55, .px_hash = 0xafef69ea91a6b080, .tok_hash = 0xf977fa5da5f98472, .samples = .{ 1.0667564868927002, 1.5826635360717773, 1.2839059829711914 } },
    .{ .w = 1540, .h = 868, .rows = 31, .cols = 55, .px_hash = 0xc667d8c8ffa98cbc, .tok_hash = 0xf977fa5da5f98472, .samples = .{ 1.12742280960083, 2.044868230819702, -0.8403167724609375 } },
    // 57 / 2 = 28.5 rounds to 28: one row, where ties away from zero would give two.
    .{ .w = 3080, .h = 57, .rows = 1, .cols = 55, .px_hash = 0xb859457a72466fc4, .tok_hash = 0x45921505b6a08c72, .samples = .{ -0.6524973511695862, -0.007830074988305569, -0.02223937213420868 } },
};

test "nemochonk media: grid, image ids and normalized pixels equal mistral_common's ImageEncoder bit for bit" {
    const gpa = testing.allocator;
    const cfg: Cfg = .{};
    for (wants) |want| {
        const g = try plan(want.w, want.h, cfg);
        try testing.expectEqual(want.rows, g.rows);
        try testing.expectEqual(want.cols, g.cols);
        try testing.expectEqual(want.cols * 28, g.pixel_w);
        try testing.expectEqual(want.rows * 28, g.pixel_h);

        const ids = try gpa.alloc(u32, g.tokenCount());
        defer gpa.free(ids);
        try tokenIds(cfg, g, ids);
        try testing.expectEqual(want.tok_hash, fnv(std.mem.sliceAsBytes(ids)));

        const rgb = try synthImage(gpa, want.w, want.h);
        defer gpa.free(rgb);
        const out = try gpa.alloc(f32, g.pixelCount());
        defer gpa.free(out);
        try pixels(gpa, rgb, want.w, want.h, g, out);
        const ph: usize = g.pixel_h;
        const pw: usize = g.pixel_w;
        const got = [3]f32{ out[0], out[ph * pw + (ph / 2) * pw + pw / 3], out[2 * ph * pw + (ph - 1) * pw + pw - 1] };
        try testing.expectEqualSlices(f32, &want.samples, &got);
        try testing.expectEqual(want.px_hash, fnv(std.mem.sliceAsBytes(out)));
    }
}

test "nemochonk media: a 100x37 image spans two rows of four [IMG] ids, [IMG_BREAK] between rows, [IMG_END] last" {
    const cfg: Cfg = .{};
    const g = try plan(100, 37, cfg);
    var ids: [10]u32 = undefined;
    try tokenIds(cfg, g, &ids);
    try testing.expectEqualSlices(u32, &.{ 10, 10, 10, 10, 12, 10, 10, 10, 10, 13 }, &ids);
    try testing.expectEqual(@as(usize, 8), g.embedRows());
    try testing.expectError(error.NemochonkImageShape, tokenIds(cfg, g, ids[0..9]));
    try testing.expectError(error.NemochonkImageShape, plan(0, 5, cfg));
}
