//! FP8 E4M3 (OCP `e4m3fn`: max 448, no infinities, NaN 0x7F/0xFF) on the host: round-to-nearest-even encode,
//! exact decode, and snapping a span onto the FP8 grid of its power-of-two block scale, as an MXFP8 conversion
//! quantizes `clamp(w / scale, -448, 448)` and serves `code * scale`. Std-only, shared by the encoder and loaders.
const std = @import("std");

pub const max: f32 = 448.0;

/// `x` clamped to +-448 and rounded to the nearest e4m3 value, ties to even; signed zero is kept. `x` is finite.
pub fn round(x: f32) f32 {
    const a = @min(@abs(x), max);
    const field: i32 = @intCast(@as(u32, @bitCast(a)) >> 23);
    // Three mantissa bits above the normal floor 2^-6; below it the subnormal step 2^-9.
    const step: f32 = @bitCast(@as(u32, @intCast(@max(field - 127, -6) - 3 + 127)) << 23);
    const q = a / step;
    const f = @floor(q);
    const frac = q - f;
    const r = if (frac > 0.5 or (frac == 0.5 and @mod(f, 2.0) != 0)) f + 1 else f;
    return std.math.copysign(r * step, x);
}

/// The e4m3 code of `x` rounded as `round` does.
pub fn encode(x: f32) u8 {
    const r = round(x);
    const sign: u8 = if (std.math.signbit(r)) 0x80 else 0;
    const a = @abs(r);
    if (a < 1.0 / 64.0) return sign | @as(u8, @intFromFloat(a * 512.0));
    const e: i32 = @as(i32, @intCast(@as(u32, @bitCast(a)) >> 23)) - 127;
    const mant: u8 = @intCast((@as(u32, @bitCast(a)) >> 20) & 7);
    return sign | (@as(u8, @intCast(e + 7)) << 3) | mant;
}

pub fn decode(code: u8) error{NonFiniteSourceWeight}!f32 {
    if ((code & 0x7F) == 0x7F) return error.NonFiniteSourceWeight;
    const e: u5 = @intCast((code >> 3) & 15);
    const m: f32 = @floatFromInt(code & 7);
    const mag = if (e == 0) m / 512.0 else (8.0 + m) * @as(f32, @floatFromInt(@as(u32, 1) << e)) / 1024.0;
    return if ((code & 0x80) != 0) -mag else mag;
}

/// True for a positive normal power of two, the only scale an MXFP8 block carries.
pub fn isBlockScale(scale: f32) bool {
    const bits: u32 = @bitCast(scale);
    const field = bits >> 23;
    return (bits & 0x807F_FFFF) == 0 and field >= 1 and field <= 254;
}

/// Snaps every value of `span` (`[]u16` BF16 bits or `[]f32`) in place to `round(v / scale) * scale`; `scale` is an
/// `isBlockScale`. A non-finite input or product is refused.
pub fn snapSpan(span: anytype, scale: f32) error{NonFiniteSourceWeight}!void {
    std.debug.assert(isBlockScale(scale));
    const T = @typeInfo(@TypeOf(span)).pointer.child;
    for (span) |*v| {
        const x: f32 = if (T == u16) @bitCast(@as(u32, v.*) << 16) else v.*;
        if (!std.math.isFinite(x)) return error.NonFiniteSourceWeight;
        const y = round(x / scale) * scale;
        if (!std.math.isFinite(y)) return error.NonFiniteSourceWeight;
        // Exact in BF16: at most four significant bits, and never below 2^-133 for a BF16 input.
        v.* = if (T == u16) @truncate(@as(u32, @bitCast(y)) >> 16) else y;
    }
}

const testing = std.testing;

test "fp8 grid: every finite e4m3 code decodes to its OCP value and encodes back to itself" {
    for (0..256) |i| {
        const code: u8 = @intCast(i);
        if ((code & 0x7F) == 0x7F) {
            try testing.expectError(error.NonFiniteSourceWeight, decode(code));
            continue;
        }
        const e = (code >> 3) & 15;
        const m: f64 = @floatFromInt(code & 7);
        var want: f64 = if (e == 0) m * std.math.pow(f64, 2, -9) else (1 + m / 8) * std.math.pow(f64, 2, @as(f64, @floatFromInt(e)) - 7);
        if (code & 0x80 != 0) want = -want;
        const got = try decode(code);
        try testing.expectEqual(@as(f32, @floatCast(want)), got);
        try testing.expectEqual(std.math.signbit(want), std.math.signbit(got));
        try testing.expectEqual(code, encode(got));
    }
    try testing.expectEqual(@as(u8, 0x7E), encode(1e30));
    try testing.expectEqual(@as(u8, 0xFE), encode(-449.0));
}

test "fp8 grid: midpoints between neighbouring codes round to the even code, off-midpoints to the nearer" {
    // Every adjacent pair of non-negative codes (subnormal, subnormal-normal seam, each binade, up to 448).
    for (0..0x7E) |i| {
        const lo_code: u8 = @intCast(i);
        const lo = try decode(lo_code);
        const hi = try decode(lo_code + 1);
        const mid = (lo + hi) / 2;
        const even: u8 = if (lo_code & 1 == 0) lo_code else lo_code + 1;
        try testing.expectEqual(even, encode(mid));
        try testing.expectEqual(even | 0x80, encode(-mid));
        try testing.expectEqual(lo_code, encode(std.math.nextAfter(f32, mid, lo)));
        try testing.expectEqual(lo_code + 1, encode(std.math.nextAfter(f32, mid, hi)));
    }
    // Below the smallest subnormal's half, and past the top: 0 and the saturated 448.
    try testing.expectEqual(@as(u8, 0), encode(std.math.pow(f32, 2, -10)));
    try testing.expectEqual(@as(u8, 1), encode(std.math.nextAfter(f32, std.math.pow(f32, 2, -10), 1)));
    try testing.expectEqual(@as(u8, 0x80), encode(-0.0));
    try testing.expectEqual(@as(f32, 448), round(464.0));
}

test "fp8 grid: a span snaps onto its block scale's grid in BF16 and f32 alike, and refuses non-finite values" {
    const scale: f32 = 1.0 / 128.0;
    // w / scale = 1.0625 (tie: 1.0), 1.1875 (tie: 1.25), 3 * 2^-10 (subnormal tie: 2^-8), -3.3 (-3.25), 500 (448).
    var f = [_]f32{ 1.0625 / 128.0, 1.1875 / 128.0, (3.0 / 1024.0) / 128.0, -3.3 / 128.0, 500.0 / 128.0, -0.0 };
    const want = [_]f32{ 1.0 / 128.0, 1.25 / 128.0, (1.0 / 256.0) / 128.0, -3.25 / 128.0, 448.0 / 128.0, -0.0 };
    var b: [f.len]u16 = undefined;
    for (&b, f) |*o, v| o.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    try snapSpan(@as([]f32, &f), scale);
    try snapSpan(@as([]u16, &b), scale);
    for (want, f, b) |w, gf, gb| {
        try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(gf)));
        try testing.expectEqual(@as(u16, @truncate(@as(u32, @bitCast(w)) >> 16)), gb);
    }
    // PyTorch `quantize_weight_to_mxfp8` then `* scale` to BF16 on two 32-value rows at scales 2^-7 and 2^-9.
    var rows = [_]u16{
        0x3C08, 0x3C18, 0x37C0, 0x8000, 0x407A, 0xC07A, 0xBD03, 0xBD37, 0x3D3E, 0xBCDB, 0xBD6E, 0xBCBC, 0x3D11, 0x3D4F, 0x3C3D, 0x3D5F,
        0xBDA2, 0xBC85, 0x3DC5, 0xBC87, 0x3C23, 0x3D20, 0x3D55, 0xBD14, 0xBC2B, 0xBC30, 0xBDBA, 0xBC8D, 0xBDD3, 0x3D0A, 0xBD88, 0xBD8B,
        0xBB89, 0xBA9A, 0x3C0F, 0x3DEB, 0x3D44, 0xBD08, 0xBD2A, 0xBCF8, 0xBD8F, 0x3D85, 0x3DA8, 0xBD58, 0xBC56, 0xBC4D, 0x3CCD, 0x3C55,
        0xBC12, 0xBC55, 0xBA3E, 0xBC9D, 0xBE18, 0xBD59, 0xBC7D, 0x3D3F, 0x3DA6, 0x38A4, 0xBCB3, 0xBDD8, 0x3D6A, 0xBC9D, 0xBC92, 0x3D1A,
    };
    const torch = [_]u16{
        0x3C00, 0x3C20, 0x3800, 0x8000, 0x4060, 0xC060, 0xBD00, 0xBD30, 0x3D40, 0xBCE0, 0xBD70, 0xBCC0, 0x3D10, 0x3D50, 0x3C40, 0x3D60,
        0xBDA0, 0xBC80, 0x3DC0, 0xBC80, 0x3C20, 0x3D20, 0x3D50, 0xBD10, 0xBC30, 0xBC30, 0xBDC0, 0xBC90, 0xBDD0, 0x3D10, 0xBD80, 0xBD90,
        0xBB90, 0xBAA0, 0x3C10, 0x3DF0, 0x3D40, 0xBD00, 0xBD30, 0xBD00, 0xBD90, 0x3D80, 0x3DA0, 0xBD60, 0xBC50, 0xBC50, 0x3CD0, 0x3C50,
        0xBC10, 0xBC50, 0xBA40, 0xBCA0, 0xBE20, 0xBD60, 0xBC80, 0x3D40, 0x3DA0, 0x38A0, 0xBCB0, 0xBDE0, 0x3D70, 0xBCA0, 0xBC90, 0x3D20,
    };
    try snapSpan(@as([]u16, rows[0..32]), 1.0 / 128.0);
    try snapSpan(@as([]u16, rows[32..]), 1.0 / 512.0);
    try testing.expectEqualSlices(u16, &torch, &rows);
    var bad = [_]u16{ 0x3F80, 0x7FC0 };
    try testing.expectError(error.NonFiniteSourceWeight, snapSpan(@as([]u16, &bad), scale));
    try testing.expect(isBlockScale(std.math.pow(f32, 2, -126)) and isBlockScale(std.math.pow(f32, 2, 127)));
    try testing.expect(!isBlockScale(0) and !isBlockScale(-1) and !isBlockScale(0.75) and !isBlockScale(std.math.pow(f32, 2, -127)));
}
