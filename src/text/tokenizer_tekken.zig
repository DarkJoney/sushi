//! Tekken v15's Split grammar (`tekken.json` `config.pattern`, run by tiktoken's fancy-regex), hand-written: cased
//! words, digits grouped by three from the end of their run, and the GPT-2 whitespace rules. `tokenizer.zig` loads
//! the file and merges each piece by vocab rank.
const std = @import("std");
const uni = @import("tokenizer_unicode.zig");
const letter_case = @import("tokenizer_letter_case.zig");
const utf8_seq = @import("utf8_seq.zig");

/// The one Split grammar `preTokenize` runs; a tekken.json spelling any other is refused.
pub const v15_pattern =
    \\[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
;

const Class = enum { upper, lower, other_letter, mark, number, newline, space, other };
const Cp = struct { class: Class, len: usize };

const ascii_class: [128]Class = blk: {
    var t: [128]Class = @splat(.other);
    for ('a'..'z' + 1) |c| t[c] = .lower;
    for ('A'..'Z' + 1) |c| t[c] = .upper;
    for ('0'..'9' + 1) |c| t[c] = .number;
    for ([_]u8{ ' ', '\t', 0x0B, 0x0C }) |c| t[c] = .space;
    t['\r'] = .newline;
    t['\n'] = .newline;
    break :blk t;
};

/// `\s` is Unicode White_Space; `[\r\n]` is those two bytes alone, both ASCII.
fn classOf(cp: u21) Class {
    if (uni.whitespace(cp)) return .space;
    return switch (uni.category(cp)) {
        .letter => switch (letter_case.letterCase(cp)) {
            .upper => .upper,
            .lower => .lower,
            .other => .other_letter,
        },
        .mark => .mark,
        .number => .number,
        else => .other,
    };
}

/// An invalid byte is its own one-byte codepoint of no class.
fn at(text: []const u8, i: usize) Cp {
    const b = text[i];
    if (b < 0x80) return .{ .class = ascii_class[b], .len = 1 };
    const n = std.unicode.utf8ByteSequenceLength(b) catch return .{ .class = .other, .len = 1 };
    if (i + n > text.len) return .{ .class = .other, .len = 1 };
    const cp = utf8_seq.decode(text[i .. i + n]) orelse return .{ .class = .other, .len = 1 };
    return .{ .class = classOf(cp), .len = n };
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`
fn upperSide(c: Class) bool {
    return c == .upper or c == .other_letter or c == .mark;
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`
fn lowerSide(c: Class) bool {
    return c == .lower or c == .other_letter or c == .mark;
}

/// `[^\r\n\p{L}\p{N}]`
fn leads(c: Class) bool {
    return c == .mark or c == .space or c == .other;
}

/// `[^\s\p{L}\p{N}]`
fn symbolic(c: Class) bool {
    return c == .mark or c == .other;
}

fn lowerRunEnd(text: []const u8, start: usize) usize {
    var e = start;
    while (e < text.len) {
        const c = at(text, e);
        if (!lowerSide(c.class)) break;
        e += c.len;
    }
    return e;
}

/// `[ULM]*[LLM]+` from `s`: the greedy head runs on into a following Ll, else backs off to the last lower-side
/// codepoint it holds.
fn casedLower(text: []const u8, s: usize) ?usize {
    var e = s;
    var last: ?usize = null;
    while (e < text.len) {
        const c = at(text, e);
        if (c.class == .lower) return lowerRunEnd(text, e + c.len);
        if (!upperSide(c.class)) break;
        e += c.len;
        if (lowerSide(c.class)) last = e;
    }
    return last;
}

/// `[ULM]+[LLM]*` from `s`.
fn casedUpper(text: []const u8, s: usize) ?usize {
    var e = s;
    while (e < text.len) {
        const c = at(text, e);
        if (!upperSide(c.class)) break;
        e += c.len;
    }
    return if (e == s) null else lowerRunEnd(text, e);
}

/// The first two alternatives, each with its optional lead tried first.
fn matchWord(text: []const u8, i: usize, c: Cp) ?usize {
    const lead = leads(c.class);
    if (lead) if (casedLower(text, i + c.len)) |e| return e;
    if (casedLower(text, i)) |e| return e;
    if (lead) if (casedUpper(text, i + c.len)) |e| return e;
    return casedUpper(text, i);
}

/// ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
fn matchSymbols(text: []const u8, i: usize) ?usize {
    const body = if (text[i] == ' ') i + 1 else i;
    var e = body;
    while (e < text.len) {
        const c = at(text, e);
        if (!symbolic(c.class)) break;
        e += c.len;
    }
    if (e == body) return null;
    while (e < text.len and (text[e] == '\r' or text[e] == '\n' or text[e] == '/')) e += 1;
    return e;
}

/// `\s*[\r\n]+` ends after the run's last newline; `\s+(?!\S)` leaves the run's last codepoint to what follows
/// unless the run ends the text; `\s+` takes a lone one.
fn matchSpace(text: []const u8, i: usize) usize {
    var e = i;
    var last = i;
    var newline_end: ?usize = null;
    while (e < text.len) {
        const c = at(text, e);
        if (c.class != .space and c.class != .newline) break;
        last = e;
        e += c.len;
        if (c.class == .newline) newline_end = e;
    }
    std.debug.assert(e > i);
    if (newline_end) |n| return n;
    return if (e == text.len or last == i) e else last;
}

/// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`: a run of digits in groups of three counted from its end.
fn appendDigits(allocator: std.mem.Allocator, text: []const u8, i: usize, words: *std.ArrayList([]const u8)) !usize {
    var n: usize = 0;
    var end = i;
    while (end < text.len) {
        const c = at(text, end);
        if (c.class != .number) break;
        end += c.len;
        n += 1;
    }
    var start = i;
    var take = (n - 1) % 3 + 1;
    while (start < end) {
        var j = start;
        for (0..take) |_| j += at(text, j).len;
        try words.append(allocator, text[start..j]);
        start = j;
        take = 3;
    }
    return end;
}

/// Splits `text` as Tekken v15's regex (`v15_pattern`) does: each piece is the first alternative matching where
/// the last ended. Every codepoint matches one, so pieces tile the text.
pub fn preTokenize(allocator: std.mem.Allocator, text: []const u8, words: *std.ArrayList([]const u8)) !void {
    var i: usize = 0;
    while (i < text.len) {
        const c = at(text, i);
        if (c.class == .number) {
            i = try appendDigits(allocator, text, i, words);
            continue;
        }
        const end = matchWord(text, i, c) orelse matchSymbols(text, i) orelse matchSpace(text, i);
        try words.append(allocator, text[i..end]);
        i = end;
    }
}

// ── Tests ──

const testing = std.testing;

fn expectPieces(input: []const u8, expected: []const []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(testing.allocator);
    try preTokenize(testing.allocator, input, &words);
    testing.expectEqual(expected.len, words.items.len) catch |e| {
        std.debug.print("input={s}\n", .{input});
        return e;
    };
    for (expected, words.items) |want, got| try testing.expectEqualStrings(want, got);
}

// Expected pieces are Python `regex.findall(v15_pattern, text)`, the semantics tiktoken's fancy-regex runs.
test "tekken pre-tokenizer: pieces split as the v15 regex does" {
    try expectPieces("HelloWorld", &.{ "Hello", "World" });
    try expectPieces("iOS", &.{ "i", "OS" });
    try expectPieces("XMLHttpRequest", &.{ "XMLHttp", "Request" });
    try expectPieces("1234567", &.{ "1", "234", "567" });
    try expectPieces("12345 + 6789", &.{ "12", "345", " +", " ", "6", "789" });
    try expectPieces("a  b\n\n  c", &.{ "a", " ", " b", "\n\n", " ", " c" });
    try expectPieces("x \t y  ", &.{ "x", " \t", " y", "  " });
    try expectPieces("foo.bar(baz)/qux\n", &.{ "foo", ".bar", "(baz", ")/", "qux", "\n" });
    try expectPieces("été Ünïcode ǅungla", &.{ "été", " Ünïcode", " ǅungla" });
    try expectPieces("e\u{301}a \u{301}b", &.{ "e\u{301}a", " \u{301}b" });
    try expectPieces("天气 怎么样？", &.{ "天气", " 怎么样", "？" });
    try expectPieces("زار ١٢٣٤", &.{ "زار", " ", "١", "٢٣٤" });
    try expectPieces("$100, 50% off!!!", &.{ "$", "100", ",", " ", "50", "%", " off", "!!!" });
    try expectPieces(" \u{3000}x\u{3000} y", &.{ " ", "\u{3000}x", "\u{3000}", " y" });
    try expectPieces("path/to//\r\nnext", &.{ "path", "/to", "//\r\n", "next" });
    try expectPieces("don't I'M", &.{ "don", "'t", " I", "'M" });
    try expectPieces("ǅǅa ʰa ʰA", &.{ "ǅǅa", " ʰa", " ʰ", "A" });
}

test "tekken pre-tokenizer: the ASCII table agrees with the Unicode tables" {
    for (0..128) |b| {
        const cp: u21 = @intCast(b);
        const want: Class = if (b == '\r' or b == '\n') .newline else classOf(cp);
        try testing.expectEqual(want, ascii_class[b]);
    }
}

fn splitAndFree(a: std.mem.Allocator, text: []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(a);
    try preTokenize(a, text, &words);
}

test "tekken pre-tokenizer: a split that runs out of memory at any allocation frees all it made" {
    try testing.checkAllAllocationFailures(testing.allocator, splitAndFree, .{"HelloWorld 1234567 été\n\n  x!!"});
}

