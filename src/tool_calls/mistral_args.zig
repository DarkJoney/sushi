//! Mistral's `[TOOL_CALLS]NAME[ARGS]{json}` calls (`Dialect.mistral_args`), read where `tool_reading` reads them: the
//! reply's `[TOOL_CALLS]` token decodes as the `<tool_call>` opener, and a call ends where its JSON object balances.
//! Rank 4 in the `chat-parse-layer` DAG (imports L0..L2).
const std = @import("std");
const reply_tags = @import("../reply_tags.zig");
const tool_syntax = @import("../tool_syntax.zig");
const tool_reading = @import("../tool_reading.zig");
const ParsedToolCall = tool_syntax.ParsedToolCall;

const opener = "<tool_call>";

/// Whether a Mistral call (`<tool_call>NAME[ARGS]`, optionally `[CALL_ID]ID` before `[ARGS]`) opens at `at`.
pub fn opensAt(text: []const u8, at: usize) bool {
    return std.mem.startsWith(u8, text[at..], opener) and tool_reading.mistralArgsStart(text, at) != null;
}

/// Appends the Mistral calls of a parser's text (token openers bare, read in `reading`), each `inferred` when asked. A
/// call the text stops inside, or one that lost its object at the next call, gives its name and `{}`, never a partial
/// value. `token_spellings`: the text decodes the model's `[TOOL_CALLS]` and `[THINK]` tokens as the marked tags
/// (`reply_tags.decodeReply`), so a value that holds one gets back the spelling the model wrote.
pub fn appendCalls(
    reading: reply_tags.Reading,
    allocator: std.mem.Allocator,
    text: []const u8,
    calls: *std.ArrayList(ParsedToolCall),
    inferred: bool,
    token_spellings: bool,
) !void {
    var reader = tool_reading.Reader.init(reading, text, true);
    while (reader.next()) |c| {
        if (c.family.values != .json_args) continue;
        const at = c.start + c.open_len - opener.len;
        const name_at = at + opener.len;
        var name_end = name_at;
        while (name_end < text.len and text[name_end] != '[') name_end += 1;
        const name = text[name_at..name_end];
        const whole = c.end != null and !c.lost;
        const args: []const u8 = blk: {
            if (!whole) break :blk "{}";
            const from = tool_reading.mistralArgsStart(text, at) orelse break :blk "{}";
            break :blk std.mem.trim(u8, text[from..c.end.?], " \t\r\n");
        };
        const name_owned = try allocator.dupe(u8, name);
        errdefer allocator.free(name_owned);
        const args_owned = if (token_spellings) try tokenSpellings(allocator, args) else try allocator.dupe(u8, args);
        errdefer allocator.free(args_owned);
        try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned, .inferred = inferred });
    }
}

/// `args` with each token the reply text marks spelled as the model's token: a bare `<tool_call>` is `[TOOL_CALLS]` (plain
/// pieces that spell it stand hidden behind a lead), a marked think tag is `[THINK]` or `[/THINK]`.
fn tokenSpellings(allocator: std.mem.Allocator, args: []const u8) ![]u8 {
    const pairs = [_][2][]const u8{
        .{ opener, "[TOOL_CALLS]" },
        .{ comptime reply_tags.Reading.token.open(), "[THINK]" },
        .{ comptime reply_tags.Reading.token.close(), "[/THINK]" },
    };
    var out = try std.ArrayList(u8).initCapacity(allocator, args.len);
    errdefer out.deinit(allocator);
    var i: usize = 0;
    outer: while (i < args.len) {
        for (pairs) |p| if (std.mem.startsWith(u8, args[i..], p[0])) {
            try out.appendSlice(allocator, p[1]);
            i += p[0].len;
            continue :outer;
        };
        try out.append(allocator, args[i]);
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

const testing = std.testing;

fn parsed(text: []const u8, token_spellings: bool) ![]ParsedToolCall {
    var calls = std.ArrayList(ParsedToolCall).empty;
    errdefer {
        for (calls.items) |tc| {
            testing.allocator.free(tc.name);
            testing.allocator.free(tc.arguments);
        }
        calls.deinit(testing.allocator);
    }
    try appendCalls(.token, testing.allocator, text, &calls, false, token_spellings);
    return calls.toOwnedSlice(testing.allocator);
}

test "mistral args: single, parallel and call-id calls end where their JSON balances" {
    const Case = struct { text: []const u8, names: []const []const u8, args: []const []const u8 };
    for ([_]Case{
        .{ .text = "<tool_call>get_weather[ARGS]{\"city\": \"Paris\"}", .names = &.{"get_weather"}, .args = &.{"{\"city\": \"Paris\"}"} },
        .{ .text = "<tool_call>a[ARGS]{\"x\":1}<tool_call>b[ARGS]{}", .names = &.{ "a", "b" }, .args = &.{ "{\"x\":1}", "{}" } },
        .{ .text = "Sure.<tool_call>a[CALL_ID]Ab3dE6gH9[ARGS] {\"x\":{\"y\":[1]}}\n<tool_call>b[ARGS]{}", .names = &.{ "a", "b" }, .args = &.{ "{\"x\":{\"y\":[1]}}", "{}" } },
    }) |c| {
        const calls = try parsed(c.text, false);
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(c.names.len, calls.len);
        for (calls, c.names, c.args) |tc, name, args| {
            try testing.expectEqualStrings(name, tc.name);
            try testing.expectEqualStrings(args, tc.arguments);
        }
    }
}

test "mistral args: markers and braces a JSON string spells are its bytes, and a token in it keeps the model's spelling" {
    const value = comptime "{\"s\": \"[TOOL_CALLS]x[ARGS]{\\\"}\\\" <tool_call> " ++ reply_tags.Reading.token.open() ++ "t" ++ reply_tags.Reading.token.close() ++ " [CALL_ID]\"}";
    const calls = try parsed("<tool_call>w[ARGS]" ++ value ++ "<tool_call>r[ARGS]{}", true);
    defer tool_syntax.freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("{\"s\": \"[TOOL_CALLS]x[ARGS]{\\\"}\\\" [TOOL_CALLS] [THINK]t[/THINK] [CALL_ID]\"}", calls[0].arguments);
    try testing.expectEqualStrings("r", calls[1].name);
}

test "mistral args: a call cut inside its object, or one the next call opens inside, gives its name and no value" {
    for ([_][]const u8{
        "<tool_call>write[ARGS]{\"path\": \"a.md\", \"content\": \"half",
        "<tool_call>write[ARGS]{\"path\": \"a.md\"",
        "<tool_call>write[ARGS]",
        "<tool_call>write[AR",
    }) |text| {
        const calls = try parsed(text, false);
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        try testing.expectEqualStrings("{}", calls[0].arguments);
    }
    const calls = try parsed("<tool_call>write[ARGS]{\"path\": 1, <tool_call>read[ARGS]{\"p\": 2}", false);
    defer tool_syntax.freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("{}", calls[0].arguments);
    try testing.expectEqualStrings("{\"p\": 2}", calls[1].arguments);
    try testing.expect(!opensAt("<tool_call>{\"name\": \"x\"}", 0));
    try testing.expect(opensAt("<tool_call>x[CALL_ID]a1[ARGS]{}", 0));
}
