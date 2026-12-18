//! NemoChonk's chat face: its pinned Mistral v15 template and effort words (`arch/chat.zig` reads it). MLX-free.
const std = @import("std");
const eff = @import("../effort.zig");
const arch_chat = @import("../arch/chat.zig");

pub const model_types = [_][]const u8{"nemochonk"};
pub const config_types = model_types;

pub const fixtures = @import("nemochonk_fixtures.zig");

/// The 400 body of a request that thinks off: the template renders `reasoning_effort` low, high or max only.
pub const think_off_refusal = "NemoChonk supports thinking low, high, max; thinking off is not supported.";

/// The template's own `reasoning_effort` words; it renders `high` when a request names none.
pub const effort: eff.Offer = .{ .fixed = &.{
    .{ .effort = .low, .sends = .{ .word = .low } },
    .{ .effort = .high, .sends = .{ .word = .high } },
    .{ .effort = .max, .sends = .{ .word = .max } },
} };

/// A consolidated checkpoint ships `tekken.json` and no chat template: the engine serves `mistral_common`'s v15
/// template for it, whose BOS it renders itself.
pub const pin: arch_chat.Pin = .{ .template = fixtures.chat_template, .image_placeholder = "[IMG]", .bos_token = "<s>", .eos_token = "</s>" };

fn pinnedConfig(a: std.mem.Allocator) !@import("../chat.zig").ChatConfig {
    var config = @import("../chat.zig").ChatConfig{
        .chat_template = pin.template,
        .bos_token = pin.bos_token,
        .eos_token = pin.eos_token,
        .add_bos_token = false,
        .allocator = a,
        .model_type = "nemochonk",
        .image_placeholder = pin.image_placeholder,
    };
    try config.compile();
    return config;
}

test "nemochonk chat: the fixed effort offer is low, high, max with no off arm" {
    const arms = effort.fixed;
    try std.testing.expectEqual(@as(usize, 3), arms.len);
    try std.testing.expect(eff.resolve(arms, .off) == null);
    for ([_]eff.Effort{ .low, .high, .max }) |w| {
        const picked = eff.resolve(arms, w).?;
        try std.testing.expectEqualDeep(eff.Sends{ .word = w }, picked.arm.sends);
    }
    try std.testing.expect(std.mem.indexOf(u8, think_off_refusal, "low, high, max") != null);
}

test "nemochonk chat: the pinned template renders every mistral_common case byte-identically" {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    const Fn = struct { name: []const u8, arguments: []const u8 };
    const Call = struct { id: []const u8, function: Fn };
    const Msg = struct {
        role: []const u8,
        content: ?[]const u8 = null,
        reasoning_content: ?[]const u8 = null,
        tool_calls: ?[]const Call = null,
        tool_call_id: ?[]const u8 = null,
    };
    const Case = struct { label: []const u8, messages: []const Msg, tools: ?std.json.Value = null, effort: ?[]const u8 = null, want: []const u8 };
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(struct { cases: []const Case }, ar, fixtures.template_cases, .{ .ignore_unknown_fields = true });
    try std.testing.expect(doc.cases.len >= 8);

    var config = try pinnedConfig(a);
    defer config.dropCompiled();
    var failed: usize = 0;
    for (doc.cases) |c| {
        const msgs = try ar.alloc(chat.Message, c.messages.len);
        for (c.messages, msgs) |m, *out| {
            var calls: ?[]chat.ToolCall = null;
            if (m.tool_calls) |tc| {
                calls = try ar.alloc(chat.ToolCall, tc.len);
                for (tc, calls.?) |t, *o| o.* = .{ .id = t.id, .name = t.function.name, .arguments = t.function.arguments };
            }
            out.* = .{ .role = m.role, .content = m.content orelse "", .reasoning_content = m.reasoning_content, .tool_calls = calls, .tool_call_id = m.tool_call_id };
        }
        const tools: ?[]const u8 = if (c.tools) |t| (if (t == .null) null else try std.json.Stringify.valueAlloc(ar, t, .{})) else null;
        const got = chat.renderChatTemplate(a, msgs, &config, tools, null, true, c.effort, false) catch |e| {
            std.debug.print("[{s}] refused: {t} {s}\n", .{ c.label, e, chat.templateRefusal() });
            failed += 1;
            continue;
        };
        defer a.free(got);
        if (!std.mem.eql(u8, got, c.want)) {
            const at = std.mem.indexOfDiff(u8, got, c.want) orelse 0;
            std.debug.print("[{s}] differs at byte {d}:\n  want: {s}\n  got:  {s}\n", .{ c.label, at, c.want[at..@min(c.want.len, at + 160)], got[at..@min(got.len, at + 160)] });
            failed += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}
