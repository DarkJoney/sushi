//! NemoChonk on the static bill (D97): the units a served request runs (a trunk step with the head's commit, a
//! verify, a verify's finish, a draft), each in the load's arena when it has plans, and the dry probes that size that
//! arena. Narrow executions (a step of at most `fixed_rows` rows, a verify, its finish, a draft, a sample) run on the
//! load's narrow arena; a wider step (a prefill chunk) in the shared wide region measured at the load's chunk.
//!
//! What a unit leaves past its execution is written in place into blocks the load or the request made before it ran
//! (`Model.makeFixed`, `Model.prepareRequest`, `Drafter.makeFixed`, `Drafter.prepareRequest`): the GDP state and
//! its rollback captures, the DSA rows, the logits, the kept hidden rows and the head's pending rows. The arithmetic
//! is the eager forward's: every block holds exact copies, so a planned request says the eager one's tokens.
const std = @import("std");
const api = @import("../tensor/api.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const log = @import("../log.zig");
const exl3 = @import("sushi_exl3");
const GemmScope = exl3.linear.GemmScope;
const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;
const nemochonk_model = @import("nemochonk_model.zig");
const mtp = @import("nemochonk_mtp.zig");
const media = @import("nemochonk_media.zig");
const Model = nemochonk_model.Model;
const Want = nemochonk_model.Want;
const Drafter = mtp.Drafter;
const Arr = api.Arr;

const log_tag = "[nemochonk-plan]";

pub const ArenaHost = plan.arena_host.ArenaHost;

pub const Plans = struct {
    gpa: std.mem.Allocator,
    alignment: u64 = plan.region.default_alignment,
    guard: u64 = plan.region.test_guard,
    reach: usize,
    joined: usize = 0,
    kv: KVQuantConfig,
    drafter: ?*Drafter = null,
    sample: @import("nemochonk_sample_plan.zig").State = .{},
    narrow: plan.region.Need = .{},
    encode: plan.region.Need = .{},
    region: plan.region.Need = .{},
    region_rows: usize = 0,
    wide_cache: plan.probe.WideCache = .empty,
    host: ArenaHost = .{},

    pub fn billedArenaBytesWith(p: *const Plans, wide_need: plan.region.Need) u64 {
        return p.host.billedArenaBytes(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn destroy(p: *Plans, gpa: std.mem.Allocator) void {
        p.host.deinit();
        p.sample.deinit();
        p.wide_cache.deinit(p.gpa);
        gpa.destroy(p);
    }
};

// ── The units ─────────────────────────────────────────────────────────────────────────────────────────────────────

/// The trunk's forward of `ids` and the head's commit of its rows: what a served step (a prefill chunk, a decode)
/// runs. A hidden the forward kept for the head past a narrow block goes with the step.
pub fn step(m: *Model, d: ?*Drafter, ids: []const u32, image: ?media.VisionRows, want: Want) !Arr {
    const out = try m.forward(ids, image, want);
    errdefer api.free(out);
    if (d) |h| try h.commit(m, ids, m.hidden);
    if (plan.planned() and ids.len > Model.fixed_rows) m.dropHidden();
    return out;
}

/// A verify: the trunk's logits `[rows, vocab]` over `ids`, each GDP layer's rollback data captured.
pub fn verify(m: *Model, ids: []const u32) !Arr {
    m.capture = true;
    defer m.capture = false;
    return m.forward(ids, null, .all);
}

/// A verify's end: the model keeps its first `ids.len` rows from `pos0` on, and the head takes them.
pub fn finish(m: *Model, d: *Drafter, pos0: u32, ids: []const u32) !void {
    const keep: c_int = @intCast(ids.len);
    try m.keepRows(pos0, @intCast(ids.len));
    const hc = api.getShape(m.hidden)[1];
    const kept = try api.slice(m.hidden, &.{ 0, 0 }, &.{ keep, hc }, &.{ 1, 1 });
    defer api.free(kept);
    try d.commit(m, ids, kept);
}

// ── On the arena ──────────────────────────────────────────────────────────────────────────────────────────────────

fn narrowFits(m: *const Model, ids: []const u32, image: ?media.VisionRows) bool {
    const image_id = if (m.config.vision) |v| v.image_token_id else 0;
    return plan.dispatch.narrowForwardFits(.{
        .rows = ids.len,
        .max_narrow = Model.fixed_rows,
        .has_vision = media.splices(ids, image_id, m.config.hidden_size, image),
    });
}

/// Runs `body(args)`, a `T`, on the load's arena (`kind`), or as it is on a load without plans.
fn onArena(comptime T: type, m: *Model, kind: plan.dispatch.ExecKind, rows: usize, comptime body: anytype, args: anytype) !T {
    const p = m.plans orelse return @call(.auto, body, args);
    const at = m.req.pos;
    var guard = try plan.dispatch.enterArena(&p.host, kind, 0);
    defer guard.deinit();
    const out = blk: {
        const scope: ?GemmScope = if (kind == .wide) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();
        break :blk @call(.auto, body, args);
    } catch |e| {
        guard.deinit();
        if (plan.dispatch.logArenaRefusal(log_tag, rows, at, p.region_rows)) return error.WideFull;
        return e;
    };
    errdefer switch (T) {
        Arr => api.free(out),
        mtp.Draft => {
            var dr = out;
            dr.deinit();
        },
        else => {},
    };
    guard.finish() catch |e| {
        if (plan.dispatch.logArenaRefusal(log_tag, rows, at, p.region_rows)) return error.WideFull;
        return e;
    };
    return out;
}

pub fn runStep(m: *Model, d: ?*Drafter, ids: []const u32, image: ?media.VisionRows, want: Want) !Arr {
    const kind: plan.dispatch.ExecKind = if (narrowFits(m, ids, image)) .narrow else .wide;
    return onArena(Arr, m, kind, ids.len, step, .{ m, d, ids, image, want });
}

pub fn runVerify(m: *Model, ids: []const u32) !Arr {
    return onArena(Arr, m, .narrow, ids.len, verify, .{ m, ids });
}

pub fn runFinish(m: *Model, d: *Drafter, pos0: u32, ids: []const u32) !void {
    return onArena(void, m, .narrow, ids.len, finish, .{ m, d, pos0, ids });
}

pub fn runDraft(m: *Model, d: *Drafter, t1: u32, limit: usize) !mtp.Draft {
    return onArena(mtp.Draft, m, .narrow, limit + 1, Drafter.draft, .{ d, @as(*const Model, m), t1, limit });
}

// ── Dry probes ───────────────────────────────────────────────────────────────────────────────────────────────────

pub const Phase = enum { step, verify, finish, draft };

/// One shape a dry probe runs: `rows` rows after a request `n` rows deep (a finish: of a verify of `rows` rows,
/// keeping `keep`), the head holding `pending` committed rows.
pub const Probe = struct {
    phase: Phase,
    rows: usize,
    n: usize,
    want: Want = .last,
    pending: u32 = 0,
    keep: u32 = 0,
};

const Seed = struct { fill: core.Fill, ids: plan.probe.Ids };
const Ctx = struct { m: *Model, d: ?*Drafter, probe: Probe, reach: usize };

fn recordPass(c: Ctx, gpa: std.mem.Allocator, seed: Seed, driver: *plan.Driver) !plan_trace.Trace {
    const m = c.m;
    const pr = c.probe;
    const n: u32 = @intCast(pr.n);
    const reach: u32 = @intCast(c.reach);
    const ids = try gpa.alloc(u32, @max(pr.rows, 1));
    defer gpa.free(ids);
    plan.probe.fillSpreadIds(ids, seed.ids, m.config.vocab_size, if (m.config.vision) |v| v.image_token_id else 0, 7919);

    // The probe runs on a dry request and dry blocks: no real store is written by it.
    const saved = m.req;
    var dry_req = false;
    var head_saved: ?mtp.Request = null;
    m.dropHidden();
    const blocks = m.takeBlocks();
    defer {
        m.dropHidden();
        m.capture = false;
        if (head_saved) |hs| c.d.?.undoDry(hs);
        m.putBlocks(blocks);
        if (dry_req) m.req.deinit(gpa);
        m.req = saved;
    }
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var state_driver: plan.Driver = .{ .gpa = gpa };
        defer state_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
        defer core.endRecording() catch {};
        m.req = try nemochonk_model.Request.initDry(gpa, m, n, reach);
        dry_req = true;
        try m.makeFixed();
        if (c.d) |d| if (pr.phase != .verify) {
            head_saved = try d.dryState(m, n, reach, pr.pending);
        };
        if (pr.phase == .finish) api.free(try verify(m, ids[0..pr.rows]));
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = seed.fill } }, &rec);
        defer core.endRecording() catch {};
        const scope: ?GemmScope = if (pr.rows > Model.fixed_rows and pr.phase == .step) try GemmScope.begin() else null;
        defer if (scope) |sc| sc.end();
        switch (pr.phase) {
            .step => api.free(try step(m, c.d, ids[0..pr.rows], null, pr.want)),
            .verify => api.free(try verify(m, ids[0..pr.rows])),
            .finish => try finish(m, c.d.?, n, ids[0..pr.keep]),
            .draft => {
                var dr = try c.d.?.draft(m, ids[0], pr.rows);
                dr.deinit();
            },
        }
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err(log_tag ++ " an ask of {d} B outlives a {t} of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, pr.phase, pr.rows, pr.n, at });
        }
        return e;
    };
}

fn recordChecked(m: *Model, d: ?*Drafter, gpa: std.mem.Allocator, probe: Probe, reach: usize) !plan.probe.Passes {
    var mm: plan.probe.Mismatch = undefined;
    return plan.probe.recordChecked(
        gpa,
        Seed{ .fill = .zeros, .ids = .zeros },
        Seed{ .fill = .ramp, .ids = .spread },
        &mm,
        Ctx{ .m = m, .d = d, .probe = probe, .reach = reach },
        recordPass,
    ) catch |e| switch (e) {
        error.ProbeDataSteers => {
            plan.probe.logDataSteers(log_tag, probe.rows, probe.n, mm);
            return error.NemochonkPlanDataSteers;
        },
        else => return e,
    };
}

fn measure(m: *Model, p: *Plans, need: *plan.region.Need, probe: Probe) !void {
    var passes = try recordChecked(m, p.drafter, p.gpa, probe, p.reach);
    defer passes.deinit();
    try plan.probe.foldNeed(p.gpa, need, &passes, p.alignment, p.guard);
}

/// The depths a probe of `rows` rows runs at: fresh, around the DSA layers' dense-to-sparse switch, and the deepest.
fn depths(m: *const Model, reach: usize, rows: usize, out: *[6]usize) []usize {
    const topk: usize = m.config.dsa.topk;
    const deep = reach -| rows;
    var len: usize = 0;
    for ([_]usize{ 0, 1, topk -| rows, topk, topk + 1, deep }) |n| {
        if (n + rows > reach) continue;
        if (std.mem.indexOfScalar(usize, out[0..len], n) != null) continue;
        out[len] = n;
        len += 1;
    }
    return out[0..len];
}

/// Sizes the narrow arena from worst-case dry probes of every narrow unit a request of the load runs to `reach`.
pub fn record(m: *Model, d: ?*Drafter, gpa: std.mem.Allocator, reach: usize, kv: KVQuantConfig) !*Plans {
    const t0 = @import("../load_clock.zig").now();
    const p = try gpa.create(Plans);
    p.* = .{ .gpa = gpa, .reach = reach, .kv = kv, .drafter = d };
    errdefer p.destroy(gpa);
    m.logits_rows = if (d != null) Model.fixed_rows else 1;
    const rows_max: usize = @min(@as(usize, Model.fixed_rows), reach);
    const pendings: []const u32 = if (d != null) &.{ 0, mtp.max_pending } else &.{0};
    var probes: usize = 0;
    var buf: [6]usize = undefined;
    for (1..rows_max + 1) |rows| for (depths(m, reach, rows, &buf)) |n| {
        for (pendings) |pending| for ([_]Want{ .last, .hidden_last }) |want| {
            try measure(m, p, &p.narrow, .{ .phase = .step, .rows = rows, .n = n, .want = want, .pending = pending });
            probes += 1;
        };
        if (d == null or rows < 2) continue;
        try measure(m, p, &p.narrow, .{ .phase = .verify, .rows = rows, .n = n });
        for (1..rows + 1) |keep| for (pendings) |pending| {
            try measure(m, p, &p.narrow, .{ .phase = .finish, .rows = rows, .n = n, .keep = @intCast(keep), .pending = pending });
            probes += 1;
        };
        probes += 1;
    };
    if (d) |h| for (depths(m, reach, 1, &buf)) |n| for (pendings) |pending| {
        try measure(m, p, &p.narrow, .{ .phase = .draft, .rows = h.depth, .n = n, .pending = pending });
        probes += 1;
    };
    const narrow_layout = plan.region.withNarrowHeadroom(p.narrow, p.alignment);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info(log_tag ++ " {d} worst-case probes to {d}: raw narrow scratch {d} KB (with headroom {d} KB), host ring {d} KB x 2; recorded in {d} ms\n", .{
        probes, reach, p.narrow.scratch >> 10, narrow_layout.scratch >> 10, narrow_layout.host >> 10, ms,
    });
    return p;
}

/// The wide region a prefill chunk of `rows` rows needs, its worst case over the request's depth and readout
/// (cached on `p` by width).
pub fn regionAt(m: *Model, p: *Plans, rows: usize) !plan.region.Need {
    if (p.wide_cache.get(rows)) |cached| return cached;
    const t0 = @import("../load_clock.zig").now();
    var most: plan.region.Need = .{};
    if (rows > Model.fixed_rows) {
        const pending: u32 = if (p.drafter != null) mtp.max_pending else 0;
        for ([_]usize{ p.reach -| rows, 0 }) |n| for ([_]Want{ .last, .hidden_last }) |want| {
            try measure(m, p, &most, .{ .phase = .step, .rows = rows, .n = n, .want = want, .pending = pending });
        };
    }
    try p.wide_cache.put(p.gpa, rows, most);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info(log_tag ++ " {d}-row prefill region: raw scratch {d} KB, host {d} KB; measured in {d} ms\n", .{ rows, most.scratch >> 10, most.host >> 10, ms });
    return most;
}

/// Makes the load's narrow arena and the shared wide region at `wide_rows`-row chunks.
pub fn makeArena(m: *Model, p: *Plans, wide_rows: usize) !void {
    const wide_need: plan.region.Need = if (wide_rows > 0) try regionAt(m, p, wide_rows) else .{};
    p.region = wide_need;
    p.region_rows = wide_rows;
    try p.host.mount(p.narrow, wide_need.max(p.encode), p.alignment, p.guard, null, .within_wide);
    const layout = p.host.layoutFor(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    plan.arena_host.logArenaReady(log_tag, layout, p.host.narrowBytes(), wide_rows);
}
