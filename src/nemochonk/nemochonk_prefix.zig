//! NemoChonk prefix cache (`arch/prefix.zig`): the request state is the restore target. A restore point is the whole
//! trunk state at one position as an `SSMCheckpoint` with one snapshot layer per canonical block: a GDP block's fixed
//! `(conv [K-1, C] bf16, ssm [H, Dv, Dk] f32)`, a DSA block's raw cache rows `(kv [pos, kv row bytes], index [pos,
//! index row bytes])` u8, which grow one row a token (the SSD tier stores them by span, `setDiskGrownSpec`). The RAM
//! tier keeps detached points (`.snapshots`); the SSD tier holds the points whole (`points_hold_state`) and a restore
//! reads one straight into the state. The MTP head's draft state is never a part of a point: a restore resets it.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const live_points = @import("../live_points.zig");
const model = @import("../model.zig");
const log = @import("../log.zig");
const restore_dump = @import("../restore_dump.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const nemochonk_model = @import("nemochonk_model.zig");
const nemochonk_config = @import("nemochonk_config.zig");
const dsa = @import("nemochonk_dsa.zig");
const Arr = api.Arr;
const SSMCheckpoint = trunk.SSMCheckpoint;
const Snapshot = @import("../ssm_cache.zig").SSMCacheEntrySnapshot;

/// The load's state: its model and the MTP head a restore resets.
pub const State = *@import("arch.zig").State;

pub const row_span: u32 = prefix_controller.default_row_span;
pub const disk_checkpoint_cap: u32 = prefix_controller.default_disk_checkpoint_cap;
pub const checkpointMax = prefix_controller.checkpointMax;

const Bridge = prefix_controller.EngineBridge(.{
    .pc = pc,
    .kv_disk_cache = kv_disk_cache,
    .live_points = live_points,
    .mlx = api.prefix_compat,
    .trunk = trunk,
});
const Ctrl = prefix_controller.Controller(Bridge, Adapter);

fn modelOf(st: State) !*nemochonk_model.Model {
    return st.model orelse error.NemochonkModelMissing;
}

/// The request forgets everything; the head too.
pub fn reset(st: State) void {
    if (st.model) |m| m.reset();
    if (st.drafter) |d| d.reset();
}

/// The model's whole state is the restore point: without points nothing restores.
pub fn checkpointsRequired(config: *const model.ModelConfig) bool {
    _ = config;
    return true;
}

pub fn restorePointModel(xfm: *trunk.Trunk) bool {
    return xfm.arch_state.nemochonk.model != null;
}

/// The state's position, then each block's arrays as a point holds them.
pub fn stateDigest(st: State, h: *std.crypto.hash.sha2.Sha256, s: api.Stream) !void {
    const m = try modelOf(st);
    const owned = api.engine.widePhase();
    defer owned.end();
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, m.req.pos)));
    if (m.req.pos == 0) return;
    var cp = try capture(m.gpa, m, m.req.pos);
    defer cp.deinit(m.gpa);
    for (cp.layers) |l| {
        try restore_dump.feedArray(h, l.conv_state, s);
        try restore_dump.feedArray(h, l.ssm_state, s);
    }
}

/// A prefill point of the model at `pos`, where the request stands.
pub fn captureCheckpoint(allocator: std.mem.Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, to_ssd: bool) !?SSMCheckpoint {
    _ = .{ ctx, to_ssd };
    const m = xfm.arch_state.nemochonk.model orelse return null;
    return try capture(allocator, m, pos);
}

/// The model's state at `pos` as an owned point: the GDP arrays shared (a planned forward first swaps a shared state
/// array for a copy of its own, `Model.prepareRequest`), the DSA rows copied. A capture asks the pool past the seal.
pub fn capture(allocator: std.mem.Allocator, m: *nemochonk_model.Model, pos: usize) !SSMCheckpoint {
    const owned = api.engine.widePhase();
    defer owned.end();
    const c = &m.config;
    if (pos == 0 or m.req.pos != pos) return error.NemochonkCachePositionMismatch;
    const n = c.num_hidden_layers;
    const layers = try allocator.alloc(Snapshot, n);
    var made: usize = 0;
    errdefer {
        for (layers[0..made]) |l| {
            api.free(l.conv_state);
            api.free(l.ssm_state);
        }
        allocator.free(layers);
    }
    var gi: usize = 0;
    var di: usize = 0;
    const p: u32 = @intCast(pos);
    for (layers, 0..) |*l, b| {
        switch (c.blocks[b].mixer) {
            .gdp => {
                const s = &m.req.gdp[gi];
                gi += 1;
                const conv = try api.retain(s.conv orelse return error.NemochonkPointMismatch);
                errdefer api.free(conv);
                const ssm = try api.retain(s.ssm orelse return error.NemochonkPointMismatch);
                l.* = .{ .conv_state = conv, .ssm_state = ssm, .initialized = true };
            },
            .dsa => {
                const cache = &m.req.dsa[di];
                di += 1;
                const kv = try cache.readRows(.kv, 0, p);
                errdefer api.free(kv);
                const idx = if (cache.indexed) try cache.readRows(.index, 0, p) else try placeholder();
                l.* = .{ .conv_state = kv, .ssm_state = idx, .initialized = true };
            },
        }
        made += 1;
    }
    return .{ .pos = pos, .layers = layers };
}

/// The one-byte array an unindexed DSA block's index field holds (the SSD tier reads it back as nothing).
fn placeholder() !Arr {
    return api.newData(&[_]u8{0}, &.{1}, .uint8);
}

fn isPlaceholder(dt: api.Dtype, shape: []const c_int) bool {
    return dt == .uint8 and shape.len == 1 and shape[0] == 1;
}

/// Every DSA cache holds room for `rows` tokens.
fn reserveRows(m: *nemochonk_model.Model, rows: u32) !void {
    for (m.req.dsa) |*cache| if (cache.cap < rows) {
        var cap = @max(cache.cap, 256);
        while (cap < rows) cap *= 2;
        try cache.reserve(cap);
    };
}

fn gdpShapes(m: *const nemochonk_model.Model) struct { conv: [2]c_int, ssm: [3]c_int } {
    const g = m.gdp_geom;
    return .{
        .conv = .{ @intCast(g.kernel - 1), @intCast(g.convDim()) },
        .ssm = .{ @intCast(g.heads), @intCast(g.dv), @intCast(g.dk) },
    };
}

/// Makes the request's state the point `cp`: the GDP arrays are shared, the DSA rows written into the caches.
pub fn restore(st: State, cp: *const SSMCheckpoint) !void {
    const m = try modelOf(st);
    const owned = api.engine.widePhase();
    defer owned.end();
    const c = &m.config;
    if (cp.layers.len != c.num_hidden_layers or cp.pos == 0) return error.NemochonkPointMismatch;
    reset(st);
    errdefer reset(st);
    const p: u32 = @intCast(cp.pos);
    try reserveRows(m, p);
    const shapes = gdpShapes(m);
    var gi: usize = 0;
    var di: usize = 0;
    for (cp.layers, 0..) |l, b| switch (c.blocks[b].mixer) {
        .gdp => {
            if (!std.mem.eql(c_int, api.getShape(l.conv_state), &shapes.conv) or api.dtype(l.conv_state) != .bfloat16 or
                !std.mem.eql(c_int, api.getShape(l.ssm_state), &shapes.ssm) or api.dtype(l.ssm_state) != .float32) return error.NemochonkPointMismatch;
            const conv = try api.retain(l.conv_state);
            errdefer api.free(conv);
            m.req.gdp[gi] = .{ .conv = conv, .ssm = try api.retain(l.ssm_state) };
            gi += 1;
        },
        .dsa => {
            const cache = &m.req.dsa[di];
            di += 1;
            try expectRows(l.conv_state, p, cache.g.kvRowBytes());
            if (cache.indexed) {
                try expectRows(l.ssm_state, p, cache.g.indexRowBytes());
                try cache.writeRows(.index, 0, l.ssm_state);
            } else if (!isPlaceholder(api.dtype(l.ssm_state), api.getShape(l.ssm_state))) return error.NemochonkPointMismatch;
            try cache.writeRows(.kv, 0, l.conv_state);
        },
    };
    m.req.pos = p;
}

fn expectRows(a: Arr, rows: u32, row_bytes: u32) !void {
    const s = api.getShape(a);
    if (s.len != 2 or s[0] != rows or s[1] != row_bytes or api.dtype(a) != .uint8) return error.NemochonkPointMismatch;
}

/// Installs the RAM entry's deepest point at or below `restore_cap`; 0 when none serves.
pub fn restoreEntry(hc: *pc.HotPrefixCache, st: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    return Ctrl.restoreEntry(hc, st, e, restore_cap, prompt_ids);
}

/// The SSD arm: the stored point under the match that beats the RAM match, read whole into the state.
pub fn restoreDisk(
    hc: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    st: State,
    target_cache: *trunk.KVCache,
    ram_eff: usize,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    dflash_target: ?pc.DflashTarget,
    s: api.Stream,
) ?pc.LookupResult {
    _ = .{ dflash_target, s };
    const owned = api.engine.widePhase();
    defer owned.end();
    return Ctrl.restoreDisk(hc, d, st, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
}

/// The SSD tier holds whole points: a DSA block's two fields grow one row a token, a GDP block's are fixed.
pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const model.ModelConfig, disk: *kv_disk_cache.DiskTier) !void {
    const c = config.nemochonk orelse return;
    disk.points_hold_state = true;
    const divs = try allocator.alloc(u32, c.num_hidden_layers);
    defer allocator.free(divs);
    const g = dsa.Geometry.of(&c, c.dsa);
    var per_token: u64 = 0;
    for (divs, 0..) |*dv, b| {
        const spec = c.blocks[b];
        dv.* = if (spec.mixer == .dsa) 1 else 0;
        if (spec.mixer == .dsa) per_token += g.bytesPerToken(spec.sharing == .full);
    }
    try disk.setGrownSpec(row_span, divs, per_token);
}

/// The SSD namespace names the state layout and the cache widths a point's rows were written at.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const model.ModelConfig, model_dir: []const u8, xfm: *trunk.Trunk) !?[]u8 {
    _ = .{ model_dir, xfm };
    const c = config.nemochonk orelse return null;
    return try std.fmt.allocPrint(allocator, "nemochonk-state-v1-kv{s}-ix{s}", .{
        if (c.dsa.fp8_kv_cache) "fp8" else "bf16",
        if (c.dsa.fp8_indexer) "fp8" else "bf16",
    });
}

/// A disk read's destinations: GDP arrays made here and adopted by `installDisk`, DSA rows written in place.
const Into = struct {
    m: State,
    conv: [nemochonk_config.max_blocks]Arr = @splat(api.none),
    ssm: [nemochonk_config.max_blocks]Arr = @splat(api.none),
    kv_rows: [nemochonk_config.max_blocks]usize = @splat(0),
    idx_rows: [nemochonk_config.max_blocks]usize = @splat(0),
    failed: ?anyerror = null,

    pub fn deinit(self: *Into) void {
        for (&self.conv, &self.ssm) |*a, *b| {
            if (a.ctx != null) api.free(a.*);
            if (b.ctx != null) api.free(b.*);
            a.* = api.none;
            b.* = api.none;
        }
    }

    fn dest(ctx: *anyopaque, li: usize, field: u1, row: usize, t: @import("../prefix_vfs_tensors.zig").Named) anyerror!?[]u8 {
        const self: *Into = @ptrCast(@alignCast(ctx));
        if (isPlaceholder(t.dtype, t.shape)) return null;
        return self.place(li, field, row, t.dtype, t.shape) catch |e| {
            self.failed = e;
            return e;
        };
    }

    fn place(self: *Into, b: usize, field: u1, row: usize, dt: api.Dtype, shape: []const c_int) ![]u8 {
        const m = try modelOf(self.m);
        const owned = api.engine.widePhase();
        defer owned.end();
        const c = &m.config;
        if (b >= c.num_hidden_layers) return error.NemochonkPointMismatch;
        switch (c.blocks[b].mixer) {
            .gdp => {
                const shapes = gdpShapes(m);
                const want: []const c_int = if (field == 0) &shapes.conv else &shapes.ssm;
                const want_dt: api.Dtype = if (field == 0) .bfloat16 else .float32;
                const slot = if (field == 0) &self.conv[b] else &self.ssm[b];
                if (row != 0 or slot.ctx != null or dt != want_dt or !std.mem.eql(c_int, shape, want)) return error.NemochonkPointMismatch;
                slot.* = try api.zeros(shape, dt);
                return api.engine.hostWritable(slot.*);
            },
            .dsa => {
                const cache = &m.req.dsa[mixerIndex(c, b)];
                if (field == 1 and !cache.indexed) return error.NemochonkPointMismatch;
                const buf = if (field == 0) cache.kv else cache.idx;
                const rb: usize = @intCast(api.getShape(buf)[1]);
                if (shape.len != 2 or dt != .uint8 or shape[1] != rb or shape[0] < 0) return error.NemochonkPointMismatch;
                const n: usize = @intCast(shape[0]);
                const at = @as(usize, cache.base) + row;
                if (at + n > cache.cap) return error.NemochonkPointMismatch;
                const counted = if (field == 0) &self.kv_rows[b] else &self.idx_rows[b];
                if (row != counted.*) return error.NemochonkPointMismatch;
                counted.* += n;
                const bytes = try api.engine.hostWritable(buf);
                return bytes[at * rb ..][0 .. n * rb];
            },
        }
    }
};

/// The state emptied and its caches made `pos` rows long, for a disk read to write into (`Into.dest`).
fn beginInto(st: State, pos: u32) !void {
    const m = try modelOf(st);
    const owned = api.engine.widePhase();
    defer owned.end();
    reset(st);
    try reserveRows(m, pos);
}

/// The state stands at the point the disk read wrote into `into`, every array of it in place.
fn installInto(st: State, into: *Into, pos: u32) !void {
    const m = try modelOf(st);
    errdefer reset(st);
    const c = &m.config;
    var gi: usize = 0;
    var di: usize = 0;
    for (0..c.num_hidden_layers) |b| switch (c.blocks[b].mixer) {
        .gdp => {
            if (into.conv[b].ctx == null or into.ssm[b].ctx == null) return error.NemochonkPointMismatch;
            m.req.gdp[gi].deinit();
            m.req.gdp[gi] = .{ .conv = into.conv[b], .ssm = into.ssm[b] };
            into.conv[b] = api.none;
            into.ssm[b] = api.none;
            gi += 1;
        },
        .dsa => {
            const cache = &m.req.dsa[di];
            di += 1;
            if (into.kv_rows[b] != pos or (cache.indexed and into.idx_rows[b] != pos)) return error.NemochonkPointMismatch;
            cache.len = pos;
        },
    };
    m.req.pos = pos;
}

/// Block `b`'s index among the blocks of its mixer kind.
fn mixerIndex(c: *const nemochonk_config.Config, b: usize) usize {
    var i: usize = 0;
    for (c.blocks[0..b]) |spec| {
        if (spec.mixer == c.blocks[b].mixer) i += 1;
    }
    return i;
}

const Adapter = struct {
    pub const Model = State;
    pub const ConstModel = State;
    pub const DiskInto = Into;
    pub const log_tag = "[nemochonk-prefix]";

    pub fn restoreFromCheckpoint(st: State, cp: *const SSMCheckpoint, _: []const u32) !void {
        return restore(st, cp);
    }

    pub fn onEntryRestored(_: *pc.HotPrefixCache, _: State, _: *const SSMCheckpoint, _: Bridge.Latch) void {}

    pub fn stateStream(st: State) api.Stream {
        return if (st.model) |m| m.s else api.stream();
    }

    pub fn resetModel(st: State) void {
        reset(st);
    }

    pub fn planDiskInto(d: *kv_disk_cache.DiskTier, st: State, _: *trunk.KVCache, idx: usize, pos: u32, into: *Into) !*kv_disk_cache.DiskTier.PointJob {
        const m = try modelOf(st);
        try beginInto(st, pos);
        return d.beginPoint(idx, pos, m.config.num_hidden_layers, .{ .ctx = into, .dest = Into.dest }, m.s) catch |e| return into.failed orelse e;
    }

    pub fn installDisk(d: *kv_disk_cache.DiskTier, st: State, target_cache: *trunk.KVCache, job: *kv_disk_cache.DiskTier.PointJob, into: *Into, _: []const u32) !void {
        const m = try modelOf(st);
        const owned = api.engine.widePhase();
        defer owned.end();
        try d.endPoint(job, target_cache, m.s);
        return installInto(st, into, job.pos);
    }

    pub fn onDiskRestored(hc: *pc.HotPrefixCache, _: State, entry_id: u64, cp: u32, _: usize, _: u64, _: Bridge.Latch) pc.LookupResult {
        hc.last_restored_disk_id = entry_id;
        return Bridge.diskLookupResult(entry_id, cp);
    }

    pub fn logDiskRestoreFailed(err: anyerror) void {
        log.warn("  [disk-cache] NemoChonk restore failed: {s}; RAM or cold path\n", .{@errorName(err)});
    }
};

// ── Tests ─────────────────────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const model_weights = @import("../model_weights.zig");
const mtp = @import("nemochonk_mtp.zig");

/// The tiny raw fixture (`NEMOCHONK_BF16_TINY`) with its MTP head, beside its oracle's prompt ids.
const Tiny = struct {
    c: nemochonk_config.Config,
    w: model_weights.Weights,
    oracle: model_weights.Weights,

    fn open(a: std.mem.Allocator, s: api.Stream) !Tiny {
        const dir = std.mem.span(std.c.getenv("NEMOCHONK_BF16_TINY") orelse return error.SkipZigTest);
        const io = std.Io.Threaded.global_single_threaded.io();
        var dd = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer dd.close(io);
        const params = try dd.readFileAlloc(io, "params.json", a, .limited(1 << 20));
        defer a.free(params);
        const text = (try nemochonk_config.canonicalFromParams(a, params)).?;
        defer a.free(text);
        const c = try nemochonk_config.parseSlice(a, text);
        var cat = try @import("../checkpoint_catalog.zig").CheckpointCatalog.open(a, io, dir);
        defer cat.deinit();
        var w = try @import("nemochonk_load.zig").rawWeightsFromCatalog(a, &cat, &c, false, true);
        errdefer w.deinit();
        var oracle = model_weights.Weights.init(a);
        errdefer oracle.deinit();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/oracle.safetensors", .{dir}, 0);
        defer a.free(path);
        try model_weights.loadSafetensorsFile(a, &oracle, path.ptr, s, true);
        return .{ .c = c, .w = w, .oracle = oracle };
    }

    fn deinit(self: *Tiny) void {
        self.oracle.deinit();
        self.w.deinit();
    }

    fn ids(self: *Tiny, a: std.mem.Allocator) ![]u32 {
        const v = try api.data(i32, self.oracle.get("long.ids") orelse return error.NemochonkOracleIds);
        const out = try a.alloc(u32, v.len);
        for (out, v) |*o, x| o.* = @intCast(x);
        return out;
    }
};

/// Runs `ids` in `chunks`-row forwards (the head committing each when it is on); the last forward's logits, every row.
fn run(st: State, ids: []const u32, chunk: usize) ![]f32 {
    const m = st.model.?;
    var out: Arr = api.none;
    defer api.free(out);
    var at: usize = 0;
    while (at < ids.len) {
        const end = @min(ids.len, at + chunk);
        if (out.ctx != null) api.free(out);
        out = try m.forward(ids[at..end], null, .all);
        if (st.drafter) |d| try d.commit(m, ids[at..end], m.hidden);
        at = end;
    }
    try api.eval(out);
    return testing.allocator.dupe(f32, try api.data(f32, out));
}

/// The point read back the way the SSD tier writes it into the state: every array through `Into.dest`, the rows in
/// segments of `seg` rows.
fn throughDisk(st: State, cp: *const SSMCheckpoint, seg: usize) !void {
    const pos: u32 = @intCast(cp.pos);
    try beginInto(st, pos);
    var into: Into = .{ .m = st };
    defer into.deinit();
    for (cp.layers, 0..) |l, li| {
        for ([_]Arr{ l.conv_state, l.ssm_state }, 0..) |arr, f| {
            const field: u1 = @intCast(f);
            const shape = api.getShape(arr);
            const host = try api.copyOwned(arr);
            defer api.free(host);
            try api.eval(host);
            const bytes = try api.engine.hostWritable(host);
            const rows_whole = arr.ctx != null and api.dtype(arr) == .uint8 and shape.len == 2;
            if (!rows_whole) {
                const t: @import("../prefix_vfs_tensors.zig").Named = .{ .key = "", .dtype = api.dtype(arr), .shape = shape };
                if (try Into.dest(&into, li, field, 0, t)) |dst| @memcpy(dst, bytes);
                continue;
            }
            const rows: usize = @intCast(shape[0]);
            const rb: usize = @intCast(shape[1]);
            var r: usize = 0;
            while (r < rows) : (r += seg) {
                const n = @min(seg, rows - r);
                const sh = [_]c_int{ @intCast(n), shape[1] };
                const t: @import("../prefix_vfs_tensors.zig").Named = .{ .key = "", .dtype = .uint8, .shape = &sh };
                const dst = (try Into.dest(&into, li, field, r, t)).?;
                @memcpy(dst, bytes[r * rb ..][0 .. n * rb]);
            }
        }
    }
    try installInto(st, &into, pos);
}

const Restore = enum { ram, disk };

/// Runs on the engine the calling test turned on. Its weights are MLX's and its eager forwards unplanned: a load the
/// step still holds would leave MLX at rest, so the held loads go first, and the forwards ask the pool as a wide phase.
fn checkRestore(how: Restore, with_mtp: bool) !void {
    @import("../test_rest.zig").releaseHeld();
    const a = testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    const owned = api.engine.widePhase();
    defer owned.end();

    var tiny = try Tiny.open(a, s);
    defer tiny.deinit();
    const m = try nemochonk_model.Model.init(a, tiny.c, &tiny.w, s);
    defer m.deinit();
    m.keep_hidden = with_mtp;
    const d: ?*mtp.Drafter = if (with_mtp) try mtp.Drafter.init(a, &tiny.c, &tiny.w) else null;
    defer if (d) |h| h.deinit();
    var arch_st: @import("arch.zig").State = .{ .model = m, .drafter = d };
    const st: State = &arch_st;

    const ids = try tiny.ids(a);
    defer a.free(ids);
    const k = ids.len / 2;

    // A fresh request: the prefix in chunks of three, then the rest.
    reset(st);
    const head = try run(st, ids[0..k], 3);
    a.free(head);
    const want = try run(st, ids[k..], ids.len);
    defer a.free(want);

    // The prefix again, its point kept, then another prompt overwrites every row and state the point holds.
    reset(st);
    const again = try run(st, ids[0..k], 3);
    a.free(again);
    var cp = try capture(a, m, k);
    defer cp.deinit(a);
    reset(st);
    const other = try run(st, ids[k..], 2);
    a.free(other);

    switch (how) {
        .ram => try restore(st, &cp),
        .disk => try throughDisk(st, &cp, 2),
    }
    try testing.expectEqual(@as(u32, @intCast(k)), m.req.pos);
    if (d) |h| {
        try testing.expectEqual(@as(u32, 0), h.req.cache.len);
        try testing.expectEqual(@as(u32, 0), h.req.n);
        try testing.expect(h.req.hs.ctx == null);
    }
    const got = try run(st, ids[k..], ids.len);
    defer a.free(got);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
}

test "nemochonk prefix: a RAM point restored after another prompt gives the fresh prefill's logits bit for bit" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    try checkRestore(.ram, false);
}

test "nemochonk prefix: a point read back in SSD segments gives the fresh prefill's logits bit for bit" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    try checkRestore(.disk, false);
}

test "nemochonk prefix: with the MTP head loaded a restore resets its draft state and the trunk's logits are the fresh ones" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    try checkRestore(.ram, true);
}
