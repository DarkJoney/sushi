//! NemoChonk loader (`arch.zig` `load` slot). A raw consolidated checkpoint is read straight into canonical resident
//! tensors (`nemochonk_canon`); a canonical pack is read tensor for tensor. Unknown tensor names refuse the load.
const std = @import("std");
const mlx = @import("../mlx.zig");
const api = @import("../tensor/api.zig");
const exl3 = @import("sushi_exl3");
const log = @import("../log.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const expert_io = @import("../expert_io.zig");
const census = @import("nemochonk_census.zig");
const nemochonk_config = @import("nemochonk_config.zig");
const canon = @import("nemochonk_canon.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const catalog_loader = @import("../arch/catalog_loader.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const TensorEntry = catalog_mod.TensorEntry;
const ModelConfig = model.ModelConfig;
const Config = nemochonk_config.Config;

/// Bytes `entry` holds once loaded: a qscale is consumed by snapping, a widened BF16 doubles.
pub fn entryHeldBytes(entry: *const TensorEntry) u64 {
    if (std.mem.endsWith(u8, entry.name, ".qscale_weight")) return 0;
    if (entry.dtype == .bfloat16 and widens(entry.name)) return entry.nbytes * 2;
    return entry.nbytes;
}

fn widens(name: []const u8) bool {
    for ([_][]const u8{ ".gate.weight", ".router_biases", ".A_log", ".dt_bias" }) |s| {
        if (std.mem.endsWith(u8, name, s)) return true;
    }
    return false;
}

/// Whether `catalog` holds the raw consolidated layout (`tok_embeddings.weight`) rather than a canonical pack.
pub fn isRawCatalog(catalog: *const CheckpointCatalog) bool {
    return catalog.get("tok_embeddings.weight") != null;
}

fn entryOf(c: *const Config, key: []const u8, buf: []u8) !?census.Entry {
    if (std.mem.startsWith(u8, key, "model.") or std.mem.startsWith(u8, key, "lm_head.") or std.mem.startsWith(u8, key, "mtp.")) {
        return try census.classify(c, key);
    }
    return census.mapRaw(c, key, buf);
}

const CatalogSpec = struct {
    pub const OwnConfig = Config;
    pub const log_name = "nemochonk";
    pub const load_tag = "nemochonk";
    pub const UnknownErr = error.NemochonkTensorUnknown;
    pub const ConfigMissingErr = error.NemochonkConfigMissing;
    pub const index_head_markers: []const []const u8 = &.{ "\"mtp_linear.weight\"", "\"mtp.linear.weight\"" };

    pub fn ownConfig(config: *const ModelConfig) ?*const OwnConfig {
        return if (config.nemochonk) |*c| c else null;
    }

    pub fn hasMtpConfig(c: *const OwnConfig) bool {
        return c.mtp.n_layers > 0;
    }

    pub const drafterOn = @import("nemochonk_load.zig").drafterOn;

    pub fn bucketOf(c: *const OwnConfig, key: []const u8) !catalog_loader.Bucket {
        var buf: [160]u8 = undefined;
        const e = (try entryOf(c, key, &buf)) orelse return .skip;
        if (e.role == .vision) return .vision;
        if (e.mtp) return .mtp;
        if (e.role == .expert) return .routed_expert;
        return .trunk;
    }

    pub fn isTransientEntry(entry: *const TensorEntry, config: *const ModelConfig) bool {
        _ = entry;
        _ = config;
        return false;
    }

    pub fn entryHeldBytes(entry: *const TensorEntry) !u64 {
        return @import("nemochonk_load.zig").entryHeldBytes(entry);
    }

    pub fn shipsHeadFromCatalog(catalog: *const CheckpointCatalog) bool {
        return catalog.get("mtp_linear.weight") != null or catalog.get("mtp.linear.weight") != null;
    }
};

/// Whether this load keeps the MTP head: MTP resolved on (`stream_mtp_head`) for a checkpoint whose config ships one.
pub fn drafterOn(config: *const ModelConfig) bool {
    const c = config.nemochonk orelse return false;
    return config.stream_mtp_head and c.mtpDepth() > 0;
}

const Loader = catalog_loader.CatalogLoader(CatalogSpec);

pub const kept = Loader.kept;
pub const keptWith = Loader.keptWith;
pub const catalogResidentSplit = Loader.catalogResidentSplit;
pub const residentLoadBytesFromCatalog = Loader.residentLoadBytesFromCatalog;
pub const residentLoadBytes = Loader.residentLoadBytes;
pub const shipsHead = Loader.shipsHead;

// ── Raw checkpoint → canonical tensors (`nemochonk_canon`) ────────────────────────────────────────────────────────

fn canonDtype(d: mlx.mlx_dtype) !canon.Dtype {
    return switch (d) {
        .float32 => .float32,
        .bfloat16 => .bfloat16,
        .uint32 => .uint32,
        .uint8 => .uint8,
        else => error.NemochonkTensorDtype,
    };
}

fn mlxDtype(d: canon.Dtype) mlx.mlx_dtype {
    return switch (d) {
        .float32 => .float32,
        .bfloat16 => .bfloat16,
        .uint32 => .uint32,
        .uint8 => .uint8,
    };
}

fn openShard(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, si: usize) !std.c.fd_t {
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ catalog.dir_path, catalog.shards[si].name }, 0);
    defer gpa.free(path);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) {
        log.err("nemochonk: cannot open {s}\n", .{path});
        return error.NemochonkShardOpenFailed;
    }
    expert_io.applyReadHints(fd, .{ .readahead_off = false });
    return fd;
}

/// Reads a raw consolidated checkpoint into canonical resident tensors.
pub fn rawWeightsFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, c: *const Config, want_vision: bool, want_mtp: bool) !model_weights.Weights {
    var srcs: std.ArrayList(canon.Src) = .empty;
    defer srcs.deinit(gpa);
    for (catalog.tensors, 0..) |*entry, i| {
        // An unindexed folder may hold other safetensors beside its weights (an oracle, a capture).
        if (!catalog.uses_index and !std.mem.startsWith(u8, catalog.shards[entry.shard_idx].name, "consolidated")) continue;
        var src: canon.Src = .{ .name = entry.name, .dtype = try canonDtype(entry.dtype), .ndim = entry.ndim, .nbytes = entry.nbytes, .id = @intCast(i) };
        for (0..entry.ndim) |d| src.shape[d] = entry.shape[d];
        try srcs.append(gpa, src);
    }
    var plan: canon.Plan = .{ .gpa = gpa };
    defer plan.deinit();
    try canon.planRaw(&plan, c, srcs.items, want_vision, want_mtp);

    const regions = try gpa.alloc(?*model_weights.MappedRegion, plan.outs.items.len);
    defer gpa.free(regions);
    @memset(regions, null);
    defer for (regions) |r| if (r) |region| model_weights.destroyRegion(region);
    for (plan.outs.items, regions) |*o, *region| {
        if (o.filled() != o.bytes) {
            log.err("nemochonk: canonical {s} expects {d} bytes, the checkpoint fills {d}\n", .{ o.name, o.bytes, o.filled() });
            return error.NemochonkTensorShape;
        }
        region.* = try model_weights.ownedRegionDeferredPin(o.bytes);
    }

    const fds = try gpa.alloc(std.c.fd_t, catalog.shards.len);
    defer gpa.free(fds);
    @memset(fds, -1);
    defer for (fds) |fd| if (fd >= 0) {
        _ = std.c.close(fd);
    };
    var reads: std.ArrayList(expert_io.ReadOp) = .empty;
    defer reads.deinit(gpa);
    for (plan.outs.items, regions) |*o, region| for (o.pieces.items) |*pc| {
        const entry = &catalog.tensors[pc.entry.id];
        const si = entry.shard_idx;
        if (fds[si] < 0) fds[si] = try openShard(gpa, catalog, si);
        const n: usize = @intCast(entry.nbytes);
        const dst: []u8 = if (canon.readsDirect(pc)) region.?.ptr[pc.at..][0..n] else blk: {
            pc.staged = try gpa.alloc(u8, n);
            break :blk pc.staged;
        };
        try reads.append(gpa, .{ .fd = fds[si], .offset = entry.file_offset, .dst = dst });
        if (pc.qscale) |qsrc| {
            const qs = &catalog.tensors[qsrc.id];
            if (fds[qs.shard_idx] < 0) fds[qs.shard_idx] = try openShard(gpa, catalog, qs.shard_idx);
            pc.scales = try gpa.alloc(u8, @intCast(qs.nbytes));
            try reads.append(gpa, .{ .fd = fds[qs.shard_idx], .offset = qs.file_offset, .dst = pc.scales });
        }
    };
    var pool = expert_io.IoPool.init(gpa, expert_io.IoPool.default_workers);
    defer pool.deinit();
    try pool.readBatch(reads.items);

    var result = model_weights.Weights.init(gpa);
    errdefer result.deinit();
    for (plan.outs.items, regions) |*o, *slot| {
        const region = slot.*.?;
        try canon.finish(o, region.ptr[0..o.bytes], c.max_forget);
        for (o.pieces.items) |*pc| {
            if (pc.staged.len > 0) gpa.free(pc.staged);
            if (pc.scales.len > 0) gpa.free(pc.scales);
            pc.staged = &.{};
            pc.scales = &.{};
        }
        var shape: [4]c_int = undefined;
        for (0..o.ndim) |d| shape[d] = o.shape[d];
        slot.* = null;
        const read = try model_weights.wrapFilledRegion(region, o.bytes, shape[0..o.ndim], mlxDtype(o.dtype));
        const key = try gpa.dupe(u8, o.name);
        errdefer gpa.free(key);
        try result.map.put(key, read.array);
    }
    model_weights.scheduleAsyncPin();
    return result;
}

pub fn weightsFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) !model_weights.Weights {
    const c = if (config.nemochonk) |*own| own else return error.NemochonkConfigMissing;
    if (isRawCatalog(catalog)) return rawWeightsFromCatalog(allocator, catalog, c, load_vision and config.has_vision, drafterOn(config));
    var w = try @import("../arch/cooler_kit.zig").CatalogWeights(CatalogSpec).weightsFromCatalog(allocator, catalog, config, load_vision);
    errdefer w.deinit();
    try packOrderTrellis(allocator, &w);
    return w;
}

/// An STQ pack's pair-major routed trellis (`<bank>.trellis_pm` U16 `[E, out/32, in/16, 2, n]`) rewritten in the pack
/// order the indexed expert kernels read (`<bank>.trellis` `[E, in/16, out/16, n]`), the same tiles moved on the host.
fn packOrderTrellis(gpa: std.mem.Allocator, w: *model_weights.Weights) !void {
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(gpa);
    var it = w.map.keyIterator();
    while (it.next()) |k| if (std.mem.endsWith(u8, k.*, ".trellis_pm")) try names.append(gpa, k.*);
    for (names.items) |name| {
        const pm = w.map.get(name).?;
        const sh = api.getShape(pm);
        if (sh.len != 5 or sh[3] != 2 or api.dtype(pm) != .uint16) return error.NemochonkTensorShape;
        const e: usize = @intCast(sh[0]);
        const ot: usize = @intCast(sh[1] * 2);
        const in_t: usize = @intCast(sh[2]);
        const n: usize = @intCast(sh[4]);
        const src = try api.data(u16, pm);
        const per = in_t * ot * n;
        const region = try model_weights.ownedRegionDeferredPin(src.len * 2);
        var wrapped = false;
        defer if (!wrapped) model_weights.destroyRegion(region);
        const dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, region.ptr[0 .. src.len * 2]));
        for (0..e) |x| exl3.group_layout.tileMajorInverse(u16, dst[x * per ..][0..per], src[x * per ..][0..per], in_t, ot, n);
        const shape = [_]c_int{ sh[0], sh[2], @intCast(ot), sh[4] };
        wrapped = true;
        const read = try model_weights.wrapFilledRegion(region, src.len * 2, &shape, .uint16);
        const key = try gpa.dupe(u8, name[0 .. name.len - "_pm".len]);
        errdefer gpa.free(key);
        try w.map.put(key, read.array);
        const old = w.map.fetchRemove(name).?;
        api.free(old.value);
        gpa.free(old.key);
    }
    if (names.items.len > 0) model_weights.scheduleAsyncPin();
}

pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model_weights.Weights {
    const Ctx = struct { allocator: std.mem.Allocator, config: *const ModelConfig, load_vision: bool };
    return try catalog_loader.withCatalog(io, allocator, model_dir, Ctx{ .allocator = allocator, .config = config, .load_vision = load_vision }, struct {
        fn run(cat: *const CheckpointCatalog, ctx: Ctx) !model_weights.Weights {
            return weightsFromCatalog(ctx.allocator, cat, ctx.config, ctx.load_vision);
        }
    }.run);
}
