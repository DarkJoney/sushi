//! NemoChonk (`nemochonk`, Mistral 5 Nano) packs from a raw Mistral consolidated checkpoint (`params.json`,
//! `tekken.json`, `consolidated*.safetensors`). Every tensor is the canonical tensor the runtime's raw-checkpoint load
//! serves (`nemochonk_canon`: GDP fusion and update-major reorder, f32 wide factors, FP8-grid snapped dense weights,
//! stacked MXFP4 expert banks), so a native pack loads tensor for tensor to the same bytes.
//! Routed experts (`model.layers.{B}.mlp.switch_mlp.{gate,down}_proj`, the source `w1`/`w2`; the expert has no up):
//! - `native`: the checkpoint's MXFP4 codes and scales, byte for byte (`.weight` U32 `[E, out, in/8]`, `.scales` U8);
//! - `stq`: re-rounded from their exact MXFP4 values to PAIR1/SPEC1, written pair-major (`.g0.{trellis_pm,suh,svh}`,
//!   `expert_layout = "w12"`), against identity Hessians or a calibration capture's (`capture_dir`, written by
//!   `sushi kld capture --layer-major`, `nemochonk_calib`): each expert's `w1` against the Gram of the latent rows
//!   routed to it, its `w2` against the Gram of `relu(c tanh(w1 x / c))^2` over the same rows. An expert routed fewer
//!   than `min_rows` rows keeps the identity.
//! The MTP head (its experts included) and the vision tower keep their source precision in both.
//! Shards: `model-layer-BB` (block BB's routed experts), `model-trunk-BB` (the rest of block BB), `model-mtp`,
//! `model-globals` (embedding, final norm, head and its read weights) and `model-vision`; every shard carries the
//! pack revision, and `--resume` keeps the shards of a matching one. `config.json` is written last.
const std = @import("std");
const host = @import("mlx_host");
const api = @import("sushi_exl3");
const format = api.format;
const source = @import("source.zig");
const shard = @import("shard.zig");
const pack = @import("pack.zig");
const pool_mod = @import("pool.zig");
const encode = @import("encode.zig");
const convert = @import("convert.zig");
const drv = @import("stq_driver.zig");
const pair_search = @import("pair_search.zig");
const hessians = @import("hessians.zig");
const metal_ops = @import("metal_ops.zig");

const cfg_mod = host.nemochonk_config;
const census = host.nemochonk_census;
const canon = host.nemochonk_canon;
const Config = cfg_mod.Config;

pub const Sink = drv.Sink;

pub const Experts = union(enum) {
    /// The checkpoint's MXFP4 routed experts, byte for byte.
    native,
    /// Routed experts rounded to STQ at `rate`.
    stq: struct { rate: format.Rate, dec: format.Decode = drv.default_expert_dec },
};

const calib = cfg_mod.calib;

pub const Options = struct {
    model_dir: []const u8,
    out_dir: []const u8,
    experts: Experts = .native,
    /// STQ: experts searched together per bank.
    batch: usize = 16,
    pin_pass: u32 = encode.default_pin_pass,
    pair1_i8_aware: ?pair_search.Pair1I8Aware = null,
    /// Timing runs: only these canonical blocks' routed experts are written; no other shard, index or config.
    only_blocks: ?[]const u32 = null,
    /// Continue an interrupted conversion in `out_dir`; keeps shards carrying this run's `pack_revision`.
    resuming: bool = false,
    /// STQ: a calibration capture's `calib/` folder whose Hessians the experts round against; empty = identity.
    capture_dir: []const u8 = "",
    /// With a capture, an expert routed fewer rows than this rounds against the identity.
    min_rows: u64 = drv.default_min_rows,
    version: []const u8,

    fn codes(self: *const Options) drv.Codes {
        return if (self.capture_dir.len > 0) .capture else .identity_hessian;
    }
};

pub const Summary = struct {
    /// MoE blocks whose routed experts were written (both modes).
    expert_layers: usize = 0,
    /// With a capture: the tokens it holds, and the banks rounded against the identity for want of rows.
    calib_tokens: u64 = 0,
    short_banks: usize = 0,
    /// Canonical tensors written as the runtime serves them.
    tensors: usize = 0,
    shards: usize = 0,
    shards_resumed: usize = 0,
    bytes_written: u64 = 0,
    pack_revision: [64]u8 = undefined,
    pack_revision_len: usize = 0,

    pub fn revision(self: *const Summary) []const u8 {
        return self.pack_revision[0..self.pack_revision_len];
    }
};

pub const globals_file = drv.globals_file;
pub const mtp_file = "model-mtp.safetensors";
pub const vision_file = "model-vision.safetensors";

/// The shard a canonical tensor lands in.
fn fileOf(c: *const Config, name: []const u8, buf: []u8) ![]const u8 {
    const e = try census.classify(c, name);
    if (e.role == .vision) return vision_file;
    if (e.mtp) return mtp_file;
    const b = e.block orelse return globals_file;
    return if (e.role == .expert) drv.layerExpertsFile(buf, b) else drv.layerTrunkFile(buf, b);
}

fn dtypeOf(s: []const u8) !canon.Dtype {
    const table = [_]struct { []const u8, canon.Dtype }{ .{ "BF16", .bfloat16 }, .{ "F32", .float32 }, .{ "U8", .uint8 }, .{ "U32", .uint32 } };
    for (table) |t| if (std.mem.eql(u8, s, t[0])) return t[1];
    return error.NemochonkTensorDtype;
}

fn dtypeName(d: canon.Dtype) []const u8 {
    return switch (d) {
        .float32 => "F32",
        .bfloat16 => "BF16",
        .uint32 => "U32",
        .uint8 => "U8",
    };
}

/// The raw checkpoint's tensors in name order, as `canon.Src` (`id` indexes `locs`).
const Census = struct {
    names: [][]const u8,
    locs: []source.TensorLoc,
    srcs: []canon.Src,

    fn init(a: std.mem.Allocator, src: *const source.SafetensorsSource) !Census {
        const names = try a.alloc([]const u8, src.tensors.count());
        errdefer a.free(names);
        var it = src.tensors.keyIterator();
        var i: usize = 0;
        while (it.next()) |k| : (i += 1) names[i] = k.*;
        std.mem.sortUnstable([]const u8, names, {}, struct {
            fn lt(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lt);
        const locs = try a.alloc(source.TensorLoc, names.len);
        errdefer a.free(locs);
        const srcs = try a.alloc(canon.Src, names.len);
        errdefer a.free(srcs);
        for (names, locs, srcs, 0..) |name, *loc, *s, id| {
            loc.* = src.tensors.get(name).?;
            if (loc.shape.len > 4) return error.NemochonkTensorShape;
            s.* = .{ .name = name, .dtype = try dtypeOf(loc.dtype), .ndim = @intCast(loc.shape.len), .nbytes = loc.end - loc.start, .id = @intCast(id) };
            for (loc.shape, 0..) |d, k| s.shape[k] = d;
        }
        return .{ .names = names, .locs = locs, .srcs = srcs };
    }

    fn deinit(self: *Census, a: std.mem.Allocator) void {
        a.free(self.names);
        a.free(self.locs);
        a.free(self.srcs);
    }
};

/// Fills the bytes of canonical tensor `o` (`dst`, `o.bytes` long) from the checkpoint, transforms applied.
pub fn fillOut(a: std.mem.Allocator, pool: *pool_mod.Pool, src: *const source.SafetensorsSource, locs: []const source.TensorLoc, o: *canon.Out, dst: []u8, max_forget: f32) !void {
    const Reader = struct {
        a: std.mem.Allocator,
        src: *const source.SafetensorsSource,
        locs: []const source.TensorLoc,
        o: *canon.Out,
        dst: []u8,
        failed: std.atomic.Value(bool) = .init(false),

        fn read(self: *@This(), i: usize) void {
            self.readOne(&self.o.pieces.items[i]) catch {
                self.failed.store(true, .monotonic);
            };
        }

        fn readOne(self: *@This(), pc: *canon.Piece) !void {
            const loc = self.locs[pc.entry.id];
            const n: usize = @intCast(pc.entry.nbytes);
            if (canon.readsDirect(pc)) {
                try self.src.readRange(loc, 0, self.dst[pc.at..][0..n]);
            } else {
                pc.staged = try self.a.alloc(u8, n);
                try self.src.readRange(loc, 0, pc.staged);
            }
            if (pc.qscale) |q| {
                pc.scales = try self.a.alloc(u8, @intCast(q.nbytes));
                try self.src.readRange(self.locs[q.id], 0, pc.scales);
            }
        }
    };
    defer for (o.pieces.items) |*pc| {
        if (pc.staged.len > 0) a.free(pc.staged);
        if (pc.scales.len > 0) a.free(pc.scales);
        pc.staged = &.{};
        pc.scales = &.{};
    };
    var r = Reader{ .a = a, .src = src, .locs = locs, .o = o, .dst = dst };
    pool.run(o.pieces.items.len, &r, Reader.read);
    if (r.failed.load(.monotonic)) return error.SourceReadFailed;
    try canon.finish(o, dst, max_forget);
}

const Writer = struct {
    a: std.mem.Allocator,
    io: std.Io,
    out: std.Io.Dir,
    src: *const source.SafetensorsSource,
    census: *const Census,
    plan: *canon.Plan,
    cfg: *const Config,
    opts: *const Options,
    pool: *pool_mod.Pool,
    revision: []const u8,
    summary: *Summary,

    fn resumable(self: *const Writer, file: []const u8, pair_major: bool) !bool {
        if (!self.opts.resuming) return false;
        if (!try drv.resumableShard(self.a, self.io, self.out, file, self.revision, pair_major)) return false;
        self.summary.shards_resumed += 1;
        return true;
    }

    /// Streams the canonical tensors `outs` (plan indices, name order) into shard `file`, one tensor in memory at a time.
    fn writeStored(self: *Writer, file: []const u8, outs: []const usize) !void {
        const a = self.a;
        var header = std.ArrayList(u8).empty;
        defer header.deinit(a);
        try header.print(a, "{{\"__metadata__\":{{\"encoder\":{f},\"pack_revision\":{f}}}", .{ std.json.fmt(self.opts.version, .{}), std.json.fmt(self.revision, .{}) });
        const starts = try a.alloc(u64, outs.len);
        defer a.free(starts);
        var offset: u64 = 0;
        for (outs, starts) |i, *s| {
            const o = &self.plan.outs.items[i];
            offset = std.mem.alignForward(u64, offset, 8);
            s.* = offset;
            try header.print(a, ",{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(o.name, .{}), dtypeName(o.dtype) });
            for (o.shape[0..o.ndim], 0..) |d, k| try header.print(a, "{s}{d}", .{ if (k == 0) "" else ",", d });
            try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + o.bytes });
            offset += o.bytes;
        }
        try header.append(a, '}');
        while ((8 + header.items.len) % 8 != 0) try header.append(a, ' ');

        var tmp_buf: [160]u8 = undefined;
        const tmp_name = try std.fmt.bufPrint(&tmp_buf, ".{s}.tmp", .{file});
        var f = try self.out.createFile(self.io, tmp_name, .{});
        errdefer self.out.deleteFile(self.io, tmp_name) catch {};
        {
            defer f.close(self.io);
            var len_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_buf, header.items.len, .little);
            try f.writeStreamingAll(self.io, &len_buf);
            try f.writeStreamingAll(self.io, header.items);
            var at: u64 = 0;
            const zeros: [8]u8 = @splat(0);
            for (outs, starts) |i, s| {
                const o = &self.plan.outs.items[i];
                try f.writeStreamingAll(self.io, zeros[0..@intCast(s - at)]);
                const buf = try a.alloc(u8, o.bytes);
                defer a.free(buf);
                try fillOut(a, self.pool, self.src, self.census.locs, o, buf, self.cfg.max_forget);
                try pack.writeAllChunked(f, self.io, buf);
                at = s + o.bytes;
            }
            try shard.fullSync(f.handle);
        }
        try self.out.rename(tmp_name, self.out, file, self.io);
        try shard.fullSyncDir(self.out);
        self.summary.tensors += outs.len;
        self.summary.shards += 1;
        self.summary.bytes_written += 8 + header.items.len + offset;
    }

    /// Block `b`'s routed experts rounded to STQ: gate (`w1`, `[latent -> hidden]`) and down (`w2`) banks, pair-major,
    /// against the capture's Hessians when there is one.
    fn writeStqExperts(self: *Writer, b: u32, file: []const u8, rate: format.Rate, dec: format.Decode) !void {
        const spec = self.cfg.block(b);
        const geom = convert.Geometry{ .experts = self.cfg.moe.num_experts, .hidden = self.cfg.moe.latent, .inter = self.cfg.moe.expert_hidden };
        var rh: ?hessians.RowsHessians = null;
        defer if (rh) |*r| r.deinit();
        var x: ?metal_ops.MappedMatrix = null;
        defer if (x) |*mm| mm.deinit();
        var ids: []i32 = &.{};
        defer self.a.free(ids);
        if (self.opts.capture_dir.len > 0) {
            var pb: [std.fs.max_path_bytes]u8 = undefined;
            var nb: [32]u8 = undefined;
            ids = try drv.readRoutes(self.a, self.io, try std.fmt.bufPrint(&pb, "{s}/{s}", .{ self.opts.capture_dir, try calib.routesFile(&nb, b) }), geom.experts);
            const tokens = ids.len / self.cfg.moe.top_k;
            x = try drv.fileMatrix(self.a, try std.fmt.bufPrint(&pb, "{s}/{s}", .{ self.opts.capture_dir, try calib.rowsFile(&nb, b) }), tokens, geom.hidden, .bf16);
            rh = try hessians.RowsHessians.init(self.a, self.src, spec.ffn_sublayer, false, geom, x.?.view(), ids, self.cfg.moe.top_k);
            rh.?.arch = .nemochonk;
            rh.?.relu2_clamp = self.cfg.clamp_scale;
        }
        var nest_buf: [48]u8 = undefined;
        var pin_buf: [24]u8 = undefined;
        var tok_buf: [24]u8 = undefined;
        var rows_buf: [24]u8 = undefined;
        const pin = try std.fmt.bufPrint(&pin_buf, "{d}", .{self.opts.pin_pass});
        const identity = [_][2][]const u8{
            .{ "encoder", self.opts.version },
            .{ "quantizer", "ldlq" },
            .{ "synthetic", "false" },
            .{ "hessian", "identity" },
            .{ "pin_pass", pin },
            .{ "pack_revision", self.revision },
        };
        const captured = [_][2][]const u8{
            .{ "encoder", self.opts.version },
            .{ "quantizer", "ldlq" },
            .{ "synthetic", "false" },
            .{ "hessian", "capture" },
            .{ "calib_tokens", try std.fmt.bufPrint(&tok_buf, "{d}", .{self.summary.calib_tokens}) },
            .{ "hessian_min_rows", try std.fmt.bufPrint(&rows_buf, "{d}", .{self.opts.min_rows}) },
            .{ "pin_pass", pin },
            .{ "pack_revision", self.revision },
        };
        const stats = try convert.convertQwenLayer(self.a, self.io, self.out, self.src, spec.ffn_sublayer, false, geom, .{
            .rate = rate,
            .dec = dec,
            .batch = self.opts.batch,
            .pin_pass = self.opts.pin_pass,
            .min_rows = self.opts.min_rows,
            .provenance = if (rh != null) &captured else &identity,
            .arch = .nemochonk,
            .naming = .{ .nest = try std.fmt.bufPrint(&nest_buf, "model.layers.{d}", .{b}), .file = file, .pair_major = true, .projs = .w12 },
            .double_buffer = true,
        }, if (rh) |*r| r.hessianSource() else null);
        if (rh != null) self.summary.short_banks += stats.gate_up_identity + stats.down_identity;
        self.summary.shards += 1;
        self.summary.bytes_written += try drv.fileBytes(self.io, self.out, file);
    }
};

/// `expert_layout = "w12"`, the MTP head's native experts, the STQ experts' quant block and the pack revision,
/// over the canonical config of `params.json`.
fn buildConfig(a: std.mem.Allocator, canonical: []const u8, cfg: *const Config, opts: *const Options, revision: []const u8) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, ar, canonical, .{}) catch return error.SourceConfigInvalid;
    if (parsed != .object) return error.SourceConfigInvalid;
    var root = parsed.object;
    try root.put(ar, "expert_layout", .{ .string = "w12" });
    if (cfg.mtp.n_layers > 0) {
        var q = std.json.ObjectMap.empty;
        try q.put(ar, "mode", .{ .string = "mxfp4" });
        try q.put(ar, "bits", .{ .integer = 4 });
        try q.put(ar, "group_size", .{ .integer = 32 });
        try root.put(ar, "mtp_expert_quant", .{ .object = q });
    }
    switch (opts.experts) {
        .native => {},
        .stq => |s| {
            var k_buf: [16]u8 = undefined;
            const extra = [_][2][]const u8{ .{ "encoder", opts.version }, .{ "hessian", opts.codes().hessian() } };
            try drv.putQuantObject(ar, &root, "expert_quant", s.dec, s.rate.kText(&k_buf), true, &extra);
        },
    }
    var rev = std.json.ObjectMap.empty;
    try rev.put(ar, "id", .{ .string = revision });
    try rev.put(ar, "unstamped", .{ .array = std.json.Array.init(ar) });
    try root.put(ar, "pack_revision", .{ .object = rev });
    return std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
}

/// The capture's tokens after checking it was taken of this checkpoint (`params.json`'s digest) at its geometry, and
/// that every MoE block's routes and rows hold that many tokens.
fn checkCapture(a: std.mem.Allocator, io: std.Io, capture_dir: []const u8, params: []const u8, cfg: *const Config) !u64 {
    var dir = std.Io.Dir.cwd().openDir(io, capture_dir, .{}) catch |err| return if (err == error.FileNotFound) error.CaptureFileMissing else err;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, calib.manifest_file, a, .limited(1 << 20)) catch |err|
        return if (err == error.FileNotFound) error.NemochonkCaptureManifestMissing else err;
    defer a.free(raw);
    const parsed = std.json.parseFromSlice(calib.Manifest, a, raw, .{ .ignore_unknown_fields = true }) catch return error.NemochonkCaptureManifestInvalid;
    defer parsed.deinit();
    const m = parsed.value;
    if (!std.mem.eql(u8, m.schema, calib.schema)) return error.NemochonkCaptureManifestInvalid;
    if (!std.mem.eql(u8, m.params_sha256, &calib.paramsSha256(params))) return error.NemochonkCaptureOtherCheckpoint;
    if (m.experts != cfg.moe.num_experts or m.top_k != cfg.moe.top_k or m.latent != cfg.moe.latent) return error.NemochonkCaptureOtherCheckpoint;
    for (0..cfg.num_hidden_layers) |b| if (cfg.isMoeLayer(b)) {
        var nb: [32]u8 = undefined;
        const routes = dir.statFile(io, try calib.routesFile(&nb, b), .{}) catch |err| return if (err == error.FileNotFound) error.CaptureFileMissing else err;
        const rows = dir.statFile(io, try calib.rowsFile(&nb, b), .{}) catch |err| return if (err == error.FileNotFound) error.CaptureFileMissing else err;
        if (routes.size != m.tokens * m.top_k * 2 or rows.size != m.tokens * m.latent * 2) return error.CaptureRowsMismatch;
    };
    return m.tokens;
}

/// SHA-256 over the capture's manifest and every MoE block's routes and rows, in block order.
fn captureDigest(a: std.mem.Allocator, io: std.Io, capture_dir: []const u8, cfg: *const Config) ![32]u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, capture_dir, .{});
    defer dir.close(io);
    const chunk = try a.alloc(u8, 1 << 20);
    defer a.free(chunk);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    try drv.hashCaptureFile(io, dir, calib.manifest_file, &h, chunk);
    for (0..cfg.num_hidden_layers) |b| if (cfg.isMoeLayer(b)) {
        var nb: [32]u8 = undefined;
        try drv.hashCaptureFile(io, dir, try calib.routesFile(&nb, b), &h, chunk);
        try drv.hashCaptureFile(io, dir, try calib.rowsFile(&nb, b), &h, chunk);
    };
    return h.finalResult();
}

/// The pack's revision: the options, the source's `params.json` and index, the capture's digest, and the canonical
/// layout the runtime reads (every tensor's name, dtype, shape and fills, in name order), so a shard of another layout
/// is never resumed into it.
fn revisionId(buf: []u8, opts: *const Options, params: []const u8, index: []const u8, capture_digest: []const u8, outs: []const canon.Out, order: []const usize) ![]const u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("nemochonk");
    for (order) |i| {
        const o = &outs[i];
        h.update(o.name);
        h.update(&.{ 0, @backingInt(o.dtype), o.ndim });
        h.update(std.mem.sliceAsBytes(o.shape[0..o.ndim]));
        for (o.pieces.items) |pc| h.update(@tagName(pc.fill));
    }
    switch (opts.experts) {
        .native => {
            h.update("native");
            h.update(opts.version);
        },
        .stq => |s| drv.hashCommonRevisionPrefix(&h, opts.version, s.rate, null, 0, opts.codes(), s.dec, opts.pin_pass, opts.pair1_i8_aware orelse pair_search.i8_aware),
    }
    var len_buf: [8]u8 = undefined;
    for ([_][]const u8{ params, index }) |part| {
        std.mem.writeInt(u64, &len_buf, part.len, .little);
        h.update(&len_buf);
        h.update(part);
    }
    if (opts.capture_dir.len > 0) {
        h.update(capture_digest);
        h.update(std.mem.asBytes(&opts.min_rows));
    }
    const hex = std.fmt.bytesToHex(h.finalResult(), .lower);
    return std.fmt.bufPrint(buf, "{s}-{s}", .{ if (opts.experts == .native) "native" else opts.codes().hessian(), hex[0..12] });
}

/// The source's shard index (`consolidated.safetensors.index.json`), or empty for a single-file checkpoint.
fn readIndex(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![]u8 {
    return dir.readFileAlloc(io, "consolidated.safetensors.index.json", a, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound => a.dupe(u8, ""),
        else => err,
    };
}

/// Converts a raw NemoChonk consolidated checkpoint into a pack (`opts.experts` picks the routed-expert format).
pub fn run(a: std.mem.Allocator, io: std.Io, opts: Options, sink: ?Sink) !Summary {
    const prev_i8 = pair_search.i8_aware;
    if (opts.pair1_i8_aware) |m| pair_search.i8_aware = m;
    defer pair_search.i8_aware = prev_i8;
    switch (opts.experts) {
        .native => {},
        .stq => |s| if (!encode.searchable(s.dec, s.rate)) return error.RateUnsupported,
    }
    var src_dir = try std.Io.Dir.cwd().openDir(io, opts.model_dir, .{ .iterate = true });
    defer src_dir.close(io);
    const params = src_dir.readFileAlloc(io, "params.json", a, .limited(16 << 20)) catch |err|
        return if (err == error.FileNotFound) error.NemochonkSourceNotRaw else err;
    defer a.free(params);
    const canonical = (try cfg_mod.canonicalFromParams(a, params)) orelse return error.NemochonkSourceNotRaw;
    defer a.free(canonical);
    const cfg = try cfg_mod.parseSlice(a, canonical);

    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    try src.checkNemochonkScaleGroups(a);
    var cen = try Census.init(a, &src);
    defer cen.deinit(a);
    var plan: canon.Plan = .{ .gpa = a };
    defer plan.deinit();
    try canon.planRaw(&plan, &cfg, cen.srcs, true, true);
    for (plan.outs.items) |*o| if (o.filled() != o.bytes) {
        drv.say(sink, "nemochonk: canonical {s} expects {d} bytes, the checkpoint fills {d}", .{ o.name, o.bytes, o.filled() });
        return error.NemochonkTensorShape;
    };
    if (opts.experts == .stq and (cfg.moe.latent % 128 != 0 or cfg.moe.expert_hidden % 128 != 0)) return error.NemochonkExpertsOffGrid;
    if (opts.capture_dir.len > 0 and opts.experts == .native) return error.NemochonkCaptureNeedsStq;
    const calib_tokens: u64 = if (opts.capture_dir.len > 0) try checkCapture(a, io, opts.capture_dir, params, &cfg) else 0;
    if (opts.only_blocks) |bs| for (bs) |b| if (b >= cfg.num_hidden_layers) return error.LayerOutOfRange;

    // Every canonical tensor's shard, in name order; STQ experts are written apart.
    var files: std.StringArrayHashMapUnmanaged(std.ArrayList(usize)) = .empty;
    defer {
        for (files.keys(), files.values()) |k, *v| {
            a.free(k);
            v.deinit(a);
        }
        files.deinit(a);
    }
    const order = try a.alloc(usize, plan.outs.items.len);
    defer a.free(order);
    for (order, 0..) |*v, i| v.* = i;
    std.mem.sortUnstable(usize, order, plan.outs.items, struct {
        fn lt(outs: []const canon.Out, x: usize, y: usize) bool {
            return std.mem.lessThan(u8, outs[x].name, outs[y].name);
        }
    }.lt);
    for (order) |i| {
        var fb: [48]u8 = undefined;
        const o = &plan.outs.items[i];
        const e = try census.classify(&cfg, o.name);
        if (opts.experts == .stq and e.role == .expert and !e.mtp) continue;
        const file = try fileOf(&cfg, o.name, &fb);
        const g = try files.getOrPut(a, file);
        if (!g.found_existing) {
            g.key_ptr.* = try a.dupe(u8, file);
            g.value_ptr.* = .empty;
        }
        try g.value_ptr.append(a, i);
    }
    const file_names = try a.dupe([]const u8, files.keys());
    defer a.free(file_names);
    std.mem.sortUnstable([]const u8, file_names, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);

    var out = try pack.openOutputDir(io, opts.out_dir, opts.resuming);
    defer out.close(io);
    if (opts.resuming and !try pack.hasPublishedShard(io, out)) return error.ResumeNothingToResume;
    const index_raw = try readIndex(a, io, src_dir);
    defer a.free(index_raw);
    var summary = Summary{ .calib_tokens = calib_tokens };
    const cap_digest: ?[32]u8 = if (opts.capture_dir.len > 0) try captureDigest(a, io, opts.capture_dir, &cfg) else null;
    const revision = try revisionId(&summary.pack_revision, &opts, params, index_raw, if (cap_digest) |*d| d else "", plan.outs.items, order);
    summary.pack_revision_len = revision.len;

    const pool = try pool_mod.Pool.init(a, @max(1, @min(pool_mod.cpuCount(), 8) - 1));
    defer pool.deinit();
    var w = Writer{ .a = a, .io = io, .out = out, .src = &src, .census = &cen, .plan = &plan, .cfg = &cfg, .opts = &opts, .pool = pool, .revision = revision, .summary = &summary };

    for (0..cfg.num_hidden_layers) |bi| {
        const b: u32 = @intCast(bi);
        if (!cfg.isMoeLayer(b)) continue;
        if (opts.only_blocks) |bs| if (std.mem.indexOfScalar(u32, bs, b) == null) continue;
        var fb: [48]u8 = undefined;
        const file = try drv.layerExpertsFile(&fb, b);
        summary.expert_layers += 1;
        if (try w.resumable(file, opts.experts == .stq)) continue;
        const started = std.Io.Timestamp.now(io, .awake);
        switch (opts.experts) {
            .native => try w.writeStored(file, (files.get(file) orelse return error.NemochonkExpertsMissing).items),
            .stq => |s| try w.writeStqExperts(b, file, s.rate, s.dec),
        }
        drv.say(sink, "block {d}: routed experts ({s}) in {d:.1} s", .{ b, @tagName(opts.experts), drv.secondsBetween(started, std.Io.Timestamp.now(io, .awake)) });
    }
    if (opts.only_blocks != null) return summary;

    for (file_names) |file| {
        if (opts.experts == .native and std.mem.startsWith(u8, file, "model-layer-")) continue;
        if (try w.resumable(file, false)) continue;
        const outs = files.get(file).?.items;
        try w.writeStored(file, outs);
        drv.say(sink, "{s}: {d} tensors", .{ file, outs.len });
    }

    try drv.writePackIndex(a, io, out, opts.out_dir, opts.experts == .stq, &.{}, 0);
    _ = try pack.copySidecars(a, io, src_dir, out);
    const config = try buildConfig(a, canonical, &cfg, &opts, revision);
    defer a.free(config);
    try shard.writeAtomicSynced(io, out, "config.json", config);
    return summary;
}

// ── tests ───────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const metal_ctx = @import("metal_ctx.zig");

/// A raw consolidated checkpoint crossing every block kind: GDP + dense FFN, then DSA + latent MoE, the MTP head and
/// one vision tensor. `side` is the routed experts' latent and hidden width (128: on the STQ grid).
const Synth = struct {
    const dim = 128;
    const inter = 256;
    const vocab = 256;
    const experts = 4;

    fn params(a: std.mem.Allocator, side: usize) ![]u8 {
        return std.fmt.allocPrint(a,
            \\{{"dim":128,"n_layers":4,"head_dim":128,"hidden_dim":256,"n_heads":2,"n_kv_heads":1,"norm_eps":1e-05,
            \\ "vocab_size":256,"tied_embeddings":false,"max_position_embeddings":4096,"nope":"nope",
            \\ "dsa":{{"topk":4,"n_heads":2,"head_dim":128,"rope_head_dim":0,"norm_eps":1e-06,"sharing":"off,off,full,off","fp8_indexer":true,"fp8_kv_cache":true}},
            \\ "moe":{{"num_experts":4,"num_experts_per_tok":2,"routed_scale":3.16,"expert_hidden_dim":{d},"num_shared_experts":1,"expert_latent_dim":{d},
            \\  "expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID","router_bias_space":"score"}},
            \\ "mtp":{{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"nope":"nope","shortcut_moe":true,
            \\  "dsa":{{"topk":4,"n_heads":2,"head_dim":128,"rope_head_dim":0,"norm_eps":1e-06,"sharing":null,"fp8_indexer":true,"fp8_kv_cache":false}}}},
            \\ "hybrid_layer_pattern":"M-*E","layer_naming_convention":"megatron","ffn_type":"squared_relu",
            \\ "squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,
            \\ "gdp":{{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":32,"v_head_dim":16,"conv_kernel_size":4,"output_gate":"mamba2",
            \\  "decay":{{"activation":"softplus","lower_bound":null}},"num_householder":3}},
            \\ "residual":{{"residual_discount":null,"wide_residual":{{"num_residuals":3,"wide_embedding":false,"retention":{{"init":0.999,"max_forget":0.1}}}}}}}}
        , .{ side, side });
    }

    const T = struct { name: []const u8, dtype: []const u8, shape: []const usize };

    fn add(a: std.mem.Allocator, b: *pack.ShardBuilder, prng: *std.Random.DefaultPrng, t: T) !void {
        var n: usize = 1;
        for (t.shape) |d| n *= d;
        const r = prng.random();
        const scale = std.mem.endsWith(u8, t.name, ".weight_scale");
        const qscale = std.mem.endsWith(u8, t.name, ".qscale_weight");
        const bytes = try a.alloc(u8, n * @as(usize, if (std.mem.eql(u8, t.dtype, "U8")) 1 else if (std.mem.eql(u8, t.dtype, "F32")) 4 else 2));
        defer a.free(bytes);
        if (std.mem.eql(u8, t.dtype, "U8")) {
            if (scale) {
                for (bytes) |*v| v.* = 120 + r.uintLessThan(u8, 10);
            } else r.bytes(bytes);
        } else if (std.mem.eql(u8, t.dtype, "F32")) {
            for (0..n) |i| {
                const v: f32 = if (qscale) std.math.ldexp(@as(f32, 1), -6 - @as(i32, r.uintLessThan(u8, 2))) else r.floatNorm(f32);
                std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little);
            }
        } else for (0..n) |i| {
            const v: f32 = r.floatNorm(f32) * 0.05;
            std.mem.writeInt(u16, bytes[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
        }
        try b.add(t.name, t.dtype, t.shape, bytes);
    }

    fn dsaAttention(a: std.mem.Allocator, b: *pack.ShardBuilder, prng: *std.Random.DefaultPrng, pre: []const u8) !void {
        var nb: [8][96]u8 = undefined;
        const p = struct {
            fn f(buf: []u8, x: []const u8, leaf: []const u8) []const u8 {
                return std.fmt.bufPrint(buf, "{s}.{s}", .{ x, leaf }) catch unreachable;
            }
        }.f;
        const rows = [_]struct { []const u8, usize, usize }{ .{ "attention.wq", 256, dim }, .{ "attention.wk", 128, dim }, .{ "attention.wv", 128, dim }, .{ "attention.wo", dim, 256 }, .{ "attention.indexer.wq_b", 256, dim } };
        for (rows) |row| {
            try add(a, b, prng, .{ .name = p(&nb[0], pre, try std.fmt.bufPrint(&nb[1], "{s}.weight", .{row[0]})), .dtype = "BF16", .shape = &.{ row[1], row[2] } });
            try add(a, b, prng, .{ .name = p(&nb[0], pre, try std.fmt.bufPrint(&nb[1], "{s}.qscale_weight", .{row[0]})), .dtype = "F32", .shape = &.{ row[1], row[2] / 32 } });
        }
        try add(a, b, prng, .{ .name = p(&nb[0], pre, "attention.indexer.wk.weight"), .dtype = "BF16", .shape = &.{ 128, dim } });
        try add(a, b, prng, .{ .name = p(&nb[0], pre, "attention.indexer.weights_proj.weight"), .dtype = "BF16", .shape = &.{ 2, dim } });
        for ([_][]const u8{ "attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias", "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias" }) |leaf|
            try add(a, b, prng, .{ .name = p(&nb[0], pre, leaf), .dtype = "BF16", .shape = &.{128} });
        try add(a, b, prng, .{ .name = p(&nb[0], pre, "attention_norm.weight"), .dtype = "BF16", .shape = &.{dim} });
    }

    fn moe(a: std.mem.Allocator, b: *pack.ShardBuilder, prng: *std.Random.DefaultPrng, pre: []const u8, side: usize) !void {
        var nb: [2][96]u8 = undefined;
        const rows = [_]T{
            .{ .name = "gate.weight", .dtype = "BF16", .shape = &.{ experts, dim } },
            .{ .name = "router_biases", .dtype = "F32", .shape = &.{experts} },
            .{ .name = "routed_expert_down_proj.weight", .dtype = "BF16", .shape = &.{ side, dim } },
            .{ .name = "routed_expert_norm.weight", .dtype = "BF16", .shape = &.{side} },
            .{ .name = "routed_expert_up_proj.weight", .dtype = "BF16", .shape = &.{ dim, side } },
            .{ .name = "shared_experts.w1.weight", .dtype = "BF16", .shape = &.{ side, dim } },
            .{ .name = "shared_experts.w1.qscale_weight", .dtype = "F32", .shape = &.{ side, dim / 32 } },
            .{ .name = "shared_experts.w2.weight", .dtype = "BF16", .shape = &.{ dim, side } },
            .{ .name = "shared_experts.w2.qscale_weight", .dtype = "F32", .shape = &.{ dim, side / 32 } },
            .{ .name = "shortcut_moe_pre_norm.weight", .dtype = "BF16", .shape = &.{dim} },
            .{ .name = "ffn_norm.weight", .dtype = "BF16", .shape = &.{dim} },
        };
        for (rows) |row| try add(a, b, prng, .{ .name = try std.fmt.bufPrint(&nb[0], "{s}.{s}", .{ pre, row.name }), .dtype = row.dtype, .shape = row.shape });
        for (0..experts) |e| for ([_][]const u8{ "w1", "w2" }) |w| {
            try add(a, b, prng, .{ .name = try std.fmt.bufPrint(&nb[0], "{s}.experts.{d}.{s}.weight", .{ pre, e, w }), .dtype = "U8", .shape = &.{ side, side / 2 } });
            try add(a, b, prng, .{ .name = try std.fmt.bufPrint(&nb[0], "{s}.experts.{d}.{s}.weight_scale", .{ pre, e, w }), .dtype = "U8", .shape = &.{ side, side / 32 } });
        };
    }

    fn connections(a: std.mem.Allocator, b: *pack.ShardBuilder, prng: *std.Random.DefaultPrng, pre: []const u8, which: []const u8) !void {
        var nb: [96]u8 = undefined;
        for ([_][]const u8{ "reader.read_logit", "writer.write_logit", "writer.discount.retention_logit" }) |leaf|
            try add(a, b, prng, .{ .name = try std.fmt.bufPrint(&nb, "{s}.{s}_connection.{s}", .{ pre, which, leaf }), .dtype = "BF16", .shape = &.{3} });
    }

    /// Writes `params.json`, `tekken.json` and `consolidated.safetensors` into `dir`.
    fn write(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, side: usize) !void {
        const p = try params(a, side);
        defer a.free(p);
        try dir.writeFile(io, .{ .sub_path = "params.json", .data = p });
        try dir.writeFile(io, .{ .sub_path = "tekken.json", .data = "{\"config\":{}}" });
        var prng = std.Random.DefaultPrng.init(0x4e43_5359);
        var b = pack.ShardBuilder.init(a);
        defer b.deinit();
        const globals = [_]T{
            .{ .name = "tok_embeddings.weight", .dtype = "BF16", .shape = &.{ vocab, dim } },
            .{ .name = "output.weight", .dtype = "BF16", .shape = &.{ vocab, dim } },
            .{ .name = "norm.weight", .dtype = "BF16", .shape = &.{dim} },
            .{ .name = "wide_residual_readout.read_logit", .dtype = "BF16", .shape = &.{3} },
            .{ .name = "mtp_linear.weight", .dtype = "BF16", .shape = &.{ dim, 2 * dim } },
            .{ .name = "mtp_linear.qscale_weight", .dtype = "F32", .shape = &.{ dim, 2 * dim / 32 } },
            .{ .name = "mtp_norm.weight", .dtype = "BF16", .shape = &.{dim} },
            .{ .name = "mtp_norm_e.weight", .dtype = "BF16", .shape = &.{dim} },
            .{ .name = "mtp_norm_h.weight", .dtype = "BF16", .shape = &.{dim} },
            .{ .name = "patch_merger.merging_layer.weight", .dtype = "BF16", .shape = &.{ dim, 4 * dim } },
            // Block 0 `M-`: GDP at raw 0 (H 2, R 3, Dk 32, Dv 16, conv 4), its dense FFN at raw 1.
            .{ .name = "layers.0.attention.decay.A_log", .dtype = "BF16", .shape = &.{2} },
            .{ .name = "layers.0.attention.decay.dt_bias", .dtype = "BF16", .shape = &.{2} },
            .{ .name = "layers.0.attention.q_conv1d.weight", .dtype = "BF16", .shape = &.{ 64, 4 } },
            .{ .name = "layers.0.attention.k_conv1d.weight", .dtype = "BF16", .shape = &.{ 192, 4 } },
            .{ .name = "layers.0.attention.v_conv1d.weight", .dtype = "BF16", .shape = &.{ 96, 4 } },
            .{ .name = "layers.0.attention.o_norm.weight", .dtype = "BF16", .shape = &.{32} },
            .{ .name = "layers.0.attention.w_beta.weight", .dtype = "BF16", .shape = &.{ 6, dim } },
            .{ .name = "layers.0.attention.w_decay.weight", .dtype = "BF16", .shape = &.{ 2, dim } },
            .{ .name = "layers.0.attention.wq.weight", .dtype = "BF16", .shape = &.{ 64, dim } },
            .{ .name = "layers.0.attention.wk.weight", .dtype = "BF16", .shape = &.{ 192, dim } },
            .{ .name = "layers.0.attention.wv.weight", .dtype = "BF16", .shape = &.{ 96, dim } },
            .{ .name = "layers.0.attention.wo.weight", .dtype = "BF16", .shape = &.{ dim, 32 } },
            .{ .name = "layers.0.attention.wo_gate.weight", .dtype = "BF16", .shape = &.{ 32, dim } },
            .{ .name = "layers.0.attention_norm.weight", .dtype = "BF16", .shape = &.{dim} },
            .{ .name = "layers.1.ffn.ffn.w1.weight", .dtype = "BF16", .shape = &.{ inter, dim } },
            .{ .name = "layers.1.ffn.ffn.w1.qscale_weight", .dtype = "F32", .shape = &.{ inter, dim / 32 } },
            .{ .name = "layers.1.ffn.ffn.w2.weight", .dtype = "BF16", .shape = &.{ dim, inter } },
            .{ .name = "layers.1.ffn.ffn.w2.qscale_weight", .dtype = "F32", .shape = &.{ dim, inter / 32 } },
            .{ .name = "layers.1.ffn_norm.weight", .dtype = "BF16", .shape = &.{dim} },
            // Block 1 `*E`: DSA and the latent MoE both at raw 2.
            .{ .name = "layers.2.shortcut_moe_reader.read_logit", .dtype = "BF16", .shape = &.{3} },
        };
        for (globals) |t| try add(a, &b, &prng, t);
        try connections(a, &b, &prng, "layers.0", "attention");
        try connections(a, &b, &prng, "layers.1", "ffn");
        try connections(a, &b, &prng, "layers.2", "attention");
        try connections(a, &b, &prng, "layers.2", "ffn");
        try dsaAttention(a, &b, &prng, "layers.2");
        try moe(a, &b, &prng, "layers.2", side);
        try dsaAttention(a, &b, &prng, "mtp_layers.0");
        try moe(a, &b, &prng, "mtp_layers.0", side);
        try b.flush(io, dir, "consolidated.safetensors", &.{});
    }
};

/// A synthetic raw checkpoint and an empty output folder under one temporary root.
const Fixture = struct {
    tmp: testing.TmpDir,
    root: []u8,
    src: []u8,
    out: []u8,

    fn init(a: std.mem.Allocator, io: std.Io, side: usize) !Fixture {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.createDirPath(io, "src");
        var src_dir = try tmp.dir.openDir(io, "src", .{});
        defer src_dir.close(io);
        try Synth.write(a, io, src_dir, side);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try a.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
        errdefer a.free(root);
        const src = try std.fmt.allocPrint(a, "{s}/src", .{root});
        errdefer a.free(src);
        return .{ .tmp = tmp, .root = root, .src = src, .out = try std.fmt.allocPrint(a, "{s}/pack", .{root}) };
    }

    fn deinit(self: *Fixture, a: std.mem.Allocator) void {
        a.free(self.out);
        a.free(self.src);
        a.free(self.root);
        self.tmp.cleanup();
    }
};

/// Every canonical tensor of `src_root` as the runtime's raw load fills it (plan, read, `canon.finish`), checked against
/// the pack's bytes, dtype and shape; `skip_experts` leaves the backbone banks out. Returns how many were compared.
fn expectCanonical(a: std.mem.Allocator, io: std.Io, src_root: []const u8, pack_dir: []const u8, skip_experts: bool) !usize {
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_root, .{ .iterate = true });
    defer src_dir.close(io);
    const params = try src_dir.readFileAlloc(io, "params.json", a, .limited(1 << 20));
    defer a.free(params);
    const canonical = (try cfg_mod.canonicalFromParams(a, params)).?;
    defer a.free(canonical);
    const cfg = try cfg_mod.parseSlice(a, canonical);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    var cen = try Census.init(a, &src);
    defer cen.deinit(a);
    var plan: canon.Plan = .{ .gpa = a };
    defer plan.deinit();
    try canon.planRaw(&plan, &cfg, cen.srcs, true, true);
    var pk_dir = try std.Io.Dir.cwd().openDir(io, pack_dir, .{ .iterate = true });
    defer pk_dir.close(io);
    var pk = try source.SafetensorsSource.open(a, io, pk_dir);
    defer pk.deinit();
    const pool = try pool_mod.Pool.init(a, 2);
    defer pool.deinit();
    var compared: usize = 0;
    for (plan.outs.items) |*o| {
        const e = try census.classify(&cfg, o.name);
        if (skip_experts and e.role == .expert and !e.mtp) continue;
        const loc = pk.tensors.get(o.name) orelse return error.TestTensorMissing;
        try testing.expectEqualStrings(dtypeName(o.dtype), loc.dtype);
        try testing.expectEqual(@as(usize, o.ndim), loc.shape.len);
        for (loc.shape, o.shape[0..o.ndim]) |x, y| try testing.expectEqual(@as(usize, @intCast(y)), x);
        const want = try a.alloc(u8, o.bytes);
        defer a.free(want);
        try fillOut(a, pool, &src, cen.locs, o, want, cfg.max_forget);
        const got = try pk.readAllAlloc(a, o.name);
        defer a.free(got);
        try testing.expectEqualSlices(u8, want, got);
        compared += 1;
    }
    return compared;
}

fn readJson(a: std.mem.Allocator, io: std.Io, dir_path: []const u8, name: []const u8) !std.json.Parsed(std.json.Value) {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, name, a, .limited(16 << 20));
    defer a.free(raw);
    return std.json.parseFromSlice(std.json.Value, a, raw, .{});
}

test "nemochonk pack: a native pack holds the runtime's canonical bytes for every tensor, MXFP4 experts as stored" {
    if (comptime !@hasDecl(host, "has_nemochonk") or !host.has_nemochonk) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try Fixture.init(a, io, 64);
    defer fx.deinit(a);
    const summary = try run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .version = "test" }, null);
    try testing.expect(std.mem.startsWith(u8, summary.revision(), "native-"));
    try testing.expectEqual(@as(usize, 1), summary.expert_layers);

    // Every tensor equals the raw load's, and the pack holds no other.
    const compared = try expectCanonical(a, io, fx.src, fx.out, false);
    var pk_dir = try std.Io.Dir.cwd().openDir(io, fx.out, .{ .iterate = true });
    defer pk_dir.close(io);
    var pk = try source.SafetensorsSource.open(a, io, pk_dir);
    defer pk.deinit();
    try testing.expectEqual(compared, pk.tensors.count());

    // The banks are the source codes and scales stacked expert by expert, byte for byte.
    var src_dir = try std.Io.Dir.cwd().openDir(io, fx.src, .{});
    defer src_dir.close(io);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const banks = [_]struct { bank: []const u8, pre: []const u8, leaf: []const u8 }{
        .{ .bank = "model.layers.1.mlp.switch_mlp.gate_proj.weight", .pre = "layers.2", .leaf = "w1.weight" },
        .{ .bank = "model.layers.1.mlp.switch_mlp.down_proj.scales", .pre = "layers.2", .leaf = "w2.weight_scale" },
        .{ .bank = "mtp.layer.mlp.switch_mlp.down_proj.weight", .pre = "mtp_layers.0", .leaf = "w2.weight" },
    };
    for (banks) |bk| {
        const bank = try pk.readAllAlloc(a, bk.bank);
        defer a.free(bank);
        const per = bank.len / Synth.experts;
        for (0..Synth.experts) |e| {
            var nb: [96]u8 = undefined;
            const raw = try src.readAllAlloc(a, try std.fmt.bufPrint(&nb, "{s}.experts.{d}.{s}", .{ bk.pre, e, bk.leaf }));
            defer a.free(raw);
            try testing.expectEqualSlices(u8, raw, bank[e * per ..][0..per]);
        }
    }

    // The config parses to the source's geometry; every shard carries the pack's revision; the tokenizer travels.
    var conf = try readJson(a, io, fx.out, "config.json");
    defer conf.deinit();
    const root = conf.value.object;
    try testing.expectEqualStrings("nemochonk", root.get("model_type").?.string);
    try testing.expectEqualStrings("w12", root.get("expert_layout").?.string);
    try testing.expect(root.get("expert_quant") == null);
    try testing.expectEqualStrings("mxfp4", root.get("mtp_expert_quant").?.object.get("mode").?.string);
    try testing.expectEqualStrings(summary.revision(), root.get("pack_revision").?.object.get("id").?.string);
    const cfg = try cfg_mod.parse(root);
    try testing.expectEqual(@as(u32, 2), cfg.num_hidden_layers);
    try testing.expect(cfg.isMoeLayer(1) and !cfg.isMoeLayer(0));
    var index = try readJson(a, io, fx.out, "model.safetensors.index.json");
    defer index.deinit();
    var files = std.StringHashMap(void).init(a);
    defer files.deinit();
    var it = index.value.object.get("weight_map").?.object.iterator();
    while (it.next()) |e| try files.put(e.value_ptr.string, {});
    try testing.expectEqual(summary.shards, files.count());
    var fit = files.keyIterator();
    while (fit.next()) |f| try testing.expect(try drv.resumableShard(a, io, pk_dir, f.*, summary.revision(), false));
    for ([_][]const u8{ globals_file, mtp_file, vision_file, "model-layer-01.safetensors", "model-trunk-00.safetensors", "model-trunk-01.safetensors" }) |f| try testing.expect(files.contains(f));
    _ = try pk_dir.statFile(io, "tekken.json", .{});
}

test "nemochonk pack: --resume keeps the matching shards and rewrites a missing one to the same bytes" {
    if (comptime !@hasDecl(host, "has_nemochonk") or !host.has_nemochonk) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try Fixture.init(a, io, 64);
    defer fx.deinit(a);
    const first = try run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .version = "test" }, null);
    var out = try std.Io.Dir.cwd().openDir(io, fx.out, .{});
    defer out.close(io);
    const before = try out.readFileAlloc(io, "model-trunk-01.safetensors", a, .limited(1 << 24));
    defer a.free(before);

    try testing.expectError(error.ResumePackComplete, run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .version = "test", .resuming = true }, null));
    try out.deleteFile(io, "config.json");
    try out.deleteFile(io, "model-trunk-01.safetensors");
    // Another revision's shards are refused rather than mixed in.
    try testing.expectError(error.ResumeRevisionMismatch, run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .version = "other", .resuming = true }, null));
    const again = try run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .version = "test", .resuming = true }, null);
    try testing.expectEqualStrings(first.revision(), again.revision());
    try testing.expectEqual(first.shards - 1, again.shards_resumed);
    try testing.expectEqual(@as(usize, 1), again.shards);
    const after = try out.readFileAlloc(io, "model-trunk-01.safetensors", a, .limited(1 << 24));
    defer a.free(after);
    try testing.expectEqualSlices(u8, before, after);
}

test "nemochonk pack: an STQ pack rounds the backbone experts to two pair-major banks near their MXFP4 values" {
    if (comptime !@hasDecl(host, "has_nemochonk") or !host.has_nemochonk) return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try Fixture.init(a, io, 128);
    defer fx.deinit(a);
    const rate = format.Rate{ .n = 64 };
    const dec = drv.default_expert_dec;
    const summary = try run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .experts = .{ .stq = .{ .rate = rate, .dec = dec } }, .version = "test" }, null);
    try testing.expect(std.mem.startsWith(u8, summary.revision(), "identity-"));

    // Everything but the backbone banks is the native pack's; the MTP head keeps its MXFP4 experts.
    _ = try expectCanonical(a, io, fx.src, fx.out, true);
    var pk_dir = try std.Io.Dir.cwd().openDir(io, fx.out, .{ .iterate = true });
    defer pk_dir.close(io);
    var pk = try source.SafetensorsSource.open(a, io, pk_dir);
    defer pk.deinit();
    for ([_][]const u8{ "weight", "scales" }) |leaf| for ([_][]const u8{ "gate_proj", "down_proj" }) |proj| {
        var nb: [96]u8 = undefined;
        try testing.expect(pk.tensors.get(try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}.{s}", .{ proj, leaf })) == null);
        try testing.expect(pk.tensors.get(try std.fmt.bufPrint(&nb, "mtp.layer.mlp.switch_mlp.{s}.{s}", .{ proj, leaf })) != null);
    };
    var up_it = pk.tensors.keyIterator();
    while (up_it.next()) |k| try testing.expect(std.mem.indexOf(u8, k.*, "switch_mlp.up_proj") == null);

    var src_dir = try std.Io.Dir.cwd().openDir(io, fx.src, .{});
    defer src_dir.close(io);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    const side = 128;
    for ([_]struct { proj: []const u8, role: source.ProjRole }{ .{ .proj = "gate_proj", .role = .gate }, .{ .proj = "down_proj", .role = .down } }) |p| {
        var nb: [96]u8 = undefined;
        const pm = pk.tensors.get(try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}.g0.trellis_pm", .{p.proj})).?;
        try testing.expectEqualStrings("U16", pm.dtype);
        try testing.expectEqualSlices(usize, &.{ Synth.experts, side / 32, side / 16, 2, rate.n }, pm.shape);
        const tiles = try pk.readAllAlloc(a, try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}.g0.trellis_pm", .{p.proj}));
        defer a.free(tiles);
        const suh = try pk.readAllAlloc(a, try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}.g0.suh", .{p.proj}));
        defer a.free(suh);
        const svh = try pk.readAllAlloc(a, try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}.g0.svh", .{p.proj}));
        defer a.free(svh);
        const per = (side / 16) * (side / 16) * rate.n;
        const order = try a.alloc(u16, per);
        defer a.free(order);
        const want = try a.alloc(f32, side * side);
        defer a.free(want);
        const got = try a.alloc(u16, side * side);
        defer a.free(got);
        for (0..Synth.experts) |e| {
            api.group_layout.tileMajorInverse(u16, order, std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(tiles)))[e * per ..][0..per], side / 16, side / 16, rate.n);
            const su = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(suh)))[e * side ..][0..side];
            const sv = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(svh)))[e * side ..][0..side];
            try format.reconstructPublic(a, order, su, sv, side, side, rate, dec, got);
            try src.readNemochonkExpertPublic(a, 2, false, p.role, e, side, side, want);
            var num: f64 = 0;
            var den: f64 = 0;
            for (want, got) |x, bits| {
                const d = @as(f64, format.f16BitsToF32(bits)) - x;
                num += d * d;
                den += @as(f64, x) * x;
            }
            // K4 against an identity Hessian: a few percent, where a swapped or transposed bank is ~1.4.
            try testing.expect(@sqrt(num / den) < 0.15);
        }
    }

    var conf = try readJson(a, io, fx.out, "config.json");
    defer conf.deinit();
    const eq = conf.value.object.get("expert_quant").?.object;
    try testing.expectEqualStrings("pair_major", eq.get("tile_order").?.string);
    try testing.expectEqualStrings("identity", eq.get("hessian").?.string);
    try testing.expectEqualStrings("w12", conf.value.object.get("expert_layout").?.string);
    try testing.expect(drv.resumableShard(a, io, pk_dir, "model-layer-01.safetensors", summary.revision(), true) catch false);
}

test "nemochonk pack: off-grid experts are refused for STQ before anything is written" {
    if (comptime !@hasDecl(host, "has_nemochonk") or !host.has_nemochonk) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try Fixture.init(a, io, 64);
    defer fx.deinit(a);
    try testing.expectError(error.NemochonkExpertsOffGrid, run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .experts = .{ .stq = .{ .rate = .{ .n = 64 } } }, .version = "test" }, null));
    try testing.expectError(error.FileNotFound, fx.tmp.dir.statFile(io, "pack", .{}));
}

/// A calibration capture of `Synth`'s one MoE block (canonical 1) in `<root>/calib`, as `nemochonk_calib` writes one:
/// `tokens` latent rows whose scale falls off across the latent width (so their Gram is far from the identity), two
/// distinct picks a token, and the manifest naming the source's `params.json`.
fn writeSynthCapture(a: std.mem.Allocator, io: std.Io, fx: *const Fixture, tokens: usize) ![]u8 {
    const side = 128;
    const dir_path = try std.fmt.allocPrint(a, "{s}/calib", .{fx.root});
    errdefer a.free(dir_path);
    try fx.tmp.dir.createDirPath(io, "calib");
    var dir = try fx.tmp.dir.openDir(io, "calib", .{});
    defer dir.close(io);
    var prng = std.Random.DefaultPrng.init(0xca11b);
    const r = prng.random();
    const rows = try a.alloc(u16, tokens * side);
    defer a.free(rows);
    for (rows, 0..) |*v, i| {
        const x = r.floatNorm(f32) * @exp(-@as(f32, @floatFromInt(i % side)) / 12.0) * 4.0;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
    const routes = try a.alloc(u16, tokens * 2);
    defer a.free(routes);
    for (0..tokens) |t| {
        const e0 = r.uintLessThan(u16, Synth.experts);
        routes[2 * t] = e0;
        routes[2 * t + 1] = (e0 + 1 + r.uintLessThan(u16, Synth.experts - 1)) % Synth.experts;
    }
    var nb: [32]u8 = undefined;
    try dir.writeFile(io, .{ .sub_path = try calib.routesFile(&nb, 1), .data = std.mem.sliceAsBytes(routes) });
    try dir.writeFile(io, .{ .sub_path = try calib.rowsFile(&nb, 1), .data = std.mem.sliceAsBytes(rows) });
    const params = try Synth.params(a, side);
    defer a.free(params);
    const sha = calib.paramsSha256(params);
    const manifest = try std.json.Stringify.valueAlloc(a, calib.Manifest{ .params_sha256 = &sha, .experts = Synth.experts, .top_k = 2, .latent = side, .tokens = tokens, .prompts = "synthetic", .prompt_count = 1 }, .{});
    defer a.free(manifest);
    try dir.writeFile(io, .{ .sub_path = calib.manifest_file, .data = manifest });
    return dir_path;
}

/// Expert `e`'s bank `proj` of block 1 in the STQ pack at `pk`, decoded to its public `[side, side]` f32 in `out`.
fn decodeExpert(a: std.mem.Allocator, pk: *const source.SafetensorsSource, proj: []const u8, e: usize, rate: format.Rate, dec: format.Decode, out: []f32) !void {
    const side = 128;
    var nb: [96]u8 = undefined;
    const tiles = try pk.readAllAlloc(a, try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}.g0.trellis_pm", .{proj}));
    defer a.free(tiles);
    const suh = try pk.readAllAlloc(a, try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}.g0.suh", .{proj}));
    defer a.free(suh);
    const svh = try pk.readAllAlloc(a, try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}.g0.svh", .{proj}));
    defer a.free(svh);
    const per = (side / 16) * (side / 16) * rate.n;
    const order = try a.alloc(u16, per);
    defer a.free(order);
    const got = try a.alloc(u16, side * side);
    defer a.free(got);
    api.group_layout.tileMajorInverse(u16, order, std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(tiles)))[e * per ..][0..per], side / 16, side / 16, rate.n);
    const su = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(suh)))[e * side ..][0..side];
    const sv = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(svh)))[e * side ..][0..side];
    try format.reconstructPublic(a, order, su, sv, side, side, rate, dec, got);
    for (out, got) |*o, bits| o.* = format.f16BitsToF32(bits);
}

/// `sum_rows |x (w - q)|^2` over the rows of `xs` (`[n, side]`), with `w` and `q` public `[side, side]`.
fn rowsError(xs: []const f32, w: []const f32, q: []const f32) f64 {
    const side = 128;
    var total: f64 = 0;
    var r: usize = 0;
    while (r < xs.len / side) : (r += 1) {
        const x = xs[r * side ..][0..side];
        for (0..side) |o| {
            var acc: f64 = 0;
            for (0..side) |i| acc += @as(f64, x[i]) * (@as(f64, w[i * side + o]) - q[i * side + o]);
            total += acc * acc;
        }
    }
    return total;
}

test "nemochonk pack: experts rounded against a calibration capture's Hessians beat the identity on the captured rows, gate and down" {
    if (comptime !@hasDecl(host, "has_nemochonk") or !host.has_nemochonk) return error.SkipZigTest;
    if (metal_ctx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try Fixture.init(a, io, 128);
    defer fx.deinit(a);
    const tokens = 384;
    const cap = try writeSynthCapture(a, io, &fx, tokens);
    defer a.free(cap);
    const rate = format.Rate{ .n = 36 };
    const dec = drv.default_expert_dec;
    const ident_out = try std.fmt.allocPrint(a, "{s}/identity", .{fx.root});
    defer a.free(ident_out);
    const got = try run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .experts = .{ .stq = .{ .rate = rate, .dec = dec } }, .capture_dir = cap, .version = "test" }, null);
    try testing.expect(std.mem.startsWith(u8, got.revision(), "capture-"));
    try testing.expectEqual(@as(u64, tokens), got.calib_tokens);
    try testing.expectEqual(@as(usize, 0), got.short_banks);
    _ = try run(a, io, .{ .model_dir = fx.src, .out_dir = ident_out, .experts = .{ .stq = .{ .rate = rate, .dec = dec } }, .version = "test" }, null);
    var conf = try readJson(a, io, fx.out, "config.json");
    defer conf.deinit();
    try testing.expectEqualStrings("capture", conf.value.object.get("expert_quant").?.object.get("hessian").?.string);

    var src_dir = try std.Io.Dir.cwd().openDir(io, fx.src, .{});
    defer src_dir.close(io);
    var src = try source.SafetensorsSource.open(a, io, src_dir);
    defer src.deinit();
    var packs: [2]source.SafetensorsSource = undefined;
    for (&packs, [_][]const u8{ fx.out, ident_out }, 0..) |*p, path, i| {
        var d = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
        defer d.close(io);
        p.* = source.SafetensorsSource.open(a, io, d) catch |e| {
            for (packs[0..i]) |*q| q.deinit();
            return e;
        };
    }
    defer for (&packs) |*p| p.deinit();

    const side = 128;
    var cap_dir = try std.Io.Dir.cwd().openDir(io, cap, .{});
    defer cap_dir.close(io);
    var nb: [32]u8 = undefined;
    const routes_raw = try cap_dir.readFileAlloc(io, try calib.routesFile(&nb, 1), a, .limited(1 << 20));
    defer a.free(routes_raw);
    const rows_raw = try cap_dir.readFileAlloc(io, try calib.rowsFile(&nb, 1), a, .limited(1 << 22));
    defer a.free(rows_raw);
    const routes = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(routes_raw)));
    const rows = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(rows_raw)));
    const bufs = try a.alloc(f32, 6 * side * side + 2 * tokens * side);
    defer a.free(bufs);
    const w1 = bufs[0 .. side * side];
    const w2 = bufs[side * side ..][0 .. side * side];
    const q = bufs[2 * side * side ..][0 .. side * side];
    const xs = bufs[6 * side * side ..][0 .. tokens * side];
    const acts = bufs[6 * side * side + tokens * side ..][0 .. tokens * side];
    var errs: [2][2]f64 = @splat(@splat(0));
    for (0..Synth.experts) |e| {
        // The rows routed to `e`, and their clamped ReLU^2 activations through the source gate.
        var n: usize = 0;
        for (0..tokens) |t| if (routes[2 * t] == e or routes[2 * t + 1] == e) {
            for (xs[n * side ..][0..side], rows[t * side ..][0..side]) |*o, v| o.* = @bitCast(@as(u32, v) << 16);
            n += 1;
        };
        try src.readNemochonkExpertPublic(a, 2, false, .gate, e, side, side, w1);
        try src.readNemochonkExpertPublic(a, 2, false, .down, e, side, side, w2);
        for (0..n) |r| for (0..side) |o| {
            var acc: f32 = 0;
            for (0..side) |i| acc += xs[r * side + i] * w1[i * side + o];
            const c = 16 * std.math.tanh(acc / 16);
            acts[r * side + o] = if (c > 0) c * c else 0;
        };
        for (&packs, 0..) |*pk, which| {
            try decodeExpert(a, pk, "gate_proj", e, rate, dec, q);
            errs[which][0] += rowsError(xs[0 .. n * side], w1, q);
            try decodeExpert(a, pk, "down_proj", e, rate, dec, q);
            errs[which][1] += rowsError(acts[0 .. n * side], w2, q);
        }
    }
    // The capture's Hessians cut the error on the rows they were taken from, for both banks.
    try testing.expect(errs[0][0] < errs[1][0]);
    try testing.expect(errs[0][1] < errs[1][1]);
}

test "nemochonk pack: a capture of another checkpoint, a missing block file, or native experts are refused before anything is written" {
    if (comptime !@hasDecl(host, "has_nemochonk") or !host.has_nemochonk) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try Fixture.init(a, io, 128);
    defer fx.deinit(a);
    const cap = try writeSynthCapture(a, io, &fx, 64);
    defer a.free(cap);
    const stq: Experts = .{ .stq = .{ .rate = .{ .n = 64 } } };
    try testing.expectError(error.NemochonkCaptureNeedsStq, run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .capture_dir = cap, .version = "test" }, null));
    var dir = try std.Io.Dir.cwd().openDir(io, cap, .{});
    defer dir.close(io);
    var nb: [32]u8 = undefined;
    const rows = try dir.readFileAlloc(io, try calib.rowsFile(&nb, 1), a, .limited(1 << 22));
    defer a.free(rows);
    try dir.deleteFile(io, try calib.rowsFile(&nb, 1));
    try testing.expectError(error.CaptureFileMissing, run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .experts = stq, .capture_dir = cap, .version = "test" }, null));
    try dir.writeFile(io, .{ .sub_path = try calib.rowsFile(&nb, 1), .data = rows[0 .. rows.len - 256] });
    try testing.expectError(error.CaptureRowsMismatch, run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .experts = stq, .capture_dir = cap, .version = "test" }, null));
    try dir.writeFile(io, .{ .sub_path = try calib.rowsFile(&nb, 1), .data = rows });
    const sha = calib.paramsSha256("{}");
    const other = try std.json.Stringify.valueAlloc(a, calib.Manifest{ .params_sha256 = &sha, .experts = Synth.experts, .top_k = 2, .latent = 128, .tokens = 64, .prompts = "synthetic", .prompt_count = 1 }, .{});
    defer a.free(other);
    try dir.writeFile(io, .{ .sub_path = calib.manifest_file, .data = other });
    try testing.expectError(error.NemochonkCaptureOtherCheckpoint, run(a, io, .{ .model_dir = fx.src, .out_dir = fx.out, .experts = stq, .capture_dir = cap, .version = "test" }, null));
    try testing.expectError(error.FileNotFound, fx.tmp.dir.statFile(io, "pack", .{}));
}
