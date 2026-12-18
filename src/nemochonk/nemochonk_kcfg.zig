//! A bounded launch-config cache for NemoChonk's custom Cooler kernels, keyed by each launch's shape and constants.
const std = @import("std");
const api = @import("../tensor/api.zig");

const cap = 256;
const gpa = std.heap.c_allocator;

pub fn Cache(comptime Key: type) type {
    return struct {
        map: std.AutoHashMapUnmanaged(Key, *api.KernelConfig) = .empty,

        pub fn get(self: *@This(), key: Key, comptime build: fn (Key) anyerror!*api.KernelConfig) !*api.KernelConfig {
            if (self.map.get(key)) |c| return c;
            if (self.map.count() >= cap) self.clear();
            const c = try build(key);
            self.map.put(gpa, key, c) catch |e| {
                api.freeKernelConfig(c);
                return e;
            };
            return c;
        }

        pub fn clear(self: *@This()) void {
            var it = self.map.valueIterator();
            while (it.next()) |c| api.freeKernelConfig(c.*);
            self.map.clearRetainingCapacity();
        }
    };
}
