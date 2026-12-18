//! NemoChonk samples on the D97 narrow arena, backed by `sample_binding`: a step's token and a round's verdicts over
//! the logits block a planned forward writes (`Model.logits_fixed`).
const plan = @import("../tensor/plan/plan_api.zig");
const sample_arena = plan.sample_arena;
const sample_binding = @import("../tensor/plan/sample_binding.zig");
const nemochonk_model = @import("nemochonk_model.zig");
const mtp = @import("nemochonk_mtp.zig");

const Spec = struct {
    pub const Model = nemochonk_model.Model;
    pub const Plans = @import("nemochonk_plan.zig").Plans;
    pub const Rounds = @import("nemochonk_drafter.zig").rounds;
    pub const max_verdict_rows: usize = mtp.max_rows;
    pub const probe_mix_err = error.NemochonkSampleProbeMix;
    pub const token_cfg: sample_arena.TokenConfig = .{
        .probe_grammar_off = true,
        .flat_logits = false,
        .log_tag = "[nemochonk-plan]",
    };

    pub fn vocabOf(m: *const Model) u32 {
        return m.config.vocab_size;
    }

    pub fn rowsMax(m: *const Model, p: *const Plans) u8 {
        return sample_arena.sampleRowsMax(p.drafter != null, mtp.max_rows, p.joined, m.logits_rows, Binding.max_group_verdict_rows);
    }
};

const Binding = sample_binding.Bind(Spec);

pub const State = Binding.State;
pub const Masks = Binding.Masks;
pub const begin = Binding.begin;
pub const end = Binding.end;
pub const fail = Binding.fail;
pub const token = Binding.token;
pub const forced = Binding.forced;
pub const record = Binding.record;
