//! Committed NemoChonk reference fixtures (strictly MLX-free).
/// The release's `params.json`, unmodified.
pub const params = @embedFile("fixtures/nemochonk_params.json");
/// The canonical `config.json` the raw reader derives from `params` (`nemochonk_config.canonicalFromParams`).
pub const config = @embedFile("fixtures/nemochonk_config.json");
/// `mistral_common`'s generated Jinja template for the release `tekken.json` (v15, reasoning effort low/high/max).
pub const chat_template = @embedFile("fixtures/nemochonk_chat_template.jinja");
/// The release's non-expert tensor names, dtypes and shapes (the routed experts are rebuilt from the blocks).
pub const tensors = @embedFile("fixtures/nemochonk_tensors.txt");
/// Byte-exact renders of the pinned template against `mistral_common` (`tests/dump_nemochonk_fixtures.py`).
pub const template_cases = @embedFile("fixtures/nemochonk_template_cases.json");
