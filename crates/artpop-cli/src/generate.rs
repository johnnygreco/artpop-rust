//! One-shot agent simulation brief generator (`artpop-rust generate '<description>'`).
//!
//! Emits a self-contained, environment-aware playbook so a coding agent can go from a
//! single command (`uvx artpop-rust generate '<object to simulate>'`) straight to a
//! visually verified PNG (and optional calibrated FITS files) without installing
//! `artpop-rust` globally or restarting the agent.

use crate::setup;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct InstalledDataset {
    pub dataset_id: String,
    pub version: String,
    pub photometric_system: String,
    pub files: u64,
    pub complete: bool,
}

impl InstalledDataset {
    fn to_json(&self) -> Value {
        json!({
            "dataset_id": self.dataset_id,
            "version": self.version,
            "photometric_system": self.photometric_system,
            "files": self.files,
            "complete": self.complete,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub prompt: String,
    pub output: Option<PathBuf>,
    pub fits: bool,
    pub workspace: Option<PathBuf>,
    pub cwd: PathBuf,
    pub cli_cmd: String,
    pub is_uvx: bool,
    pub data_dir: Option<PathBuf>,
    pub artifact_dir: PathBuf,
    pub installed_datasets: Vec<InstalledDataset>,
}

/// Detect whether the natural-language prompt asks for FITS files (avoiding false
/// positives like "benefits" or explicit negations like "no FITS" / "without FITS").
pub fn prompt_mentions_fits(prompt: &str) -> bool {
    let cleaned = prompt.replace(['\'', '\u{2019}'], "");
    let tokens: Vec<String> = cleaned
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();
    for (idx, tok) in tokens.iter().enumerate() {
        if tok == "fits" {
            let window: Vec<&str> = tokens[idx.saturating_sub(3)..idx]
                .iter()
                .map(String::as_str)
                .filter(|t| !matches!(*t, "the" | "any" | "a"))
                .collect();
            let prev = window.last().copied();
            let prev2 = window.len().checked_sub(2).map(|i| window[i]);
            let negated = matches!(prev, Some("no" | "without" | "skip" | "omit" | "not"))
                || (matches!(prev, Some("keep" | "save" | "write" | "export" | "include" | "output"))
                    && matches!(prev2, Some("not" | "dont" | "no" | "never")));
            if !negated {
                return true;
            }
        }
    }
    false
}

fn has_word(lower: &str, word: &str) -> bool {
    let bytes = lower.as_bytes();
    let wlen = word.len();
    let mut start = 0;
    while let Some(pos) = lower[start..].find(word) {
        let abs = start + pos;
        let before_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let after = abs + wlen;
        let after_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Recommend companion bundled skills relevant to the user's description.
pub fn recommend_skills(prompt: &str) -> Vec<&'static str> {
    let lower = prompt.to_ascii_lowercase();
    let mut rec = Vec::new();
    let roman_words = ["roman", "wfi", "wfirst", "f062", "f087", "f106", "f129", "f146", "f158", "f184", "f213"];
    if roman_words.iter().any(|w| has_word(&lower, w)) {
        rec.push("observatory-roman-wfi");
    }
    let scene_words = [
        "globular", "cluster", "m13", "47 tuc", "omega cen", "double cluster", "persei", "pleiades", "spiral",
        "whirlpool", "m51", "m83", "m101", "edge-on", "disk", "elliptical", "m87", "dwarf", "udg", "ultra-diffuse",
        "df2", "deep field", "hudf", "markarian", "virgo", "group", "interacting", "starfield", "halo", "bulge",
    ];
    if scene_words.iter().any(|w| has_word(&lower, w)) {
        rec.push("astro-scene-modeling");
    }
    let rgb_words = [
        "rgb", "color", "colour", "hdr", "stretch", "mosaic", "deep field", "hudf", "group", "cluster", "galaxy",
    ];
    if rgb_words.iter().any(|w| has_word(&lower, w)) {
        rec.push("astro-rgb-rendering");
    }
    rec
}

/// Strip YAML frontmatter (`--- ... ---`) from a bundled `SKILL.md`.
pub fn strip_frontmatter(md: &str) -> &str {
    let rest = if let Some(r) = md.strip_prefix("---\n") {
        r
    } else if let Some(r) = md.strip_prefix("---\r\n") {
        r
    } else {
        return md;
    };
    if let Some(end) = rest.find("\n---\n") {
        rest[end + 5..].trim_start_matches(['\r', '\n'])
    } else if let Some(end) = rest.find("\r\n---\r\n") {
        rest[end + 7..].trim_start_matches(['\r', '\n'])
    } else {
        md
    }
}

fn is_cli_subcommand_token(tok: &str) -> bool {
    if tok.starts_with("--") || tok.starts_with("<domain>") {
        return true;
    }
    matches!(
        tok,
        "init"
            | "setup"
            | "skill"
            | "skills"
            | "rgb"
            | "clean"
            | "mcp"
            | "batch"
            | "invoke"
            | "operations"
            | "example"
            | "generate"
            | "worker"
            | "data"
            | "simulate"
            | "source"
            | "population"
            | "observe"
            | "image"
            | "psf"
            | "filters"
            | "isochrone"
            | "imf"
            | "spatial"
            | "artifact"
            | "system"
            | "job"
    )
}

/// Adapt copy-pasteable `artpop-rust <subcommand>` CLI examples inside bundled skill
/// markdown to `cli_cmd` (e.g. `uvx artpop-rust`), leaving prose mentions (`artpop-rust`),
/// directory names (`./artpop-rust-simulation`), and already-prefixed `uvx artpop-rust`
/// commands untouched.
pub fn rewrite_skill_cli_commands(body: &str, cli_cmd: &str) -> String {
    if cli_cmd == "artpop-rust" {
        return body.to_string();
    }
    const NEEDLE: &str = "artpop-rust ";
    let mut out = String::with_capacity(body.len() + 256);
    let mut cursor = 0;
    while let Some(rel) = body[cursor..].find(NEEDLE) {
        let pos = cursor + rel;
        let before = &body[..pos];
        let prev_char = before.chars().next_back();
        let prev_ok = prev_char.is_none_or(|c| !c.is_ascii_alphanumeric() && !matches!(c, '-' | '_' | '/' | '.'));
        let already_prefixed = before.ends_with("uvx ") || before.ends_with(&format!("{cli_cmd} "));

        let after_start = pos + NEEDLE.len();
        let next_tok_end = body[after_start..]
            .find(|c: char| c.is_whitespace() || matches!(c, '`' | '\'' | '"' | ')' | ']' | ',' | ';'))
            .map_or(body.len(), |i| after_start + i);
        let next_tok = &body[after_start..next_tok_end];

        if prev_ok && !already_prefixed && is_cli_subcommand_token(next_tok) {
            out.push_str(&body[cursor..pos]);
            out.push_str(cli_cmd);
            out.push(' ');
            cursor = after_start;
        } else {
            out.push_str(&body[cursor..after_start]);
            cursor = after_start;
        }
    }
    out.push_str(&body[cursor..]);
    out
}

fn resolve_rel(cwd: &Path, p: &Path) -> PathBuf {
    let abs = if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) };
    artpop_service::config::normalize(&abs)
}

fn is_png_path(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("png"))
}

/// Render both the human/agent Markdown simulation brief and its structured JSON representation.
pub fn render_brief(opts: &GenerateOptions) -> (String, Value) {
    let wants_fits = opts.fits || prompt_mentions_fits(&opts.prompt);
    let cwd_initialized = opts.cwd.join(".agents/skills/simulate-astro-object/SKILL.md").is_file();
    let target_workspace = match &opts.workspace {
        Some(ws) => resolve_rel(&opts.cwd, ws),
        None if cwd_initialized => opts.cwd.clone(),
        None => opts.cwd.join("artpop-rust-simulation"),
    };
    let workspace_initialized = target_workspace.join(".agents/skills/simulate-astro-object/SKILL.md").is_file();
    let workspace_display = opts
        .workspace
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| if cwd_initialized { ".".to_string() } else { "./artpop-rust-simulation".to_string() });

    let recommended = recommend_skills(&opts.prompt);
    let cmd = &opts.cli_cmd;
    let resolved_output = opts.output.as_ref().map(|p| resolve_rel(&opts.cwd, p));
    let default_action = if resolved_output.is_some() && opts.workspace.is_none() {
        "use_output_path"
    } else if workspace_initialized {
        "use_existing"
    } else {
        "init"
    };
    let default_output_dir = match &resolved_output {
        Some(p) if is_png_path(p) => p.parent().map(Path::to_path_buf).unwrap_or_else(|| opts.cwd.clone()),
        Some(p) => p.clone(),
        None => target_workspace.join("output"),
    };

    let mut md = String::with_capacity(24 * 1024);
    md.push_str("# artpop-rust One-Shot Simulation Brief\n\n");
    if opts.is_uvx {
        md.push_str(&format!(
            "> **For your coding agent:** Execute this simulation end-to-end right now in the current session using `{cmd}`. \
             Do **not** run `uv tool install artpop-rust`, do **not** ask the user to restart their agent, and do **not** finish before visually inspecting the rendered PNG.\n\n"
        ));
    } else {
        md.push_str(&format!(
            "> **For your coding agent:** Execute this simulation end-to-end right now in the current session using `{cmd}`. \
             Do **not** reinstall `artpop-rust`, do **not** ask the user to restart their agent, and do **not** finish before visually inspecting the rendered PNG.\n\n"
        ));
    }

    md.push_str("## Target Simulation\n\n");
    md.push_str(&format!("- **Object / scene:** {}\n", opts.prompt));
    if wants_fits {
        md.push_str(
            "- **Deliverables:** A visually inspected, auto-stretched RGB PNG **plus** calibrated FITS science images \
             (`<band>_image.fits` with `PIXSCALE` and WCS headers: set `\"export_formats\": [\"fits\"], \"fits_planes\": [\"image\"]` in `simulate.run` or export via `artifact export`).\n",
        );
    } else {
        md.push_str(
            "- **Deliverable:** A visually inspected, auto-stretched RGB PNG only (omit `export_formats` and set `\"retain\": []` in `simulate.run` so no leftover FITS or artifact clutter is written).\n",
        );
    }
    if let Some(ref resolved_out) = resolved_output {
        if is_png_path(resolved_out) {
            md.push_str(&format!(
                "- **Output PNG:** `{}` (create parent directories if needed).\n",
                resolved_out.display()
            ));
        } else {
            md.push_str(&format!(
                "- **Output directory:** `{}` (save the final PNG — and FITS files if requested — inside this directory).\n",
                resolved_out.display()
            ));
        }
    } else if workspace_initialized {
        md.push_str(&format!(
            "- **Output directory:** `{}` (default — reusing existing initialized workspace).\n",
            target_workspace.join("output").display()
        ));
    } else {
        md.push_str(&format!(
            "- **Output directory:** `{workspace_display}/output/` (default — created by `{cmd} init {workspace_display}`).\n"
        ));
    }

    md.push_str("\n## Runtime Environment (Auto-Detected)\n\n");
    if opts.is_uvx {
        md.push_str(&format!(
            "- **CLI command:** `{cmd}` *(invoked via `uvx` — zero install required; warm cache starts in ~30 ms, and all artifacts/MIST grids persist in `~/.artpop-rust`. Use `{cmd}` for every command below and in any companion skill.)*\n"
        ));
    } else {
        md.push_str(&format!("- **CLI command:** `{cmd}` *(use this exact command prefix for all CLI calls below.)*\n"));
    }
    md.push_str(&format!("- **Working directory:** `{}`\n", opts.cwd.display()));
    match default_action {
        "use_output_path" => {
            let out_disp = resolved_output.as_ref().unwrap().display();
            if workspace_initialized {
                md.push_str(&format!(
                    "- **Workspace:** **Default:** write directly to `{out_disp}` (existing workspace at `{}` is also available if you need bundled helper scripts).\n",
                    target_workspace.display()
                ));
            } else {
                md.push_str(&format!(
                    "- **Workspace:** **Default:** write directly to `{out_disp}` without running `init` (only run `{cmd} init {workspace_display}` if you need bundled helper scripts such as `observatory-roman-wfi/scripts/fetch_roman_kit.py`).\n"
                ));
            }
        }
        "use_existing" => {
            md.push_str(&format!(
                "- **Workspace:** **Default:** reuse initialized workspace at `{}` (all 5 bundled skills & helper scripts are already extracted; do not re-run `init`).\n",
                target_workspace.display()
            ));
        }
        _ => {
            md.push_str(&format!(
                "- **Workspace:** Not yet initialized. **Default:** run `{cmd} init {workspace_display}` to create `{workspace_display}/output/` and extract all 5 bundled skills and helper scripts (such as `observatory-roman-wfi/scripts/fetch_roman_kit.py`). Only skip `init` if the user explicitly requested a different output location or asked not to create a workspace subdirectory (and no bundled helper scripts are needed).\n"
            ));
        }
    }
    if let Some(ref dd) = opts.data_dir {
        md.push_str(&format!("- **MIST data directory:** `{}`\n", dd.display()));
    } else {
        md.push_str("- **MIST data directory:** not configured (pass `--data-dir` or set `ARTPOP_DATA_DIR`)\n");
    }
    if opts.installed_datasets.is_empty() {
        md.push_str(&format!(
            "  - **Installed MIST grids:** none yet — fetch the fast MIST v1.2 grid on demand via `{cmd} data fetch --set photometric_system=<SYS> --set version=1.2` (~15 s).\n"
        ));
    } else {
        md.push_str(&format!(
            "  - **Installed MIST grids ({} ready to reuse):**\n",
            opts.installed_datasets.len()
        ));
        for d in &opts.installed_datasets {
            let state = if d.complete { "complete" } else { "partial" };
            md.push_str(&format!(
                "    - `{}` (system: `{}`, v{}, {} files, {})\n",
                d.dataset_id, d.photometric_system, d.version, d.files, state
            ));
        }
    }
    md.push_str(&format!(
        "- **Artifact store:** `{}` *(persists across invocations; prune anytime with `{cmd} clean`)*\n",
        opts.artifact_dir.display()
    ));
    md.push_str(&format!("- **Companion bundled skills** *(read on demand with `{cmd} skill <name>`)*:\n"));
    for s in setup::BUNDLED_SKILLS {
        if s.name == setup::ENTRY_SKILL_NAME {
            continue;
        }
        let tag = if recommended.contains(&s.name) {
            " *(recommended for this request)*"
        } else {
            ""
        };
        md.push_str(&format!("  - `{}`{} — {}\n", s.name, tag, s.description));
    }

    md.push_str("\n## Execution Checklist\n\n");
    match default_action {
        "use_output_path" => {
            let out_disp = resolved_output.as_ref().unwrap().display();
            md.push_str(&format!(
                "1. **Output target:** Write directly to `{out_disp}` (only run `{cmd} init {workspace_display}` if you need bundled helper scripts such as `fetch_roman_kit.py`).\n"
            ));
        }
        "use_existing" => {
            md.push_str(&format!(
                "1. **Workspace:** Reuse `{}` and save outputs under `{}` (no need to re-run `init`).\n",
                target_workspace.display(),
                target_workspace.join("output").display()
            ));
        }
        _ => {
            md.push_str(&format!(
                "1. **Workspace (default):** Run `{cmd} init {workspace_display}` to create `{workspace_display}/output/` and extract bundled skills/helper scripts (skip only if the user requested a different output location or asked not to create a workspace subdirectory and no helper scripts are needed).\n"
            ));
        }
    }
    md.push_str("2. Verify scope (Section 1 below) and choose the observatory, filters, and framing math (Sections 3–4).\n");
    md.push_str(&format!(
        "3. Reuse an already-installed MIST grid listed above if it matches, or fetch the fast MIST v1.2 grid (`{cmd} data fetch --set photometric_system=<SYS> --set version=1.2`).\n"
    ));
    md.push_str(&format!(
        "4. Run the simulation (`{cmd} simulate run` for single populations, or `{cmd} batch --jobs 8` + `source compose` + `observe artificial` + `image rgb` for multi-component scenes).\n"
    ));
    md.push_str("5. Check the returned `diagnostics` **and** visually inspect the PNG with your image viewer tool; refine stretch, framing, or color balance once if needed.\n");
    if wants_fits {
        md.push_str("6. Deliver the final PNG path and calibrated FITS paths with a concise astrophysical summary.\n");
    } else {
        md.push_str("6. Deliver the final PNG path with a concise astrophysical summary.\n");
    }

    md.push_str("\n---\n\n");

    let entry_skill_md = setup::find_bundled_skill(setup::ENTRY_SKILL_NAME)
        .and_then(|s| s.files.iter().find(|f| f.rel_path == "SKILL.md"))
        .map(|f| strip_frontmatter(f.contents))
        .unwrap_or("");
    let adapted_skill = rewrite_skill_cli_commands(entry_skill_md, cmd);
    md.push_str(&adapted_skill);
    if !md.ends_with('\n') {
        md.push('\n');
    }

    let payload = json!({
        "command": "generate",
        "prompt": opts.prompt,
        "cli_command": opts.cli_cmd,
        "is_uvx": opts.is_uvx,
        "fits": wants_fits,
        "output": resolved_output,
        "workspace": {
            "cwd": opts.cwd,
            "target": target_workspace,
            "initialized": workspace_initialized,
            "default_action": default_action,
            "default_output_dir": default_output_dir,
        },
        "data_dir": opts.data_dir,
        "artifact_dir": opts.artifact_dir,
        "installed_datasets": opts.installed_datasets.iter().map(InstalledDataset::to_json).collect::<Vec<_>>(),
        "recommended_skills": recommended,
        "available_skills": setup::BUNDLED_SKILLS.iter().map(|s| s.name).collect::<Vec<_>>(),
        "instructions": md,
    });

    (md, payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_detection_handles_word_boundaries_and_negations() {
        assert!(prompt_mentions_fits("an ultra-diffuse galaxy like NGC 1052-DF2 — keep the FITS files too"));
        assert!(prompt_mentions_fits("M13 globular cluster (save fits)"));
        assert!(!prompt_mentions_fits("a galaxy that benefits from deep exposure"));
        assert!(!prompt_mentions_fits("an ancient globular cluster, no FITS files"));
        assert!(!prompt_mentions_fits("a dwarf galaxy without fits"));
        assert!(!prompt_mentions_fits("an ancient globular cluster, do not keep FITS"));
    }

    #[test]
    fn recommend_skills_matches_roman_and_scene_keywords() {
        let roman_gc = recommend_skills("an ancient globular cluster observed with the Roman Space Telescope");
        assert!(roman_gc.contains(&"observatory-roman-wfi"), "{roman_gc:?}");
        assert!(roman_gc.contains(&"astro-scene-modeling"), "{roman_gc:?}");
        assert!(roman_gc.contains(&"astro-rgb-rendering"), "{roman_gc:?}");

        let lsst_dwarf = recommend_skills("a nearby dwarf spheroidal galaxy with Rubin/LSST");
        assert!(!lsst_dwarf.contains(&"observatory-roman-wfi"), "{lsst_dwarf:?}");
        assert!(lsst_dwarf.contains(&"astro-scene-modeling"), "{lsst_dwarf:?}");
    }

    #[test]
    fn rewrite_skill_cli_commands_adapts_commands_without_touching_prose_or_paths() {
        let sample = concat!(
            "`artpop-rust` simulates populations.\n",
            "  artpop-rust init ./artpop-rust-simulation\n",
            "  artpop-rust data fetch --set photometric_system=WFIRST --set version=1.2\n",
            "Run `artpop-rust skill observatory-roman-wfi` or `uvx artpop-rust clean`.\n",
            "Check `~/.artpop-rust/data` and `artpop-rust <domain> <action> --input req.json`.\n",
        );

        let rewritten = rewrite_skill_cli_commands(sample, "uvx artpop-rust");
        assert!(rewritten.contains("`artpop-rust` simulates populations."), "{rewritten}");
        assert!(rewritten.contains("  uvx artpop-rust init ./artpop-rust-simulation"), "{rewritten}");
        assert!(rewritten.contains("  uvx artpop-rust data fetch --set photometric_system=WFIRST"), "{rewritten}");
        assert!(rewritten.contains("`uvx artpop-rust skill observatory-roman-wfi`"), "{rewritten}");
        assert!(rewritten.contains("`uvx artpop-rust clean`"), "{rewritten}");
        assert!(!rewritten.contains("uvx uvx artpop-rust"), "{rewritten}");
        assert!(rewritten.contains("`~/.artpop-rust/data`"), "{rewritten}");
        assert!(rewritten.contains("`uvx artpop-rust <domain> <action> --input req.json`"), "{rewritten}");
    }

    #[test]
    fn render_brief_for_uvx_includes_environment_datasets_and_adapted_playbook() {
        let opts = GenerateOptions {
            prompt: "an ancient globular cluster observed with the Roman Space Telescope".into(),
            output: None,
            fits: false,
            workspace: None,
            cwd: PathBuf::from("/tmp/nonexistent-artpop-cwd"),
            cli_cmd: "uvx artpop-rust".into(),
            is_uvx: true,
            data_dir: Some(PathBuf::from("/tmp/artpop-data")),
            artifact_dir: PathBuf::from("/tmp/artpop-artifacts"),
            installed_datasets: vec![InstalledDataset {
                dataset_id: "mist-v1.2-vvcrit0.4-WFIRST".into(),
                version: "1.2".into(),
                photometric_system: "WFIRST".into(),
                files: 12,
                complete: true,
            }],
        };
        let (md, val) = render_brief(&opts);
        assert!(md.contains("an ancient globular cluster observed with the Roman Space Telescope"), "{md}");
        assert!(md.contains("Do **not** run `uv tool install artpop-rust`"), "{md}");
        assert!(md.contains("mist-v1.2-vvcrit0.4-WFIRST"), "{md}");
        assert!(md.contains("uvx artpop-rust data fetch"), "{md}");
        assert!(md.contains("uvx artpop-rust init ./artpop-rust-simulation"), "{md}");
        assert!(!md.contains("name: simulate-astro-object"), "YAML frontmatter should be stripped");
        assert!(!md.contains("uvx uvx artpop-rust"), "must never double-prefix uvx");
        assert_eq!(val["is_uvx"], true);
        assert_eq!(val["cli_command"], "uvx artpop-rust");
        assert_eq!(val["fits"], false);
        assert_eq!(val["workspace"]["default_action"], "init");
        assert!(md.contains("**Workspace (default):** Run `uvx artpop-rust init ./artpop-rust-simulation`"), "{md}");
    }
}
