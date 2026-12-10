//! Embedded Agent Skills and one-command harness setup (`artpop-rust setup`, `artpop-rust skills`).
//!
//! Auto-detects installed AI coding harnesses (Cursor, Claude Code, Codex, generic `~/.agents`),
//! installs version-locked skills from the binary itself, and registers the `artpop-rust` MCP
//! server idempotently without clobbering existing client configuration.

use serde_json::{Map, Value, json};
use std::fs;
use std::path::{Path, PathBuf};

pub struct EmbeddedFile {
    pub rel_path: &'static str,
    pub contents: &'static str,
    pub executable: bool,
}

pub struct EmbeddedSkill {
    pub name: &'static str,
    pub description: &'static str,
    pub files: &'static [EmbeddedFile],
}

pub const BUNDLED_SKILLS: &[EmbeddedSkill] = &[
    EmbeddedSkill {
        name: "artpop-operator",
        description: "Drive artpop-rust cleanly over MCP or CLI (simulate.run, batch, calibration, artifact reuse).",
        files: &[EmbeddedFile {
            rel_path: "SKILL.md",
            contents: include_str!("../../../skills/artpop-operator/SKILL.md"),
            executable: false,
        }],
    },
    EmbeddedSkill {
        name: "observatory-roman-wfi",
        description: "Simulate Nancy Grace Roman Space Telescope WFI observations with NASA PSFs, effective areas, and MIST WFIRST grids.",
        files: &[
            EmbeddedFile {
                rel_path: "SKILL.md",
                contents: include_str!("../../../skills/observatory-roman-wfi/SKILL.md"),
                executable: false,
            },
            EmbeddedFile {
                rel_path: "reference/roman_wfi_parameters.json",
                contents: include_str!("../../../skills/observatory-roman-wfi/reference/roman_wfi_parameters.json"),
                executable: false,
            },
            EmbeddedFile {
                rel_path: "scripts/fetch_roman_kit.py",
                contents: include_str!("../../../skills/observatory-roman-wfi/scripts/fetch_roman_kit.py"),
                executable: true,
            },
        ],
    },
    EmbeddedSkill {
        name: "astro-scene-modeling",
        description: "Construct realistic multi-component astronomical scenes (King clusters, EHB, spiral galaxies, foreground stars).",
        files: &[EmbeddedFile {
            rel_path: "SKILL.md",
            contents: include_str!("../../../skills/astro-scene-modeling/SKILL.md"),
            executable: false,
        }],
    },
    EmbeddedSkill {
        name: "astro-rgb-rendering",
        description: "Render presentation-grade multi-band astronomical RGB composites in artpop-rust (OKLab, Malin HDR, PSF-matched chroma).",
        files: &[EmbeddedFile {
            rel_path: "SKILL.md",
            contents: include_str!("../../../skills/astro-rgb-rendering/SKILL.md"),
            executable: false,
        }],
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Harness {
    Cursor,
    Claude,
    Codex,
}

impl Harness {
    pub fn name(self) -> &'static str {
        match self {
            Harness::Cursor => "cursor",
            Harness::Claude => "claude",
            Harness::Codex => "codex",
        }
    }

    pub fn all() -> [Harness; 3] {
        [Harness::Cursor, Harness::Claude, Harness::Codex]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    Global,
    Project,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpCommandMode {
    Auto,
    Binary,
    Uvx,
}

pub struct SetupOptions {
    pub agents: Vec<Harness>,
    pub auto_detect: bool,
    pub scope: Scope,
    pub install_skills: bool,
    pub configure_mcp: bool,
    pub custom_skills_dir: Option<PathBuf>,
    pub mcp_command: McpCommandMode,
    pub mcp_profile_full: bool,
    pub dry_run: bool,
}

/// Detect which agent harnesses are present on the machine (or in the current project).
pub fn detect_harnesses(home: &Path, cwd: &Path, scope: Scope) -> Vec<Harness> {
    let mut found = Vec::new();
    match scope {
        Scope::Global => {
            if home.join(".cursor").is_dir() {
                found.push(Harness::Cursor);
            }
            if home.join(".claude").is_dir() || home.join(".claude.json").is_file() {
                found.push(Harness::Claude);
            }
            if home.join(".codex").is_dir() {
                found.push(Harness::Codex);
            }
        }
        Scope::Project => {
            if cwd.join(".cursor").is_dir() {
                found.push(Harness::Cursor);
            }
            if cwd.join(".claude").is_dir() || cwd.join(".mcp.json").is_file() {
                found.push(Harness::Claude);
            }
            if cwd.join(".codex").is_dir() {
                found.push(Harness::Codex);
            }
        }
    }
    found
}

fn is_uvx_ephemeral_cache(s: &str) -> bool {
    // Match uvx ephemeral archive directories (`.../archive-v0/...`, `.../cache/uv/...`, `.../uv-cache/...`)
    // without false-matching unrelated directories like `~/archive-viewer/bin/`.
    let bytes = s.as_bytes();
    for needle in [b"/archive-v".as_slice(), b"\\archive-v".as_slice()] {
        let mut start = 0;
        while let Some(pos) = s[start..].find(std::str::from_utf8(needle).unwrap()) {
            let after = start + pos + needle.len();
            if bytes.get(after).is_some_and(u8::is_ascii_digit) {
                return true;
            }
            start = after;
        }
    }
    s.contains("/cache/uv/") || s.contains("\\cache\\uv\\") || s.contains("/uv-cache/")
}

/// Choose the `(command, args)` pair written into MCP client configs.
/// Keeps absolute paths for local binary installs so GUI MCP clients (Cursor, Claude Desktop)
/// work even when `~/.local/bin` is not on the GUI PATH, and switches to `uvx artpop-rust mcp serve`
/// when invoked from an ephemeral `uvx` cache directory.
pub fn resolve_mcp_command(mode: McpCommandMode, current_exe: Option<&Path>, profile_full: bool) -> (String, Vec<String>) {
    let mut tail = vec!["mcp".to_string(), "serve".to_string()];
    if profile_full {
        tail.push("--profile".to_string());
        tail.push("full".to_string());
    }
    let uvx_cmd = || {
        let mut args = vec!["artpop-rust".to_string()];
        args.extend(tail.clone());
        ("uvx".to_string(), args)
    };
    let bin_cmd = || match current_exe {
        Some(exe) => (exe.to_string_lossy().into_owned(), tail.clone()),
        None => ("artpop-rust".to_string(), tail.clone()),
    };
    match mode {
        McpCommandMode::Uvx => uvx_cmd(),
        McpCommandMode::Binary => bin_cmd(),
        McpCommandMode::Auto => {
            if let Some(exe) = current_exe
                && is_uvx_ephemeral_cache(&exe.to_string_lossy())
            {
                return uvx_cmd();
            }
            bin_cmd()
        }
    }
}

fn skill_dir_matches(dest_skill_dir: &Path, skill: &EmbeddedSkill) -> bool {
    if !dest_skill_dir.is_dir() || dest_skill_dir.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(false) {
        return false;
    }
    for f in skill.files {
        let target = dest_skill_dir.join(f.rel_path);
        match fs::read(&target) {
            Ok(bytes) if bytes == f.contents.as_bytes() => {}
            _ => return false,
        }
    }
    true
}

fn symlink_matches(canonical_skill_dir: &Path, link_path: &Path) -> bool {
    #[cfg(unix)]
    {
        fs::read_link(link_path).is_ok_and(|target| target == canonical_skill_dir)
    }
    #[cfg(not(unix))]
    {
        let _ = (canonical_skill_dir, link_path);
        false
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create directory {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!(
        "{}tmp.{}",
        path.extension().and_then(|s| s.to_str()).map(|s| format!("{s}.")).unwrap_or_default(),
        std::process::id()
    ));
    fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("replace {}: {e}", path.display())
    })
}

fn write_skill_dir(dest_skill_dir: &Path, skill: &EmbeddedSkill) -> Result<(), String> {
    if dest_skill_dir.exists() || dest_skill_dir.symlink_metadata().is_ok() {
        if dest_skill_dir.is_dir() && !dest_skill_dir.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(false) {
            fs::remove_dir_all(dest_skill_dir).map_err(|e| format!("clean {}: {e}", dest_skill_dir.display()))?;
        } else {
            fs::remove_file(dest_skill_dir).map_err(|e| format!("remove {}: {e}", dest_skill_dir.display()))?;
        }
    }
    for f in skill.files {
        let target = dest_skill_dir.join(f.rel_path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        fs::write(&target, f.contents.as_bytes()).map_err(|e| format!("write {}: {e}", target.display()))?;
        #[cfg(unix)]
        if f.executable {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&target).map_err(|e| e.to_string())?.permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&target, perms).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn link_or_copy_skill(canonical_skill_dir: &Path, link_path: &Path, skill: &EmbeddedSkill) -> Result<&'static str, String> {
    if let Some(parent) = link_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    if link_path.exists() || link_path.symlink_metadata().is_ok() {
        if link_path.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(false) || link_path.is_file() {
            fs::remove_file(link_path).map_err(|e| format!("remove {}: {e}", link_path.display()))?;
        } else {
            fs::remove_dir_all(link_path).map_err(|e| format!("clean {}: {e}", link_path.display()))?;
        }
    }
    #[cfg(unix)]
    {
        if std::os::unix::fs::symlink(canonical_skill_dir, link_path).is_ok() {
            return Ok("symlinked");
        }
    }
    write_skill_dir(link_path, skill)?;
    Ok("copied")
}

/// Merge `"mcpServers": { "artpop-rust": { "command", "args" } }` into a JSON config file.
fn upsert_json_mcp_config(path: &Path, command: &str, args: &[String], dry_run: bool) -> Result<&'static str, String> {
    let mut root: Value = if path.exists() {
        let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if text.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(&text).map_err(|e| format!("{} is not valid JSON (refusing to overwrite): {e}", path.display()))?
        }
    } else {
        json!({})
    };
    let obj = root
        .as_object_mut()
        .ok_or_else(|| format!("{} root must be a JSON object", path.display()))?;
    let servers = obj.entry("mcpServers").or_insert_with(|| Value::Object(Map::new()));
    let servers_obj = servers
        .as_object_mut()
        .ok_or_else(|| format!("{} field `mcpServers` is not a JSON object", path.display()))?;
    let entry = json!({ "command": command, "args": args });
    let existed = servers_obj.contains_key("artpop-rust");
    if servers_obj.get("artpop-rust") == Some(&entry) {
        return Ok("unchanged");
    }
    servers_obj.insert("artpop-rust".into(), entry);
    if !dry_run {
        let mut pretty = serde_json::to_string_pretty(&root).map_err(|e| e.to_string())?;
        pretty.push('\n');
        write_atomic(path, pretty.as_bytes())?;
    }
    Ok(if existed { "updated" } else { "added" })
}

fn toml_quote(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""))
}

/// Insert or replace `[mcp_servers.artpop-rust]` inside a Codex `config.toml` file
/// without touching any other tables or comments.
fn upsert_codex_toml_config(path: &Path, command: &str, args: &[String], dry_run: bool) -> Result<&'static str, String> {
    let existing = if path.exists() {
        fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?
    } else {
        String::new()
    };
    let args_toml = args.iter().map(|a| toml_quote(a)).collect::<Vec<_>>().join(", ");
    let block = format!(
        "[mcp_servers.artpop-rust]\ncommand = {}\nargs = [{}]\n",
        toml_quote(command),
        args_toml
    );

    let is_our_header = |line: &str| {
        let t = line.trim();
        t == "[mcp_servers.artpop-rust]" || t == "[mcp_servers.\"artpop-rust\"]" || t == "[mcp_servers.'artpop-rust']"
    };

    let mut out = String::new();
    let mut replaced = false;
    let mut skipping = false;
    for line in existing.lines() {
        let trimmed = line.trim();
        if skipping {
            if trimmed.starts_with('[') {
                skipping = false;
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }
        if is_our_header(line) {
            replaced = true;
            skipping = true;
            out.push_str(&block);
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    if !replaced {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str(&block);
    }
    if replaced && out == existing {
        return Ok("unchanged");
    }
    if !dry_run {
        write_atomic(path, out.as_bytes())?;
    }
    Ok(if replaced { "updated" } else { "added" })
}

pub fn run_setup_with_roots(home: &Path, cwd: &Path, current_exe: Option<&Path>, opts: &SetupOptions) -> Result<Value, String> {
    let base = match opts.scope {
        Scope::Global => home,
        Scope::Project => cwd,
    };
    let harnesses = if opts.auto_detect {
        detect_harnesses(home, cwd, opts.scope)
    } else {
        opts.agents.clone()
    };

    let canonical_skills_dir = opts
        .custom_skills_dir
        .clone()
        .unwrap_or_else(|| base.join(".agents").join("skills"));

    let mut skill_actions = Vec::new();
    if opts.install_skills {
        for skill in BUNDLED_SKILLS {
            let dest = canonical_skills_dir.join(skill.name);
            let up_to_date = skill_dir_matches(&dest, skill);
            let action = if up_to_date {
                "unchanged"
            } else if opts.dry_run {
                "would_install"
            } else {
                write_skill_dir(&dest, skill)?;
                "installed"
            };
            skill_actions.push(json!({
                "skill": skill.name,
                "target": "canonical",
                "path": dest,
                "action": action,
            }));
            for &h in &harnesses {
                let h_dir = match h {
                    Harness::Cursor => base.join(".cursor").join("skills"),
                    Harness::Claude => base.join(".claude").join("skills"),
                    Harness::Codex => base.join(".codex").join("skills"),
                };
                if h_dir == canonical_skills_dir {
                    continue;
                }
                let link_path = h_dir.join(skill.name);
                let act = if symlink_matches(&dest, &link_path) {
                    "unchanged"
                } else if opts.dry_run {
                    "would_link"
                } else {
                    link_or_copy_skill(&dest, &link_path, skill)?
                };
                skill_actions.push(json!({
                    "skill": skill.name,
                    "target": h.name(),
                    "path": link_path,
                    "action": act,
                }));
            }
        }
    }

    let (mcp_cmd, mcp_args) = resolve_mcp_command(opts.mcp_command, current_exe, opts.mcp_profile_full);
    let mut mcp_actions = Vec::new();
    if opts.configure_mcp {
        for &h in &harnesses {
            let (cfg_path, status) = match h {
                Harness::Cursor => {
                    let p = base.join(".cursor").join("mcp.json");
                    let s = upsert_json_mcp_config(&p, &mcp_cmd, &mcp_args, opts.dry_run)?;
                    (p, s)
                }
                Harness::Claude => {
                    let p = match opts.scope {
                        Scope::Global => home.join(".claude.json"),
                        Scope::Project => cwd.join(".mcp.json"),
                    };
                    let s = upsert_json_mcp_config(&p, &mcp_cmd, &mcp_args, opts.dry_run)?;
                    (p, s)
                }
                Harness::Codex => {
                    let p = base.join(".codex").join("config.toml");
                    let s = upsert_codex_toml_config(&p, &mcp_cmd, &mcp_args, opts.dry_run)?;
                    (p, s)
                }
            };
            let action = if status == "unchanged" {
                "unchanged"
            } else if opts.dry_run {
                if status == "updated" { "would_update" } else { "would_add" }
            } else {
                status
            };
            mcp_actions.push(json!({
                "harness": h.name(),
                "config_path": cfg_path,
                "command": mcp_cmd,
                "args": mcp_args,
                "action": action,
            }));
        }
    }

    Ok(json!({
        "dry_run": opts.dry_run,
        "scope": match opts.scope { Scope::Global => "global", Scope::Project => "project" },
        "harnesses": harnesses.iter().map(|h| h.name()).collect::<Vec<_>>(),
        "canonical_skills_dir": canonical_skills_dir,
        "skills": skill_actions,
        "mcp": mcp_actions,
        "next_steps": [
            "Restart your AI coding client (or reload MCP servers) to pick up artpop-rust.",
            "Optional MIST grids: artpop-rust data fetch --set photometric_system=WFIRST",
            "Quick RGB render:    artpop-rust rgb out.png F062=a.fits F106=b.fits F184=c.fits --preset cluster"
        ]
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_skills_have_valid_frontmatter() {
        assert_eq!(BUNDLED_SKILLS.len(), 4);
        for s in BUNDLED_SKILLS {
            let md = s.files.iter().find(|f| f.rel_path == "SKILL.md").expect("SKILL.md");
            assert!(md.contents.starts_with("---\n"), "{} missing YAML frontmatter", s.name);
            assert!(md.contents.contains(&format!("name: {}", s.name)), "{} name mismatch", s.name);
        }
    }

    #[test]
    fn setup_detects_harnesses_installs_skills_and_merges_mcp_idempotently() {
        let tmp = std::env::temp_dir().join(format!("artpop-setup-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let home = tmp.join("home");
        let cwd = tmp.join("project");
        fs::create_dir_all(home.join(".cursor")).unwrap();
        fs::create_dir_all(home.join(".claude")).unwrap();
        fs::create_dir_all(home.join(".codex")).unwrap();
        fs::create_dir_all(&cwd).unwrap();

        // Seed existing Cursor, Claude, and Codex configs to ensure nothing is clobbered.
        fs::write(
            home.join(".cursor/mcp.json"),
            r#"{"mcpServers":{"other":{"command":"echo","args":["hi"]}}}"#,
        )
        .unwrap();
        fs::write(home.join(".claude.json"), r#"{"theme":"dark","mcpServers":{"keep":{"command":"x","args":[]}}}"#).unwrap();
        fs::write(home.join(".codex/config.toml"), "model = \"gpt-5\"\n\n[mcp_servers.other]\ncommand = \"other\"\n").unwrap();

        let opts = SetupOptions {
            agents: vec![],
            auto_detect: true,
            scope: Scope::Global,
            install_skills: true,
            configure_mcp: true,
            custom_skills_dir: None,
            mcp_command: McpCommandMode::Auto,
            mcp_profile_full: false,
            dry_run: true,
        };
        let dry = run_setup_with_roots(&home, &cwd, Some(Path::new("/Users/me/.cache/uv/archive-v0/xyz/artpop-rust")), &opts).unwrap();
        assert_eq!(dry["harnesses"].as_array().unwrap().len(), 3);
        // Dry run must not create ~/.agents/skills.
        assert!(!home.join(".agents/skills").exists());
        assert_eq!(dry["mcp"][0]["command"], "uvx");

        // Real run + idempotent second run (preserves absolute path so GUI MCP clients work without ~/.local/bin on PATH).
        let opts_real = SetupOptions { dry_run: false, ..opts };
        let res1 = run_setup_with_roots(&home, &cwd, Some(Path::new("/Users/me/.local/bin/artpop-rust")), &opts_real).unwrap();
        assert_eq!(res1["mcp"][0]["command"], "/Users/me/.local/bin/artpop-rust");
        assert!(home.join(".agents/skills/observatory-roman-wfi/scripts/fetch_roman_kit.py").is_file());
        assert!(home.join(".cursor/skills/artpop-operator").exists());
        assert!(home.join(".claude/skills/astro-rgb-rendering").exists());
        assert!(home.join(".codex/skills/astro-scene-modeling").exists());

        // Verify existing configs preserved cleanly.
        let cursor_cfg: Value = serde_json::from_str(&fs::read_to_string(home.join(".cursor/mcp.json")).unwrap()).unwrap();
        assert!(cursor_cfg["mcpServers"]["other"].is_object());
        assert_eq!(cursor_cfg["mcpServers"]["artpop-rust"]["command"], "/Users/me/.local/bin/artpop-rust");
        let claude_cfg: Value = serde_json::from_str(&fs::read_to_string(home.join(".claude.json")).unwrap()).unwrap();
        assert_eq!(claude_cfg["theme"], "dark");
        assert!(claude_cfg["mcpServers"]["keep"].is_object());
        assert_eq!(claude_cfg["mcpServers"]["artpop-rust"]["command"], "/Users/me/.local/bin/artpop-rust");
        let codex_cfg = fs::read_to_string(home.join(".codex/config.toml")).unwrap();
        assert!(codex_cfg.contains("model = \"gpt-5\""));
        assert!(codex_cfg.contains("[mcp_servers.other]"));
        assert!(codex_cfg.contains("[mcp_servers.artpop-rust]"));

        // Verify custom UV_CACHE_DIR (`.../uv-cache/archive-v0/...`) resolves to `uvx`,
        // while unrelated paths like `~/archive-viewer/bin/artpop-rust` stay binary paths.
        let (uvx_cmd, _) = resolve_mcp_command(
            McpCommandMode::Auto,
            Some(Path::new("/tmp/custom-uv-cache/archive-v0/EbSeVx5ga/bin/artpop-rust")),
            false,
        );
        assert_eq!(uvx_cmd, "uvx");
        let (non_uvx, _) = resolve_mcp_command(
            McpCommandMode::Auto,
            Some(Path::new("/Users/me/archive-viewer/bin/artpop-rust")),
            false,
        );
        assert_eq!(non_uvx, "/Users/me/archive-viewer/bin/artpop-rust");

        // Second run reports `unchanged` for both skills and MCP configs without duplicating TOML blocks.
        let res2 = run_setup_with_roots(&home, &cwd, Some(Path::new("/Users/me/.local/bin/artpop-rust")), &opts_real).unwrap();
        assert!(res2["skills"].as_array().unwrap().iter().all(|s| s["action"] == "unchanged"), "{}", res2["skills"]);
        assert!(res2["mcp"].as_array().unwrap().iter().all(|m| m["action"] == "unchanged"), "{}", res2["mcp"]);
        let codex_cfg2 = fs::read_to_string(home.join(".codex/config.toml")).unwrap();
        assert_eq!(codex_cfg2.matches("[mcp_servers.artpop-rust]").count(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }
}
