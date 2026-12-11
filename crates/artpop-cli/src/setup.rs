//! Embedded Agent Skills and one-command harness setup (`artpop-rust init`, `artpop-rust setup`, `artpop-rust skills`).
//!
//! Auto-detects active and installed AI coding harnesses (Cursor, Claude Code, Codex,
//! OpenCode, Windsurf, Gemini CLI, plus universal `.agents/skills`), installs version-locked
//! skills from the binary itself, and optionally registers the `artpop-rust` MCP server
//! idempotently without clobbering existing client configuration.

use serde_json::{Map, Value, json};
use std::fs;
use std::path::{Path, PathBuf};

pub struct EmbeddedFile {
    pub rel_path: &'static str,
    pub contents: &'static str,
    #[cfg_attr(not(unix), allow(dead_code))]
    pub executable: bool,
}

pub struct EmbeddedSkill {
    pub name: &'static str,
    pub description: &'static str,
    pub files: &'static [EmbeddedFile],
}

pub const ENTRY_SKILL_NAME: &str = "simulate-astro-object";

pub const BUNDLED_SKILLS: &[EmbeddedSkill] = &[
    EmbeddedSkill {
        name: "simulate-astro-object",
        description: "End-to-end playbook to simulate any astronomical object (cluster, galaxy, starfield) and render a shareable PNG (optional FITS).",
        files: &[EmbeddedFile {
            rel_path: "SKILL.md",
            contents: include_str!("../../../skills/simulate-astro-object/SKILL.md"),
            executable: false,
        }],
    },
    EmbeddedSkill {
        name: "artpop-operator",
        description: "Drive artpop-rust cleanly over CLI or MCP (simulate.run, batch, calibration, artifact reuse).",
        files: &[EmbeddedFile {
            rel_path: "SKILL.md",
            contents: include_str!("../../../skills/artpop-operator/SKILL.md"),
            executable: false,
        }],
    },
    EmbeddedSkill {
        name: "observatory-roman-wfi",
        description: "Simulate Nancy Grace Roman Space Telescope WFI observations with NASA PSFs, effective areas, and MIST Roman/WFIRST grids.",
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
        description: "Render presentation-grade multi-band astronomical RGB composites in artpop-rust (auto-stretch, OKLab, Malin HDR, PSF-matched chroma).",
        files: &[EmbeddedFile {
            rel_path: "SKILL.md",
            contents: include_str!("../../../skills/astro-rgb-rendering/SKILL.md"),
            executable: false,
        }],
    },
];

pub fn find_bundled_skill(name: &str) -> Option<&'static EmbeddedSkill> {
    BUNDLED_SKILLS.iter().find(|s| s.name.eq_ignore_ascii_case(name))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Harness {
    Cursor,
    Claude,
    Codex,
    OpenCode,
    Windsurf,
    Gemini,
}

impl Harness {
    pub fn name(self) -> &'static str {
        match self {
            Harness::Cursor => "cursor",
            Harness::Claude => "claude",
            Harness::Codex => "codex",
            Harness::OpenCode => "opencode",
            Harness::Windsurf => "windsurf",
            Harness::Gemini => "gemini",
        }
    }

    pub fn skills_rel_dir(self) -> &'static str {
        match self {
            Harness::Cursor => ".cursor/skills",
            Harness::Claude => ".claude/skills",
            Harness::Codex => ".codex/skills",
            Harness::OpenCode => ".opencode/skills",
            Harness::Windsurf => ".windsurf/skills",
            Harness::Gemini => ".gemini/skills",
        }
    }

    pub fn supports_mcp_setup(self) -> bool {
        matches!(self, Harness::Cursor | Harness::Claude | Harness::Codex)
    }

    pub fn all() -> [Harness; 6] {
        [
            Harness::Cursor,
            Harness::Claude,
            Harness::Codex,
            Harness::OpenCode,
            Harness::Windsurf,
            Harness::Gemini,
        ]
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
    pub copy_skills: bool,
    pub dry_run: bool,
}

fn push_unique(list: &mut Vec<Harness>, h: Harness) {
    if !list.contains(&h) {
        list.push(h);
    }
}

/// Detect whichever AI coding harness(es) are actively executing right now via runtime env vars.
pub fn detect_active_env_harnesses_with<F>(has_env: F) -> Vec<Harness>
where
    F: Fn(&str) -> bool,
{
    let mut found = Vec::new();
    if has_env("CURSOR_AGENT") || has_env("CURSOR_TRACE_ID") || has_env("CURSOR_SESSION_ID") || has_env("CURSOR_CLI") {
        push_unique(&mut found, Harness::Cursor);
    }
    if has_env("CLAUDECODE") || has_env("CLAUDE_CODE") || has_env("CLAUDE_CODE_ENTRYPOINT") || has_env("CLAUDE_PROJECT_DIR") {
        push_unique(&mut found, Harness::Claude);
    }
    if has_env("CODEX_SANDBOX") || has_env("CODEX_CI") || has_env("CODEX_THREAD_ID") || has_env("CODEX_HOME") {
        push_unique(&mut found, Harness::Codex);
    }
    if has_env("OPENCODE") || has_env("OPENCODE_SESSION") {
        push_unique(&mut found, Harness::OpenCode);
    }
    if has_env("WINDSURF_SESSION") || has_env("CODEIUM_EDITOR") {
        push_unique(&mut found, Harness::Windsurf);
    }
    if has_env("GEMINI_CLI") {
        push_unique(&mut found, Harness::Gemini);
    }
    found
}

fn detect_dirs_in(root: &Path, is_home: bool) -> Vec<Harness> {
    let mut found = Vec::new();
    if root.join(".cursor").is_dir() {
        push_unique(&mut found, Harness::Cursor);
    }
    if root.join(".claude").is_dir() || (is_home && root.join(".claude.json").is_file()) || (!is_home && root.join(".mcp.json").is_file()) {
        push_unique(&mut found, Harness::Claude);
    }
    if root.join(".codex").is_dir() {
        push_unique(&mut found, Harness::Codex);
    }
    if root.join(".opencode").is_dir() || (is_home && root.join(".config").join("opencode").is_dir()) {
        push_unique(&mut found, Harness::OpenCode);
    }
    if root.join(".windsurf").is_dir() || (is_home && root.join(".codeium").join("windsurf").is_dir()) {
        push_unique(&mut found, Harness::Windsurf);
    }
    if root.join(".gemini").is_dir() {
        push_unique(&mut found, Harness::Gemini);
    }
    found
}

/// Detect which agent harnesses are present on the machine or in the target project.
/// In `Scope::Project`, inspects project markers AND active runtime agent env vars,
/// falling back to `$HOME`-installed harnesses so fresh project directories still link cleanly.
pub fn detect_harnesses_with_env<F>(home: &Path, cwd: &Path, scope: Scope, has_env: F) -> (Vec<Harness>, &'static str)
where
    F: Fn(&str) -> bool,
{
    let active = detect_active_env_harnesses_with(has_env);
    match scope {
        Scope::Global => {
            let mut found = detect_dirs_in(home, true);
            for h in active {
                push_unique(&mut found, h);
            }
            (found, "home_and_active_env")
        }
        Scope::Project => {
            let mut found = detect_dirs_in(cwd, false);
            let had_project_markers = !found.is_empty();
            let had_active = !active.is_empty();
            for h in active {
                push_unique(&mut found, h);
            }
            if !found.is_empty() {
                let src = match (had_project_markers, had_active) {
                    (true, true) => "project_and_active_env",
                    (true, false) => "project_markers",
                    (false, true) => "active_env",
                    (false, false) => unreachable!(),
                };
                return (found, src);
            }
            let home_found = detect_dirs_in(home, true);
            let src = if home_found.is_empty() { "none" } else { "home_fallback" };
            (home_found, src)
        }
    }
}

pub fn is_uvx_ephemeral_cache(s: &str) -> bool {
    // Match uvx ephemeral cache directories (`.../archive-v0/...`, `.../environments-v2/...`,
    // `.../cache/uv/...`, `.../Caches/uv/...`, `...\uv\cache\...`, `.../uv-cache/...`)
    // without false-matching unrelated directories like `~/archive-viewer/bin/`.
    let bytes = s.as_bytes();
    for needle in [
        b"/archive-v".as_slice(),
        b"\\archive-v".as_slice(),
        b"/environments-v".as_slice(),
        b"\\environments-v".as_slice(),
    ] {
        let needle_str = std::str::from_utf8(needle).unwrap();
        let mut start = 0;
        while let Some(pos) = s[start..].find(needle_str) {
            let after = start + pos + needle.len();
            if bytes.get(after).is_some_and(u8::is_ascii_digit) {
                return true;
            }
            start = after;
        }
    }
    s.contains("/cache/uv/")
        || s.contains("\\cache\\uv\\")
        || s.contains("/Caches/uv/")
        || s.contains("\\uv\\cache\\")
        || s.contains("/uv-cache/")
        || s.contains("\\uv-cache\\")
}

fn shell_quote_cli_path(p: &Path) -> String {
    let s = p.to_string_lossy();
    let is_safe = |c: char| {
        c.is_ascii_alphanumeric()
            || matches!(c, '/' | '.' | '-' | '_' | ':')
            || (cfg!(windows) && matches!(c, '\\' | '~'))
    };
    if !s.is_empty() && s.chars().all(is_safe) {
        s.into_owned()
    } else if cfg!(windows) {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn find_on_path(bin_name: &str, path_var: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    let path_var = path_var?;
    let candidates: Vec<String> = if cfg!(windows) {
        vec![format!("{bin_name}.exe"), bin_name.to_string()]
    } else {
        vec![bin_name.to_string()]
    };
    for dir in std::env::split_paths(path_var) {
        for name in &candidates {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Resolve the CLI invocation prefix (`uvx artpop-rust`, `artpop-rust`, or an explicit
/// binary path) along with whether the current process was launched from an ephemeral `uvx` cache.
pub fn resolve_cli_command(current_exe: Option<&Path>) -> (String, bool) {
    let path_var = std::env::var_os("PATH");
    resolve_cli_command_with_path(current_exe, path_var.as_deref())
}

pub fn resolve_cli_command_with_path(current_exe: Option<&Path>, path_var: Option<&std::ffi::OsStr>) -> (String, bool) {
    if let Some(exe) = current_exe
        && is_uvx_ephemeral_cache(&exe.to_string_lossy())
    {
        return ("uvx artpop-rust".to_string(), true);
    }
    if let Some(path_bin) = find_on_path("artpop-rust", path_var) {
        match current_exe {
            None => return ("artpop-rust".to_string(), false),
            Some(exe) => {
                let same = exe == path_bin
                    || fs::canonicalize(exe)
                        .ok()
                        .zip(fs::canonicalize(&path_bin).ok())
                        .is_some_and(|(a, b)| a == b);
                if same {
                    return ("artpop-rust".to_string(), false);
                }
            }
        }
    }
    match current_exe {
        Some(exe) => (shell_quote_cli_path(exe), false),
        None => ("artpop-rust".to_string(), false),
    }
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

fn symlink_matches(expected_target: &Path, canonical_skill_dir: &Path, link_path: &Path) -> bool {
    #[cfg(unix)]
    {
        fs::read_link(link_path).is_ok_and(|target| target == expected_target || target == canonical_skill_dir)
    }
    #[cfg(not(unix))]
    {
        let _ = (expected_target, canonical_skill_dir, link_path);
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

fn link_or_copy_skill(symlink_target: &Path, link_path: &Path, skill: &EmbeddedSkill, copy_only: bool) -> Result<&'static str, String> {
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
    if !copy_only {
        #[cfg(unix)]
        {
            if std::os::unix::fs::symlink(symlink_target, link_path).is_ok() {
                return Ok("symlinked");
            }
        }
    }
    let _ = symlink_target;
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
    run_setup_with_roots_and_env(home, cwd, current_exe, opts, |k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
}

pub fn run_setup_with_roots_and_env<F>(home: &Path, cwd: &Path, current_exe: Option<&Path>, opts: &SetupOptions, has_env: F) -> Result<Value, String>
where
    F: Fn(&str) -> bool,
{
    let base = match opts.scope {
        Scope::Global => home,
        Scope::Project => cwd,
    };
    let (harnesses, detection_source) = if opts.auto_detect {
        detect_harnesses_with_env(home, cwd, opts.scope, has_env)
    } else {
        (opts.agents.clone(), "explicit")
    };

    let uses_default_canonical = opts.custom_skills_dir.is_none();
    let canonical_skills_dir = opts
        .custom_skills_dir
        .clone()
        .unwrap_or_else(|| base.join(".agents").join("skills"));

    let mut skill_actions = Vec::new();
    let mut skill_paths = Map::new();
    if opts.install_skills {
        for skill in BUNDLED_SKILLS {
            let dest = canonical_skills_dir.join(skill.name);
            skill_paths.insert(skill.name.into(), json!(dest.join("SKILL.md")));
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
                let h_dir = base.join(h.skills_rel_dir());
                if h_dir == canonical_skills_dir {
                    continue;
                }
                let link_path = h_dir.join(skill.name);
                // Project-scoped skills use portable relative symlinks (`../../.agents/skills/<name>`)
                // when canonical dir is the default `<base>/.agents/skills`.
                let symlink_target = if opts.scope == Scope::Project && uses_default_canonical {
                    PathBuf::from("../..").join(".agents").join("skills").join(skill.name)
                } else {
                    dest.clone()
                };
                let act = if opts.copy_skills || cfg!(not(unix)) {
                    if skill_dir_matches(&link_path, skill) {
                        "unchanged"
                    } else if opts.dry_run {
                        "would_copy"
                    } else {
                        link_or_copy_skill(&symlink_target, &link_path, skill, true)?
                    }
                } else if symlink_matches(&symlink_target, &dest, &link_path) {
                    "unchanged"
                } else if opts.dry_run {
                    "would_link"
                } else {
                    link_or_copy_skill(&symlink_target, &link_path, skill, false)?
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
    let mut mcp_modified = false;
    if opts.configure_mcp {
        for &h in &harnesses {
            if !h.supports_mcp_setup() {
                continue;
            }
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
                Harness::OpenCode | Harness::Windsurf | Harness::Gemini => unreachable!(),
            };
            if status != "unchanged" {
                mcp_modified = true;
            }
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

    let entry_skill_path = canonical_skills_dir.join(ENTRY_SKILL_NAME).join("SKILL.md");
    let cli_prefix = if current_exe.is_some_and(|p| is_uvx_ephemeral_cache(&p.to_string_lossy())) {
        "uvx artpop-rust"
    } else {
        "artpop-rust"
    };
    let mut next_steps = Vec::new();
    next_steps.push(format!(
        "Ready immediately via CLI (no client restart needed): read {} or run `{cli_prefix} skill {}`.",
        entry_skill_path.display(),
        ENTRY_SKILL_NAME
    ));
    if mcp_modified {
        next_steps.push("For MCP tools in future sessions, restart or reload your AI client (CLI works right away).".into());
    }
    next_steps.push(format!("MIST v2.5 optical grid (cached once): {cli_prefix} data fetch --set photometric_system=LSST --set rotation=0.4 --set 'alpha_enhancements=[0.0,0.4]'"));
    next_steps.push(format!("One-shot RGB PNG (no FITS clutter): pass `outputs.rgb` in `simulate.run` or run `{cli_prefix} rgb out.png ...`"));

    Ok(json!({
        "dry_run": opts.dry_run,
        "scope": match opts.scope { Scope::Global => "global", Scope::Project => "project" },
        "target_dir": base,
        "harnesses": harnesses.iter().map(|h| h.name()).collect::<Vec<_>>(),
        "detection_source": detection_source,
        "canonical_skills_dir": canonical_skills_dir,
        "entry_skill": entry_skill_path,
        "skill_paths": skill_paths,
        "skills": skill_actions,
        "mcp": mcp_actions,
        "next_steps": next_steps,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_skills_have_valid_frontmatter() {
        assert_eq!(BUNDLED_SKILLS.len(), 5);
        assert!(find_bundled_skill(ENTRY_SKILL_NAME).is_some());
        for s in BUNDLED_SKILLS {
            let md = s.files.iter().find(|f| f.rel_path == "SKILL.md").expect("SKILL.md");
            assert!(md.contents.lines().next() == Some("---"), "{} missing YAML frontmatter", s.name);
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
            copy_skills: false,
            dry_run: true,
        };
        let dry = run_setup_with_roots_and_env(&home, &cwd, Some(Path::new("/Users/me/.cache/uv/archive-v0/xyz/artpop-rust")), &opts, |_| false).unwrap();
        assert_eq!(dry["harnesses"].as_array().unwrap().len(), 3);
        // Dry run must not create ~/.agents/skills.
        assert!(!home.join(".agents/skills").exists());
        assert_eq!(dry["mcp"][0]["command"], "uvx");

        // Real run + idempotent second run (preserves absolute path so GUI MCP clients work without ~/.local/bin on PATH).
        let opts_real = SetupOptions { dry_run: false, ..opts };
        let res1 = run_setup_with_roots_and_env(&home, &cwd, Some(Path::new("/Users/me/.local/bin/artpop-rust")), &opts_real, |_| false).unwrap();
        assert_eq!(res1["mcp"][0]["command"], "/Users/me/.local/bin/artpop-rust");
        assert!(home.join(".agents/skills/simulate-astro-object/SKILL.md").is_file());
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
        let res2 = run_setup_with_roots_and_env(&home, &cwd, Some(Path::new("/Users/me/.local/bin/artpop-rust")), &opts_real, |_| false).unwrap();
        assert!(res2["skills"].as_array().unwrap().iter().all(|s| s["action"] == "unchanged"), "{}", res2["skills"]);
        assert!(res2["mcp"].as_array().unwrap().iter().all(|m| m["action"] == "unchanged"), "{}", res2["mcp"]);
        let codex_cfg2 = fs::read_to_string(home.join(".codex/config.toml")).unwrap();
        assert_eq!(codex_cfg2.matches("[mcp_servers.artpop-rust]").count(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn project_scope_detects_active_agent_and_home_fallback_with_relative_symlinks() {
        let tmp = std::env::temp_dir().join(format!("artpop-project-setup-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let home = tmp.join("home");
        let fresh_proj = tmp.join("artpop-rust-simulation");
        fs::create_dir_all(home.join(".cursor")).unwrap();
        fs::create_dir_all(&fresh_proj).unwrap();

        // 1. Fresh directory with active CLAUDECODE env var -> detects Claude directly.
        let opts = SetupOptions {
            agents: vec![],
            auto_detect: true,
            scope: Scope::Project,
            install_skills: true,
            configure_mcp: false,
            custom_skills_dir: None,
            mcp_command: McpCommandMode::Auto,
            mcp_profile_full: false,
            copy_skills: false,
            dry_run: false,
        };
        let res = run_setup_with_roots_and_env(&home, &fresh_proj, None, &opts, |k| k == "CLAUDECODE").unwrap();
        assert_eq!(res["scope"], "project");
        assert_eq!(res["detection_source"], "active_env");
        assert_eq!(res["harnesses"], json!(["claude"]));
        assert!(fresh_proj.join(".agents/skills/simulate-astro-object/SKILL.md").is_file());
        let link = fresh_proj.join(".claude/skills/simulate-astro-object");
        assert!(link.join("SKILL.md").is_file());
        #[cfg(unix)]
        assert_eq!(
            fs::read_link(&link).unwrap(),
            PathBuf::from("../../.agents/skills/simulate-astro-object"),
            "project symlinks should be portable relative paths"
        );
        // Re-running is idempotent.
        let res2 = run_setup_with_roots_and_env(&home, &fresh_proj, None, &opts, |k| k == "CLAUDECODE").unwrap();
        assert!(res2["skills"].as_array().unwrap().iter().all(|s| s["action"] == "unchanged"), "{}", res2["skills"]);

        // 2. Fresh directory with NO active env vars -> falls back to $HOME harnesses (~/.cursor).
        let fresh_proj2 = tmp.join("fresh-no-env");
        fs::create_dir_all(&fresh_proj2).unwrap();
        let res3 = run_setup_with_roots_and_env(&home, &fresh_proj2, None, &opts, |_| false).unwrap();
        assert_eq!(res3["detection_source"], "home_fallback");
        assert_eq!(res3["harnesses"], json!(["cursor"]));
        assert!(fresh_proj2.join(".cursor/skills/simulate-astro-object/SKILL.md").is_file());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resolve_cli_command_handles_uvx_path_and_local_binary() {
        let tmp = std::env::temp_dir().join(format!("artpop-cli-cmd-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let bin_dir = tmp.join("bin");
        let tool_dir = tmp.join("tool");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&tool_dir).unwrap();

        // 1. uvx cache paths across Linux, macOS, and Windows resolve to `uvx artpop-rust`.
        for p in [
            "/home/me/.cache/uv/archive-v0/abc123/bin/artpop-rust",
            "/Users/me/Library/Caches/uv/archive-v0/abc123/bin/artpop-rust",
            "/tmp/custom/environments-v2/xyz/bin/artpop-rust",
            r"C:\Users\me\AppData\Local\uv\cache\archive-v0\abc123\Scripts\artpop-rust.exe",
        ] {
            let (cmd, is_uvx) = resolve_cli_command_with_path(Some(Path::new(p)), None);
            assert_eq!((cmd.as_str(), is_uvx), ("uvx artpop-rust", true), "path: {p}");
        }

        // 2. Installed binary matching PATH entry resolves cleanly to `artpop-rust`.
        let bin_name = if cfg!(windows) { "artpop-rust.exe" } else { "artpop-rust" };
        let path_bin = bin_dir.join(bin_name);
        fs::write(&path_bin, b"stub").unwrap();
        let path_env = std::env::join_paths([&bin_dir]).unwrap();
        let (cmd, is_uvx) = resolve_cli_command_with_path(Some(&path_bin), Some(&path_env));
        assert_eq!((cmd.as_str(), is_uvx), ("artpop-rust", false));

        // 3. Local dev binary different from PATH resolves to its explicit path.
        let dev_bin = tool_dir.join(bin_name);
        fs::write(&dev_bin, b"dev").unwrap();
        let (cmd, is_uvx) = resolve_cli_command_with_path(Some(&dev_bin), Some(&path_env));
        assert_eq!(cmd, dev_bin.to_string_lossy());
        assert!(!is_uvx);

        // 4. Path containing spaces is safely quoted.
        let spaced = tmp.join("my dir").join(bin_name);
        let (cmd, is_uvx) = resolve_cli_command_with_path(Some(&spaced), None);
        assert!(!is_uvx);
        assert!(cmd.starts_with('\'') || cmd.starts_with('"'), "{cmd}");

        let _ = fs::remove_dir_all(&tmp);
    }
}
