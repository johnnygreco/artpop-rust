//! Read-only agent instructions, embedded from the same files as the standalone skills.
use super::{AgentAction, Format, Global, discovery_output, launcher_args};
use std::path::Path;

const UVX_PACKAGE: &str = concat!("artpop-rust@", env!("CARGO_PKG_VERSION"));
const SIMULATION: &str = include_str!("../../../skills/simulate-astro-object/SKILL.md");
const SKILLS: &[&str] = &[
    SIMULATION,
    include_str!("../../../skills/artpop-operator/SKILL.md"),
    include_str!("../../../skills/observatory-roman-wfi/SKILL.md"),
    include_str!("../../../skills/astro-scene-modeling/SKILL.md"),
    include_str!("../../../skills/astro-rgb-rendering/SKILL.md"),
    include_str!("../../../skills/astro-dust-extinction/SKILL.md"),
    include_str!("../../../skills/astro-star-forming-regions/SKILL.md"),
];

fn metadata<'a>(skill: &'a str, prefix: &str) -> &'a str {
    skill.lines().find_map(|l| l.strip_prefix(prefix)).expect("bundled skill frontmatter")
}

pub fn print(g: &Global, action: AgentAction) -> i32 {
    let json = matches!(g.format, Some(Format::Json));
    match action {
        AgentAction::Skills { name: Some(name) } => {
            let Some(skill) = SKILLS.iter().find(|s| metadata(s, "name: ") == name) else {
                eprintln!("Unknown skill '{name}'. Run `artpop-rust agent skills`.");
                return 2;
            };
            discovery_output(|out| write!(out, "{skill}"))
        }
        AgentAction::Skills { name: None } => discovery_output(|out| {
            let entries = SKILLS.iter().map(|s| (metadata(s, "name: "), metadata(s, "description: ")));
            if json {
                let skills: Vec<_> = entries.map(|(name, description)| serde_json::json!({ "name": name, "description": description })).collect();
                writeln!(out, "{}", serde_json::json!({"skills":skills}))
            } else {
                for (name, description) in entries {
                    writeln!(out, "{name}  {description}")?;
                }
                Ok(())
            }
        }),
        AgentAction::Simulate { description } => {
            if description.trim().is_empty() {
                eprintln!("Supply a simulation description.");
                return 2;
            }
            let (exe, mut args) = launcher(std::env::current_exe().ok().as_deref());
            args.extend(launcher_args(g));
            let cmd = std::iter::once(exe).chain(args).map(|arg| shell_quote_arg(&arg)).collect::<Vec<_>>().join(" ");
            // Substitute only the launcher in the skill, never interpret the description.
            let instructions = SIMULATION.replace("`artpop-rust ", &format!("`{cmd} "));
            discovery_output(|out| {
                if json {
                    writeln!(out, "{}", serde_json::json!({"request":description,"instructions":instructions}))
                } else {
                    writeln!(out, "Simulation request: {description}\n\n{instructions}")
                }
            })
        }
    }
}

pub fn launcher(exe: Option<&Path>) -> (String, Vec<String>) {
    if let Some(exe) = exe {
        if is_uvx_ephemeral_cache(&exe.to_string_lossy()) {
            return ("uvx".into(), vec![UVX_PACKAGE.into()]);
        }
        return (exe.display().to_string(), vec![]);
    }
    ("artpop-rust".into(), vec![])
}

pub fn is_uvx_ephemeral_cache(s: &str) -> bool {
    // Match uvx ephemeral cache directories (`.../archive-v0/...`, `.../environments-v2/...`,
    // `.../cache/uv/...`, `.../Caches/uv/...`, `...\uv\cache\...`, `.../uv-cache/...`)
    // without false-matching unrelated directories like `~/archive-viewer/bin/`.
    let bytes = s.as_bytes();
    for needle in [b"/archive-v".as_slice(), b"\\archive-v".as_slice(), b"/environments-v".as_slice(), b"\\environments-v".as_slice()] {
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

pub fn shell_quote_arg(s: &str) -> String {
    let is_safe = |c: char| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | ':') || (cfg!(windows) && matches!(c, '\\' | '~'));
    if !s.is_empty() && s.chars().all(is_safe) {
        s.to_string()
    } else if cfg!(windows) {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}
