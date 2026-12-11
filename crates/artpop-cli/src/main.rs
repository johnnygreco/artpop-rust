//! `artpop-rust`: CLI adapter over the shared operation registry.
//!
//! stdout carries exactly one JSON result envelope per operation (or streaming
//! JSONL in `batch` mode); diagnostics go to stderr. Exit codes follow the
//! contract: 0 ok, 2 validation, 3 missing data, 4 resource limit, 5 I/O/network,
//! 6 numerical, 7 job conflict, 130 cancelled, 1 internal.

mod generate;
mod setup;

use artpop_service::config::{FilePolicy, ServiceConfig};
use artpop_service::{Envelope, Service, registry};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::{Value, json};
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "artpop-rust",
    version,
    about = "High-performance artificial stellar populations and mock astronomical images (Rust port of ArtPop 0.1.2)",
    long_about = None,
    after_help = "\
Quick start:
  uvx artpop-rust generate 'an ancient globular cluster observed with the Roman Space Telescope'
  artpop-rust skill simulate-astro-object               Print the end-to-end simulation skill directly in this session
  artpop-rust init ./artpop-rust-simulation             Create a project workspace with bundled Agent Skills (zero restart needed)
  artpop-rust setup                                     Auto-detect AI harnesses, install skills, and register MCP
  artpop-rust rgb out.png F062=a.fits F106=b.fits F184=c.fits --preset cluster
  artpop-rust operations [DOMAIN]                       List all 69 operations (or filter by domain)
  artpop-rust <domain> --help                           List operations in a domain (e.g. `population --help`)
  artpop-rust <domain> <action> --help                  Show fields, defaults, and example for any operation
  artpop-rust example <operation>                       Print a ready-to-run JSON request for any operation
  artpop-rust population build --input pop.json --seed 42 --format text
  artpop-rust batch --input -                           Stream JSONL requests over one warm cached process
  artpop-rust clean                                     Prune cached artifacts from the artifact store
  artpop-rust mcp serve                                 Start the MCP stdio server for AI agents
  artpop-rust mcp config                                Print a ready-to-paste MCP client configuration"
)]
struct Cli {
    #[command(flatten)]
    global: Global,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Clone)]
struct Global {
    /// Artifact store root (alias: --output-dir). Default: $ARTPOP_ARTIFACT_DIR or ~/.artpop-rust/artifacts.
    #[arg(long, global = true, alias = "output-dir", value_name = "DIR")]
    artifact_dir: Option<PathBuf>,
    /// Model data directory (MIST manifests). Default: $ARTPOP_DATA_DIR or ~/.artpop-rust/data.
    #[arg(long, global = true, value_name = "DIR")]
    data_dir: Option<PathBuf>,
    /// Output format for results (default: json for operations; text at terminal for setup/operations/skills).
    #[arg(long, global = true, value_enum)]
    format: Option<Format>,
    /// Pretty-print JSON (default when stdout is a terminal).
    #[arg(long, global = true)]
    pretty: bool,
    /// Disable network access (data.fetch fails with NETWORK_ERROR).
    #[arg(long, global = true)]
    offline: bool,
    /// Print only this JSON pointer (strings unquoted), e.g. `--get /result/population_artifact_id`
    /// for operations or `/workspace/target` for `generate`/`setup`; exit code reflects status.
    #[arg(long, global = true, value_name = "POINTER")]
    get: Option<String>,
    /// In-process artifact cache budget in MiB for `batch`, `simulate.run`, and `mcp serve` (0 disables).
    #[arg(long, global = true, value_name = "MIB", default_value_t = 256)]
    cache_mb: usize,
    /// Keep artifacts in memory only (no disk persistence until `artifact.export`; ideal for `batch` and `mcp serve`).
    #[arg(long, global = true)]
    ephemeral: bool,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Format {
    Json,
    Text,
}

#[derive(Subcommand)]
enum Command {
    /// Run any registered operation: `invoke population.build --input req.json`.
    Invoke(InvokeArgs),
    /// Stream newline-delimited {"operation", "request"} objects over one warm process; one envelope per line.
    Batch {
        /// Path to JSONL file, or `-` for interactive streaming stdin.
        #[arg(long, value_name = "PATH|-")]
        input: String,
        /// Keep going after a failed request (default: stop).
        #[arg(long)]
        continue_on_error: bool,
        /// Number of concurrent worker threads sharing one in-memory artifact cache (default: 1 serial streaming; 0 = CPU count).
        #[arg(long, short = 'j', default_value_t = 1, value_name = "N")]
        jobs: usize,
    },
    /// List operations (optionally filtered to one domain, e.g. `operations population`).
    Operations {
        /// Optional domain filter (e.g. `population`, `source`, `image`, `observe`).
        domain: Option<String>,
    },
    /// Print a ready-to-run JSON request example for an operation (pipeable into `invoke --input -`).
    Example {
        /// Operation ID (e.g. `simulate.run`) or MCP tool name.
        operation: String,
    },
    /// Print a self-contained one-shot simulation brief for a coding agent (`uvx artpop-rust generate '<object>'`).
    Generate(GenerateArgs),
    /// Create/initialize a project simulation workspace with bundled Agent Skills (default: project scope, zero restart).
    Init(InitArgs),
    /// Auto-detect AI harnesses, install bundled skills, and configure MCP in one command.
    Setup(SetupArgs),
    /// Print one bundled Agent Skill's `SKILL.md` directly (`artpop-rust skill simulate-astro-object`).
    Skill {
        /// Skill name (`simulate-astro-object`, `artpop-operator`, `observatory-roman-wfi`, `astro-scene-modeling`, `astro-rgb-rendering`).
        name: String,
    },
    /// List, inspect, or install bundled Agent Skills embedded in this binary.
    Skills {
        #[command(subcommand)]
        action: SkillsAction,
    },
    /// Directly render a presentation-grade RGB PNG from 2+ aligned FITS files or artifact IDs (`artpop-rust rgb out.png F062=a.fits ...`).
    Rgb(RgbCliArgs),
    /// Prune cached artifacts from the artifact store (`~/.artpop-rust/artifacts` or `--artifact-dir`).
    Clean {
        /// Preview what would be removed without deleting files.
        #[arg(long)]
        dry_run: bool,
        /// Only remove artifacts older than this duration (e.g. `30m`, `24h`, `7d`, `2w`).
        #[arg(long, value_name = "DURATION")]
        older_than: Option<String>,
        /// Always keep the N most recently modified object artifacts (sorted by modification time).
        #[arg(long, value_name = "N")]
        keep_last: Option<usize>,
        /// Only prune artifacts of this kind (e.g. `observation`, `source`, `preview`, `staging`).
        #[arg(long, value_name = "KIND")]
        kind: Option<String>,
    },
    /// Model Context Protocol server and client config helper.
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },
    /// Background job worker (started by job.submit).
    Worker {
        #[command(subcommand)]
        action: WorkerAction,
    },
    /// Domain commands: `artpop-rust <domain> <action> [--input FILE] [--set key=value]...`
    #[command(external_subcommand)]
    Domain(Vec<String>),
}

#[derive(Args)]
struct InvokeArgs {
    /// Operation ID (e.g. `imf.sample`) or MCP tool name.
    operation: String,
    #[command(flatten)]
    request: RequestArgs,
}

#[derive(Args, Default)]
struct RequestArgs {
    /// Request JSON file, or `-` for stdin.
    #[arg(long, value_name = "PATH|-")]
    input: Option<String>,
    /// Set request fields absent from --input: `--set count=1000 --set imf.kind=kroupa`.
    #[arg(long = "set", value_name = "KEY=JSON")]
    set: Vec<String>,
    /// Explicitly override request fields (even if present in --input): `--override outputs.overwrite=true`.
    #[arg(long = "override", value_name = "KEY=JSON")]
    overrides: Vec<String>,
    /// Execution seed (16 hex digits, `0x`-prefixed hex, or non-negative integer like `42`).
    #[arg(long)]
    seed: Option<String>,
    /// Generate a fresh random 64-bit seed (recorded verbatim in resolved_request and provenance).
    #[arg(long)]
    random_seed: bool,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum McpProfileArg {
    Core,
    Full,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum McpConfigStyle {
    /// Standard JSON snippet (`{"mcpServers": ...}`).
    Json,
    /// TOML block (`[mcp_servers.artpop]`).
    Toml,
    /// Plain shell command line.
    Command,
}

#[derive(Subcommand)]
enum McpAction {
    /// Serve over stdio (stdout is reserved for protocol messages).
    Serve {
        #[arg(long, default_value = "stdio")]
        transport: String,
        /// Tool surface advertised by `tools/list`: `core` (curated 23-tool subset, default) or `full` (all 69).
        #[arg(long, value_enum, default_value_t = McpProfileArg::Core)]
        profile: McpProfileArg,
        /// Extra directories requests may read or write (defaults to cwd if safe; artifact & data dirs are always allowed).
        #[arg(long = "allow-path", value_name = "DIR")]
        allow_path: Vec<PathBuf>,
        /// Allow any local path (trusted local use only).
        #[arg(long)]
        unrestricted_paths: bool,
    },
    /// Print a harness-agnostic MCP client config snippet (JSON, TOML, or command line).
    Config {
        /// Tool surface advertised by `tools/list`: `core` (default) or `full`.
        #[arg(long, value_enum, default_value_t = McpProfileArg::Core)]
        profile: McpProfileArg,
        /// Output representation: `json` (default), `toml`, or `command`.
        #[arg(long, value_enum, default_value_t = McpConfigStyle::Json)]
        style: McpConfigStyle,
        /// Extra directories requests may read or write (if omitted, `mcp serve` auto-allows safe cwd at startup).
        #[arg(long = "allow-path", value_name = "DIR")]
        allow_path: Vec<PathBuf>,
    },
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum AgentArg {
    Auto,
    Cursor,
    Claude,
    Codex,
    #[value(alias = "opencode")]
    OpenCode,
    Windsurf,
    Gemini,
    All,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum ScopeArg {
    Global,
    Project,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum McpCmdArg {
    Auto,
    Binary,
    Uvx,
}

#[derive(Args)]
struct GenerateArgs {
    /// Natural-language description of the astronomical object or scene to simulate.
    #[arg(required = true, num_args = 1.., value_name = "DESCRIPTION")]
    prompt: Vec<String>,
    /// Target PNG path (or output directory) for the rendered image.
    #[arg(short = 'o', long, value_name = "PATH")]
    output: Option<PathBuf>,
    /// Also export calibrated FITS science images (`<band>_image.fits` with WCS headers).
    #[arg(long)]
    fits: bool,
    /// Project workspace directory (default: `./artpop-rust-simulation` unless already in an initialized workspace).
    #[arg(long, value_name = "DIR")]
    workspace: Option<PathBuf>,
}

#[derive(Args)]
struct InitArgs {
    /// Target project directory (created if absent; defaults to current directory).
    #[arg(value_name = "DIR")]
    dir: Option<PathBuf>,
    /// Target harness(es): `auto` (detect active/installed), `cursor`, `claude`, `codex`, `opencode`, `windsurf`, `gemini`, or `all`.
    #[arg(long, value_enum, value_delimiter = ',', default_value = "auto")]
    agent: Vec<AgentArg>,
    /// Install skills globally into `$HOME` instead of project-level.
    #[arg(long)]
    global: bool,
    /// Also register the MCP server config for detected harnesses (optional; CLI works immediately without restart).
    #[arg(long)]
    with_mcp: bool,
    /// Copy skill files into harness directories instead of using relative symlinks.
    #[arg(long)]
    copy: bool,
    /// Preview all planned actions without creating or writing files.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args)]
struct SetupArgs {
    /// Target harness(es): `auto` (detect active/installed), `cursor`, `claude`, `codex`, `opencode`, `windsurf`, `gemini`, or `all`.
    #[arg(long, value_enum, value_delimiter = ',', default_value = "auto")]
    agent: Vec<AgentArg>,
    /// Install globally (`~/.agents`, `~/.cursor`, `~/.claude.json`, `~/.codex`) or into the current project.
    #[arg(long, value_enum, default_value_t = ScopeArg::Global)]
    scope: ScopeArg,
    /// Skip installing bundled Agent Skills.
    #[arg(long)]
    no_skills: bool,
    /// Skip registering the MCP server in detected harness configs.
    #[arg(long)]
    no_mcp: bool,
    /// Custom canonical directory for skills (default: `~/.agents/skills` or `./.agents/skills`).
    #[arg(long, value_name = "DIR")]
    skills_dir: Option<PathBuf>,
    /// MCP launcher command: `auto` (uses `uvx` when invoked from uvx cache), `binary`, or `uvx`.
    #[arg(long, value_enum, default_value_t = McpCmdArg::Auto)]
    mcp_command: McpCmdArg,
    /// Tool surface advertised by MCP `tools/list`: `core` (curated 23-tool subset, default) or `full` (all 69).
    #[arg(long, value_enum, default_value_t = McpProfileArg::Core)]
    profile: McpProfileArg,
    /// Copy skill files into harness directories instead of symlinking.
    #[arg(long)]
    copy: bool,
    /// Preview all planned skill/config changes without writing any files.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Subcommand)]
enum SkillsAction {
    /// List bundled Agent Skills embedded in this binary.
    List,
    /// Print an embedded skill's `SKILL.md` directly (for zero-restart same-session agent use).
    Show {
        /// Skill name (default: `simulate-astro-object`).
        name: Option<String>,
        /// Print all bundled skills concatenated.
        #[arg(long)]
        all: bool,
    },
    /// Install bundled Agent Skills (defaults to project scope `./.agents/skills` + active/detected harnesses).
    Install {
        /// Target harness(es): `auto` (default), `cursor`, `claude`, `codex`, `opencode`, `windsurf`, `gemini`, or `all`.
        #[arg(long, value_enum, value_delimiter = ',', default_value = "auto")]
        agent: Vec<AgentArg>,
        /// Scope: `project` (default) or `global`.
        #[arg(long, value_enum)]
        scope: Option<ScopeArg>,
        /// Shorthand for `--scope project` (default).
        #[arg(long)]
        project: bool,
        /// Shorthand for `--scope global`.
        #[arg(long)]
        global: bool,
        /// Target project directory when installing at project scope (created if absent; default: cwd).
        #[arg(long, value_name = "DIR")]
        path: Option<PathBuf>,
        /// Custom canonical directory for skills (overrides `<base>/.agents/skills`).
        #[arg(long, value_name = "DIR")]
        dir: Option<PathBuf>,
        /// Copy skill files into harness directories instead of symlinking.
        #[arg(long)]
        copy: bool,
        /// Preview actions without writing files.
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum RgbPresetArg {
    Cluster,
    Galaxy,
    #[value(alias = "wide_mosaic")]
    WideMosaic,
    Lupton,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum RgbWbArg {
    Stars,
    Percentile,
    None,
}

#[derive(Args)]
struct RgbCliArgs {
    /// Output PNG path (e.g. `m13.png`).
    output: PathBuf,
    /// Two or more aligned FITS inputs or observation artifact IDs (`F062=path.fits`, `F062=sha256:...`, or `path.fits`).
    #[arg(required = true, num_args = 2..)]
    bands: Vec<String>,
    /// Rendering preset (`cluster` default: Rector/STScI warm hues, auto-stretch, PSF-matched chroma, Malin HDR, OKLab).
    #[arg(long, value_enum, default_value_t = RgbPresetArg::Cluster)]
    preset: RgbPresetArg,
    /// Hue endpoints `BLUE,RED` in degrees (e.g. `240,15`).
    #[arg(long, value_name = "BLUE,RED")]
    hue_range: Option<String>,
    /// Explicit asinh linear stretch scale (disables auto-stretch; smaller = brighter midtones).
    #[arg(long)]
    stretch: Option<f64>,
    /// Disable automatic scale-invariant stretch calibration.
    #[arg(long)]
    no_auto_stretch: bool,
    /// Asinh softening parameter Q (overrides preset).
    #[arg(long)]
    q: Option<f64>,
    /// Maximum output side in pixels (linear flux block-averaged before stretch).
    #[arg(long, default_value_t = 1200)]
    max_size: usize,
    /// Malin diffuse-light HDR compression strength (`0` = off, `0.5`–`0.8` resolves dense cluster cores).
    #[arg(long)]
    hdr: Option<f64>,
    /// Diffuse HDR smoothing scale in output pixels.
    #[arg(long)]
    hdr_scale: Option<f64>,
    /// Perceptual OKLab saturation multiplier (e.g. `1.25`).
    #[arg(long)]
    saturation: Option<f64>,
    /// Display gamma on stretched lightness (`> 1` brightens midtones).
    #[arg(long)]
    gamma: Option<f64>,
    /// Chroma-only Gaussian smoothing sigma in output pixels.
    #[arg(long)]
    chroma_sigma: Option<f64>,
    /// Shadow neutralization threshold in `(0, 1)`.
    #[arg(long)]
    neutral_shadows: Option<f64>,
    /// White-balance strategy override (`stars`, `percentile`, or `none`).
    #[arg(long, value_enum)]
    wb: Option<RgbWbArg>,
    /// Disable chroma-only PSF matching.
    #[arg(long)]
    no_psf_match: bool,
    /// Disable automatic full-frame 16x16 block sky subtraction.
    #[arg(long)]
    no_auto_sky: bool,
    /// Native-pixel crop region `X0,Y0,WIDTH,HEIGHT` applied after full-frame sky estimation.
    #[arg(long, value_name = "X0,Y0,W,H")]
    crop: Option<String>,
    /// Output PNG bit depth (`8` default, or `16` for 48-bit RGB).
    #[arg(long, default_value_t = 8)]
    bit_depth: u8,
    /// FITS HDU index to read (default: first image HDU).
    #[arg(long)]
    hdu: Option<usize>,
}

#[derive(Subcommand)]
enum WorkerAction {
    RunJob {
        #[arg(long)]
        job_dir: PathBuf,
    },
}

/// Default user home root for `artpop-rust` state (`$ARTPOP_HOME` or `~/.artpop-rust`).
fn default_home_dir() -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("ARTPOP_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(h));
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".artpop-rust"))
}

/// Safe cwd helper: returns cwd when it is neither `/` nor `$HOME`.
fn safe_default_cwd() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(|h| artpop_service::config::normalize(&PathBuf::from(h)));
    let cwd = std::env::current_dir().ok().map(|p| artpop_service::config::normalize(&p))?;
    if cwd == std::path::Path::new("/") || home.as_ref().is_some_and(|h| *h == cwd) {
        None
    } else {
        Some(cwd)
    }
}

fn config(g: &Global) -> ServiceConfig {
    let default_home = default_home_dir();
    let root = g
        .artifact_dir
        .clone()
        .or_else(|| std::env::var_os("ARTPOP_ARTIFACT_DIR").map(PathBuf::from))
        .or_else(|| default_home.as_ref().map(|h| h.join("artifacts")))
        .unwrap_or_else(|| PathBuf::from("artpop-artifacts"));
    let root = if root.is_absolute() { root } else { std::env::current_dir().map(|c| c.join(&root)).unwrap_or(root) };
    let root = artpop_service::config::normalize(&root);
    let mut c = ServiceConfig::new(root);
    let data = g
        .data_dir
        .clone()
        .or_else(|| std::env::var_os("ARTPOP_DATA_DIR").map(PathBuf::from))
        .or_else(|| default_home.as_ref().map(|h| h.join("data")));
    if let Some(d) = data {
        let abs = if d.is_absolute() { d } else { std::env::current_dir().map(|c| c.join(&d)).unwrap_or(d) };
        c.data_dir = Some(artpop_service::config::normalize(&abs));
    }
    c.allow_network = !g.offline;
    c.cache_bytes = g.cache_mb.saturating_mul(1 << 20);
    c.ephemeral = g.ephemeral || std::env::var_os("ARTPOP_EPHEMERAL").is_some_and(|v| v == "1" || v == "true");
    c
}

/// Normalize CLI `--seed`: accepts 16 hex digits verbatim, `0x`-prefixed hex,
/// or a decimal `u64` (e.g. `42` -> `"000000000000002a"`).
fn normalize_cli_seed(raw: &str) -> Result<String, (String, String)> {
    if raw.len() == 16 && raw.chars().all(|c| c.is_ascii_hexdigit()) {
        return Ok(raw.to_ascii_lowercase());
    }
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        let v = u64::from_str_radix(hex, 16).map_err(|_| (format!("Invalid hex seed '{raw}'."), "/execution/seed".into()))?;
        return Ok(format!("{v:016x}"));
    }
    if raw.chars().all(|c| c.is_ascii_digit()) && !raw.is_empty() {
        let v = raw.parse::<u64>().map_err(|_| (format!("Seed integer '{raw}' overflows u64."), "/execution/seed".into()))?;
        return Ok(format!("{v:016x}"));
    }
    Err((format!("Seed '{raw}' must be 16 hex digits, 0x-prefixed hex, or a non-negative integer (e.g. --seed 42)."), "/execution/seed".into()))
}

fn generate_random_seed() -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::time::SystemTime::now().hash(&mut h);
    std::process::id().hash(&mut h);
    let a = h.finish();
    // Mix with a second clock sample for extra entropy.
    std::time::Instant::now().hash(&mut h);
    let b = h.finish();
    format!("{:016x}", a ^ b.rotate_left(27))
}

fn read_input(spec: &str) -> Result<Value, String> {
    let text = if spec == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).map_err(|e| format!("Cannot read stdin: {e}"))?;
        s
    } else {
        std::fs::read_to_string(spec).map_err(|e| format!("Cannot read {spec}: {e}"))?
    };
    serde_json::from_str(&text).map_err(|e| format!("Request is not valid JSON: {e}"))
}

/// Insert `value` at a dotted path; refuses overrides unless `allow_override` is true.
fn set_path(v: &mut Value, parts: &[&str], value: Value, key: &str, allow_override: bool) -> Result<(), (String, String)> {
    let obj = v.as_object_mut().ok_or_else(|| (format!("--set {key}: '{}' is not inside an object.", parts[0]), String::new()))?;
    if parts.len() == 1 {
        if !allow_override && obj.contains_key(parts[0]) {
            return Err((format!("--set {key} would override a value from --input; use --override {key}=... or edit the input file."), format!("/{}", key.replace('.', "/"))));
        }
        obj.insert(parts[0].to_string(), value);
        return Ok(());
    }
    let child = obj.entry(parts[0].to_string()).or_insert_with(|| json!({}));
    set_path(child, &parts[1..], value, key, allow_override)
}

/// Build a request from --input, --set, --override, --seed, and --random-seed.
fn build_request(args: &RequestArgs) -> Result<Value, (String, String)> {
    let mut req = match &args.input {
        Some(spec) => read_input(spec).map_err(|m| (m, "/input".to_string()))?,
        None => json!({ "schema_version": "1" }),
    };
    if !req.is_object() {
        return Err(("A request must be a JSON object.".into(), String::new()));
    }
    // Convenience: if a JSON file omitted `schema_version`, default to "1".
    req.as_object_mut().unwrap().entry("schema_version".to_string()).or_insert_with(|| json!("1"));
    for s in &args.set {
        let (key, raw) = s.split_once('=').ok_or_else(|| (format!("--set expects KEY=VALUE, got '{s}'."), "/set".to_string()))?;
        let value: Value = serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
        let parts: Vec<&str> = key.split('.').collect();
        set_path(&mut req, &parts, value, key, false)?;
    }
    for s in &args.overrides {
        let (key, raw) = s.split_once('=').ok_or_else(|| (format!("--override expects KEY=VALUE, got '{s}'."), "/override".to_string()))?;
        let value: Value = serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
        let parts: Vec<&str> = key.split('.').collect();
        set_path(&mut req, &parts, value, key, true)?;
    }
    if args.seed.is_some() && args.random_seed {
        return Err(("Specify at most one of --seed or --random-seed.".into(), "/execution/seed".into()));
    }
    let resolved_seed = if let Some(raw_seed) = &args.seed {
        Some(normalize_cli_seed(raw_seed)?)
    } else if args.random_seed {
        Some(generate_random_seed())
    } else {
        None
    };
    if let Some(seed) = resolved_seed {
        let exec = req.as_object_mut().unwrap().entry("execution").or_insert_with(|| json!({}));
        match exec.as_object_mut() {
            Some(e) => {
                if e.get("seed").is_some_and(|s| s.as_str() != Some(seed.as_str())) {
                    return Err(("--seed conflicts with execution.seed in --input.".into(), "/execution/seed".into()));
                }
                e.insert("seed".into(), json!(seed));
            }
            None => return Err(("execution must be an object.".into(), "/execution".into())),
        }
    }
    Ok(req)
}

fn error_envelope(operation: &str, code: &str, message: &str, path: &str) -> Value {
    json!({
        "schema_version": "1",
        "status": "error",
        "operation": operation,
        "request_id": null,
        "artifacts": [],
        "warnings": [],
        "error": { "code": code, "message": message, "path": if path.is_empty() { Value::Null } else { json!(path) }, "retryable": false },
        "provenance": { "engine_version": artpop_core::ENGINE_VERSION, "algorithm_profile": artpop_core::ALGORITHM_PROFILE },
        "metrics": {},
    })
}

/// Emit response envelope (or `--get` projection). Returns `false` if `--get` could not
/// resolve the requested JSON pointer on a successful response.
fn emit(g: &Global, v: &Value) -> bool {
    let pretty = g.pretty || std::io::stdout().is_terminal();
    let mut out = std::io::stdout().lock();
    if let Some(ptr) = &g.get {
        if v["status"] == "error" {
            // If the caller explicitly projected an error field (e.g. `--get /error/code`),
            // print that field; otherwise print the full error envelope so scripts see why it failed.
            if ptr.starts_with("/error")
                && let Some(val) = v.pointer(ptr)
            {
                match val {
                    Value::String(s) => {
                        let _ = writeln!(out, "{s}");
                    }
                    other => {
                        let _ = writeln!(out, "{other}");
                    }
                }
            } else {
                let _ = writeln!(out, "{}", serde_json::to_string(v).unwrap());
            }
            return true;
        }
        match v.pointer(ptr) {
            Some(Value::String(s)) => {
                let _ = writeln!(out, "{s}");
                return true;
            }
            Some(other) => {
                let _ = writeln!(out, "{other}");
                return true;
            }
            None => {
                eprintln!("--get: no value at {ptr}");
                return false;
            }
        }
    }
    if g.format == Some(Format::Text) {
        let _ = writeln!(out, "{}", text_summary(v));
    } else if pretty {
        let _ = writeln!(out, "{}", serde_json::to_string_pretty(v).unwrap());
    } else {
        let _ = writeln!(out, "{}", serde_json::to_string(v).unwrap());
    }
    true
}

fn fmt_bytes(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
    } else if b >= 1 << 20 {
        format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64)
    } else if b >= 1 << 10 {
        format!("{:.1} KiB", b as f64 / (1u64 << 10) as f64)
    } else {
        format!("{b} B")
    }
}

fn text_summary(v: &Value) -> String {
    let op = v["operation"].as_str().unwrap_or("?");
    let status = v["status"].as_str().unwrap_or("?");
    let mut header = format!("{op} [{status}]");
    if let Some(ms) = v.pointer("/metrics/elapsed_ms").and_then(Value::as_f64) {
        header.push_str(&format!("  {ms:.1} ms"));
    }
    if let Some(rss) = v.pointer("/metrics/process_peak_rss_bytes").and_then(Value::as_u64) {
        header.push_str(&format!("  peak RSS {}", fmt_bytes(rss)));
    }
    let mut s = header;
    if let Some(e) = v.get("error").filter(|e| !e.is_null()) {
        s.push_str(&format!("\n  error {}: {}", e["code"].as_str().unwrap_or(""), e["message"].as_str().unwrap_or("")));
        if let Some(p) = e["path"].as_str() {
            s.push_str(&format!(" (at {p})"));
        }
        if let Some(ex) = e.pointer("/details/example") {
            s.push_str(&format!("\n  example: {ex}"));
        }
    }
    if let Some(r) = v.get("result").and_then(Value::as_object) {
        if op == "data.list" {
            if let Some(dd) = r.get("data_dir").and_then(Value::as_str) {
                s.push_str(&format!("\n  {:<28} {dd}", "data_dir"));
            }
            if let Some(dv) = r.get("default_mist_version").and_then(Value::as_str) {
                s.push_str(&format!("\n  {:<28} {dv}", "default_mist_version"));
            }
            let reg = r.get("registered").and_then(Value::as_array);
            let n_reg = reg.map_or(0, Vec::len);
            s.push_str(&format!("\n  {:<28} ({n_reg})", "registered"));
            if let Some(arr) = reg {
                for d in arr {
                    let id = d["dataset_id"].as_str().unwrap_or("?");
                    let ver = d["version"].as_str().unwrap_or("?");
                    let files = d["files"].as_u64().unwrap_or(0);
                    let complete = d["complete"].as_bool().unwrap_or(false);
                    s.push_str(&format!("\n    - {id}  (v{ver}, {files} files, {})", if complete { "complete" } else { "partial" }));
                }
            }
            if let Some(rem) = r.get("available_remote").and_then(Value::as_array) {
                s.push_str(&format!("\n  {:<28} {} remote grids (use --format json for full list)", "available_remote", rem.len()));
            }
            return s;
        }
        for (k, val) in r.iter().take(28) {
            let t = match val {
                Value::String(st) => st.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                Value::Null => "null".into(),
                other => {
                    let raw = other.to_string();
                    if raw.len() > 140 {
                        let mut cut = 140;
                        while cut > 0 && !raw.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        format!("{}…", &raw[..cut])
                    } else {
                        raw
                    }
                }
            };
            s.push_str(&format!("\n  {k:<28} {t}"));
        }
    }
    for a in v["artifacts"].as_array().into_iter().flatten() {
        let kind = a["kind"].as_str().unwrap_or("");
        let id = a["artifact_id"].as_str().unwrap_or("");
        let size = a["bytes"].as_u64().map(|b| format!(" ({})", fmt_bytes(b))).unwrap_or_default();
        s.push_str(&format!("\n  artifact {kind:<12} {id}{size}"));
    }
    for w in v["warnings"].as_array().into_iter().flatten() {
        s.push_str(&format!("\n  warning {}: {}", w["code"].as_str().unwrap_or(""), w["message"].as_str().unwrap_or("")));
    }
    s
}

/// Format schema-driven human help for a single operation.
fn print_operation_help(d: &registry::OperationDef) {
    let (domain, action) = d.id.split_once('.').unwrap_or((d.id, ""));
    println!("{}  (MCP tool: {})", d.id, d.mcp_name());
    println!("  {}\n", d.summary);
    println!("Usage:");
    println!(
        "  artpop-rust {domain} {action} [--input FILE|-] [--set KEY=JSON]... [--override KEY=JSON]...{}",
        if d.stochastic { " --seed HEX|INT|--random-seed" } else { "" }
    );
    println!("  artpop-rust invoke {} --input FILE|-\n", d.id);
    let schema = d.input_schema();
    let required: Vec<&str> = schema.get("required").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    if let Some(props) = schema.get("properties").and_then(Value::as_object) {
        println!("Request fields:");
        for (name, prop) in props {
            if name == "schema_version" {
                continue;
            }
            let req_tag = if required.contains(&name.as_str()) { "required" } else { "optional" };
            let ty = prop
                .get("type")
                .map(|t| t.to_string().trim_matches('"').to_string())
                .or_else(|| prop.get("$ref").and_then(Value::as_str).map(|r| r.rsplit('/').next().unwrap_or(r).to_string()))
                .unwrap_or_else(|| "value".into());
            let desc = prop.get("description").and_then(Value::as_str).unwrap_or("");
            let def = prop.get("default").map(|v| format!(" [default: {v}]")).unwrap_or_default();
            println!("  {name:<26} ({req_tag}, {ty}){def}");
            if !desc.is_empty() {
                println!("      {desc}");
            }
        }
        println!();
    }
    let lim = artpop_service::config::Limits::default();
    let mut lim_parts: Vec<String> = Vec::new();
    match d.id {
        "population.build" | "population.sample-fraction" | "imf.sample" | "imf.build" | "spatial.sample" => {
            lim_parts.push(format!("max_stars={}", lim.max_stars));
            if d.id == "spatial.sample" {
                lim_parts.push(format!("max_grid_pixels={}", lim.max_grid_pixels));
            }
        }
        "source.build" | "simulate.run" => {
            lim_parts.push(format!("max_stars={}", lim.max_stars));
            lim_parts.push(format!("max_image_pixels={}", lim.max_image_pixels));
            lim_parts.push(format!("max_grid_pixels={}", lim.max_grid_pixels));
            lim_parts.push(format!("max_inline_values={}", lim.max_inline_values));
        }
        "spatial.grid-build" | "spatial.evaluate" => {
            lim_parts.push(format!("max_grid_pixels={}", lim.max_grid_pixels));
            lim_parts.push(format!("max_inline_values={}", lim.max_inline_values));
        }
        "population.query" | "source.query" | "isochrone.inspect" | "artifact.list" | "population.phases" => {
            lim_parts.push(format!("max_page_rows={}", lim.max_page_rows));
        }
        "isochrone.import" | "isochrone.interpolate" | "isochrone.weights" | "psf.import" => {
            lim_parts.push(format!("max_inline_values={}", lim.max_inline_values));
        }
        "observe.ideal" | "observe.artificial" | "image.histogram" | "image.smooth" | "image.convolve" | "image.rgb" => {
            lim_parts.push(format!("max_image_pixels={}", lim.max_image_pixels));
        }
        _ => {}
    }
    if !lim_parts.is_empty() {
        println!("Limits: {} (default service limits; inspect via `system.capabilities`, tighten via `execution.*`)\n", lim_parts.join(", "));
    }
    println!("Example JSON (`artpop-rust example {}`):", d.id);
    let ex = artpop_service::ops::system::example(d.id);
    println!("{}", serde_json::to_string_pretty(&ex).unwrap());
}

/// Format help for a domain (listing every operation in that domain).
fn print_domain_help(domain: &str) -> i32 {
    let ops: Vec<&registry::OperationDef> = registry::all().iter().filter(|d| d.domain() == domain).collect();
    if ops.is_empty() {
        eprintln!("Unknown domain '{domain}'. Run `artpop-rust operations` to list all domains and operations.");
        return 2;
    }
    println!("Domain `{domain}` ({} operations):\n", ops.len());
    for d in &ops {
        let action = d.id.split_once('.').map_or(d.id, |(_, a)| a);
        let seed_tag = if d.stochastic { " [seed]" } else { "" };
        println!("  {action:<22} {:<34} {}{seed_tag}", d.mcp_name(), d.summary);
    }
    println!("\nRun `artpop-rust {domain} <action> --help` for fields and an example.");
    0
}

fn run_operation(g: &Global, svc: &Service, operation: &str, args: &RequestArgs) -> i32 {
    match build_request(args) {
        Ok(req) => {
            let env: Envelope = svc.execute(operation, req);
            let ok = emit(g, &serde_json::to_value(&env).unwrap());
            let code = env.exit_code();
            if code == 0 && !ok { 2 } else { code }
        }
        Err((msg, path)) => {
            let _ = emit(g, &error_envelope(operation, "INVALID_PARAMETER", &msg, &path));
            2
        }
    }
}

enum DomainParsed {
    Run(String, RequestArgs),
    DomainHelp(String),
    OpHelp(String),
}

fn parse_domain(args: &[String], g: &mut Global) -> Result<DomainParsed, String> {
    let (domain, rest) = args.split_first().ok_or("missing domain")?;
    if rest.is_empty() || matches!(rest[0].as_str(), "--help" | "-h" | "help") {
        return Ok(DomainParsed::DomainHelp(domain.clone()));
    }
    let (action, flags) = rest.split_first().unwrap();
    let op = format!("{domain}.{action}");
    if flags.iter().any(|f| f == "--help" || f == "-h") {
        return Ok(DomainParsed::OpHelp(op));
    }
    let mut ra = RequestArgs::default();
    let mut it = flags.iter().peekable();
    while let Some(f) = it.next() {
        // Support both `--flag value` and `--flag=value`.
        let (flag, inline_val) = match f.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
            _ => (f.as_str(), None),
        };
        let mut take = |name: &str| -> Result<String, String> {
            if let Some(v) = inline_val.clone() {
                Ok(v)
            } else {
                it.next().cloned().ok_or_else(|| format!("{name} needs a value"))
            }
        };
        match flag {
            "--input" => ra.input = Some(take("--input")?),
            "--set" => ra.set.push(take("--set")?),
            "--override" => ra.overrides.push(take("--override")?),
            "--seed" => ra.seed = Some(take("--seed")?),
            "--random-seed" => ra.random_seed = true,
            // Global flags are also accepted after the action.
            "--artifact-dir" | "--output-dir" => g.artifact_dir = Some(PathBuf::from(take(flag)?)),
            "--data-dir" => g.data_dir = Some(PathBuf::from(take(flag)?)),
            "--format" => {
                g.format = Some(match take(flag)?.as_str() {
                    "json" => Format::Json,
                    "text" => Format::Text,
                    other => return Err(format!("Unknown format '{other}' (json or text).")),
                })
            }
            "--pretty" => g.pretty = true,
            "--get" => g.get = Some(take(flag)?),
            "--offline" => g.offline = true,
            "--cache-mb" => {
                let raw = take(flag)?;
                g.cache_mb = raw.parse().map_err(|_| format!("--cache-mb expects a non-negative integer, got '{raw}'."))?;
            }
            "--ephemeral" => g.ephemeral = true,
            other if other.starts_with("--") => {
                let key = other.trim_start_matches("--").replace('-', "_");
                // Allow bare boolean flags (`--overwrite`, `--statistics`) when
                // followed by nothing or another `--flag`.
                let value = if let Some(v) = inline_val {
                    v
                } else if it.peek().is_none_or(|next| next.starts_with("--")) {
                    "true".to_string()
                } else {
                    it.next().cloned().unwrap()
                };
                ra.set.push(format!("{key}={value}"));
            }
            other => return Err(format!("Unexpected argument '{other}'.")),
        }
    }
    Ok(DomainParsed::Run(op, ra))
}

fn execute_batch_line(svc: &Service, line_no: usize, line: &str) -> Value {
    match serde_json::from_str::<Value>(line) {
        Ok(mut v) => {
            let op = v.get("operation").and_then(Value::as_str).map(String::from);
            let req = v.get_mut("request").map(Value::take);
            match (op, req) {
                (Some(op), Some(mut req)) => {
                    if let Value::Object(ref mut m) = req {
                        m.entry("schema_version".to_string()).or_insert_with(|| json!("1"));
                    }
                    serde_json::to_value(svc.execute(&op, req)).unwrap()
                }
                _ => error_envelope("batch", "INVALID_PARAMETER", &format!("Line {} needs \"operation\" and \"request\".", line_no + 1), ""),
            }
        }
        Err(e) => error_envelope("batch", "INVALID_PARAMETER", &format!("Line {} is not JSON: {e}", line_no + 1), ""),
    }
}

fn emit_batch_line(g: &Global, out: &mut impl Write, env: &Value) {
    if g.format == Some(Format::Text) {
        let _ = writeln!(out, "{}", text_summary(env));
    } else {
        let _ = writeln!(out, "{}", serde_json::to_string(env).unwrap());
    }
    let _ = out.flush();
}

fn run_batch_lines<R: BufRead>(g: &Global, svc: &Service, reader: R, continue_on_error: bool) -> i32 {
    let mut out = std::io::stdout().lock();
    let mut worst = 0;
    for (n, line_res) in reader.lines().enumerate() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                let env = error_envelope("batch", "IO_ERROR", &format!("Cannot read batch input: {e}"), "");
                emit_batch_line(g, &mut out, &env);
                return 5;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let env = execute_batch_line(svc, n, &line);
        emit_batch_line(g, &mut out, &env);
        if env["status"] == "error" {
            worst = 2;
            if !continue_on_error {
                break;
            }
        }
    }
    worst
}

/// Parallel streaming worker pool sharing one warm `Service` & in-memory artifact cache:
/// a reader thread feeds a bounded channel line-by-line so interactive `--input -` streams
/// results in strict input order as soon as each next index finishes (without waiting for EOF).
/// Note: when `!continue_on_error`, in-flight jobs already started on other workers may finish
/// before workers exit, while stdout stops at the first failing index.
fn run_batch_parallel<R: BufRead + Send>(g: &Global, svc: &Service, reader: R, continue_on_error: bool, jobs: usize) -> i32 {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, mpsc};

    let workers = if jobs == 0 {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        jobs
    };
    if workers <= 1 {
        return run_batch_lines(g, svc, reader, continue_on_error);
    }
    if g.ephemeral {
        eprintln!("warning: --ephemeral with `batch --jobs {workers}` keeps artifacts in memory only and discards them when `batch` exits; drop `--ephemeral` if later commands (e.g. `source.compose`) will consume the returned artifact IDs.");
    }

    let (work_tx, work_rx) = mpsc::sync_channel::<(usize, usize, String)>(workers.saturating_mul(2).max(2));
    let work_rx = Mutex::new(work_rx);
    let (res_tx, res_rx) = mpsc::channel::<Result<(usize, Value), Value>>();
    let abort = AtomicBool::new(false);
    let mut worst = 0;

    std::thread::scope(|scope| {
        // Streaming reader thread: dispatches lines immediately without waiting for EOF.
        let r_err_tx = res_tx.clone();
        let r_abort = &abort;
        scope.spawn(move || {
            let mut seq = 0usize;
            for (line_no, line_res) in reader.lines().enumerate() {
                if !continue_on_error && r_abort.load(Ordering::Relaxed) {
                    break;
                }
                let line = match line_res {
                    Ok(l) => l,
                    Err(e) => {
                        let _ = r_err_tx.send(Err(error_envelope("batch", "IO_ERROR", &format!("Cannot read batch input: {e}"), "")));
                        break;
                    }
                };
                if line.trim().is_empty() {
                    continue;
                }
                if work_tx.send((seq, line_no, line)).is_err() {
                    break;
                }
                seq += 1;
            }
            drop(work_tx);
        });

        for _ in 0..workers {
            let tx = res_tx.clone();
            let rx = &work_rx;
            let ab = &abort;
            scope.spawn(move || loop {
                if !continue_on_error && ab.load(Ordering::Relaxed) {
                    break;
                }
                let next = rx.lock().ok().and_then(|g| g.recv().ok());
                let Some((seq, line_no, line)) = next else {
                    break;
                };
                if !continue_on_error && ab.load(Ordering::Relaxed) {
                    break;
                }
                let env = execute_batch_line(svc, line_no, &line);
                if env["status"] == "error" && !continue_on_error {
                    ab.store(true, Ordering::Relaxed);
                }
                if tx.send(Ok((seq, env))).is_err() {
                    break;
                }
            });
        }
        drop(res_tx);

        let mut out = std::io::stdout().lock();
        let mut pending: BTreeMap<usize, Value> = BTreeMap::new();
        let mut next_emit = 0usize;
        let mut stop_emitting = false;
        while let Ok(msg) = res_rx.recv() {
            match msg {
                Err(io_env) => {
                    emit_batch_line(g, &mut out, &io_env);
                    worst = 5;
                    stop_emitting = true;
                    abort.store(true, Ordering::Relaxed);
                }
                Ok((seq, env)) => {
                    pending.insert(seq, env);
                    while !stop_emitting && let Some(e) = pending.remove(&next_emit) {
                        let is_err = e["status"] == "error";
                        emit_batch_line(g, &mut out, &e);
                        if is_err {
                            worst = 2;
                            if !continue_on_error {
                                stop_emitting = true;
                            }
                        }
                        next_emit += 1;
                    }
                }
            }
        }
        if !stop_emitting {
            for (_, e) in pending {
                if e["status"] == "error" {
                    worst = 2;
                }
                emit_batch_line(g, &mut out, &e);
            }
        }
    });
    worst
}

fn main() {
    let cli = Cli::parse();
    let mut g = cli.global.clone();
    let code = match cli.command {
        Command::Invoke(a) => {
            let svc = Service::new(config(&g));
            run_operation(&g, &svc, &a.operation, &a.request)
        }
        Command::Domain(args) => match parse_domain(&args, &mut g) {
            Ok(DomainParsed::DomainHelp(domain)) => print_domain_help(&domain),
            Ok(DomainParsed::OpHelp(op)) => match registry::find(&op) {
                Some(d) => {
                    print_operation_help(d);
                    0
                }
                None => {
                    eprintln!("Unknown operation '{op}'. Run `artpop-rust operations` for the list.");
                    2
                }
            },
            Ok(DomainParsed::Run(op, ra)) => {
                if registry::find(&op).is_none() {
                    eprintln!("Unknown command '{}'. Run `artpop-rust operations` for the list.", args.join(" "));
                    emit(&g, &error_envelope(&op, "INVALID_PARAMETER", &format!("Unknown operation '{op}'."), "/operation"));
                    2
                } else {
                    let svc = Service::new(config(&g));
                    run_operation(&g, &svc, &op, &ra)
                }
            }
            Err(m) => {
                eprintln!("{m}");
                2
            }
        },
        Command::Operations { domain } => {
            let ops: Vec<&registry::OperationDef> = registry::all().iter().filter(|d| domain.as_deref().is_none_or(|dom| d.domain() == dom)).collect();
            if ops.is_empty() {
                eprintln!("Unknown domain '{}'. Run `artpop-rust operations` for all domains.", domain.unwrap_or_default());
                2
            } else {
                let want_text = matches!(g.format, Some(Format::Text)) || (g.format.is_none() && std::io::stdout().is_terminal() && !g.pretty);
                if want_text {
                    for d in ops {
                        println!("{:28} {:34} {}", d.id, d.mcp_name(), d.summary);
                    }
                } else {
                    let items: Vec<Value> = ops
                        .iter()
                        .map(|d| json!({ "id": d.id, "mcp_name": d.mcp_name(), "domain": d.domain(), "summary": d.summary, "stochastic": d.stochastic }))
                        .collect();
                    let payload = json!({ "operations": items });
                    if g.pretty || std::io::stdout().is_terminal() {
                        println!("{}", serde_json::to_string_pretty(&payload).unwrap());
                    } else {
                        println!("{}", serde_json::to_string(&payload).unwrap());
                    }
                }
                0
            }
        }
        Command::Example { operation } => match registry::find(&operation) {
            Some(d) => {
                let ex = artpop_service::ops::system::example(d.id);
                println!("{}", serde_json::to_string_pretty(&ex).unwrap());
                0
            }
            None => {
                eprintln!("Unknown operation '{operation}'. Run `artpop-rust operations` for the list.");
                2
            }
        },
        Command::Batch { input, continue_on_error, jobs } => {
            let svc = Service::new(config(&g));
            if input == "-" {
                if jobs == 1 {
                    let stdin = std::io::stdin();
                    run_batch_lines(&g, &svc, stdin.lock(), continue_on_error)
                } else {
                    run_batch_parallel(&g, &svc, std::io::BufReader::new(std::io::stdin()), continue_on_error, jobs)
                }
            } else {
                match std::fs::File::open(&input) {
                    Ok(f) => {
                        if jobs == 1 {
                            run_batch_lines(&g, &svc, std::io::BufReader::new(f), continue_on_error)
                        } else {
                            run_batch_parallel(&g, &svc, std::io::BufReader::new(f), continue_on_error, jobs)
                        }
                    }
                    Err(e) => {
                        let env = error_envelope("batch", "IO_ERROR", &format!("Cannot open {input}: {e}"), "/input");
                        emit(&g, &env);
                        5
                    }
                }
            }
        }
        Command::Generate(a) => run_generate_cli(&g, a),
        Command::Init(a) => run_init_cli(&g, a),
        Command::Setup(a) => run_setup_cli(&g, a),
        Command::Skill { name } => print_bundled_skill(&name),
        Command::Skills { action } => run_skills_cli(&g, action),
        Command::Rgb(a) => run_rgb_cli(&g, a),
        Command::Clean { dry_run, older_than, keep_last, kind } => run_clean_cli(&g, dry_run, older_than.as_deref(), keep_last, kind.as_deref()),
        Command::Mcp { action } => match action {
            McpAction::Serve { transport, profile, allow_path, unrestricted_paths } => {
                if transport != "stdio" {
                    eprintln!("Only the stdio transport is available in this build.");
                    std::process::exit(2);
                }
                let mut c = config(&g);
                if !unrestricted_paths {
                    let mut roots = vec![c.artifact_root.clone()];
                    roots.extend(c.data_dir.clone());
                    if allow_path.is_empty() {
                        if let Some(cwd) = safe_default_cwd() {
                            roots.push(cwd);
                        }
                    } else {
                        roots.extend(allow_path.into_iter().map(|p| {
                            let abs = if p.is_absolute() { p } else { std::env::current_dir().map(|cwd| cwd.join(&p)).unwrap_or(p) };
                            artpop_service::config::normalize(&abs)
                        }));
                    }
                    c.file_policy = FilePolicy::Roots(roots);
                }
                let mcp_profile = match profile {
                    McpProfileArg::Full => artpop_mcp::McpProfile::Full,
                    McpProfileArg::Core => artpop_mcp::McpProfile::Core,
                };
                let rt = tokio_runtime();
                match rt.block_on(artpop_mcp::serve_stdio_with_profile(Service::new(c), mcp_profile)) {
                    Ok(()) => 0,
                    Err(e) => {
                        eprintln!("MCP server error: {e}");
                        1
                    }
                }
            }
            McpAction::Config { profile, style, allow_path } => {
                let exe_path = std::env::current_exe().ok();
                let (exe, mut args) = setup::resolve_mcp_command(setup::McpCommandMode::Auto, exe_path.as_deref(), profile == McpProfileArg::Full);
                if let Some(ref d) = g.artifact_dir {
                    let abs = if d.is_absolute() { d.clone() } else { std::env::current_dir().map(|cwd| cwd.join(d)).unwrap_or_else(|_| d.clone()) };
                    args.push("--artifact-dir".into());
                    args.push(artpop_service::config::normalize(&abs).display().to_string());
                }
                if let Some(ref d) = g.data_dir {
                    let abs = if d.is_absolute() { d.clone() } else { std::env::current_dir().map(|cwd| cwd.join(d)).unwrap_or_else(|_| d.clone()) };
                    args.push("--data-dir".into());
                    args.push(artpop_service::config::normalize(&abs).display().to_string());
                }
                for p in allow_path {
                    let abs = if p.is_absolute() { p } else { std::env::current_dir().map(|cwd| cwd.join(&p)).unwrap_or(p) };
                    args.push("--allow-path".into());
                    args.push(artpop_service::config::normalize(&abs).display().to_string());
                }
                if g.ephemeral {
                    args.push("--ephemeral".into());
                }
                if g.offline {
                    args.push("--offline".into());
                }
                if g.cache_mb != 256 {
                    args.push("--cache-mb".into());
                    args.push(g.cache_mb.to_string());
                }
                match style {
                    McpConfigStyle::Json => {
                        let snippet = json!({
                            "mcpServers": {
                                "artpop-rust": {
                                    "command": exe,
                                    "args": args
                                }
                            }
                        });
                        println!("{}", serde_json::to_string_pretty(&snippet).unwrap());
                    }
                    McpConfigStyle::Toml => {
                        let quoted_args: Vec<String> = args.iter().map(|a| serde_json::to_string(a).unwrap()).collect();
                        println!("[mcp_servers.artpop-rust]");
                        println!("command = {}", serde_json::to_string(&exe).unwrap());
                        println!("args = [{}]", quoted_args.join(", "));
                    }
                    McpConfigStyle::Command => {
                        let quote = |s: &str| {
                            if s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | ':')) {
                                s.to_string()
                            } else {
                                format!("'{}'", s.replace('\'', "'\\''"))
                            }
                        };
                        let mut parts = vec![quote(&exe)];
                        parts.extend(args.iter().map(|a| quote(a)));
                        println!("{}", parts.join(" "));
                    }
                }
                0
            }
        },
        Command::Worker { action: WorkerAction::RunJob { job_dir } } => {
            let svc = Service::new(config(&g));
            artpop_service::ops::jobs::run_job(&svc, &job_dir)
        }
    };
    std::process::exit(code);
}

fn tokio_runtime() -> artpop_mcp::Runtime {
    artpop_mcp::runtime()
}

fn user_home_dir() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| "Could not determine user home directory ($HOME / $USERPROFILE not set).".into())
}

fn parse_agent_targets(args: &[AgentArg]) -> (Vec<setup::Harness>, bool) {
    if args.is_empty() || args.contains(&AgentArg::Auto) {
        return (vec![], true);
    }
    if args.contains(&AgentArg::All) {
        return (setup::Harness::all().to_vec(), false);
    }
    let mut out = Vec::new();
    for a in args {
        let h = match a {
            AgentArg::Cursor => setup::Harness::Cursor,
            AgentArg::Claude => setup::Harness::Claude,
            AgentArg::Codex => setup::Harness::Codex,
            AgentArg::OpenCode => setup::Harness::OpenCode,
            AgentArg::Windsurf => setup::Harness::Windsurf,
            AgentArg::Gemini => setup::Harness::Gemini,
            AgentArg::Auto | AgentArg::All => unreachable!(),
        };
        if !out.contains(&h) {
            out.push(h);
        }
    }
    (out, false)
}

fn print_setup_summary(g: &Global, result: &Value) {
    let pretty = g.pretty || std::io::stdout().is_terminal();
    let want_text = matches!(g.format, Some(Format::Text)) || (g.format.is_none() && std::io::stdout().is_terminal() && g.get.is_none() && !g.pretty);
    if want_text {
        let dry = result["dry_run"].as_bool().unwrap_or(false);
        let harnesses: Vec<&str> = result["harnesses"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        let det = result["detection_source"].as_str().unwrap_or("auto");
        println!(
            "{}artpop-rust setup (scope: {}, target: {}, harnesses: {} [{}])",
            if dry { "[dry-run] " } else { "" },
            result["scope"].as_str().unwrap_or("project"),
            result["target_dir"].as_str().unwrap_or("."),
            if harnesses.is_empty() { "none (installed canonical .agents/skills)".into() } else { harnesses.join(", ") },
            det,
        );
        if let Some(dir) = result["canonical_skills_dir"].as_str()
            && result["skills"].as_array().is_some_and(|a| !a.is_empty())
        {
            println!("  skills ({}) -> {dir}", setup::BUNDLED_SKILLS.len());
            for h in &harnesses {
                println!("    linked -> {h}");
            }
        }
        if let Some(entry) = result["entry_skill"].as_str() {
            println!("  entry skill -> {entry}");
        }
        if let Some(out_dir) = result.get("output_dir").and_then(Value::as_str) {
            println!("  output dir  -> {out_dir}");
        }
        if let Some(mcps) = result["mcp"].as_array() {
            for m in mcps {
                println!(
                    "  mcp [{}] {} ({}) -> {} {}",
                    m["harness"].as_str().unwrap_or(""),
                    m["action"].as_str().unwrap_or(""),
                    m["config_path"].as_str().unwrap_or(""),
                    m["command"].as_str().unwrap_or(""),
                    m["args"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" ")).unwrap_or_default(),
                );
            }
        }
        if let Some(steps) = result["next_steps"].as_array() {
            println!("\nNext steps:");
            for s in steps {
                if let Some(txt) = s.as_str() {
                    println!("  - {txt}");
                }
            }
        }
    } else if let Some(ptr) = &g.get {
        if let Some(v) = result.pointer(ptr) {
            match v {
                Value::String(s) => println!("{s}"),
                other => println!("{other}"),
            }
        }
    } else if pretty {
        println!("{}", serde_json::to_string_pretty(result).unwrap());
    } else {
        println!("{}", serde_json::to_string(result).unwrap());
    }
}

fn resolve_target_dir(raw: Option<PathBuf>) -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match raw {
        Some(p) => {
            let abs = if p.is_absolute() { p } else { cwd.join(p) };
            artpop_service::config::normalize(&abs)
        }
        None => artpop_service::config::normalize(&cwd),
    }
}

fn run_generate_cli(g: &Global, a: GenerateArgs) -> i32 {
    let prompt = a.prompt.join(" ").trim().to_string();
    if prompt.is_empty() {
        eprintln!("error: description must not be empty (example: uvx artpop-rust generate 'an ancient globular cluster observed with the Roman Space Telescope').");
        return 2;
    }
    if let Some(ref out_p) = a.output
        && let Err(e) = generate::validate_output_arg(out_p)
    {
        eprintln!("error: {e}");
        return 2;
    }
    let cfg = config(g);
    let data_dir = cfg.data_dir.clone();
    let artifact_dir = cfg.artifact_root.clone();
    let svc = Service::new(cfg);
    let installed_datasets = svc
        .execute("data.list", json!({ "schema_version": "1" }))
        .result
        .as_ref()
        .and_then(|r| r.get("registered"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|d| generate::InstalledDataset {
                    dataset_id: d["dataset_id"].as_str().unwrap_or("?").to_string(),
                    version: d["version"].as_str().unwrap_or("?").to_string(),
                    photometric_system: d["photometric_system"].as_str().unwrap_or("?").to_string(),
                    files: d["files"].as_u64().unwrap_or(0),
                    complete: d["complete"].as_bool().unwrap_or(false),
                })
                .collect()
        })
        .unwrap_or_default();

    let cwd = std::env::current_dir()
        .map(|p| artpop_service::config::normalize(&p))
        .unwrap_or_else(|_| PathBuf::from("."));
    let exe = std::env::current_exe().ok();
    let (cli_cmd, is_uvx) = setup::resolve_cli_command(exe.as_deref());

    let opts = generate::GenerateOptions {
        prompt,
        output: a.output,
        fits: a.fits,
        workspace: a.workspace,
        cwd,
        home: user_home_dir().ok(),
        cli_cmd,
        is_uvx,
        data_dir,
        artifact_dir,
        installed_datasets,
    };
    let (md, payload) = generate::render_brief(&opts);

    if let Some(ref ptr) = g.get {
        match payload.pointer(ptr) {
            Some(Value::String(s)) => {
                println!("{s}");
                0
            }
            Some(other) => {
                println!("{other}");
                0
            }
            None => {
                eprintln!("--get: no value at {ptr}");
                2
            }
        }
    } else if g.format == Some(Format::Json) {
        if g.pretty || std::io::stdout().is_terminal() {
            println!("{}", serde_json::to_string_pretty(&payload).unwrap());
        } else {
            println!("{}", serde_json::to_string(&payload).unwrap());
        }
        0
    } else {
        print!("{md}");
        0
    }
}

fn run_init_cli(g: &Global, a: InitArgs) -> i32 {
    let home = match user_home_dir() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("error: {e}");
            return 5;
        }
    };
    let target = resolve_target_dir(a.dir);
    let scope = if a.global { setup::Scope::Global } else { setup::Scope::Project };
    if scope == setup::Scope::Project && !a.dry_run
        && let Err(e) = std::fs::create_dir_all(&target)
    {
        eprintln!("init failed: create {}: {e}", target.display());
        return 5;
    }
    let out_dir = target.join("output");
    if scope == setup::Scope::Project && !a.dry_run
        && let Err(e) = std::fs::create_dir_all(&out_dir)
    {
        eprintln!("init failed: create {}: {e}", out_dir.display());
        return 5;
    }
    let exe = std::env::current_exe().ok();
    let (agents, auto_detect) = parse_agent_targets(&a.agent);
    let opts = setup::SetupOptions {
        agents,
        auto_detect,
        scope,
        install_skills: true,
        configure_mcp: a.with_mcp,
        custom_skills_dir: None,
        mcp_command: setup::McpCommandMode::Auto,
        mcp_profile_full: false,
        copy_skills: a.copy,
        dry_run: a.dry_run,
    };
    match setup::run_setup_with_roots(&home, &target, exe.as_deref(), &opts) {
        Ok(mut res) => {
            if scope == setup::Scope::Project {
                res["output_dir"] = json!(out_dir);
            }
            print_setup_summary(g, &res);
            0
        }
        Err(e) => {
            eprintln!("init failed: {e}");
            5
        }
    }
}

fn run_setup_cli(g: &Global, a: SetupArgs) -> i32 {
    let home = match user_home_dir() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("error: {e}");
            return 5;
        }
    };
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let exe = std::env::current_exe().ok();
    let (agents, auto_detect) = parse_agent_targets(&a.agent);
    let opts = setup::SetupOptions {
        agents,
        auto_detect,
        scope: match a.scope {
            ScopeArg::Global => setup::Scope::Global,
            ScopeArg::Project => setup::Scope::Project,
        },
        install_skills: !a.no_skills,
        configure_mcp: !a.no_mcp,
        custom_skills_dir: a.skills_dir,
        mcp_command: match a.mcp_command {
            McpCmdArg::Auto => setup::McpCommandMode::Auto,
            McpCmdArg::Binary => setup::McpCommandMode::Binary,
            McpCmdArg::Uvx => setup::McpCommandMode::Uvx,
        },
        mcp_profile_full: a.profile == McpProfileArg::Full,
        copy_skills: a.copy,
        dry_run: a.dry_run,
    };
    match setup::run_setup_with_roots(&home, &cwd, exe.as_deref(), &opts) {
        Ok(res) => {
            print_setup_summary(g, &res);
            0
        }
        Err(e) => {
            eprintln!("setup failed: {e}");
            5
        }
    }
}

fn print_bundled_skill(target_name: &str) -> i32 {
    match setup::find_bundled_skill(target_name) {
        Some(s) => {
            if let Some(md) = s.files.iter().find(|f| f.rel_path == "SKILL.md") {
                print!("{}", md.contents);
            }
            0
        }
        None => {
            let avail: Vec<&str> = setup::BUNDLED_SKILLS.iter().map(|s| s.name).collect();
            eprintln!("Unknown skill '{target_name}'. Available skills: {}", avail.join(", "));
            2
        }
    }
}

fn run_skills_cli(g: &Global, action: SkillsAction) -> i32 {
    match action {
        SkillsAction::List => {
            let want_text = matches!(g.format, Some(Format::Text)) || (g.format.is_none() && std::io::stdout().is_terminal() && !g.pretty);
            if want_text {
                for s in setup::BUNDLED_SKILLS {
                    println!("{:24} {}", s.name, s.description);
                }
            } else {
                let items: Vec<Value> = setup::BUNDLED_SKILLS
                    .iter()
                    .map(|s| {
                        json!({
                            "name": s.name,
                            "description": s.description,
                            "files": s.files.iter().map(|f| f.rel_path).collect::<Vec<_>>(),
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&json!({ "skills": items })).unwrap());
            }
            0
        }
        SkillsAction::Show { name, all } => {
            if all {
                for (i, s) in setup::BUNDLED_SKILLS.iter().enumerate() {
                    if i > 0 {
                        println!("\n================================================================================\n");
                    }
                    if let Some(md) = s.files.iter().find(|f| f.rel_path == "SKILL.md") {
                        print!("{}", md.contents);
                    }
                }
                return 0;
            }
            let target_name = name.as_deref().unwrap_or(setup::ENTRY_SKILL_NAME);
            print_bundled_skill(target_name)
        }
        SkillsAction::Install { agent, scope, project, global, path, dir, copy, dry_run } => {
            if project && global {
                eprintln!("error: specify at most one of --project or --global");
                return 2;
            }
            let home = match user_home_dir() {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("error: {e}");
                    return 5;
                }
            };
            let resolved_scope = if global || scope == Some(ScopeArg::Global) {
                setup::Scope::Global
            } else {
                let _ = project;
                setup::Scope::Project
            };
            let target = resolve_target_dir(path);
            if resolved_scope == setup::Scope::Project && !dry_run
                && let Err(e) = std::fs::create_dir_all(&target)
            {
                eprintln!("skills install failed: create {}: {e}", target.display());
                return 5;
            }
            let (agents, auto_detect) = parse_agent_targets(&agent);
            let opts = setup::SetupOptions {
                agents,
                auto_detect,
                scope: resolved_scope,
                install_skills: true,
                configure_mcp: false,
                custom_skills_dir: dir,
                mcp_command: setup::McpCommandMode::Auto,
                mcp_profile_full: false,
                copy_skills: copy,
                dry_run,
            };
            match setup::run_setup_with_roots(&home, &target, None, &opts) {
                Ok(res) => {
                    print_setup_summary(g, &res);
                    0
                }
                Err(e) => {
                    eprintln!("skills install failed: {e}");
                    5
                }
            }
        }
    }
}

fn dir_size_recursive(path: &std::path::Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(path) else { return 0 };
    let mut sum = 0u64;
    for e in rd.flatten() {
        let p = e.path();
        if let Ok(md) = e.metadata() {
            if md.is_dir() {
                sum = sum.saturating_add(dir_size_recursive(&p));
            } else {
                sum = sum.saturating_add(md.len());
            }
        }
    }
    sum
}

fn parse_duration_arg(raw: &str) -> Result<std::time::Duration, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("Duration must not be empty (examples: 30s, 15m, 24h, 7d, 2w).".into());
    }
    let split = s.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(s.len());
    let (num_str, unit) = s.split_at(split);
    let val: f64 = num_str.parse().map_err(|_| format!("Invalid duration '{raw}' (expected e.g. 30s, 15m, 24h, 7d, 2w)."))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!("Duration '{raw}' must be finite and nonnegative."));
    }
    let mult = match unit.to_ascii_lowercase().as_str() {
        "" | "s" | "sec" | "secs" => 1.0,
        "m" | "min" | "mins" => 60.0,
        "h" | "hr" | "hrs" => 3600.0,
        "d" | "day" | "days" => 86_400.0,
        "w" | "wk" | "wks" => 7.0 * 86_400.0,
        other => return Err(format!("Unknown duration unit '{other}' in '{raw}' (use s, m, h, d, or w).")),
    };
    let secs = val * mult;
    if !secs.is_finite() || secs > u64::MAX as f64 {
        return Err(format!("Duration '{raw}' overflows supported range."));
    }
    Ok(std::time::Duration::from_secs_f64(secs))
}

fn entry_mtime(path: &std::path::Path) -> std::time::SystemTime {
    let manifest_mt = path.join("manifest.json").metadata().and_then(|m| m.modified()).ok();
    manifest_mt
        .or_else(|| path.metadata().and_then(|m| m.modified()).ok())
        .unwrap_or(std::time::UNIX_EPOCH)
}

fn is_artifact_id_str(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn collect_artifact_refs(v: &Value, self_id: &str, out: &mut Vec<String>) {
    match v {
        Value::String(s) => {
            if s != self_id && is_artifact_id_str(s) {
                out.push(s.clone());
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_artifact_refs(item, self_id, out);
            }
        }
        Value::Object(map) => {
            for val in map.values() {
                collect_artifact_refs(val, self_id, out);
            }
        }
        _ => {}
    }
}

fn run_clean_cli(g: &Global, dry_run: bool, older_than: Option<&str>, keep_last: Option<usize>, kind_filter: Option<&str>) -> i32 {
    let min_age = match older_than {
        Some(raw) => match parse_duration_arg(raw) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("error: --older-than: {e}");
                return 2;
            }
        },
        None => None,
    };
    let cfg = config(g);
    let objects_dir = cfg.artifact_root.join("objects");
    let staging_dir = cfg.artifact_root.join("staging");
    let now = std::time::SystemTime::now();

    struct CleanEntry {
        path: PathBuf,
        is_dir: bool,
        is_staging: bool,
        artifact_id: Option<String>,
        kind: String,
        bytes: u64,
        mtime: std::time::SystemTime,
        refs: Vec<String>,
    }

    let mut entries: Vec<CleanEntry> = Vec::new();
    for (sub_name, sub) in [("objects", &objects_dir), ("staging", &staging_dir)] {
        if let Ok(rd) = std::fs::read_dir(sub) {
            for e in rd.flatten() {
                let p = e.path();
                let is_dir = p.is_dir();
                let bytes = if is_dir { dir_size_recursive(&p) } else { e.metadata().map(|m| m.len()).unwrap_or(0) };
                let is_staging = sub_name == "staging";
                let (artifact_id, kind, refs) = if is_staging {
                    (None, "staging".to_string(), Vec::new())
                } else {
                    let fallback_id = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| format!("sha256:{n}"));
                    let manifest_val = std::fs::read(p.join("manifest.json"))
                        .ok()
                        .and_then(|b| serde_json::from_slice::<Value>(&b).ok());
                    let id = manifest_val
                        .as_ref()
                        .and_then(|v| v.get("artifact_id").and_then(Value::as_str).map(String::from))
                        .or(fallback_id);
                    let kind = manifest_val
                        .as_ref()
                        .and_then(|v| v.get("kind").and_then(Value::as_str).map(String::from))
                        .unwrap_or_else(|| "unknown".to_string());
                    let mut refs = Vec::new();
                    if let Some(ref mv) = manifest_val {
                        let self_id = id.as_deref().unwrap_or("");
                        if let Some(inputs) = mv.get("inputs") {
                            collect_artifact_refs(inputs, self_id, &mut refs);
                        }
                        if let Some(meta) = mv.get("metadata") {
                            collect_artifact_refs(meta, self_id, &mut refs);
                        }
                        refs.sort();
                        refs.dedup();
                    }
                    (id, kind, refs)
                };
                let mtime = entry_mtime(&p);
                entries.push(CleanEntry { path: p, is_dir, is_staging, artifact_id, kind, bytes, mtime, refs });
            }
        }
    }

    // Sort newest-first so `--keep-last N` deterministically protects the N most recent matching object artifacts.
    entries.sort_by(|a, b| b.mtime.cmp(&a.mtime).then_with(|| a.path.cmp(&b.path)));

    let mut kept_by_limit = 0usize;
    let mut remove_flags: Vec<bool> = Vec::with_capacity(entries.len());
    for e in &entries {
        let kind_matches = kind_filter.is_none_or(|k| e.kind.eq_ignore_ascii_case(k));
        let protected_by_keep_last = if !e.is_staging && kind_matches {
            if let Some(n) = keep_last
                && kept_by_limit < n
            {
                kept_by_limit += 1;
                true
            } else {
                false
            }
        } else {
            false
        };
        let age_matches = match min_age {
            None => true,
            Some(d) => now.duration_since(e.mtime).unwrap_or(std::time::Duration::ZERO) >= d,
        };
        remove_flags.push(kind_matches && !protected_by_keep_last && age_matches);
    }

    // Protect the transitive closure of artifacts referenced by any kept artifact
    // (via `inputs` or `metadata`, such as `SmoothProfile::Grid.grid_artifact_id`) so
    // selective pruning never breaks kept sources or observations.
    let mut id_to_idx: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    for (idx, e) in entries.iter().enumerate() {
        if let Some(ref id) = e.artifact_id {
            id_to_idx.insert(id.clone(), idx);
        }
        if !remove_flags[idx] && !e.is_staging {
            queue.push_back(idx);
        }
    }
    let mut protected_referenced = 0usize;
    while let Some(idx) = queue.pop_front() {
        for r in &entries[idx].refs {
            if let Some(&dep_idx) = id_to_idx.get(r)
                && remove_flags[dep_idx]
            {
                remove_flags[dep_idx] = false;
                protected_referenced += 1;
                queue.push_back(dep_idx);
            }
        }
    }

    let mut removed_objects = 0usize;
    let mut reclaimed_bytes = 0u64;
    let mut kept_entries = 0usize;
    let mut kept_bytes = 0u64;
    let mut by_kind: std::collections::BTreeMap<String, (usize, u64)> = std::collections::BTreeMap::new();

    for (e, remove) in entries.into_iter().zip(remove_flags) {
        if remove {
            let slot = by_kind.entry(e.kind).or_insert((0, 0));
            slot.0 += 1;
            slot.1 = slot.1.saturating_add(e.bytes);
            reclaimed_bytes = reclaimed_bytes.saturating_add(e.bytes);
            removed_objects += 1;
            if !dry_run {
                if e.is_dir {
                    let _ = std::fs::remove_dir_all(&e.path);
                } else {
                    let _ = std::fs::remove_file(&e.path);
                }
            }
        } else {
            kept_entries += 1;
            kept_bytes = kept_bytes.saturating_add(e.bytes);
        }
    }
    let by_kind_json: serde_json::Map<String, Value> = by_kind
        .iter()
        .map(|(k, (count, bytes))| (k.clone(), json!({ "count": count, "bytes": bytes })))
        .collect();
    let summary = json!({
        "dry_run": dry_run,
        "artifact_root": cfg.artifact_root,
        "filters": { "older_than": older_than, "keep_last": keep_last, "kind": kind_filter },
        "removed_entries": removed_objects,
        "reclaimed_bytes": reclaimed_bytes,
        "kept_entries": kept_entries,
        "kept_bytes": kept_bytes,
        "protected_referenced_entries": protected_referenced,
        "by_kind": by_kind_json,
    });
    let want_text = matches!(g.format, Some(Format::Text)) || (g.format.is_none() && std::io::stdout().is_terminal() && g.get.is_none() && !g.pretty);
    if want_text {
        println!(
            "{}artpop-rust clean: {} removed ({}), {} kept ({}{} ) in {}",
            if dry_run { "[dry-run] " } else { "" },
            removed_objects,
            fmt_bytes(reclaimed_bytes),
            kept_entries,
            fmt_bytes(kept_bytes),
            if protected_referenced > 0 { format!(", {protected_referenced} protected by references") } else { String::new() },
            cfg.artifact_root.display()
        );
        for (kind, (count, bytes)) in &by_kind {
            println!("  {kind:<16} {count:>4} entries  ({})", fmt_bytes(*bytes));
        }
    } else if g.pretty || std::io::stdout().is_terminal() {
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    } else {
        println!("{}", serde_json::to_string(&summary).unwrap());
    }
    0
}

fn infer_filter_from_filename_or_cards(path: &std::path::Path, cards: &[String]) -> Option<(String, f64)> {
    // 1. Check FITS FILTER / BANDPASS header cards first (`KEY     = 'VAL' / comment`).
    for card in cards {
        if let Some((lhs, rhs)) = card.split_once('=') {
            let key = lhs.trim();
            if key.eq_ignore_ascii_case("FILTER") || key.eq_ignore_ascii_case("BANDPASS") || key.eq_ignore_ascii_case("FILTNAM") {
                let raw = rhs.split('/').next().unwrap_or(rhs).trim().trim_matches('\'').trim();
                if let Some(wl) = artpop_io::preview::filter_wavelength_um(raw) {
                    return Some((raw.to_string(), wl));
                }
            }
        }
    }
    // 2. Scan alphanumeric tokens in filename stem (e.g. `M13_hero_sim_F062.fits` -> `F062`).
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    for tok in stem.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 3
            && let Some(wl) = artpop_io::preview::filter_wavelength_um(tok)
        {
            return Some((tok.to_string(), wl));
        }
    }
    None
}

fn run_rgb_cli(g: &Global, a: RgbCliArgs) -> i32 {
    use artpop_io::preview::{BandInput, Origin, WhiteBalance, filter_wavelength_um, render_multiband_rgb};
    use artpop_service::ops::image::{RgbPreset, resolve_rgb_preset};

    let preset = match a.preset {
        RgbPresetArg::Cluster => RgbPreset::Cluster,
        RgbPresetArg::Galaxy => RgbPreset::Galaxy,
        RgbPresetArg::WideMosaic => RgbPreset::WideMosaic,
        RgbPresetArg::Lupton => RgbPreset::Lupton,
    };
    let (def_q, def_stretch, mut adv) = resolve_rgb_preset(Some(preset));
    let q = a.q.unwrap_or(def_q);
    let stretch = a.stretch.unwrap_or(def_stretch);
    if a.stretch.is_some() || a.no_auto_stretch {
        adv.auto_stretch = false;
    }

    if let Some(ref hr) = a.hue_range {
        let parts: Vec<&str> = hr.split(',').collect();
        if parts.len() != 2 {
            eprintln!("error: --hue-range expects BLUE,RED (e.g. 240,15)");
            return 2;
        }
        let (Ok(h0), Ok(h1)) = (parts[0].trim().parse::<f64>(), parts[1].trim().parse::<f64>()) else {
            eprintln!("error: invalid numbers in --hue-range '{hr}'");
            return 2;
        };
        adv.hue_range = Some([h0, h1]);
    }
    if let Some(h) = a.hdr {
        adv.hdr_diffuse_strength = if h > 0.0 { Some(h) } else { None };
    }
    if let Some(hs) = a.hdr_scale {
        adv.hdr_diffuse_scale = Some(hs);
    }
    if let Some(s) = a.saturation {
        adv.saturation = Some(s);
    }
    if let Some(gm) = a.gamma {
        adv.gamma = Some(gm);
    }
    if let Some(cs) = a.chroma_sigma {
        adv.chroma_sigma = Some(cs);
    }
    if let Some(ns) = a.neutral_shadows {
        adv.neutral_shadows = if ns > 0.0 { Some(ns) } else { None };
    }
    if let Some(wb) = a.wb {
        adv.white_balance = match wb {
            RgbWbArg::Stars => Some(WhiteBalance::Stars { percentile_low: 25.0, percentile_high: 90.0 }),
            RgbWbArg::Percentile => Some(WhiteBalance::Percentile { q: 99.0 }),
            RgbWbArg::None => None,
        };
    }
    if a.no_psf_match {
        adv.psf_match_chroma = false;
    }
    if a.no_auto_sky {
        adv.auto_sky = false;
    }
    if let Some(ref cr) = a.crop {
        let parts: Vec<&str> = cr.split(',').collect();
        if parts.len() != 4 {
            eprintln!("error: --crop expects X0,Y0,WIDTH,HEIGHT (e.g. 100,200,512,512)");
            return 2;
        }
        let nums: Result<Vec<usize>, _> = parts.iter().map(|p| p.trim().parse::<usize>()).collect();
        match nums {
            Ok(v) => adv.crop = Some(artpop_io::preview::CropRegion { x0: v[0], y0: v[1], width: v[2], height: v[3] }),
            Err(_) => {
                eprintln!("error: invalid integers in --crop '{cr}'");
                return 2;
            }
        }
    }
    if a.bit_depth != 8 && a.bit_depth != 16 {
        eprintln!("error: --bit-depth must be 8 or 16");
        return 2;
    }
    adv.bit_depth = Some(a.bit_depth);

    let mut loaded = Vec::with_capacity(a.bands.len());
    let mut labels = Vec::with_capacity(a.bands.len());
    let mut wavelengths = Vec::with_capacity(a.bands.len());
    let mut known_sigs = Vec::with_capacity(a.bands.len());
    let mut svc_opt: Option<Service> = None;
    for raw in &a.bands {
        let (explicit_band, spec_str) = match raw.split_once('=') {
            Some((b, p)) if !b.contains('/') && !b.contains('\\') && !b.contains('.') && !b.contains(':') => (Some(b.trim()), p),
            _ => (None, raw.as_str()),
        };
        if spec_str.starts_with("sha256:") {
            let svc = svc_opt.get_or_insert_with(|| Service::new(config(g)));
            let l = match svc.store.load(spec_str, "/bands", &["image", "observation", "psf", "spatial_grid"]) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("error loading artifact {spec_str}: {}", e.message);
                    return 3;
                }
            };
            let member = match l.manifest.kind.as_str() {
                "observation" => "image",
                "psf" => "kernel",
                "spatial_grid" => "weights",
                _ => "image",
            };
            let img = match artpop_service::codec::read_image(&l, member) {
                Ok(im) => im,
                Err(e) => {
                    eprintln!("error reading artifact {spec_str} plane '{member}': {}", e.message);
                    return 5;
                }
            };
            let known_sig = if l.manifest.kind == "observation" && l.manifest.metadata.get("kind").and_then(Value::as_str) == Some("artificial") {
                match (
                    l.manifest.metadata.get("sky_counts").and_then(Value::as_f64),
                    l.manifest.metadata.get("read_noise").and_then(Value::as_f64),
                    l.manifest.metadata.get("calibration").and_then(Value::as_f64),
                ) {
                    (Some(sky), Some(rn), Some(cal)) if sky + rn * rn >= 0.0 => Some(cal.abs() * (sky + rn * rn).sqrt()),
                    _ => None,
                }
            } else {
                None
            };
            let meta_bp = l.manifest.metadata.get("bandpass").and_then(Value::as_str);
            let (label, wl) = if let Some(bp) = explicit_band {
                (bp.to_string(), filter_wavelength_um(bp))
            } else if let Some(bp) = meta_bp {
                (bp.to_string(), filter_wavelength_um(bp))
            } else {
                (spec_str.to_string(), None)
            };
            loaded.push(img);
            labels.push(label);
            wavelengths.push(wl);
            known_sigs.push(known_sig);
            continue;
        }
        let path = PathBuf::from(spec_str);
        let fits = match artpop_io::fits::read_image(&path, a.hdu, None) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("error reading {}: {}", path.display(), e.message);
                return 5;
            }
        };
        let (label, wl) = if let Some(bp) = explicit_band {
            (bp.to_string(), filter_wavelength_um(bp))
        } else if let Some((bp, wl)) = infer_filter_from_filename_or_cards(&path, &fits.cards) {
            (bp, Some(wl))
        } else {
            (path.file_name().and_then(|s| s.to_str()).unwrap_or("band").to_string(), None)
        };
        loaded.push(fits.image);
        labels.push(label);
        wavelengths.push(wl);
        known_sigs.push(None);
    }

    let band_inputs: Vec<BandInput<'_>> = loaded
        .iter()
        .enumerate()
        .map(|(i, img)| BandInput { image: img, scale: 1.0, wavelength_um: wavelengths[i], hue_deg: None, known_sky_sigma: known_sigs[i], label: Some(labels[i].as_str()) })
        .collect();
    let identity_3band = matches!(preset, RgbPreset::Lupton) && band_inputs.len() == 3 && adv.hue_range.is_none();
    let (png, diag) = match render_multiband_rgb(&band_inputs, identity_3band, q, stretch, 0.0, Origin::Lower, a.max_size.clamp(16, 8192), &adv) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("rgb render error: {}", e.message);
            return 2;
        }
    };
    if let Some(parent) = a.output.parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        eprintln!("error creating directory {}: {e}", parent.display());
        return 5;
    }
    if let Err(e) = std::fs::write(&a.output, &png) {
        eprintln!("error writing {}: {e}", a.output.display());
        return 5;
    }
    let summary = json!({
        "output": a.output,
        "bytes": png.len(),
        "bands": labels,
        "wavelengths_um": wavelengths,
        "preset": preset,
        "q": q,
        "stretch": diag.resolved_stretch,
        "diagnostics": diag,
    });
    if g.format == Some(Format::Text) {
        println!(
            "wrote {} ({}x{}, {} bands [{}], {:.1} KiB)",
            a.output.display(),
            diag.width,
            diag.height,
            diag.num_bands,
            labels.join(", "),
            png.len() as f64 / 1024.0
        );
    } else {
        let pretty = g.pretty || std::io::stdout().is_terminal();
        if pretty {
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        } else {
            println!("{}", serde_json::to_string(&summary).unwrap());
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_command_definition_is_valid() {
        Cli::command().debug_assert();
    }
}
