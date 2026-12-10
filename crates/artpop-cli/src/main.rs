//! `artpop-rust`: CLI adapter over the shared operation registry.
//!
//! stdout carries exactly one JSON result envelope per operation (or streaming
//! JSONL in `batch` mode); diagnostics go to stderr. Exit codes follow the
//! contract: 0 ok, 2 validation, 3 missing data, 4 resource limit, 5 I/O/network,
//! 6 numerical, 7 job conflict, 130 cancelled, 1 internal.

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
  artpop-rust operations [DOMAIN]                       List all 68 operations (or filter by domain)
  artpop-rust <domain> --help                           List operations in a domain (e.g. `population --help`)
  artpop-rust <domain> <action> --help                  Show fields, defaults, and example for any operation
  artpop-rust example <operation>                       Print a ready-to-run JSON request for any operation
  artpop-rust population build --input pop.json --seed 42 --format text
  artpop-rust batch --input -                           Stream JSONL requests over one warm cached process
  artpop-rust mcp serve --artifact-dir ./art            Start the MCP stdio server for AI agents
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
    /// Output format for results.
    #[arg(long, global = true, value_enum, default_value_t = Format::Json)]
    format: Format,
    /// Pretty-print JSON (default when stdout is a terminal).
    #[arg(long, global = true)]
    pretty: bool,
    /// Disable network access (data.fetch fails with NETWORK_ERROR).
    #[arg(long, global = true)]
    offline: bool,
    /// Print only this JSON pointer of the envelope (strings unquoted), e.g.
    /// `--get /result/population_artifact_id`; the exit code still reflects the status.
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
        /// Tool surface advertised by `tools/list`: `core` (curated 21-tool subset, default) or `full` (all 69).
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

fn emit(g: &Global, v: &Value) {
    let pretty = g.pretty || std::io::stdout().is_terminal();
    let mut out = std::io::stdout().lock();
    if let Some(ptr) = &g.get {
        if v["status"] == "error" {
            let _ = writeln!(out, "{}", serde_json::to_string(v).unwrap());
            return;
        }
        match v.pointer(ptr) {
            Some(Value::String(s)) => {
                let _ = writeln!(out, "{s}");
            }
            Some(other) => {
                let _ = writeln!(out, "{other}");
            }
            None => eprintln!("--get: no value at {ptr}"),
        }
        return;
    }
    if g.format == Format::Text {
        let _ = writeln!(out, "{}", text_summary(v));
    } else if pretty {
        let _ = writeln!(out, "{}", serde_json::to_string_pretty(v).unwrap());
    } else {
        let _ = writeln!(out, "{}", serde_json::to_string(v).unwrap());
    }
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
            emit(g, &serde_json::to_value(&env).unwrap());
            env.exit_code()
        }
        Err((msg, path)) => {
            emit(g, &error_envelope(operation, "INVALID_PARAMETER", &msg, &path));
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
                g.format = match take(flag)?.as_str() {
                    "json" => Format::Json,
                    "text" => Format::Text,
                    other => return Err(format!("Unknown format '{other}' (json or text).")),
                }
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

fn run_batch_lines<R: BufRead>(g: &Global, svc: &Service, reader: R, continue_on_error: bool) -> i32 {
    let mut out = std::io::stdout().lock();
    let mut worst = 0;
    for (n, line_res) in reader.lines().enumerate() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                let env = error_envelope("batch", "IO_ERROR", &format!("Cannot read batch input: {e}"), "");
                let _ = writeln!(out, "{}", serde_json::to_string(&env).unwrap());
                let _ = out.flush();
                return 5;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let env = match serde_json::from_str::<Value>(&line) {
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
                    _ => error_envelope("batch", "INVALID_PARAMETER", &format!("Line {} needs \"operation\" and \"request\".", n + 1), ""),
                }
            }
            Err(e) => error_envelope("batch", "INVALID_PARAMETER", &format!("Line {} is not JSON: {e}", n + 1), ""),
        };
        if g.format == Format::Text {
            let _ = writeln!(out, "{}", text_summary(&env));
        } else {
            let _ = writeln!(out, "{}", serde_json::to_string(&env).unwrap());
        }
        let _ = out.flush();
        if env["status"] == "error" {
            worst = 2;
            if !continue_on_error {
                break;
            }
        }
    }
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
                for d in ops {
                    println!("{:28} {:34} {}", d.id, d.mcp_name(), d.summary);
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
        Command::Batch { input, continue_on_error } => {
            let svc = Service::new(config(&g));
            if input == "-" {
                let stdin = std::io::stdin();
                run_batch_lines(&g, &svc, stdin.lock(), continue_on_error)
            } else {
                match std::fs::File::open(&input) {
                    Ok(f) => run_batch_lines(&g, &svc, std::io::BufReader::new(f), continue_on_error),
                    Err(e) => {
                        let env = error_envelope("batch", "IO_ERROR", &format!("Cannot open {input}: {e}"), "/input");
                        emit(&g, &env);
                        5
                    }
                }
            }
        }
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
                let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "artpop-rust".into());
                let mut args = vec!["mcp".to_string(), "serve".to_string()];
                if profile == McpProfileArg::Full {
                    args.push("--profile".into());
                    args.push("full".into());
                }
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
                                "artpop": {
                                    "command": exe,
                                    "args": args
                                }
                            }
                        });
                        println!("{}", serde_json::to_string_pretty(&snippet).unwrap());
                    }
                    McpConfigStyle::Toml => {
                        let quoted_args: Vec<String> = args.iter().map(|a| serde_json::to_string(a).unwrap()).collect();
                        println!("[mcp_servers.artpop]");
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
