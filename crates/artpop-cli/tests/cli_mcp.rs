//! Adapter tests: CLI stream/exit-code contract, durable jobs, and an MCP
//! client session (official rmcp SDK) producing the same artifacts as the CLI.

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_artpop-rust");

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("artpop-cli-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run `artpop-rust invoke OP` with a JSON request on stdin.
fn invoke(dir: &Path, op: &str, req: Value) -> (i32, Value, String) {
    let mut child = Command::new(BIN)
        .args(["--artifact-dir", dir.join("art").to_str().unwrap(), "--data-dir", dir.join("models").to_str().unwrap(), "invoke", op, "--input", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child.stdin.take().unwrap().write_all(req.to_string().as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 1, "exactly one JSON document on stdout: {stdout}");
    (out.status.code().unwrap(), serde_json::from_str(&stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
}

fn sample_request() -> Value {
    json!({ "schema_version": "1", "imf": { "kind": "kroupa" }, "count": 1000, "execution": { "seed": "00000000000000aa" } })
}

#[test]
fn exit_codes_and_clean_streams() {
    let d = Dir::new("exit");
    let (code, env, stderr) = invoke(&d.0, "imf.sample", sample_request());
    assert_eq!((code, env["status"].as_str().unwrap()), (0, "completed"));
    assert!(stderr.is_empty());
    let masses = env["result"]["masses_artifact_id"].clone();
    let (code, env, _) = invoke(&d.0, "imf.sample", json!({ "schema_version": "1", "count": 10 }));
    assert_eq!((code, env["error"]["path"].as_str().unwrap()), (2, "/execution/seed"));
    let (code, env, _) = invoke(&d.0, "isochrone.mist", json!({ "schema_version": "1", "log_age_yr": 9, "feh": 0, "photometric_systems": ["LSST"] }));
    assert_eq!((code, env["error"]["code"].as_str().unwrap()), (3, "DATA_MISSING"));
    let (code, env, _) = invoke(&d.0, "imf.sample", json!({ "schema_version": "1", "count": 1_000_000_000u64, "execution": { "seed": "0000000000000001", "max_stars": 100 } }));
    assert_eq!((code, env["error"]["code"].as_str().unwrap()), (4, "RESOURCE_LIMIT"));
    // Domain form with --set and --seed builds the same request as invoke.
    let out = Command::new(BIN).args(["--artifact-dir", d.0.join("art").to_str().unwrap(), "imf", "sample", "--set", "count=1000", "--set", "imf={\"kind\":\"kroupa\"}", "--seed", "00000000000000aa"]).output().unwrap();
    let env2: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(env2["result"]["masses_artifact_id"], masses);
}

fn wait_for(d: &Path, job: &str, states: &[&str], timeout: Duration) -> Value {
    let start = Instant::now();
    loop {
        let (_, st, _) = invoke(d, "job.status", json!({ "schema_version": "1", "job_id": job }));
        let s = st["result"]["job"]["state"].as_str().unwrap_or("").to_string();
        if states.contains(&s.as_str()) {
            return st;
        }
        assert!(start.elapsed() < timeout, "job {job} stuck in {s}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn slow_psf() -> Value {
    // Adaptive 2D quadrature over 401x401 pixels: seconds of CPU, little memory.
    json!({ "schema_version": "1", "kind": "moffat", "fwhm": { "value": 40, "unit": "pixel" }, "width": 401, "height": 401, "mode": "integrate", "integration_rel_tol": 1e-13 })
}

fn long_psf() -> Value {
    // Brute-force oversampling (401 x 401 pixels x 400^2 sub-samples, about
    // 2.6e10 evaluations): minutes of CPU in any build profile, so the job is
    // still running when the test kills its worker. It never completes here.
    json!({ "schema_version": "1", "kind": "moffat", "fwhm": { "value": 40, "unit": "pixel" }, "width": 401, "height": 401, "mode": "oversample", "factor": 400 })
}

#[test]
fn jobs_complete_dedupe_conflict_and_cancel() {
    let d = Dir::new("jobs");
    let (code, sub, _) = invoke(&d.0, "job.submit", json!({ "schema_version": "1", "operation": "imf.sample", "request": sample_request(), "idempotency_key": "k1" }));
    assert_eq!(code, 0, "{sub}");
    let job = sub["result"]["job_id"].as_str().unwrap().to_string();
    let (_, again, _) = invoke(&d.0, "job.submit", json!({ "schema_version": "1", "operation": "imf.sample", "request": sample_request(), "idempotency_key": "k1" }));
    assert_eq!(again["result"]["job_id"], job.as_str());
    assert_eq!(again["result"]["reused"], true);
    let mut other = sample_request();
    other["count"] = json!(2000);
    let (code, conflict, _) = invoke(&d.0, "job.submit", json!({ "schema_version": "1", "operation": "imf.sample", "request": other, "idempotency_key": "k1" }));
    assert_eq!((code, conflict["error"]["code"].as_str().unwrap()), (7, "IDEMPOTENCY_CONFLICT"));
    wait_for(&d.0, &job, &["succeeded"], Duration::from_secs(60));
    let (_, res, _) = invoke(&d.0, "job.result", json!({ "schema_version": "1", "job_id": job }));
    let direct = invoke(&d.0, "imf.sample", sample_request()).1;
    assert_eq!(res["result"]["envelope"]["result"]["masses_artifact_id"], direct["result"]["masses_artifact_id"]);

    // Cancellation: no PSF artifact may be published.
    let (_, sub, _) = invoke(&d.0, "job.submit", json!({ "schema_version": "1", "operation": "psf.build", "request": slow_psf() }));
    let job = sub["result"]["job_id"].as_str().unwrap().to_string();
    wait_for(&d.0, &job, &["running"], Duration::from_secs(30));
    let (_, c, _) = invoke(&d.0, "job.cancel", json!({ "schema_version": "1", "job_id": job }));
    assert_eq!(c["result"]["cancel_requested"], true);
    let st = wait_for(&d.0, &job, &["cancelled", "succeeded"], Duration::from_secs(60));
    assert_eq!(st["result"]["job"]["state"], "cancelled");
    let (code, r, _) = invoke(&d.0, "job.result", json!({ "schema_version": "1", "job_id": job }));
    assert_eq!((code, r["error"]["code"].as_str().unwrap()), (130, "CANCELLED"));
    let (_, list, _) = invoke(&d.0, "artifact.list", json!({ "schema_version": "1", "kind": "psf" }));
    assert_eq!(list["result"]["total"], 0);
}

#[test]
fn killed_worker_is_reported_interrupted() {
    let d = Dir::new("interrupt");
    let (_, sub, _) = invoke(&d.0, "job.submit", json!({ "schema_version": "1", "operation": "psf.build", "request": long_psf() }));
    let job = sub["result"]["job_id"].as_str().unwrap().to_string();
    let st = wait_for(&d.0, &job, &["running"], Duration::from_secs(30));
    let pid = st["result"]["job"]["worker_pid"].as_u64().unwrap();
    #[cfg(unix)]
    Command::new("kill").args(["-9", &pid.to_string()]).status().unwrap();
    #[cfg(windows)]
    Command::new("taskkill").args(["/F", "/PID", &pid.to_string()]).status().unwrap();
    let st = wait_for(&d.0, &job, &["interrupted"], Duration::from_secs(30));
    assert_eq!(st["result"]["resumable"], false);
    let (code, r, _) = invoke(&d.0, "job.result", json!({ "schema_version": "1", "job_id": job }));
    assert_eq!((code, r["error"]["code"].as_str().unwrap()), (7, "JOB_NOT_READY"));
}

#[tokio::test(flavor = "multi_thread")]
async fn mcp_session_matches_cli_artifacts() {
    use rmcp::ServiceExt;
    use rmcp::model::{CallToolRequestParams, ReadResourceRequestParams};
    use rmcp::transport::{ConfigureCommandExt, TokioChildProcess};
    let d = Dir::new("mcp");
    let art = d.0.join("mcp-art");
    let transport = TokioChildProcess::new(tokio::process::Command::new(BIN).configure(|c| {
        c.args(["--artifact-dir", art.to_str().unwrap(), "mcp", "serve", "--profile", "full"]);
    }))
    .unwrap();
    let client = ().serve(transport).await.unwrap();
    let info = client.peer_info().unwrap();
    assert_eq!(info.server_info.as_ref().unwrap().name, "artpop-rust");
    let tools = client.list_all_tools().await.unwrap();
    assert_eq!(tools.len(), 69);
    let t = tools.iter().find(|t| t.name == "artpop_population_build").unwrap();
    assert!(t.output_schema.is_some());
    assert_eq!(t.input_schema["additionalProperties"], json!(false));

    let args = sample_request().as_object().unwrap().clone();
    let r = client.call_tool(CallToolRequestParams::new("artpop_imf_sample").with_arguments(args)).await.unwrap();
    assert_eq!(r.is_error, Some(false));
    let env = r.structured_content.unwrap();
    let cli = invoke(&d.0, "imf.sample", sample_request()).1;
    assert_eq!(env["result"]["masses_artifact_id"], cli["result"]["masses_artifact_id"], "same request => same content-addressed artifact via MCP and CLI");

    let bad = client.call_tool(CallToolRequestParams::new("artpop_imf_sample").with_arguments(json!({ "schema_version": "1", "count": 5 }).as_object().unwrap().clone())).await.unwrap();
    assert_eq!(bad.is_error, Some(true));
    assert_eq!(bad.structured_content.unwrap()["error"]["path"], "/execution/seed");

    // MCP file access is confined to configured roots.
    let outside = client
        .call_tool(CallToolRequestParams::new("artpop_artifact_export").with_arguments(json!({ "schema_version": "1", "artifact_id": env["result"]["masses_artifact_id"], "destination": "/etc/artpop-should-not-write.csv", "format": "csv" }).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(outside.is_error, Some(true));

    let caps = client.read_resource(ReadResourceRequestParams::new("artpop://capabilities")).await.unwrap();
    assert!(!caps.contents.is_empty());
    let manifest_uri = format!("artpop://artifacts/{}/manifest", env["result"]["masses_artifact_id"].as_str().unwrap());
    assert!(!client.read_resource(ReadResourceRequestParams::new(manifest_uri)).await.unwrap().contents.is_empty());
    client.cancel().await.unwrap();
}

/// Raw JSON-RPC over stdio: legacy `initialize` lifecycles and the 2026-07-28
/// stateless `server/discover` lifecycle are negotiated separately.
#[test]
fn mcp_protocol_revisions_negotiate() {
    let d = Dir::new("mcp-raw");
    let run = |lines: &[String]| -> Vec<Value> {
        let mut child = Command::new(BIN)
            .args(["--artifact-dir", d.0.join("art").to_str().unwrap(), "mcp", "serve", "--profile", "full"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        use std::io::Write;
        let mut stdin = child.stdin.take().unwrap();
        for l in lines {
            writeln!(stdin, "{l}").unwrap();
        }
        drop(stdin);
        let out = child.wait_with_output().unwrap();
        String::from_utf8(out.stdout).unwrap().lines().map(|l| serde_json::from_str(l).expect("stdout carries only JSON-RPC")).collect()
    };
    for v in ["2024-11-05", "2025-06-18", "2025-11-25"] {
        let msgs = run(&[
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": v, "capabilities": {}, "clientInfo": { "name": "raw", "version": "0" } } }).to_string(),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }).to_string(),
        ]);
        let init = msgs.iter().find(|m| m["id"] == 1).unwrap();
        assert_eq!(init["result"]["protocolVersion"], v);
        assert_eq!(msgs.iter().find(|m| m["id"] == 2).unwrap()["result"]["tools"].as_array().unwrap().len(), 69);
    }
    let meta = json!({ "io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientInfo": { "name": "raw", "version": "0" }, "io.modelcontextprotocol/clientCapabilities": {} });
    let msgs = run(&[
        json!({ "jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": { "_meta": meta } }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": { "_meta": meta, "name": "artpop_imf_integrate", "arguments": { "schema_version": "1", "m_min": 0.1, "m_max": 1.0 } } }).to_string(),
    ]);
    let disc = msgs.iter().find(|m| m["id"] == 1).unwrap();
    assert!(disc["result"]["supportedVersions"].as_array().unwrap().contains(&json!("2026-07-28")));
    let call = msgs.iter().find(|m| m["id"] == 2).unwrap();
    assert_eq!(call["result"]["isError"], false);
    assert!(call["result"]["structuredContent"]["result"]["integral"].as_f64().unwrap() > 0.0);
}

#[test]
fn get_flag_prints_one_field_and_full_errors() {
    let d = Dir::new("get");
    let art = d.0.join("art");
    let run = |args: &[&str]| Command::new(BIN).arg("--artifact-dir").arg(&art).args(args).output().unwrap();
    let out = run(&["imf", "sample", "--set", "count=10", "--seed", "0000000000000001", "--get", "/result/masses_artifact_id"]);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success());
    assert!(text.trim().starts_with("sha256:") && text.lines().count() == 1, "{text}");
    // Missing pointer on success exits non-zero (2) instead of silently yielding an empty string.
    let miss = run(&["imf", "sample", "--set", "count=10", "--seed", "0000000000000001", "--get", "/result/does_not_exist"]);
    assert_eq!(miss.status.code(), Some(2));
    assert!(miss.stdout.is_empty());
    // Error with result pointer prints full error envelope; error with `/error/...` pointer projects it.
    let err = run(&["imf", "sample", "--set", "count=10", "--get", "/result/masses_artifact_id"]);
    assert_eq!(err.status.code(), Some(2));
    let env: Value = serde_json::from_slice(&err.stdout).unwrap();
    assert_eq!(env["error"]["path"], "/execution/seed");
    let err_code = run(&["imf", "sample", "--set", "count=10", "--get", "/error/code"]);
    assert_eq!(err_code.status.code(), Some(2));
    assert_eq!(String::from_utf8(err_code.stdout).unwrap().trim(), "INVALID_PARAMETER");
}

#[test]
fn cli_ergonomics_help_seed_override_example_and_streaming_batch() {
    use std::io::{BufRead, BufReader, Write};
    let d = Dir::new("ergo");
    let art = d.0.join("art");
    let run = |args: &[&str]| Command::new(BIN).arg("--artifact-dir").arg(&art).args(args).output().unwrap();

    // 1. Domain & operation --help work and print schema-driven docs.
    let dom = run(&["population", "--help"]);
    assert!(dom.status.success(), "{}", String::from_utf8_lossy(&dom.stderr));
    let dom_txt = String::from_utf8(dom.stdout).unwrap();
    assert!(dom_txt.contains("build") && dom_txt.contains("photometry"), "{dom_txt}");

    let op_help = run(&["population", "build", "--help"]);
    assert!(op_help.status.success());
    let op_txt = String::from_utf8(op_help.stdout).unwrap();
    assert!(op_txt.contains("normalization") && op_txt.contains("Example JSON"), "{op_txt}");

    // 2. `example` and `mcp config` print valid JSON.
    let ex = run(&["example", "simulate.run"]);
    assert!(ex.status.success());
    let ex_val: Value = serde_json::from_slice(&ex.stdout).unwrap();
    assert_eq!(ex_val["schema_version"], "1");

    let cfg = run(&["mcp", "config"]);
    assert!(cfg.status.success());
    let cfg_val: Value = serde_json::from_slice(&cfg.stdout).unwrap();
    assert!(cfg_val["mcpServers"]["artpop-rust"]["command"].is_string());

    // 3. Human-friendly `--seed 42` equals `--seed 000000000000002a`, and `--random-seed` works.
    let a = run(&["imf", "sample", "--count=500", "--seed", "42", "--get", "/result/masses_artifact_id"]);
    let b = run(&["imf", "sample", "--set", "count=500", "--seed", "000000000000002a", "--get", "/result/masses_artifact_id"]);
    assert!(a.status.success() && b.status.success());
    assert_eq!(a.stdout, b.stdout);

    let rnd = run(&["imf", "sample", "--count=100", "--random-seed", "--format", "text"]);
    assert!(rnd.status.success());
    let rnd_txt = String::from_utf8(rnd.stdout).unwrap();
    assert!(rnd_txt.contains("[completed]") && rnd_txt.contains("ms"), "{rnd_txt}");

    // 4. `--override` overrides an input file field while `--set` still refuses.
    let req_file = d.0.join("req.json");
    std::fs::write(&req_file, r#"{"schema_version":"1","count":100}"#).unwrap();
    let denied = run(&["imf", "sample", "--input", req_file.to_str().unwrap(), "--set", "count=200", "--seed", "1"]);
    assert_eq!(denied.status.code(), Some(2));
    let allowed = run(&["imf", "sample", "--input", req_file.to_str().unwrap(), "--override", "count=200", "--seed", "1"]);
    assert!(allowed.status.success());
    let env: Value = serde_json::from_slice(&allowed.stdout).unwrap();
    assert_eq!(env["result"]["statistics"]["count"], 200);

    // 5. Interactive streaming `batch --input - --ephemeral`: line 1 responds BEFORE stdin closes,
    //    and line 2 reuses line 1's ephemeral artifact from RAM!
    let mut child = Command::new(BIN)
        .args(["--artifact-dir", d.0.join("eph").to_str().unwrap(), "--ephemeral", "batch", "--input", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    writeln!(stdin, "{}", json!({"operation": "imf.sample", "request": {"count": 100, "execution": {"seed": "0000000000000001"}}})).unwrap();
    stdin.flush().unwrap();
    let mut line1 = String::new();
    reader.read_line(&mut line1).unwrap();
    let env1: Value = serde_json::from_str(&line1).unwrap();
    assert_eq!(env1["status"], "completed");
    let mid = env1["result"]["masses_artifact_id"].as_str().unwrap().to_string();
    // Ephemeral store wrote nothing to disk yet!
    assert!(!d.0.join("eph/objects").exists());
    // Line 2 inspects that exact ephemeral artifact from RAM while stdin is still open.
    writeln!(stdin, "{}", json!({"operation": "artifact.inspect", "request": {"artifact_id": mid}})).unwrap();
    stdin.flush().unwrap();
    let mut line2 = String::new();
    reader.read_line(&mut line2).unwrap();
    let env2: Value = serde_json::from_str(&line2).unwrap();
    assert_eq!(env2["status"], "completed");
    assert_eq!(env2["result"]["manifest"]["kind"], "masses");
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[tokio::test(flavor = "multi_thread")]
async fn mcp_prompts_auto_schema_version_and_inline_png() {
    use rmcp::ServiceExt;
    use rmcp::model::{CallToolRequestParams, ContentBlock, GetPromptRequestParams};
    use rmcp::transport::{ConfigureCommandExt, TokioChildProcess};
    let d = Dir::new("mcp-ergo");
    let art = d.0.join("art");
    let transport = TokioChildProcess::new(tokio::process::Command::new(BIN).configure(|c| {
        c.args(["--artifact-dir", art.to_str().unwrap(), "--ephemeral", "mcp", "serve"]);
    }))
    .unwrap();
    let client = ().serve(transport).await.unwrap();

    // Prompts are advertised and readable.
    let prompts = client.list_all_prompts().await.unwrap();
    assert!(prompts.len() >= 4);
    assert!(prompts.iter().any(|p| p.name == "simulate_galaxy"));
    let got = client
        .get_prompt(GetPromptRequestParams::new("simulate_galaxy").with_arguments(json!({"morphology": "plummer"}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert!(!got.messages.is_empty());

    // Omitting `schema_version` auto-defaults to "1", while an invalid version still errors.
    let ok = client
        .call_tool(CallToolRequestParams::new("artpop_imf_integrate").with_arguments(json!({"m_min": 0.1, "m_max": 1.0}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(ok.is_error, Some(false));
    let bad = client
        .call_tool(CallToolRequestParams::new("artpop_imf_integrate").with_arguments(json!({"schema_version": "99", "m_min": 0.1, "m_max": 1.0}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(bad.is_error, Some(true));

    // `image.preview` returns an inline PNG image block alongside structuredContent!
    let eval = client
        .call_tool(
            CallToolRequestParams::new("artpop_spatial_evaluate")
                .with_arguments(json!({"model": {"kind": "gaussian", "x0": 15, "y0": 15, "amplitude": 10.0, "sigma": 4.0}, "grid": {"width": 31, "height": 31}}).as_object().unwrap().clone()),
        )
        .await
        .unwrap();
    assert_eq!(eval.is_error, Some(false));
    let img_id = eval.structured_content.unwrap()["result"]["image_artifact_id"].as_str().unwrap().to_string();
    let pv = client
        .call_tool(CallToolRequestParams::new("artpop_image_preview").with_arguments(json!({"image": {"artifact_id": img_id}}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(pv.is_error, Some(false));
    assert!(
        pv.content.iter().any(|b| matches!(b, ContentBlock::Image(im) if im.mime_type == "image/png" && !im.data.is_empty())),
        "expected inline PNG ContentBlock on artpop_image_preview"
    );
    assert!(prompts.iter().any(|p| p.name == "simulate_roman_cluster"));

    // Integer seed (42) and "random" seed work directly over MCP.
    let int_seed = client
        .call_tool(CallToolRequestParams::new("artpop_imf_sample").with_arguments(json!({"count": 500, "execution": {"seed": 42}}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(int_seed.is_error, Some(false));
    let hex_seed = client
        .call_tool(CallToolRequestParams::new("artpop_imf_sample").with_arguments(json!({"count": 500, "execution": {"seed": "000000000000002a"}}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(
        int_seed.structured_content.unwrap()["result"]["masses_artifact_id"],
        hex_seed.structured_content.unwrap()["result"]["masses_artifact_id"]
    );
    let rnd_seed = client
        .call_tool(CallToolRequestParams::new("artpop_imf_sample").with_arguments(json!({"count": 100, "execution": {"seed": "random"}}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(rnd_seed.is_error, Some(false));
    assert_eq!(rnd_seed.structured_content.unwrap()["provenance"]["seed"].as_str().unwrap().len(), 16);
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn mcp_core_profile_and_config_defaults() {
    use rmcp::ServiceExt;
    use rmcp::model::CallToolRequestParams;
    use rmcp::transport::{ConfigureCommandExt, TokioChildProcess};
    let d = Dir::new("mcp-core");
    let fake_home = d.0.join("home-state");

    // Zero-config `mcp config` emits minimal `args: ["mcp", "serve"]` across json, toml, and command styles.
    let cfg = Command::new(BIN).args(["mcp", "config"]).output().unwrap();
    assert!(cfg.status.success());
    let cfg_val: Value = serde_json::from_slice(&cfg.stdout).unwrap();
    assert_eq!(cfg_val["mcpServers"]["artpop-rust"]["args"], json!(["mcp", "serve"]));

    let toml_out = Command::new(BIN).args(["mcp", "config", "--style", "toml", "--profile", "full"]).output().unwrap();
    assert!(toml_out.status.success());
    let toml_txt = String::from_utf8(toml_out.stdout).unwrap();
    assert!(toml_txt.contains("[mcp_servers.artpop-rust]") && toml_txt.contains("\"--profile\", \"full\""), "{toml_txt}");

    let cmd_out = Command::new(BIN).args(["mcp", "config", "--style", "command"]).output().unwrap();
    assert!(cmd_out.status.success());
    let cmd_txt = String::from_utf8(cmd_out.stdout).unwrap();
    assert!(cmd_txt.trim().ends_with("mcp serve"), "{cmd_txt}");

    // Default `mcp serve` uses `--profile core` (21 tools), defaults data/artifacts to $ARTPOP_HOME,
    // and still executes non-core operations if called directly by name.
    let transport = TokioChildProcess::new(tokio::process::Command::new(BIN).configure(|c| {
        c.env("ARTPOP_HOME", &fake_home);
        c.args(["--ephemeral", "mcp", "serve"]);
    }))
    .unwrap();
    let client = ().serve(transport).await.unwrap();
    let tools = client.list_all_tools().await.unwrap();
    assert_eq!(tools.len(), artpop_mcp::CORE_OPERATIONS.len());
    assert!(tools.iter().any(|t| t.name == "artpop_simulate_run"));
    assert!(tools.iter().any(|t| t.name == "artpop_psf_transform"));
    assert!(tools.iter().any(|t| t.name == "artpop_artifact_import"));
    assert!(tools.iter().any(|t| t.name == "artpop_observe_ideal"));

    // `operations` respects `--format json` vs `--format text`.
    let ops_json = Command::new(BIN).args(["--format", "json", "operations", "image"]).output().unwrap();
    assert!(ops_json.status.success());
    let ops_val: Value = serde_json::from_slice(&ops_json.stdout).unwrap();
    assert_eq!(ops_val["operations"].as_array().unwrap().len(), 7);

    let caps = client
        .call_tool(CallToolRequestParams::new("artpop_system_capabilities").with_arguments(json!({}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(caps.is_error, Some(false));
    let caps_res = &caps.structured_content.unwrap()["result"];
    assert_eq!(caps_res["data_dir"], json!(fake_home.join("data")));
    assert_eq!(caps_res["artifact_root"], json!(fake_home.join("artifacts")));

    let non_core = client
        .call_tool(CallToolRequestParams::new("artpop_imf_integrate").with_arguments(json!({"m_min": 0.1, "m_max": 1.0}).as_object().unwrap().clone()))
        .await
        .unwrap();
    assert_eq!(non_core.is_error, Some(false));
    client.cancel().await.unwrap();
}

fn scrub_harness_env(cmd: &mut Command) -> &mut Command {
    for k in [
        "CURSOR_AGENT",
        "CURSOR_TRACE_ID",
        "CURSOR_SESSION_ID",
        "CURSOR_CLI",
        "CLAUDECODE",
        "CLAUDE_CODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_PROJECT_DIR",
        "CODEX_SANDBOX",
        "CODEX_CI",
        "CODEX_THREAD_ID",
        "CODEX_HOME",
        "OPENCODE",
        "OPENCODE_SESSION",
        "WINDSURF_SESSION",
        "CODEIUM_EDITOR",
        "GEMINI_CLI",
    ] {
        cmd.env_remove(k);
    }
    cmd
}

#[test]
fn init_skills_show_rgb_from_artifacts_and_clean_cli() {
    let d = Dir::new("init-skills-rgb-clean");
    let fake_home = d.0.join("home");
    let proj = d.0.join("artpop-rust-simulation");
    std::fs::create_dir_all(fake_home.join(".claude")).unwrap();

    // 1. `artpop-rust init <dir>` creates project workspace + installs all 5 project-level skills + output dir.
    let mut init_cmd = Command::new(BIN);
    scrub_harness_env(&mut init_cmd);
    let init_out = init_cmd
        .env("HOME", &fake_home)
        .env("CLAUDECODE", "1")
        .args(["init", proj.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(init_out.status.success(), "stderr: {}", String::from_utf8_lossy(&init_out.stderr));
    let init_val: Value = serde_json::from_slice(&init_out.stdout).unwrap();
    assert_eq!(init_val["scope"], "project");
    assert_eq!(init_val["harnesses"], json!(["claude"]));
    assert!(proj.join("output").is_dir());
    assert!(proj.join(".agents/skills/simulate-astro-object/SKILL.md").is_file());
    assert!(proj.join(".claude/skills/simulate-astro-object/SKILL.md").is_file());

    // 2. `artpop-rust skill <name>` and `artpop-rust skills show` print bundled skills directly.
    let skill_out = Command::new(BIN).args(["skill", "simulate-astro-object"]).output().unwrap();
    assert!(skill_out.status.success());
    let skill_txt = String::from_utf8(skill_out.stdout).unwrap();
    assert!(skill_txt.contains("name: simulate-astro-object"), "{skill_txt}");

    let rgb_skill_out = Command::new(BIN).args(["skill", "astro-rgb-rendering"]).output().unwrap();
    assert!(rgb_skill_out.status.success());
    let rgb_skill_txt = String::from_utf8(rgb_skill_out.stdout).unwrap();
    assert!(rgb_skill_txt.contains("name: astro-rgb-rendering"), "{rgb_skill_txt}");

    let bad_skill_out = Command::new(BIN).args(["skill", "does-not-exist"]).output().unwrap();
    assert_eq!(bad_skill_out.status.code(), Some(2));
    let bad_skill_err = String::from_utf8(bad_skill_out.stderr).unwrap();
    assert!(bad_skill_err.contains("simulate-astro-object"), "{bad_skill_err}");

    let show_out = Command::new(BIN).args(["skills", "show"]).output().unwrap();
    assert!(show_out.status.success());
    let show_txt = String::from_utf8(show_out.stdout).unwrap();
    assert_eq!(show_txt, skill_txt);

    // 3. `artpop-rust skills install` defaults to project scope (`--path`).
    let proj2 = d.0.join("proj-default-scope");
    let mut sk_cmd = Command::new(BIN);
    scrub_harness_env(&mut sk_cmd);
    let sk_out = sk_cmd
        .env("HOME", &fake_home)
        .args(["skills", "install", "--path", proj2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(sk_out.status.success(), "stderr: {}", String::from_utf8_lossy(&sk_out.stderr));
    let sk_val: Value = serde_json::from_slice(&sk_out.stdout).unwrap();
    assert_eq!(sk_val["scope"], "project");
    assert_eq!(sk_val["detection_source"], "home_fallback");
    assert!(proj2.join(".agents/skills/simulate-astro-object/SKILL.md").is_file());

    // 4. `artpop-rust rgb` accepts observation `sha256:...` artifact IDs directly (no FITS export needed!)
    //    and `artpop-rust clean` prunes cached artifacts cleanly.
    let art_dir = d.0.join("art-store");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/lsst_feh_m1.00_10gyr_iso.csv");
    let iso_out = Command::new(BIN)
        .args([
            "--artifact-dir",
            art_dir.to_str().unwrap(),
            "isochrone",
            "import",
            "--set",
            "format=csv",
            "--set",
            &format!("path={}", serde_json::to_string(fixture.to_str().unwrap()).unwrap()),
            "--set",
            r#"magnitude_columns={"LSST_g":"LSST_g","LSST_r":"LSST_r","LSST_i":"LSST_i"}"#,
            "--set",
            "magnitude_system=AB",
            "--get",
            "/result/isochrone_artifact_id",
        ])
        .output()
        .unwrap();
    assert!(iso_out.status.success(), "{}", String::from_utf8_lossy(&iso_out.stderr));
    let iso_id = String::from_utf8(iso_out.stdout).unwrap().trim().to_string();

    let sim_req = json!({
        "schema_version": "1",
        "population": { "isochrone": { "artifact_id": iso_id }, "normalization": { "kind": "count", "value": 8000 }, "distance": { "value": 3, "unit": "Mpc" } },
        "source": { "spatial_model": { "kind": "plummer", "scale_radius": { "value": 40, "unit": "pc" } }, "geometry": { "width": 81, "height": 81, "pixel_scale_arcsec": 0.2 } },
        "psf": { "kind": "gaussian", "fwhm": { "value": 0.6, "unit": "arcsec" }, "width": 15, "height": 15 },
        "instrument": { "kind": "physical", "photometric_systems": ["LSST"], "diameter": { "value": 6.4, "unit": "m" }, "read_noise_electrons": 4.0 },
        "observations": [
            { "bandpass": "LSST_g", "exposure_s": 600, "sky_sb_mag_arcsec2": 22.0 },
            { "bandpass": "LSST_r", "exposure_s": 600, "sky_sb_mag_arcsec2": 21.0 },
            { "bandpass": "LSST_i", "exposure_s": 600, "sky_sb_mag_arcsec2": 20.5 }
        ],
        "render": { "kind": "artificial" },
        "execution": { "seed": 42 }
    });
    let mut sim_child = Command::new(BIN)
        .args(["--artifact-dir", art_dir.to_str().unwrap(), "simulate", "run", "--input", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    sim_child.stdin.take().unwrap().write_all(sim_req.to_string().as_bytes()).unwrap();
    let sim_out = sim_child.wait_with_output().unwrap();
    assert!(sim_out.status.success(), "{}", String::from_utf8_lossy(&sim_out.stderr));
    let sim_val: Value = serde_json::from_slice(&sim_out.stdout).unwrap();
    let obs = sim_val["result"]["stages"]["observations"].as_array().unwrap();
    let g_id = obs[0]["observation_artifact_id"].as_str().unwrap();
    let r_id = obs[1]["observation_artifact_id"].as_str().unwrap();
    let i_id = obs[2]["observation_artifact_id"].as_str().unwrap();

    let rgb_png = proj.join("output/from_artifacts.png");
    let rgb_out = Command::new(BIN)
        .args([
            "--artifact-dir",
            art_dir.to_str().unwrap(),
            "rgb",
            rgb_png.to_str().unwrap(),
            &format!("LSST_g={g_id}"),
            &format!("LSST_r={r_id}"),
            &format!("LSST_i={i_id}"),
            "--preset",
            "galaxy",
        ])
        .output()
        .unwrap();
    assert!(rgb_out.status.success(), "{}", String::from_utf8_lossy(&rgb_out.stderr));
    assert!(rgb_png.is_file());
    assert_eq!(&std::fs::read(&rgb_png).unwrap()[1..4], b"PNG");

    let dry_clean = Command::new(BIN)
        .args(["--artifact-dir", art_dir.to_str().unwrap(), "clean", "--dry-run"])
        .output()
        .unwrap();
    assert!(dry_clean.status.success());
    let dry_val: Value = serde_json::from_slice(&dry_clean.stdout).unwrap();
    assert!(dry_val["by_kind"]["observation"]["count"].as_u64().unwrap() >= 3, "{dry_val}");

    let clean_out = Command::new(BIN)
        .args(["--artifact-dir", art_dir.to_str().unwrap(), "clean"])
        .output()
        .unwrap();
    assert!(clean_out.status.success());
    let clean_val: Value = serde_json::from_slice(&clean_out.stdout).unwrap();
    assert!(clean_val["removed_entries"].as_u64().unwrap() >= 3);
    assert!(clean_val["reclaimed_bytes"].as_u64().unwrap() > 0);
    assert!(clean_val["by_kind"].is_object());

    // `data list --format text` prints a readable summary rather than a 140-char truncated JSON array.
    let dl_txt = Command::new(BIN)
        .args(["--data-dir", d.0.join("empty-data").to_str().unwrap(), "data", "list", "--format", "text"])
        .output()
        .unwrap();
    assert!(dl_txt.status.success());
    let dl_str = String::from_utf8(dl_txt.stdout).unwrap();
    assert!(dl_str.contains("remote grids") && !dl_str.contains("…"), "{dl_str}");
}

#[test]
fn cli_issue7_parallel_batch_selective_clean_help_limits_and_skill_links() {
    use std::io::Write;
    let d = Dir::new("issue7-cli");
    let art = d.0.join("art");

    // 1. `<domain> <action> --help` prints the `Limits:` footer.
    let help_pop = Command::new(BIN).args(["population", "build", "--help"]).output().unwrap();
    assert!(help_pop.status.success());
    let help_pop_txt = String::from_utf8(help_pop.stdout).unwrap();
    assert!(help_pop_txt.contains("Limits:") && help_pop_txt.contains("max_stars=50000000"), "{help_pop_txt}");

    let help_q = Command::new(BIN).args(["population", "query", "--help"]).output().unwrap();
    assert!(help_q.status.success());
    let help_q_txt = String::from_utf8(help_q.stdout).unwrap();
    assert!(help_q_txt.contains("max_page_rows=1000"), "{help_q_txt}");

    // 2. `skill simulate-astro-object` has no broken relative link when printed to stdout.
    let sk = Command::new(BIN).args(["skill", "simulate-astro-object"]).output().unwrap();
    assert!(sk.status.success());
    let sk_txt = String::from_utf8(sk.stdout).unwrap();
    assert!(!sk_txt.contains("../observatory-roman-wfi/"), "broken relative link still present");

    // 3. `batch --jobs 4` executes concurrently sharing one warm cache and preserves strict input order!
    let batch_file = d.0.join("jobs.jsonl");
    {
        let mut f = std::fs::File::create(&batch_file).unwrap();
        for i in 1..=8u64 {
            writeln!(
                f,
                "{}",
                json!({
                    "operation": "imf.sample",
                    "request": { "count": 500 + i * 10, "execution": { "seed": i } }
                })
            )
            .unwrap();
        }
    }
    let b_out = Command::new(BIN)
        .args(["--artifact-dir", art.to_str().unwrap(), "batch", "--jobs", "4", "--input", batch_file.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b_out.status.success(), "stderr: {}", String::from_utf8_lossy(&b_out.stderr));
    let lines: Vec<Value> = String::from_utf8(b_out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 8);
    for (idx, env) in lines.iter().enumerate() {
        assert_eq!(env["status"], "completed");
        assert_eq!(env["result"]["statistics"]["count"], 500 + (idx as u64 + 1) * 10);
    }

    // 4. Selective `clean --keep-last 3`, `--older-than 1h`, and `--kind`!
    let older_dry = Command::new(BIN)
        .args(["--artifact-dir", art.to_str().unwrap(), "clean", "--older-than", "1h", "--dry-run"])
        .output()
        .unwrap();
    assert!(older_dry.status.success());
    let older_val: Value = serde_json::from_slice(&older_dry.stdout).unwrap();
    assert_eq!(older_val["removed_entries"], 0, "fresh artifacts must not be removed by --older-than 1h");
    assert_eq!(older_val["kept_entries"], 8);

    let keep_out = Command::new(BIN)
        .args(["--artifact-dir", art.to_str().unwrap(), "clean", "--keep-last", "3", "--kind", "masses"])
        .output()
        .unwrap();
    assert!(keep_out.status.success(), "stderr: {}", String::from_utf8_lossy(&keep_out.stderr));
    let keep_val: Value = serde_json::from_slice(&keep_out.stdout).unwrap();
    assert_eq!(keep_val["removed_entries"], 5);
    assert_eq!(keep_val["kept_entries"], 3);

    // Invalid duration exits cleanly with exit code 2.
    let bad_dur = Command::new(BIN)
        .args(["--artifact-dir", art.to_str().unwrap(), "clean", "--older-than", "bogus"])
        .output()
        .unwrap();
    assert_eq!(bad_dur.status.code(), Some(2));

    // 5. Interactive streaming `batch --jobs 4 --input -`: line 1 responds BEFORE stdin closes!
    {
        use std::io::{BufRead, BufReader};
        let mut child = Command::new(BIN)
            .args(["--artifact-dir", art.to_str().unwrap(), "batch", "--jobs", "4", "--input", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        writeln!(stdin, "{}", json!({"operation": "imf.integrate", "request": {"m_min": 0.1, "m_max": 1.0}})).unwrap();
        stdin.flush().unwrap();
        let mut line1 = String::new();
        reader.read_line(&mut line1).unwrap();
        let env1: Value = serde_json::from_str(&line1).unwrap();
        assert_eq!(env1["status"], "completed");
        writeln!(stdin, "{}", json!({"operation": "imf.integrate", "request": {"m_min": 0.1, "m_max": 2.0}})).unwrap();
        stdin.flush().unwrap();
        let mut line2 = String::new();
        reader.read_line(&mut line2).unwrap();
        let env2: Value = serde_json::from_str(&line2).unwrap();
        assert_eq!(env2["status"], "completed");
        drop(stdin);
        assert!(child.wait().unwrap().success());
    }

    // 6. Reference-aware `clean --older-than 7d`: an old `spatial_grid` referenced by a newer grid-backed
    //    source MUST be protected so `image.smooth` on the newer source continues to succeed!
    let art_ref = d.0.join("art-ref");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/lsst_feh_m1.00_10gyr_iso.csv");
    let iso_out = Command::new(BIN)
        .args([
            "--artifact-dir",
            art_ref.to_str().unwrap(),
            "isochrone",
            "import",
            "--set",
            "format=csv",
            "--set",
            &format!("path={}", serde_json::to_string(fixture.to_str().unwrap()).unwrap()),
            "--set",
            r#"magnitude_columns={"LSST_i":"LSST_i"}"#,
            "--set",
            "magnitude_system=AB",
            "--get",
            "/result/isochrone_artifact_id",
        ])
        .output()
        .unwrap();
    assert!(iso_out.status.success());
    let iso_id = String::from_utf8(iso_out.stdout).unwrap().trim().to_string();

    let grid_out = Command::new(BIN)
        .args([
            "--artifact-dir",
            art_ref.to_str().unwrap(),
            "spatial",
            "grid-build",
            "--set",
            "width=3",
            "--set",
            "height=3",
            "--set",
            "weights_yx=[[0,1,0],[1,4,1],[0,1,0]]",
            "--get",
            "/result/spatial_grid_artifact_id",
        ])
        .output()
        .unwrap();
    assert!(grid_out.status.success());
    let grid_id = String::from_utf8(grid_out.stdout).unwrap().trim().to_string();

    // Build a grid-backed smooth source today, then backdate ONLY the grid's manifest by 10 days.
    let src_req = json!({
        "schema_version": "1",
        "population": {
            "isochrone": { "artifact_id": iso_id },
            "normalization": { "kind": "total_mag", "band": "LSST_i", "value": 18.0 },
            "distance": { "value": 10.0, "unit": "Mpc" },
            "resolved": false
        },
        "spatial_model": { "kind": "grid", "grid": { "artifact_id": grid_id } },
        "geometry": { "width": 21, "height": 21, "pixel_scale_arcsec": 0.2 },
        "smooth_light": true
    });
    let mut src_child = Command::new(BIN)
        .args(["--artifact-dir", art_ref.to_str().unwrap(), "source", "build", "--input", "-", "--get", "/result/source_artifact_id"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    src_child.stdin.take().unwrap().write_all(src_req.to_string().as_bytes()).unwrap();
    let src_out = src_child.wait_with_output().unwrap();
    assert!(src_out.status.success(), "{}", String::from_utf8_lossy(&src_out.stderr));
    let src_id = String::from_utf8(src_out.stdout).unwrap().trim().to_string();

    // Backdate the grid's manifest.json by 10 days!
    let grid_hex = grid_id.trim_start_matches("sha256:");
    let grid_manifest = art_ref.join("objects").join(grid_hex).join("manifest.json");
    let ten_days_ago = std::time::SystemTime::now() - Duration::from_secs(10 * 86_400);
    std::fs::File::options().write(true).open(&grid_manifest).unwrap().set_modified(ten_days_ago).unwrap();

    // `clean --older-than 7d` must protect the referenced grid!
    let clean_ref = Command::new(BIN)
        .args(["--artifact-dir", art_ref.to_str().unwrap(), "clean", "--older-than", "7d"])
        .output()
        .unwrap();
    assert!(clean_ref.status.success());
    let clean_ref_val: Value = serde_json::from_slice(&clean_ref.stdout).unwrap();
    assert_eq!(clean_ref_val["removed_entries"], 0, "referenced grid must not be deleted: {clean_ref_val}");
    assert!(clean_ref_val["protected_referenced_entries"].as_u64().unwrap() >= 1, "{clean_ref_val}");

    // `image.smooth` on today's source still succeeds!
    let sm_out = Command::new(BIN)
        .args([
            "--artifact-dir",
            art_ref.to_str().unwrap(),
            "image",
            "smooth",
            "--set",
            &format!("source={}", serde_json::to_string(&src_id).unwrap()),
            "--set",
            "bandpass=LSST_i",
        ])
        .output()
        .unwrap();
    assert!(sm_out.status.success(), "image.smooth failed after clean: {}", String::from_utf8_lossy(&sm_out.stderr));
}

#[test]
fn generate_cli_emits_self_contained_brief_and_json() {
    let d = Dir::new("generate-cli");
    let work = d.0.join("fresh-cwd");
    let data = d.0.join("data");
    let art = d.0.join("art");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::create_dir_all(data.join("manifests")).unwrap();

    // Seed a synthetic MIST manifest so `generate` detects already-installed grids offline.
    let manifest = json!({
        "schema_version": "1",
        "dataset_id": "mist-v1.2-vvcrit0.4-WFIRST",
        "provider": "MIST",
        "version": "1.2",
        "rotation": 0.4,
        "alpha_enhancement": 0.0,
        "photometric_system": "WFIRST",
        "root": data.join("MIST_v1.2_vvcrit0.4_WFIRST"),
        "files": [],
        "missing_artpop_grid_feh": [],
        "complete": true,
        "registered_by": "test",
        "manifest_id": "sha256:0000000000000000000000000000000000000000000000000000000000000000"
    });
    std::fs::write(data.join("manifests/mist-v1.2-vvcrit0.4-WFIRST.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();

    // 1. Default output is clean markdown even on piped (non-TTY) stdout, and does not mutate cwd.
    let out = Command::new(BIN)
        .current_dir(&work)
        .args([
            "--artifact-dir",
            art.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
            "generate",
            "an ancient globular cluster observed with the Roman Space Telescope",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let md = String::from_utf8(out.stdout).unwrap();
    assert!(md.contains("# artpop-rust One-Shot Simulation Brief"), "{md}");
    assert!(md.contains("an ancient globular cluster observed with the Roman Space Telescope"), "{md}");
    assert!(md.contains("mist-v1.2-vvcrit0.4-WFIRST"), "{md}");
    assert!(md.contains("observatory-roman-wfi"), "{md}");
    assert!(md.contains("Simulating Stellar Populations & Astronomical Scenes"), "{md}");
    assert!(!md.contains("name: simulate-astro-object"), "frontmatter should be stripped");
    assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0, "generate must be read-only by default");

    // 2. Unquoted multi-word args + --fits + --output + --format json.
    let json_out = Command::new(BIN)
        .current_dir(&work)
        .args([
            "--artifact-dir",
            art.to_str().unwrap(),
            "--data-dir",
            data.to_str().unwrap(),
            "--format",
            "json",
            "generate",
            "a",
            "nearby",
            "dwarf",
            "galaxy",
            "--fits",
            "-o",
            "./renders/dwarf.png",
        ])
        .output()
        .unwrap();
    assert!(json_out.status.success(), "stderr: {}", String::from_utf8_lossy(&json_out.stderr));
    let val: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(val["command"], "generate");
    assert_eq!(val["prompt"], "a nearby dwarf galaxy");
    assert_eq!(val["fits"], true);
    assert!(val["output"].as_str().unwrap().ends_with("renders/dwarf.png") || val["output"].as_str().unwrap().ends_with(r"renders\dwarf.png"));
    assert_eq!(val["installed_datasets"].as_array().unwrap().len(), 1);
    assert_eq!(val["workspace"]["initialized"], false);
    assert_eq!(val["workspace"]["default_action"], "use_output_path");
    assert_eq!(val["outputs_snippet"]["rgb"]["filename"], "dwarf.png");
    assert_eq!(val["outputs_snippet"]["export_formats"], json!(["fits"]));
    assert_eq!(val["outputs_snippet"]["fits_planes"], json!(["image"]));

    // 2b. Out-of-scope requests emit an explicit scope warning up front and omit `<SYS>` fetch.
    let oos = Command::new(BIN)
        .current_dir(&work)
        .args(["--format", "json", "generate", "Jupiter and its moons"])
        .output()
        .unwrap();
    assert!(oos.status.success());
    let oos_val: Value = serde_json::from_slice(&oos.stdout).unwrap();
    assert!(oos_val["out_of_scope_hint"].as_str().is_some());
    let oos_md = oos_val["instructions"].as_str().unwrap();
    assert!(oos_md.contains("Scope check:"), "{oos_md}");
    assert!(!oos_md.contains("photometric_system=<SYS>"), "{oos_md}");

    // 2c. Non-PNG file extensions on `-o` fail with exit code 2, while versioned dir names work.
    let bad_ext = Command::new(BIN)
        .current_dir(&work)
        .args(["generate", "M13", "-o", "renders/gc.jpg"])
        .output()
        .unwrap();
    assert_eq!(bad_ext.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_ext.stderr).contains("unsupported file extension"));

    let dot_dir = Command::new(BIN)
        .current_dir(&work)
        .args(["generate", "M13", "-o", "./run-v2.5"])
        .output()
        .unwrap();
    assert!(dot_dir.status.success());

    // 2d. `--workspace` containing spaces is shell-quoted cleanly in generated commands.
    let spaced_ws = Command::new(BIN)
        .current_dir(&work)
        .args(["generate", "M13", "--workspace", "./QA workspace"])
        .output()
        .unwrap();
    assert!(spaced_ws.status.success());
    let spaced_md = String::from_utf8(spaced_ws.stdout).unwrap();
    assert!(spaced_md.contains("init './QA workspace'") || spaced_md.contains("init \"./QA workspace\""), "{spaced_md}");

    // 3. `--get` projects structured fields cleanly and exits 2 on missing pointers.
    let get_ok = Command::new(BIN)
        .current_dir(&work)
        .args(["generate", "an ultra-diffuse galaxy — keep the FITS files too", "--get", "/fits"])
        .output()
        .unwrap();
    assert!(get_ok.status.success());
    assert_eq!(String::from_utf8(get_ok.stdout).unwrap().trim(), "true");

    let get_miss = Command::new(BIN)
        .current_dir(&work)
        .args(["generate", "M13", "--get", "/does_not_exist"])
        .output()
        .unwrap();
    assert_eq!(get_miss.status.code(), Some(2));

    // 4. Whitespace-only prompt fails with validation exit code 2.
    let empty = Command::new(BIN).args(["generate", "   "]).output().unwrap();
    assert_eq!(empty.status.code(), Some(2));

    // 5. Inside an initialized workspace, `generate` reports `workspace.initialized == true`.
    let fake_home = d.0.join("home");
    std::fs::create_dir_all(&fake_home).unwrap();
    let mut init_cmd = Command::new(BIN);
    scrub_harness_env(&mut init_cmd);
    let init_res = init_cmd.env("HOME", &fake_home).args(["init", work.to_str().unwrap()]).output().unwrap();
    assert!(init_res.status.success());

    let in_ws = Command::new(BIN)
        .current_dir(&work)
        .args(["--format", "json", "generate", "M13 globular cluster"])
        .output()
        .unwrap();
    assert!(in_ws.status.success());
    let in_ws_val: Value = serde_json::from_slice(&in_ws.stdout).unwrap();
    assert_eq!(in_ws_val["workspace"]["initialized"], true);
    assert_eq!(in_ws_val["workspace"]["default_action"], "use_existing");

    // 6. `-o` inside an already-initialized workspace tells the agent not to re-run `init`.
    let in_ws_out = Command::new(BIN)
        .current_dir(&work)
        .args(["generate", "M13 globular cluster", "-o", "./m13.png"])
        .output()
        .unwrap();
    assert!(in_ws_out.status.success());
    let in_ws_out_md = String::from_utf8(in_ws_out.stdout).unwrap();
    assert!(in_ws_out_md.contains("do not re-run `init`"), "{in_ws_out_md}");
    assert!(!in_ws_out_md.contains("only run"), "{in_ws_out_md}");

    // 7. Running `generate` from a subdirectory (`output/`) detects the enclosing workspace.
    let from_sub = Command::new(BIN)
        .current_dir(work.join("output"))
        .args(["--format", "json", "generate", "M13 globular cluster"])
        .output()
        .unwrap();
    assert!(from_sub.status.success());
    let from_sub_val: Value = serde_json::from_slice(&from_sub.stdout).unwrap();
    assert_eq!(from_sub_val["workspace"]["initialized"], true);
    assert_eq!(from_sub_val["workspace"]["default_action"], "use_existing");
    assert_eq!(
        std::fs::canonicalize(from_sub_val["workspace"]["target"].as_str().unwrap()).unwrap(),
        std::fs::canonicalize(&work).unwrap(),
    );
}
