//! MCP adapter: every registry operation becomes a tool with its generated
//! input schema and the shared result-envelope output schema. Tool results
//! carry the envelope as `structuredContent`; scientific failures are tool
//! execution errors (`isError: true`), not protocol errors.
//!
//! Enhancements for effortless agent use:
//! - Tool schemas are cached once in memory (`OnceLock`) for sub-millisecond `tools/list`.
//! - `schema_version` defaults to `"1"` if omitted by an MCP client (invalid versions still error).
//! - Guided MCP prompt templates (`simulate_galaxy`, `make_rgb_image`,
//!   `population_photometry`, `setup_mist_data`) teach complete workflows.
//! - Compact PNG previews (`<= 512 KiB`) from `image.preview` and `image.rgb`
//!   are returned as inline `image/png` content blocks alongside `structuredContent`.
//! - The server shares one bounded in-process artifact cache across tool calls.
//! - stdout carries exclusively MCP JSON-RPC protocol messages.

#![allow(clippy::result_large_err, clippy::neg_cmp_op_on_partial_ord)]

use artpop_service::registry::{self, OperationDef};
use artpop_service::{Service, store::parse_artifact_id};
use base64::Engine as _;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, GetPromptRequestParams, GetPromptResponse, GetPromptResult, Implementation, InitializeResult, ListPromptsResult,
    ListResourceTemplatesResult, ListResourcesResult, ListToolsResult, PaginatedRequestParams, Prompt, PromptArgument, PromptMessage, ReadResourceRequestParams, ReadResourceResponse,
    ReadResourceResult, Resource, ResourceContents, ResourceTemplate, Role, ServerCapabilities, ServerConfig, Tool, ToolAnnotations,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{ErrorData as McpError, ServerHandler, ServiceExt};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};

/// Maximum PNG size in bytes returned inline as an image block on `image.preview` / `image.rgb`.
const MAX_INLINE_PREVIEW_BYTES: usize = 512 * 1024;

/// Tool surface advertised by `tools/list`.
/// - `Full` exposes every registered operation (default).
/// - `Core` exposes a curated 23-tool subset for lean agent context windows;
///   any operation can still be called directly if referenced by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McpProfile {
    #[default]
    Full,
    Core,
}

pub const CORE_OPERATIONS: &[&str] = &[
    "system.capabilities",
    "system.schema",
    "data.list",
    "data.fetch",
    "data.import",
    "filters.list",
    "filters.import",
    "isochrone.import",
    "isochrone.mist",
    "population.build",
    "population.photometry",
    "source.build",
    "source.compose",
    "psf.build",
    "psf.import",
    "psf.transform",
    "observe.ideal",
    "observe.artificial",
    "simulate.run",
    "image.preview",
    "image.rgb",
    "artifact.import",
    "artifact.export",
];

#[derive(Clone)]
pub struct ArtpopMcp {
    svc: Arc<Service>,
    profile: McpProfile,
}

impl ArtpopMcp {
    pub fn new(svc: Service) -> ArtpopMcp {
        ArtpopMcp { svc: Arc::new(svc), profile: McpProfile::Full }
    }

    pub fn with_profile(svc: Service, profile: McpProfile) -> ArtpopMcp {
        ArtpopMcp { svc: Arc::new(svc), profile }
    }
}

fn object(v: Value) -> Arc<serde_json::Map<String, Value>> {
    match v {
        Value::Object(m) => Arc::new(m),
        _ => Arc::new(serde_json::Map::new()),
    }
}

fn compact_mcp_output_schema() -> Value {
    json!({
        "type": "object",
        "required": ["schema_version", "status", "operation", "artifacts", "warnings"],
        "properties": {
            "schema_version": { "const": "1" },
            "status": { "enum": ["completed", "accepted", "error"] },
            "operation": { "type": "string" },
            "result": { "type": "object" },
            "artifacts": { "type": "array" },
            "warnings": { "type": "array" },
            "error": { "type": ["object", "null"] }
        }
    })
}

pub fn tool_for(d: &OperationDef) -> Tool {
    let e = d.effects;
    let ann = ToolAnnotations::with_title(d.id)
        .read_only(e.read_only)
        .destructive(e.destructive)
        .idempotent(e.idempotent)
        .open_world(e.network);
    let description = format!(
        "{} (operation `{}`; {}{}cost: {}).",
        d.summary,
        d.id,
        if d.stochastic { "stochastic, requires execution.seed (int, 0x hex, 16-hex, or 'random'); " } else { "" },
        if e.writes_artifacts { "writes content-addressed artifacts; " } else if e.writes_files { "writes files; " } else { "" },
        d.cost
    );
    let mut input_schema = d.input_schema();
    if let Value::Object(ref mut m) = input_schema {
        m.remove("$schema");
    }
    Tool::new(d.mcp_name(), description, object(input_schema))
        .with_title(d.id)
        .with_raw_output_schema(object(compact_mcp_output_schema()))
        .with_annotations(ann)
}

fn cached_tools() -> &'static [Tool] {
    static TOOLS: OnceLock<Vec<Tool>> = OnceLock::new();
    TOOLS.get_or_init(|| registry::all().iter().map(tool_for).collect())
}

fn cached_core_tools() -> &'static [Tool] {
    static CORE: OnceLock<Vec<Tool>> = OnceLock::new();
    CORE.get_or_init(|| {
        registry::all()
            .iter()
            .filter(|d| CORE_OPERATIONS.contains(&d.id))
            .map(tool_for)
            .collect()
    })
}

fn cached_prompts() -> Vec<Prompt> {
    vec![
        Prompt::new(
            "simulate_galaxy",
            Some("End-to-end guide to simulate a mock galaxy image (FITS + PNG preview) in one call via artpop_simulate_run."),
            Some(vec![
                PromptArgument::new("morphology").with_description("Spatial profile: sersic, plummer, or uniform (default: sersic)."),
                PromptArgument::new("bands").with_description("Comma-separated filter bands, e.g. LSST_g,LSST_r,LSST_i."),
                PromptArgument::new("distance_mpc").with_description("Galaxy distance in Mpc (default: 5)."),
            ]),
        )
        .with_title("Simulate a mock galaxy"),
        Prompt::new(
            "make_rgb_image",
            Some("Create a 3-band Lupton asinh RGB color image from a stellar population."),
            Some(vec![
                PromptArgument::new("red_band").with_description("Red channel filter (default: LSST_i)."),
                PromptArgument::new("green_band").with_description("Green channel filter (default: LSST_r)."),
                PromptArgument::new("blue_band").with_description("Blue channel filter (default: LSST_g)."),
            ]),
        )
        .with_title("Make a 3-band RGB composite"),
        Prompt::new(
            "population_photometry",
            Some("Build a simple stellar population (SSP) and inspect integrated magnitudes, colors, SBF, and evolutionary phases."),
            Some(vec![
                PromptArgument::new("imf").with_description("IMF preset: kroupa, salpeter, or scalo (default: kroupa)."),
                PromptArgument::new("num_stars").with_description("Number of stars to sample (default: 100000)."),
            ]),
        )
        .with_title("Analyze a stellar population"),
        Prompt::new(
            "setup_mist_data",
            Some("Check registered MIST v2.5 (or v1.2) isochrone grids and register a local grid or fetch a verified archive."),
            Some(vec![PromptArgument::new("photometric_system").with_description("Photometric system, e.g. Roman, LSST, HSC, HST_WFC3, JWST (default: LSST).")]),
        )
        .with_title("Set up MIST isochrone data"),
        Prompt::new(
            "simulate_roman_cluster",
            Some("Simulate a realistic Roman Space Telescope WFI globular cluster (King profile, empirical PSFs, coadd calibration, HDR RGB)."),
            Some(vec![
                PromptArgument::new("distance_kpc").with_description("Cluster distance in kpc (default: 7.2 for M13)."),
                PromptArgument::new("mass_msun").with_description("Current stellar mass in Msun (default: 500000)."),
                PromptArgument::new("bands").with_description("Blue,Green,Red Roman filters (default: F062,F106,F184)."),
            ]),
        )
        .with_title("Simulate a Roman WFI globular cluster"),
    ]
}

fn render_prompt(name: &str, args: &serde_json::Map<String, Value>) -> Result<GetPromptResult, McpError> {
    let arg = |k: &str, def: &str| args.get(k).and_then(Value::as_str).unwrap_or(def).to_string();
    match name {
        "simulate_galaxy" => {
            let morph = arg("morphology", "sersic");
            let bands = arg("bands", "LSST_g,LSST_r,LSST_i");
            let dist = arg("distance_mpc", "5");
            let text = format!(
                "Simulate a mock galaxy at {dist} Mpc with {morph} morphology in bands [{bands}] using artpop-rust:\n\
                 1. Check available MIST datasets with `artpop_data_list`. If missing, fetch with `artpop_data_fetch` (e.g. `photometric_system: \"LSST\"`) or import a custom CSV/PARSEC isochrone via `artpop_isochrone_import`.\n\
                 2. Run the entire pipeline in one fast call via `artpop_simulate_run` (it builds the population, spatial model, optional `source.inline_stars`, PSF, and all bands in memory, and exports FITS/PNG directly):\n\
                    - Pass `execution: {{\"seed\": 100}}` (integers, `\"0x...\"`, 16-hex strings, or `\"random\"` all work).\n\
                    - Set `outputs.directory` (defaults `export_formats` to `[\"fits\"]`) and optionally `outputs.retain: [\"observations\"]`.\n\
                 3. Preview any observation plane with `artpop_image_preview` or render an RGB composite with `artpop_image_rgb` (`preset: \"galaxy\"` or `\"cluster\"`; returns an inline PNG!).\n\
                 4. Inspect the full schema & runnable example anytime with `artpop_system_schema` (`operation: \"simulate.run\"`)."
            );
            Ok(GetPromptResult::new(vec![PromptMessage::new_text(Role::User, text)]).with_description("Guided mock galaxy simulation workflow"))
        }
        "make_rgb_image" => {
            let r = arg("red_band", "LSST_i");
            let g = arg("green_band", "LSST_r");
            let b = arg("blue_band", "LSST_g");
            let text = format!(
                "Produce a presentation-grade RGB composite ({r} / {g} / {b}) with artpop-rust:\n\
                 1. Ensure an isochrone is available (`artpop_data_list` / `artpop_data_fetch` or `artpop_isochrone_import`), then run `artpop_simulate_run` for `{b}`, `{g}`, and `{r}` so all bands share exact star positions.\n\
                 2. Pass the returned `observation_artifact_id` values directly as bare strings to `artpop_image_rgb` (`red`, `green`, `blue` or N-band `bands`) with `preset: \"cluster\"` or `\"galaxy\"` (returns an inline PNG preview!).\n\
                 3. Export the PNG to disk if requested via `artpop_artifact_export` (`format: \"png\"`)."
            );
            Ok(GetPromptResult::new(vec![PromptMessage::new_text(Role::User, text)]).with_description("Guided 3-band RGB composite workflow"))
        }
        "population_photometry" => {
            let imf = arg("imf", "kroupa");
            let n = arg("num_stars", "100000");
            let text = format!(
                "Build and analyze a {n}-star SSP with the {imf} IMF using artpop-rust:\n\
                 1. Import an isochrone (`artpop_isochrone_import`) or select a MIST isochrone (`artpop_isochrone_mist`, fetching first with `artpop_data_fetch` if needed).\n\
                 2. Build the population via `artpop_population_build` with `imf: {{\"kind\": \"{imf}\"}}`, `normalization: {{\"kind\": \"count\", \"value\": {n}}}`, and `execution: {{\"seed\": 42}}`.\n\
                 3. Compute integrated magnitudes, SBF magnitudes, and colors with `artpop_population_photometry`.\n\
                 4. Inspect evolutionary phase counts with `artpop_population_phases` and page sample stars with `artpop_population_query`."
            );
            Ok(GetPromptResult::new(vec![PromptMessage::new_text(Role::User, text)]).with_description("Guided stellar population photometry workflow"))
        }
        "setup_mist_data" => {
            let raw_sys = arg("photometric_system", "LSST");
            let sys = artpop_core::mist::canonical_v2_5_system(&raw_sys).unwrap_or(&raw_sys);
            let text = format!(
                "Set up verified MIST v2.5 (alpha-enhanced; Dotter et al. 2026) isochrone data for photometric system `{sys}`:\n\
                 1. Call `artpop_data_list` to see if `mist-v2.5-{sys}` (or an existing v1.2 grid) is already registered.\n\
                 2. If you have a local MIST v2.5 or v1.2 directory, register it offline with `artpop_data_import`.\n\
                 3. Otherwise download explicitly via `artpop_data_fetch` (note: MIST v2.5 tarballs are 0.8–2.6 GB compressed and ~4–24 GB extracted; prefer running `artpop-rust data fetch --set photometric_system={sys}` from the CLI or via `artpop_job_submit` to avoid MCP timeouts. Optional `rotation: 0.4` / `alpha_enhancements: [0.0, 0.4]` reduce extracted disk size; re-fetching merges new slices cleanly. Or pass `version: \"1.2\"` for ~75 MB legacy ArtPop parity).\n\
                 4. Verify integrity anytime with `artpop_data_verify`."
            );
            Ok(GetPromptResult::new(vec![PromptMessage::new_text(Role::User, text)]).with_description("MIST v2.5 dataset setup workflow"))
        }
        "simulate_roman_cluster" => {
            let dist = arg("distance_kpc", "7.2");
            let mass = arg("mass_msun", "500000");
            let bands = arg("bands", "F062,F106,F184");
            let text = format!(
                "Simulate a Roman Space Telescope WFI globular cluster ({mass} Msun at {dist} kpc in [{bands}]) with artpop-rust:\n\
                 1. Fetch/load MIST v2.5 native AB Roman isochrones (`artpop_data_fetch` with `photometric_system: \"Roman\"`, supporting `[a/Fe]` up to `+0.6` and all 8 WFI imaging filters `Roman_F062..Roman_F213`; or import an EHB-adjusted Roman AB CSV via `artpop_isochrone_import`).\n\
                 2. Import per-band NASA GSFC WFI PSFs (`artpop_psf_import` with `extname: \"DET_SAMP\"` or `\"OVERSAMP\"`) and optionally apply detector/drizzle blur via `artpop_psf_transform` (`target_fwhm_pixels` + `bin_factor`).\n\
                 3. Run `artpop_simulate_run` with `spatial_model: {{\"kind\": \"king\", \"core_radius\": {{\"value\": 0.56, \"unit\": \"arcmin\"}}, \"concentration\": 1.53}}` (optionally adding bright foreground stars via `source.inline_stars`), `pixel_scale_arcsec: 0.11`, `boundary: \"fill\"`, per-band empirical `observations[i].psf`, and Roman effective-area filters (`artpop_filters_import` with `transmission_kind: \"effective_area_m2\"`) with `execution: {{\"seed\": 42}}`.\n\
                 4. Render an HDR color image with `artpop_image_rgb` using `bands: [...]` and `preset: \"cluster\"` (warm amber hues `[240, 15]`, full-frame sky, PSF-matched chroma, Malin diffuse HDR, and OKLab saturation)."
            );
            Ok(GetPromptResult::new(vec![PromptMessage::new_text(Role::User, text)]).with_description("Guided Roman WFI globular cluster simulation workflow"))
        }
        other => Err(McpError::invalid_params(format!("Unknown prompt '{other}'."), None)),
    }
}

/// Compact text companion of a structured envelope (UTF-8 char-boundary safe).
fn summary_text(env: &Value) -> String {
    let mut s = json!({
        "status": env["status"],
        "operation": env["operation"],
        "artifacts": env["artifacts"].as_array().map(|a| a.iter().map(|x| json!({ "artifact_id": x["artifact_id"], "kind": x["kind"] })).collect::<Vec<_>>()),
    });
    if let Some(e) = env.get("error") {
        s["error"] = e.clone();
    } else {
        s["result"] = env["result"].clone();
    }
    let text = s.to_string();
    if text.len() > 20_000 {
        let mut cut = 20_000;
        while cut > 0 && !text.is_char_boundary(cut) {
            cut -= 1;
        }
        format!("{}… (truncated; see structuredContent)", &text[..cut])
    } else {
        text
    }
}

impl ServerHandler for ArtpopMcp {
    fn get_info(&self) -> ServerConfig {
        InitializeResult::new(ServerCapabilities::builder().enable_tools().enable_resources().enable_prompts().build())
            .with_server_info(Implementation::new("artpop-rust", artpop_core::ENGINE_VERSION).with_title("artpop-rust stellar population and image simulator"))
            .with_instructions(
                "High-performance scientific tools for artificial stellar populations and mock astronomical images (Rust port of ArtPop 0.1.2). \
                 For end-to-end galaxy or star-cluster simulations prefer `artpop_simulate_run` (supports per-band empirical PSFs and fused multi-band deposition). \
                 `schema_version` defaults to \"1\" if omitted; stochastic tools require `execution.seed` (integer like 42, \"0x2a\", 16 hex digits, or \"random\"). \
                 Producing tools return content-addressed artifact IDs (`sha256:...`) cached in memory for instant reuse across calls; \
                 export files with `artpop_artifact_export`. `artpop_image_preview` and `artpop_image_rgb` return inline PNG images. \
                 Call `artpop_system_schema` for full JSON Schemas & runnable examples, or browse the built-in MCP prompts (`prompts/list`).",
            )
    }

    async fn list_tools(&self, _request: Option<PaginatedRequestParams>, _context: RequestContext<RoleServer>) -> Result<ListToolsResult, McpError> {
        let tools = match self.profile {
            McpProfile::Full => cached_tools().to_vec(),
            McpProfile::Core => cached_core_tools().to_vec(),
        };
        Ok(ListToolsResult::with_all_items(tools))
    }

    async fn list_prompts(&self, _request: Option<PaginatedRequestParams>, _context: RequestContext<RoleServer>) -> Result<ListPromptsResult, McpError> {
        Ok(ListPromptsResult::with_all_items(cached_prompts()))
    }

    async fn get_prompt(&self, request: GetPromptRequestParams, _context: RequestContext<RoleServer>) -> Result<GetPromptResponse, McpError> {
        let args = request.arguments.unwrap_or_default();
        Ok(render_prompt(&request.name, &args)?.into())
    }

    async fn call_tool(&self, request: CallToolRequestParams, _context: RequestContext<RoleServer>) -> Result<CallToolResponse, McpError> {
        let def = registry::find(&request.name).ok_or_else(|| McpError::invalid_params(format!("Unknown tool '{}'.", request.name), Some(json!({ "tools": "see tools/list" }))))?;
        let mut map = request.arguments.unwrap_or_default();
        // Ergonomic default: if an MCP client omits `schema_version`, fill in `"1"`
        // while preserving strict rejection of unsupported values like `"2"`.
        map.entry("schema_version".to_string()).or_insert_with(|| Value::String(artpop_service::SCHEMA_VERSION.to_string()));
        let args = Value::Object(map);
        let svc = self.svc.clone();
        let id = def.id;
        let (env, inline_png) = tokio::task::spawn_blocking(move || {
            let env = svc.execute(id, args.clone());
            let png = if env.status == "completed" && matches!(id, "image.preview" | "image.rgb" | "simulate.run") {
                let direct = env
                    .result
                    .as_ref()
                    .and_then(|r| r.get("preview_artifact_id").or_else(|| r.get("rgb_preview_artifact_id")))
                    .and_then(Value::as_str)
                    .and_then(|pid| svc.store.load(pid, "/result/preview_artifact_id", &["preview"]).ok())
                    .and_then(|l| l.bytes("png").ok());
                match direct {
                    Some(b) if b.len() <= MAX_INLINE_PREVIEW_BYTES => Some(b),
                    Some(_) if matches!(id, "image.preview" | "image.rgb") => {
                        // Full PNG remains stored in the artifact; render a compact inline copy in memory
                        // without writing orphan preview artifacts to disk.
                        let mut compact = None;
                        for sz in [640usize, 512, 384, 256] {
                            if let Ok(bytes) = artpop_service::ops::image::render_inline_png_ephemeral(&svc, id, &args, sz)
                                && bytes.len() <= MAX_INLINE_PREVIEW_BYTES
                            {
                                compact = Some(bytes);
                                break;
                            }
                        }
                        compact
                    }
                    _ => None,
                }
            } else {
                None
            };
            (env, png)
        })
        .await
        .map_err(|e| McpError::internal_error(format!("Operation worker failed: {e}"), None))?;
        let value = serde_json::to_value(&env).map_err(|e| McpError::internal_error(e.to_string(), None))?;
        let mut result = if env.status == "error" { CallToolResult::structured_error(value.clone()) } else { CallToolResult::structured(value.clone()) };
        let mut blocks = vec![ContentBlock::text(summary_text(&value))];
        if let Some(png_bytes) = inline_png {
            blocks.push(ContentBlock::image(base64::engine::general_purpose::STANDARD.encode(png_bytes), "image/png"));
        }
        result.content = blocks;
        Ok(result.into())
    }

    async fn list_resources(&self, _request: Option<PaginatedRequestParams>, _context: RequestContext<RoleServer>) -> Result<ListResourcesResult, McpError> {
        let mut resources = vec![Resource::new("artpop://capabilities", "capabilities").with_description("Engine versions, operations, algorithms, limits, and datasets.").with_mime_type("application/json")];
        if let Ok(list) = self.svc.store.list() {
            for m in list.iter().take(200) {
                resources.push(Resource::new(format!("artpop://artifacts/{}/manifest", m.artifact_id), format!("{} {}", m.kind, &m.artifact_id[7..19])).with_mime_type("application/json"));
            }
        }
        Ok(ListResourcesResult::with_all_items(resources))
    }

    async fn list_resource_templates(&self, _request: Option<PaginatedRequestParams>, _context: RequestContext<RoleServer>) -> Result<ListResourceTemplatesResult, McpError> {
        let t = |uri: &str, name: &str, mime: &str, d: &str| ResourceTemplate::new(uri, name).with_mime_type(mime).with_description(d);
        Ok(ListResourceTemplatesResult::with_all_items(vec![
            t("artpop://schemas/{operation}/1", "operation-schema", "application/json", "Input JSON Schema and runnable example of an operation."),
            t("artpop://artifacts/{artifact_id}/manifest", "artifact-manifest", "application/json", "Artifact manifest with member digests and metadata."),
            t("artpop://artifacts/{artifact_id}/preview", "artifact-preview", "image/png", "PNG preview (preview artifacts, or an automatic preview of image/observation artifacts)."),
            t("artpop://datasets/{dataset_id}/manifest", "dataset-manifest", "application/json", "Registered model dataset manifest."),
            t("artpop://jobs/{job_id}/status", "job-status", "application/json", "Background job state."),
        ]))
    }

    async fn read_resource(&self, request: ReadResourceRequestParams, _context: RequestContext<RoleServer>) -> Result<ReadResourceResponse, McpError> {
        let uri = request.uri.clone();
        let svc = self.svc.clone();
        let contents = tokio::task::spawn_blocking(move || read(&svc, &uri)).await.map_err(|e| McpError::internal_error(e.to_string(), None))??;
        Ok(ReadResourceResult::new(vec![contents]).into())
    }
}

fn json_contents(v: &Value, uri: &str) -> ResourceContents {
    ResourceContents::text(serde_json::to_string_pretty(v).unwrap_or_default(), uri).with_mime_type("application/json")
}

fn op_result(svc: &Service, op: &str, req: Value) -> Result<Value, McpError> {
    let env = svc.execute(op, req);
    if env.status == "error" {
        let e = env.error.as_ref().map(|e| serde_json::to_value(e).unwrap()).unwrap_or(Value::Null);
        return Err(McpError::resource_not_found(e["message"].as_str().unwrap_or("resource unavailable").to_string(), Some(e)));
    }
    Ok(env.result.unwrap_or(Value::Null))
}

fn read(svc: &Service, uri: &str) -> Result<ResourceContents, McpError> {
    let rest = uri.strip_prefix("artpop://").ok_or_else(|| McpError::resource_not_found("Unknown resource scheme.", None))?;
    let parts: Vec<&str> = rest.split('/').collect();
    match parts.as_slice() {
        ["capabilities"] => Ok(json_contents(&op_result(svc, "system.capabilities", json!({ "schema_version": "1" }))?, uri)),
        ["schemas", op, "1"] => Ok(json_contents(&op_result(svc, "system.schema", json!({ "schema_version": "1", "operation": op }))?, uri)),
        ["artifacts", id, "manifest"] => Ok(json_contents(&op_result(svc, "artifact.inspect", json!({ "schema_version": "1", "artifact_id": id }))?, uri)),
        ["artifacts", id, "preview"] => {
            parse_artifact_id(id, "/uri").map_err(|e| McpError::invalid_params(e.message, None))?;
            let l = svc.store.load(id, "/uri", &[]).map_err(|e| McpError::resource_not_found(e.message, None))?;
            let png_id = if l.manifest.kind == "preview" {
                id.to_string()
            } else {
                let r = op_result(svc, "image.preview", json!({ "schema_version": "1", "image": { "artifact_id": id }, "max_size": 512 }))?;
                r["preview_artifact_id"].as_str().unwrap_or_default().to_string()
            };
            let p = svc.store.load(&png_id, "/uri", &["preview"]).map_err(|e| McpError::resource_not_found(e.message, None))?;
            let bytes = p.bytes("png").map_err(|e| McpError::internal_error(e.message, None))?;
            Ok(ResourceContents::blob(base64::engine::general_purpose::STANDARD.encode(bytes), uri).with_mime_type("image/png"))
        }
        ["datasets", id, "manifest"] => {
            let list = op_result(svc, "data.list", json!({ "schema_version": "1" }))?;
            let found = list["registered"].as_array().and_then(|a| a.iter().find(|d| d["dataset_id"] == *id).cloned()).ok_or_else(|| McpError::resource_not_found(format!("Dataset {id} is not registered."), None))?;
            Ok(json_contents(&found, uri))
        }
        ["jobs", id, "status"] => Ok(json_contents(&op_result(svc, "job.status", json!({ "schema_version": "1", "job_id": id }))?, uri)),
        _ => Err(McpError::resource_not_found(format!("Unknown resource {uri}."), Some(json!({ "templates": "see resources/templates/list" })))),
    }
}

/// Serve MCP over stdio until the client disconnects.
pub async fn serve_stdio(svc: Service) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    serve_stdio_with_profile(svc, McpProfile::Full).await
}

/// Serve MCP over stdio with a chosen tool profile (`Full` or `Core`).
pub async fn serve_stdio_with_profile(svc: Service, profile: McpProfile) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let server = ArtpopMcp::with_profile(svc, profile).serve(rmcp::transport::stdio()).await?;
    server.waiting().await?;
    Ok(())
}

pub type Runtime = tokio::runtime::Runtime;

/// Multi-threaded runtime for the MCP server (protocol I/O stays responsive
/// while scientific work runs on blocking threads).
pub fn runtime() -> Runtime {
    tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("tokio runtime")
}
