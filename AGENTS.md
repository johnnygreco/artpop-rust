# Repository Guide for Agents (`artpop-rust`)

This file is for agents **developing, testing, and releasing** `artpop-rust`.
Skills for agents **using** `artpop-rust` to run astronomical simulations live in top-level [`skills/`](skills/) (installable via `npx skills add johnnygreco/artpop-rust`).

## Layout

- `crates/artpop-core` — pure-Rust scientific engine (no I/O): IMFs, MIST/PARSEC isochrones, streaming SSPs, spatial models (Sérsic, Plummer, King, uniform, grids), PSFs, FFT convolution, detector noise.
- `crates/artpop-io` — CSV, FITS (vendored CFITSIO), PNG/HDR RGB previews, SVG plots.
- `crates/artpop-service` — single typed operation registry (`69` operations), JSON Schemas, content-addressed artifact store, durable jobs.
- `crates/artpop-mcp` — stdio MCP server (`--profile core|full`, inline PNG previews, resources, prompts).
- `crates/artpop-cli` — the `artpop-rust` binary (`invoke`, domain subcommands, `batch`, `mcp serve`, `mcp config`).
- `skills/` — user-facing Agent Skills bundled into release tarballs and installable via `npx skills add johnnygreco/artpop-rust`.
- `tools/` — maintainer scripts (`perf_suite.py`, `release.sh`, `convert_bundled_data.py`, `side_by_side.py`).

## Verification Before Any PR or Release

Run these checks locally before opening/updating a PR or cutting a release:

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python3 -m unittest discover -s tools -p 'test_*.py' -v
```

For performance-sensitive changes, run an interleaved ABBA comparison against `main`:

```bash
python3 tools/perf_suite.py ab-git --base-ref main --suite standard --repeat 6
```

## Cutting a Release

Cutting a release is fully scripted via [`tools/release.sh`](tools/release.sh) and [`.github/workflows/release.yml`](.github/workflows/release.yml).

### Step-by-step release procedure

1. **Ensure the target PR(s) are merged into `main`** and GitHub CI (`ci.yml`) is green.
2. **Switch to `main` and pull latest:**
   ```bash
   git checkout main && git pull --ff-only origin main
   ```
3. **Preview with `--dry-run` first** (validates clean tree, `origin/main` sync, SemVer format, and unused tag without touching anything):
   ```bash
   # Accepts: patch | minor | major | X.Y.Z | vX.Y.Z (or the current Cargo.toml version to tag without bumping)
   tools/release.sh minor --dry-run
   ```
4. **Cut and publish the release:**
   ```bash
   tools/release.sh minor          # bumps Cargo.toml + Cargo.lock, runs clippy + tests, commits, tags vX.Y.Z, pushes atomically
   # Or pin an explicit version:
   tools/release.sh 0.2.0
   # Or stage locally without pushing:
   tools/release.sh 0.2.0 --no-push
   ```
5. **What happens automatically on tag push (`v*`):**
   - [`.github/workflows/release.yml`](.github/workflows/release.yml) validates `^v[0-9]+\.[0-9]+\.[0-9]+`, checks out the exact tag, and builds release binaries (`--locked`) on 4 native runners:
     - `x86_64-unknown-linux-gnu` (`ubuntu-22.04`)
     - `aarch64-unknown-linux-gnu` (`ubuntu-22.04-arm`)
     - `aarch64-apple-darwin` (`macos-15`)
     - `x86_64-apple-darwin` (`macos-15-intel`)
   - Each job smoke-tests `--version` and `operations`, packages `artpop-rust`, `LICENSE`, `LICENSE-ArtPop`, `README.md`, and `skills/` into `artpop-rust-<tag>-<target>.tar.gz`, and writes per-archive SHA-256 digests.
   - The `publish` job assembles and verifies `SHA256SUMS.txt` and creates/updates the GitHub Release, making the release immediately available via:
     ```sh
     curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh
     ```
6. **Verify & recover:**
   - Monitor the release workflow run via `gh run list --workflow=release.yml` (or Actions UI) and confirm all 4 archives + `SHA256SUMS.txt` appear on the release page.
   - If a runner fails transiently, re-run the failed job in GitHub Actions or dispatch **Actions → Release → Run workflow** with the existing tag (`vX.Y.Z`); the workflow checks out that exact tag (`--verify-tag`) and overwrites assets with `--clobber`.
   - Never manually delete or force-move a published release tag once users may have downloaded it; cut a new patch release (`tools/release.sh patch`) instead.
