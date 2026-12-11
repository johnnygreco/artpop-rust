# AGENTS.md

## Checks

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python3 -m unittest discover -s tools -p 'test_*.py' -v
```

Perf comparison against `main`:

```bash
python3 tools/perf_suite.py ab-git --base-ref main --suite standard --repeat 6
```

## Releases

Cut from an up-to-date, clean `main` after CI is green:

```bash
git checkout main && git pull --ff-only origin main
tools/release.sh <patch|minor|major|X.Y.Z> --dry-run
tools/release.sh <patch|minor|major|X.Y.Z>
```

`tools/release.sh` bumps `Cargo.toml` + `Cargo.lock` (unless tagging the current version), runs clippy and tests (`--locked`), commits, creates annotated tag `vX.Y.Z`, and pushes atomically to trigger `.github/workflows/release.yml` (5-target binaries, `SHA256SUMS.txt`, and PyPI wheels/sdist).

- Re-run a failed release job via GitHub Actions or `workflow_dispatch` with the existing `vX.Y.Z` tag for transient runner/network failures; code fixes require a new `patch` tag.
- Never force-move a published tag; cut a `patch` release instead.
- Top-level `skills/` is user-facing (`npx skills add johnnygreco/artpop-rust`), not maintainer docs.
