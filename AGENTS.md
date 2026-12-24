# AGENTS.md

## Commit attribution

Reserve `Co-authored-by` trailers for human contributors. Omit AI coding agents and preserve human credits. Run `python3 tools/check_coauthors.py` to check the history reachable from `HEAD`.

## Checks

Use Python 3.11. The [CI workflow](.github/workflows/ci.yml) pins the upstream ArtPop checkout for parity tests and checks the packages.

```bash
python3 -m pip install -r validation/requirements.txt
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --release --locked
python3 validation/agent_workflows.py --check
python3 -m unittest discover -s tools -p 'test_*.py' -v
```

## Performance against `main`

```bash
python3 tools/perf_suite.py ab-git --base-ref main --suite standard --repeat 6
python3 tools/perf_suite.py run --help
```

## Skills

The binary embeds `skills/*/SKILL.md`. Optional scripts are available in the repository and standalone release archives. Keep scientific guidance in skills and use live CLI help for options.

## Releases

Cut releases from a clean, up-to-date `main` after CI passes. CI requests macOS separately for pushes to main and same-repository PRs. Optional macOS runs cancel after five minutes in the queue and allow 20 minutes for execution. A failed macOS test or build opens or updates an issue for that branch or tag. The next matching success closes it. Cancellations leave issues unchanged.

```bash
git checkout main && git pull --ff-only origin main
tools/release.sh <patch|minor|major|X.Y.Z> --dry-run
tools/release.sh <patch|minor|major|X.Y.Z>
```

`tools/release.sh` checks the version, runs Clippy and tests, then pushes the commit and tag together. The [release workflow](.github/workflows/release.yml) publishes Linux, Windows and the source distribution to GitHub and PyPI. A separate run adds both macOS architectures when a runner is available.

- Retry a transient failure in the affected run. To add missing macOS packages manually, dispatch the release workflow from `main` with the existing tag and `macos_only` enabled. Keep the original PyPI setting.
- For code fixes, cut a new patch release.
- Never force-move a published tag; cut a `patch` release instead.
