#!/usr/bin/env bash
# Cut a verified semver release of artpop-rust.
#
# Usage:
#   tools/release.sh <X.Y.Z|vX.Y.Z|patch|minor|major> [OPTIONS]
#
# Options:
#   --dry-run        Validate preconditions and print the release plan without modifying files, git, or remote.
#   --no-push        Bump, test, commit, and tag locally, but do not push to origin.
#   --skip-tests     Skip `cargo clippy` and `cargo test --workspace` (still checks `--locked`).
#   --allow-branch   Allow cutting from a branch other than `main` (not recommended for official releases).
#   -h, --help       Show help.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DRY_RUN=0
NO_PUSH=0
SKIP_TESTS=0
ALLOW_BRANCH=0
VERSION_ARG=""

usage() {
    cat <<'EOF'
Cut a verified semver release of artpop-rust.

Usage:
  tools/release.sh <X.Y.Z|vX.Y.Z|patch|minor|major> [OPTIONS]

Options:
  --dry-run        Validate preconditions and print the release plan without modifying files, git, or remote.
  --no-push        Bump, test, commit, and tag locally, but do not push to origin.
  --skip-tests     Skip `cargo clippy` and `cargo test --workspace` (still checks `--locked`).
  --allow-branch   Allow cutting from a branch other than `main` (not recommended for official releases).
  -h, --help       Show help.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run)      DRY_RUN=1; shift ;;
        --no-push)      NO_PUSH=1; shift ;;
        --skip-tests)   SKIP_TESTS=1; shift ;;
        --allow-branch) ALLOW_BRANCH=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        -*)
            echo "error: unknown flag '$1'" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [ -n "$VERSION_ARG" ]; then
                echo "error: unexpected extra argument '$1'" >&2
                usage >&2
                exit 2
            fi
            VERSION_ARG="$1"
            shift
            ;;
    esac
done

if [ -z "$VERSION_ARG" ]; then
    echo "error: version argument required (e.g. 0.2.0, patch, minor, major)" >&2
    usage >&2
    exit 2
fi

for cmd in git cargo python3; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "error: required command '$cmd' not found in PATH" >&2
        exit 1
    fi
done

# Read current workspace version from [workspace.package] in Cargo.toml.
CURRENT_VER="$(python3 -c '
import re, sys
txt = open("Cargo.toml", encoding="utf-8").read()
m = re.search(r"(?ms)^\[workspace\.package\]\s*(.*?)^(?:\[|\Z)", txt)
if not m:
    sys.exit("missing [workspace.package] in Cargo.toml")
vm = re.search(r"(?m)^version\s*=\s*\"([^\"]+)\"", m.group(1))
if not vm:
    sys.exit("missing version in [workspace.package]")
print(vm.group(1))
')"

# Resolve target SemVer (strip optional leading `v`; expand patch/minor/major).
TARGET_VER="$(python3 - "$CURRENT_VER" "$VERSION_ARG" <<'PYEOF'
import re, sys
cur, arg = sys.argv[1], sys.argv[2]
m = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$", cur)
if not m:
    sys.exit(f"error: current Cargo.toml version '{cur}' is not valid SemVer")
maj, min_, pat = map(int, m.groups())
if arg == "patch":
    out = f"{maj}.{min_}.{pat + 1}"
elif arg == "minor":
    out = f"{maj}.{min_ + 1}.0"
elif arg == "major":
    out = f"{maj + 1}.0.0"
else:
    cand = arg[1:] if arg.startswith("v") else arg
    if not re.match(r"^\d+\.\d+\.\d+([-.][0-9A-Za-z.]+)?$", cand):
        sys.exit(f"error: target version '{arg}' must be X.Y.Z, vX.Y.Z, patch, minor, or major")
    out = cand
print(out)
PYEOF
)"
TAG="v${TARGET_VER}"

# Preconditions: branch, clean working tree, up-to-date with origin, tag unused.
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [ "$ALLOW_BRANCH" -eq 0 ] && [ "$BRANCH" != "main" ]; then
    echo "error: releases must be cut from 'main' (currently on '${BRANCH}'; pass --allow-branch to override)." >&2
    exit 1
fi

if [ -n "$(git status --porcelain)" ]; then
    echo "error: working tree is dirty; commit or stash changes before cutting a release." >&2
    git status --short >&2
    exit 1
fi

if git remote get-url origin >/dev/null 2>&1; then
    echo "Fetching origin refs and tags..."
    git fetch origin --tags --quiet
    if [ "$BRANCH" = "main" ] && git rev-parse --verify origin/main >/dev/null 2>&1; then
        LOCAL_SHA="$(git rev-parse HEAD)"
        REMOTE_SHA="$(git rev-parse origin/main)"
        if [ "$LOCAL_SHA" != "$REMOTE_SHA" ]; then
            echo "error: local 'main' (${LOCAL_SHA:0:7}) differs from 'origin/main' (${REMOTE_SHA:0:7}). Pull/push first." >&2
            exit 1
        fi
    fi
fi

if git rev-parse --verify "refs/tags/${TAG}" >/dev/null 2>&1; then
    echo "error: tag '${TAG}' already exists locally." >&2
    exit 1
fi
if git remote get-url origin >/dev/null 2>&1 && git ls-remote --tags origin "refs/tags/${TAG}" | grep -q .; then
    echo "error: tag '${TAG}' already exists on origin." >&2
    exit 1
fi

NEED_BUMP=1
if [ "$TARGET_VER" = "$CURRENT_VER" ]; then
    NEED_BUMP=0
fi

REPO_SLUG="$(git remote get-url origin 2>/dev/null | sed -E 's#^(git@github\.com:|https://github\.com/)##; s#\.git$##' || true)"
HEAD_SHORT="$(git rev-parse --short HEAD)"

echo "Release plan:"
echo "  Branch:          ${BRANCH} (${HEAD_SHORT})"
echo "  Current version: ${CURRENT_VER}"
echo "  Target version:  ${TARGET_VER} (tag: ${TAG})"
echo "  Bump Cargo.toml: $([ "$NEED_BUMP" -eq 1 ] && echo "yes" || echo "no (tagging existing version)")"
echo "  Run tests:       $([ "$SKIP_TESTS" -eq 1 ] && echo "no (--skip-tests)" || echo "yes (clippy + cargo test --workspace)")"
echo "  Push to origin:  $([ "$NO_PUSH" -eq 1 ] && echo "no (--no-push)" || echo "yes")"

if [ "$DRY_RUN" -eq 1 ]; then
    echo ""
    echo "[dry-run] Preconditions satisfied; no files or git refs were modified."
    exit 0
fi

# 1. Bump [workspace.package].version in Cargo.toml and refresh Cargo.lock.
if [ "$NEED_BUMP" -eq 1 ]; then
    python3 - "$TARGET_VER" <<'PYEOF'
import re, sys
target = sys.argv[1]
txt = open("Cargo.toml", encoding="utf-8").read()
def repl(m):
    body, count = re.subn(r'(?m)^(version\s*=\s*")[^"]+(")', rf'\g<1>{target}\g<2>', m.group(1), count=1)
    if count != 1:
        sys.exit("error: could not update version in [workspace.package]")
    return f"[workspace.package]\n{body}"
new_txt, n = re.subn(r"(?ms)^\[workspace\.package\]\n(.*?)(?=^\[|\Z)", repl, txt, count=1)
if n != 1:
    sys.exit("error: could not locate [workspace.package]")
open("Cargo.toml", "w", encoding="utf-8").write(new_txt)
PYEOF
    echo "Updated Cargo.toml workspace version -> ${TARGET_VER}; refreshing Cargo.lock..."
    cargo check --workspace --quiet
fi

# Verify Cargo.lock is clean for `--locked` release builds.
cargo metadata --locked --no-deps --format-version 1 >/dev/null

# 2. Run local clippy + workspace tests unless explicitly skipped.
if [ "$SKIP_TESTS" -eq 0 ]; then
    echo "Running clippy and workspace tests..."
    cargo clippy --workspace --all-targets --locked -- -D warnings
    cargo test --workspace --locked
fi

# 3. Commit version bump (if needed) and create annotated tag.
if [ "$NEED_BUMP" -eq 1 ]; then
    git add Cargo.toml Cargo.lock
    git commit -m "Release ${TAG}"
fi

git tag -a "$TAG" -m "artpop-rust ${TAG}"
echo "Created annotated tag ${TAG} at $(git rev-parse --short HEAD)."

# 4. Push branch + tag (atomically) to trigger .github/workflows/release.yml.
if [ "$NO_PUSH" -eq 1 ]; then
    echo ""
    echo "Local release prepared (--no-push). To publish, run:"
    if [ "$NEED_BUMP" -eq 1 ]; then
        echo "  git push --atomic origin ${BRANCH} ${TAG}"
    else
        echo "  git push origin ${TAG}"
    fi
else
    if [ "$NEED_BUMP" -eq 1 ]; then
        git push --atomic origin "$BRANCH" "$TAG"
    else
        git push origin "$TAG"
    fi
    echo ""
    echo "Pushed ${TAG} to origin!"
    if [ -n "$REPO_SLUG" ]; then
        echo "  Workflow: https://github.com/${REPO_SLUG}/actions/workflows/release.yml"
        echo "  Release:  https://github.com/${REPO_SLUG}/releases/tag/${TAG}"
    fi
fi
