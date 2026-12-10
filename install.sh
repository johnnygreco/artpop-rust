#!/bin/sh
# artpop-rust installer — downloads a verified prebuilt binary from GitHub Releases.
#
# Standard usage:
#   curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh
#
# Options (pass via `sh -s -- ...`):
#   --version <tag>          Install a specific release tag (default: latest release)
#   --dir <path>             Installation directory (default: $ARTPOP_INSTALL_DIR or ~/.local/bin)
#   --setup                  Run `artpop-rust setup` after install (auto-detects Cursor/Claude/Codex, installs skills & MCP)
#   --with-skills [dir]      Also install bundled Agent Skills (default: ~/.agents/skills)
#   --repo <owner/repo>      Override GitHub repository (default: johnnygreco/artpop-rust)
#   -h, --help               Show this help message
set -eu

REPO="${ARTPOP_REPO:-johnnygreco/artpop-rust}"
VERSION="${ARTPOP_VERSION:-}"
INSTALL_DIR="${ARTPOP_INSTALL_DIR:-$HOME/.local/bin}"
RUN_SETUP=0
INSTALL_SKILLS=0
SKILLS_DIR="${ARTPOP_SKILLS_DIR:-$HOME/.agents/skills}"

usage() {
    cat <<'EOF'
artpop-rust installer

Usage:
  curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh
  curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh -s -- [OPTIONS]

Options:
  --version <tag>       Release tag to install (e.g. v0.2.0; default: latest)
  --dir <path>          Destination directory for artpop-rust (default: ~/.local/bin)
  --setup               Run `artpop-rust setup` after install (install skills + register MCP for detected agents)
  --with-skills [dir]   Install bundled Agent Skills into [dir] (default: ~/.agents/skills)
  --repo <owner/repo>   GitHub repository (default: johnnygreco/artpop-rust)
  -h, --help            Show help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            VERSION="${2:?--version requires a tag}"
            shift 2
            ;;
        --dir)
            INSTALL_DIR="${2:?--dir requires a path}"
            shift 2
            ;;
        --setup)
            RUN_SETUP=1
            shift 1
            ;;
        --with-skills)
            INSTALL_SKILLS=1
            if [ "$#" -ge 2 ] && [ "${2#-}" = "$2" ]; then
                SKILLS_DIR="$2"
                shift 2
            else
                shift 1
            fi
            ;;
        --repo)
            REPO="${2:?--repo requires owner/repo}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "error: required command '$1' not found in PATH" >&2
        exit 1
    fi
}

need_cmd curl
need_cmd tar
need_cmd uname

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$os" in
        Linux)  os_part="unknown-linux-gnu" ;;
        Darwin) os_part="apple-darwin" ;;
        *)
            echo "error: unsupported OS '$os' (prebuilt binaries are published for Linux and macOS)." >&2
            echo "Build from source instead: cargo install --git https://github.com/${REPO}.git artpop-cli" >&2
            exit 1
            ;;
    esac
    case "$arch" in
        x86_64|amd64)  arch_part="x86_64" ;;
        arm64|aarch64) arch_part="aarch64" ;;
        *)
            echo "error: unsupported architecture '$arch' (supported: x86_64, arm64/aarch64)." >&2
            echo "Build from source instead: cargo install --git https://github.com/${REPO}.git artpop-cli" >&2
            exit 1
            ;;
    esac
    printf '%s-%s\n' "$arch_part" "$os_part"
}

resolve_latest_version() {
    # Follow the HTML redirect from /releases/latest rather than hitting the rate-limited REST API.
    final_url="$(curl -fsSL -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" 2>/dev/null || true)"
    case "$final_url" in
        */releases/tag/*)
            tag="${final_url##*/releases/tag/}"
            ;;
        *)
            tag=""
            ;;
    esac
    if [ -z "$tag" ]; then
        echo "error: no published GitHub Release found for ${REPO}." >&2
        echo "Install from source instead:" >&2
        echo "  cargo install --git https://github.com/${REPO}.git artpop-cli" >&2
        exit 1
    fi
    printf '%s\n' "$tag"
}

verify_sha256() {
    file="$1"
    expected="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$file" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    elif command -v openssl >/dev/null 2>&1; then
        actual="$(openssl dgst -sha256 "$file" | awk '{print $NF}')"
    else
        echo "error: no SHA-256 tool found (need sha256sum, shasum, or openssl); refusing unverified install." >&2
        exit 1
    fi
    if [ "$actual" != "$expected" ]; then
        echo "error: SHA-256 mismatch for $(basename "$file")" >&2
        echo "  expected: $expected" >&2
        echo "  actual:   $actual" >&2
        exit 1
    fi
}

TARGET="$(detect_target)"
if [ -z "$VERSION" ]; then
    VERSION="$(resolve_latest_version)"
else
    case "$VERSION" in
        v*) ;;
        *)  VERSION="v${VERSION}" ;;
    esac
fi

ARCHIVE="artpop-rust-${VERSION}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT INT TERM

echo "Installing artpop-rust ${VERSION} (${TARGET})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED="$(awk -v name="$ARCHIVE" '$2 == name || $2 == "*"name {print $1}' "${TMP_DIR}/SHA256SUMS.txt" | head -n 1)"
if [ -z "$EXPECTED" ]; then
    echo "error: ${ARCHIVE} was not listed in SHA256SUMS.txt" >&2
    exit 1
fi
verify_sha256 "${TMP_DIR}/${ARCHIVE}" "$EXPECTED"
echo "Verified SHA-256: ${EXPECTED}"

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}"
EXTRACTED="${TMP_DIR}/artpop-rust-${VERSION}-${TARGET}"

mkdir -p "$INSTALL_DIR"
cp "${EXTRACTED}/artpop-rust" "${INSTALL_DIR}/artpop-rust.tmp"
chmod 0755 "${INSTALL_DIR}/artpop-rust.tmp"
mv -f "${INSTALL_DIR}/artpop-rust.tmp" "${INSTALL_DIR}/artpop-rust"

echo "Installed binary: ${INSTALL_DIR}/artpop-rust"

if [ "$RUN_SETUP" -eq 1 ]; then
    "${INSTALL_DIR}/artpop-rust" --format text setup
elif [ "$INSTALL_SKILLS" -eq 1 ] && [ -d "${EXTRACTED}/skills" ]; then
    mkdir -p "$SKILLS_DIR"
    for skill in "${EXTRACTED}/skills"/*; do
        [ -d "$skill" ] || continue
        name="$(basename "$skill")"
        rm -rf "${SKILLS_DIR:?}/${name}"
        cp -R "$skill" "${SKILLS_DIR}/${name}"
        echo "Installed skill:  ${SKILLS_DIR}/${name}"
    done
fi

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo ""
        echo "Add ${INSTALL_DIR} to your PATH:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac

if [ "$RUN_SETUP" -eq 0 ]; then
    echo ""
    echo "Next: auto-configure Cursor / Claude Code / Codex skills & MCP in one command:"
    echo "  ${INSTALL_DIR}/artpop-rust setup"
    echo "  ${INSTALL_DIR}/artpop-rust --version"
fi
