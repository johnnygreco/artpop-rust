#!/usr/bin/env python3
"""Extract the built artpop-rust binary from a maturin wheel, smoke-test it,
and package the standalone release archive (.tar.gz or .zip) + .sha256 file.

Zero external Python dependencies (stdlib only).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import shutil
import stat
import struct
import subprocess
import tarfile
import zipfile
from pathlib import Path

WHEEL_GLOBS: dict[str, str] = {
    "x86_64-unknown-linux-gnu": "*manylinux*x86_64.whl",
    "aarch64-unknown-linux-gnu": "*manylinux*aarch64.whl",
    "aarch64-apple-darwin": "*macosx*arm64.whl",
    "x86_64-apple-darwin": "*macosx*x86_64.whl",
    "x86_64-pc-windows-msvc": "*win_amd64.whl",
}

MACHO_64_LE_MAGIC = 0xFEEDFACF
MACHO_CPU_TYPE_X86_64 = 0x01000007
MACHO_CPU_TYPE_ARM64 = 0x0100000C


def find_wheel(wheels_dir: Path, target: str) -> Path:
    pattern = WHEEL_GLOBS.get(target)
    if pattern is None:
        raise ValueError(f"Unsupported target '{target}' (expected one of {sorted(WHEEL_GLOBS)})")
    matches = sorted(Path(p) for p in glob.glob(str(wheels_dir / pattern)))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly 1 wheel matching {wheels_dir / pattern}, found {matches}")
    return matches[0]


def extract_binary_from_wheel(wheel_path: Path, target: str, dest: Path) -> Path:
    is_win = "windows" in target
    bin_name = "artpop-rust.exe" if is_win else "artpop-rust"
    suffix = f".data/scripts/{bin_name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel_path) as zf:
        members = [n for n in zf.namelist() if n.endswith(suffix)]
        if len(members) != 1:
            raise RuntimeError(f"Expected 1 binary ending with '{suffix}' in {wheel_path}, found {members}")
        with zf.open(members[0]) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)
    if not is_win:
        mode = dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        os.chmod(dest, mode)
    return dest


def verify_cross_binary_arch(bin_path: Path, target: str) -> None:
    if "apple-darwin" in target:
        with open(bin_path, "rb") as f:
            hdr = f.read(8)
        if len(hdr) < 8:
            raise RuntimeError(f"Mach-O binary {bin_path} is truncated ({len(hdr)} bytes)")
        magic, cputype = struct.unpack("<II", hdr)
        if magic != MACHO_64_LE_MAGIC:
            raise RuntimeError(f"Expected 64-bit Mach-O magic 0x{MACHO_64_LE_MAGIC:08x}, got 0x{magic:08x} for {bin_path}")
        expected_cpu = MACHO_CPU_TYPE_X86_64 if "x86_64" in target else MACHO_CPU_TYPE_ARM64
        if cputype != expected_cpu:
            raise RuntimeError(f"Expected Mach-O cputype 0x{expected_cpu:08x} for {target}, got 0x{cputype:08x}")
        print(f"Verified Mach-O header: cputype=0x{cputype:08x} ({target})")
        return

    res = subprocess.run(["file", "-b", str(bin_path)], check=True, capture_output=True, text=True, encoding="utf-8")
    info = res.stdout.strip()
    print(info)
    expected_arch = "x86_64" if "x86_64" in target else "aarch64"
    if expected_arch not in info and not (expected_arch == "aarch64" and "arm64" in info):
        raise RuntimeError(f"Expected architecture '{expected_arch}' in `file -b` output: {info}")


def smoke_test_binary(bin_path: Path, target: str, native: bool) -> None:
    if native:
        subprocess.run([str(bin_path), "--version"], check=True)
        subprocess.run([str(bin_path), "skills", "list"], check=True)
        ops = subprocess.run([str(bin_path), "operations"], check=True, capture_output=True, text=True, encoding="utf-8")
        print("\n".join(ops.stdout.splitlines()[:5]))
    else:
        verify_cross_binary_arch(bin_path, target)


def package_archive(
    *,
    repo_root: Path,
    wheels_dir: Path,
    out_dir: Path,
    tag: str,
    target: str,
    native: bool,
    skip_smoke_test: bool = False,
) -> tuple[Path, Path]:
    wheel = find_wheel(wheels_dir, target)
    is_win = "windows" in target
    bin_name = "artpop-rust.exe" if is_win else "artpop-rust"
    stage_name = f"artpop-rust-{tag}-{target}"
    stage = out_dir / stage_name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    bin_dest = extract_binary_from_wheel(wheel, target, stage / bin_name)
    if not skip_smoke_test:
        smoke_test_binary(bin_dest, target, native=native)

    for doc in ("LICENSE", "LICENSE-ArtPop", "README.md"):
        src_doc = repo_root / doc
        if src_doc.is_file():
            shutil.copy2(src_doc, stage / doc)
    skills_src = repo_root / "skills"
    if skills_src.is_dir():
        shutil.copytree(skills_src, stage / "skills")

    if is_win:
        archive_name = f"{stage_name}.zip"
        archive_path = out_dir / archive_name
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(stage):
                for fname in sorted(files):
                    full = Path(root) / fname
                    zf.write(full, full.relative_to(out_dir).as_posix())
    else:
        archive_name = f"{stage_name}.tar.gz"
        archive_path = out_dir / archive_name
        with tarfile.open(archive_path, "w:gz") as tf:
            tf.add(stage, arcname=stage_name)

    digest = hashlib.sha256()
    with open(archive_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    sha_path = out_dir / f"{archive_name}.sha256"
    sha_path.write_bytes(f"{digest.hexdigest()}  {archive_name}\n".encode("utf-8"))
    shutil.rmtree(stage)
    print(f"Packaged {archive_name} ({archive_path.stat().st_size} bytes, sha256={digest.hexdigest()[:16]}...)")
    return archive_path, sha_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Package standalone release archive from a built maturin wheel.")
    ap.add_argument("--tag", required=True, help="Release tag (e.g. v0.0.6)")
    ap.add_argument("--target", required=True, choices=sorted(WHEEL_GLOBS), help="Rust target triple")
    ap.add_argument("--wheels-dir", default="dist-wheels", help="Directory containing built .whl files")
    ap.add_argument("--out-dir", default="dist-archives", help="Output directory for archive and .sha256")
    ap.add_argument("--repo-root", default=".", help="Repository root containing LICENSE, README.md, skills/")
    ap.add_argument("--cross", action="store_true", help="Target is cross-compiled (verify binary architecture instead of executing)")
    ap.add_argument("--skip-smoke-test", action="store_true", help="Skip smoke testing the extracted binary")
    args = ap.parse_args()

    package_archive(
        repo_root=Path(args.repo_root).resolve(),
        wheels_dir=Path(args.wheels_dir).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        tag=args.tag,
        target=args.target,
        native=not args.cross,
        skip_smoke_test=args.skip_smoke_test,
    )


if __name__ == "__main__":
    main()
