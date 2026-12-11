"""Unit tests for tools/package_release_archive.py (stdlib unittest, zero external deps)."""
from __future__ import annotations

import hashlib
import stat
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_release_archive as pra


def _make_stub_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (root / "LICENSE-ArtPop").write_text("MIT\n", encoding="utf-8")
    (root / "README.md").write_text("# artpop-rust\n", encoding="utf-8")
    skill_dir = root / "skills" / "simulate-astro-object"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text("---\nname: simulate-astro-object\n---\n", encoding="utf-8")


def _make_stub_wheel(wheels_dir: Path, filename: str, bin_name: str, payload: bytes) -> Path:
    wheels_dir.mkdir(parents=True, exist_ok=True)
    whl = wheels_dir / filename
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr(f"artpop_rust-0.0.6.data/scripts/{bin_name}", payload)
        zf.writestr("artpop_rust-0.0.6.dist-info/METADATA", "Name: artpop-rust\n")
    return whl


class PackageReleaseArchiveTests(unittest.TestCase):
    def test_packages_unix_tarball_with_executable_binary_and_verified_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            repo = tmp / "repo"
            wheels = tmp / "wheels"
            out = tmp / "out"
            _make_stub_repo(repo)
            payload = b"#!/bin/sh\necho artpop-rust 0.0.6\n"
            _make_stub_wheel(wheels, "artpop_rust-0.0.6-py3-none-macosx_11_0_arm64.whl", "artpop-rust", payload)
            _make_stub_wheel(wheels, "artpop_rust-0.0.6-py3-none-macosx_10_12_x86_64.whl", "artpop-rust", b"intel-bin")

            archive, sha_file = pra.package_archive(
                repo_root=repo,
                wheels_dir=wheels,
                out_dir=out,
                tag="v0.0.6",
                target="aarch64-apple-darwin",
                native=True,
                skip_smoke_test=True,
            )
            self.assertEqual(archive.name, "artpop-rust-v0.0.6-aarch64-apple-darwin.tar.gz")
            self.assertEqual(sha_file.name, "artpop-rust-v0.0.6-aarch64-apple-darwin.tar.gz.sha256")

            expected_hex = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertEqual(sha_file.read_text(encoding="utf-8"), f"{expected_hex}  {archive.name}\n")

            with tarfile.open(archive, "r:gz") as tf:
                names = set(tf.getnames())
                bin_member = tf.getmember("artpop-rust-v0.0.6-aarch64-apple-darwin/artpop-rust")
                self.assertTrue(bin_member.mode & stat.S_IXUSR, f"binary not executable: {oct(bin_member.mode)}")
                extracted = tf.extractfile(bin_member)
                assert extracted is not None
                self.assertEqual(extracted.read(), payload)
                self.assertIn("artpop-rust-v0.0.6-aarch64-apple-darwin/LICENSE", names)
                self.assertIn("artpop-rust-v0.0.6-aarch64-apple-darwin/README.md", names)
                self.assertIn("artpop-rust-v0.0.6-aarch64-apple-darwin/skills/simulate-astro-object/SKILL.md", names)

    def test_packages_windows_zip_archive_with_exe_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            repo = tmp / "repo"
            wheels = tmp / "wheels"
            out = tmp / "out"
            _make_stub_repo(repo)
            payload = b"MZ-stub-exe"
            _make_stub_wheel(wheels, "artpop_rust-0.0.6-py3-none-win_amd64.whl", "artpop-rust.exe", payload)

            archive, sha_file = pra.package_archive(
                repo_root=repo,
                wheels_dir=wheels,
                out_dir=out,
                tag="v0.0.6",
                target="x86_64-pc-windows-msvc",
                native=True,
                skip_smoke_test=True,
            )
            self.assertEqual(archive.name, "artpop-rust-v0.0.6-x86_64-pc-windows-msvc.zip")
            expected_hex = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertEqual(sha_file.read_bytes(), f"{expected_hex}  {archive.name}\n".encode("utf-8"))

            with zipfile.ZipFile(archive) as zf:
                names = set(zf.namelist())
                self.assertIn("artpop-rust-v0.0.6-x86_64-pc-windows-msvc/artpop-rust.exe", names)
                self.assertEqual(zf.read("artpop-rust-v0.0.6-x86_64-pc-windows-msvc/artpop-rust.exe"), payload)
                self.assertIn("artpop-rust-v0.0.6-x86_64-pc-windows-msvc/LICENSE", names)

    def test_verify_cross_binary_arch_checks_macho_cputype_not_path_name(self) -> None:
        import struct

        with tempfile.TemporaryDirectory() as tmp_s:
            # Directory name deliberately contains `x86_64-apple-darwin` to ensure
            # architecture verification inspects binary headers, never the path string.
            stage = Path(tmp_s) / "artpop-rust-v0.0.6-x86_64-apple-darwin"
            stage.mkdir(parents=True, exist_ok=True)
            bin_path = stage / "artpop-rust"

            # Arm64 Mach-O header must FAIL for x86_64-apple-darwin.
            bin_path.write_bytes(struct.pack("<II", pra.MACHO_64_LE_MAGIC, pra.MACHO_CPU_TYPE_ARM64) + b"\x00" * 32)
            with self.assertRaises(RuntimeError):
                pra.verify_cross_binary_arch(bin_path, "x86_64-apple-darwin")
            pra.verify_cross_binary_arch(bin_path, "aarch64-apple-darwin")

            # x86_64 Mach-O header must PASS for x86_64-apple-darwin and FAIL for arm64.
            bin_path.write_bytes(struct.pack("<II", pra.MACHO_64_LE_MAGIC, pra.MACHO_CPU_TYPE_X86_64) + b"\x00" * 32)
            pra.verify_cross_binary_arch(bin_path, "x86_64-apple-darwin")
            with self.assertRaises(RuntimeError):
                pra.verify_cross_binary_arch(bin_path, "aarch64-apple-darwin")


if __name__ == "__main__":
    unittest.main()
