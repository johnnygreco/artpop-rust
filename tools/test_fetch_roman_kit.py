"""Unit tests for skills/observatory-roman-wfi/scripts/fetch_roman_kit.py."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "observatory-roman-wfi"
    / "scripts"
    / "fetch_roman_kit.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("fetch_roman_kit", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FetchRomanKitTests(unittest.TestCase):
    def test_resolve_artpop_cmd_uses_installed_binary_when_on_path(self) -> None:
        mod = _load_module()
        with mock.patch.object(mod.shutil, "which", side_effect=lambda name: "/usr/local/bin/artpop-rust" if name == "artpop-rust" else None):
            self.assertEqual(mod.resolve_artpop_cmd("artpop-rust"), ["artpop-rust"])

    def test_resolve_artpop_cmd_falls_back_to_uvx_when_not_installed(self) -> None:
        mod = _load_module()
        with mock.patch.object(mod.shutil, "which", side_effect=lambda name: "/usr/local/bin/uvx" if name == "uvx" else None):
            self.assertEqual(mod.resolve_artpop_cmd("artpop-rust"), ["uvx", "artpop-rust"])

    def test_resolve_artpop_cmd_splits_explicit_uvx_command(self) -> None:
        mod = _load_module()
        self.assertEqual(mod.resolve_artpop_cmd("uvx artpop-rust"), ["uvx", "artpop-rust"])

    def test_resolve_artpop_cmd_preserves_existing_path_with_spaces(self) -> None:
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "dir with spaces" / "artpop-rust"
            bin_path.parent.mkdir(parents=True, exist_ok=True)
            bin_path.write_text("stub", encoding="utf-8")
            self.assertEqual(mod.resolve_artpop_cmd(str(bin_path)), [str(bin_path)])


if __name__ == "__main__":
    unittest.main()
