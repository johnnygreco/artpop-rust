"""Unit tests for tools/perf_suite.py (stdlib unittest, zero external deps)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_suite as ps


class PerfSuiteTests(unittest.TestCase):
    def test_paired_ratio_ci_is_deterministic_and_bounded(self) -> None:
        base = [100.0, 102.0, 98.0, 101.0, 99.0]
        head = [20.0, 20.5, 19.5, 20.2, 19.8]
        a = ps.paired_ratio_ci(base, head)
        b = ps.paired_ratio_ci(base, head)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["median"], 5.0, places=2)
        self.assertGreater(a["ci95_low"], 4.8)
        self.assertLess(a["ci95_high"], 5.2)

    def test_classify_delta_distinguishes_regression_noisy_faster_same(self) -> None:
        # Clear 25% regression with tight CI below 1.0 -> regression
        self.assertEqual(ps.classify_delta({"median": 0.78, "ci95_low": 0.75, "ci95_high": 0.82}, 15.0), "regression")
        # Slow median but CI crosses 1.0 (noisy) -> NOT a regression!
        self.assertEqual(ps.classify_delta({"median": 0.85, "ci95_low": 0.75, "ci95_high": 1.12}, 15.0), "noisy")
        # Clear 20% speedup with CI above 1.0 -> faster
        self.assertEqual(ps.classify_delta({"median": 1.25, "ci95_low": 1.18, "ci95_high": 1.32}, 15.0), "faster")
        # Small difference inside noise floor -> same
        self.assertEqual(ps.classify_delta({"median": 1.01, "ci95_low": 0.98, "ci95_high": 1.04}, 15.0), "same")

    def test_scientific_parity_accepts_close_and_rejects_corrupt(self) -> None:
        p = ps.verify_scientific_parity(
            "population_1m",
            {"total_mag_g": 5.1234567, "total_mag_i": 4.2345678},
            {"total_mag_g": 5.12345671, "total_mag_i": 4.23456781},
        )
        self.assertLess(p["max_rel_diff"], 1e-7)
        with self.assertRaises(AssertionError):
            ps.verify_scientific_parity(
                "population_1m",
                {"total_mag_g": 5.1234567},
                {"total_mag_g": 5.5},
            )
        with self.assertRaises(AssertionError):
            ps.verify_scientific_parity(
                "artificial_2k",
                {"sky_counts": 40627.39, "expected_source_counts": 1.0e8},
                {"sky_counts": 40000.0, "expected_source_counts": 1.0e8},
            )

    def test_compare_kernel_reports_and_markdown_render(self) -> None:
        base_k = {
            "kernels": [
                {"id": "k1", "label": "kernel 1", "median_ms": 20.0, "samples_ms": [20.0, 20.1, 19.9, 20.2, 19.8], "checksum": 1.25},
                {"id": "k2", "label": "kernel 2", "median_ms": 10.0, "samples_ms": [10.0, 10.1, 9.9, 10.0, 10.0], "checksum": 42.0},
            ]
        }
        head_k = {
            "kernels": [
                {"id": "k1", "label": "kernel 1", "median_ms": 5.0, "samples_ms": [5.0, 5.1, 4.9, 5.0, 5.0], "checksum": 1.2500001},
                {"id": "k2", "label": "kernel 2", "median_ms": 13.0, "samples_ms": [13.0, 13.1, 12.9, 13.0, 13.0], "checksum": 42.0},
            ]
        }
        cmp = ps.compare_kernel_reports(base_k, head_k, 15.0)
        self.assertEqual(cmp["regressions"], ["k2"])
        self.assertEqual(cmp["rows"][0]["status"], "faster")
        self.assertEqual(cmp["rows"][1]["status"], "regression")
        self.assertLess(cmp["rows"][0]["checksum_rel_diff"], 1e-6)

        ab_report = {
            "mode": "ab",
            "host": {"platform": "Linux", "cpu": "EPYC", "logical_cpus": 4},
            "threads": 4,
            "warmup": 1,
            "repeat": 5,
            "thresholds": {"max_time_regression_pct": 15.0, "max_rss_regression_pct": 15.0},
            "base": {"ref": "main", "sha256": "a" * 64, "size_bytes": 12_000_000},
            "head": {"ref": "pr", "sha256": "b" * 64, "size_bytes": 13_000_000},
            "summary": {
                "geomean_wall_speedup": 2.5,
                "geomean_inproc_speedup": 3.0,
                "geomean_rss_reduction": 4.0,
                "regressions": [],
                "kernel_regressions": ["k2"],
                "noisy_cases": ["population_1m"],
            },
            "skipped_cases": {"batch_artificial_2k": "base binary does not support streaming batch"},
            "cases": {
                "population_1m": {
                    "base": {"wall_ms": {"median": 50.0, "cv_pct": 12.2}, "peak_rss_bytes": {"median": 40 << 20}, "artifact_bytes": 20 << 20, "load_range": [0.5, 0.7]},
                    "head": {"wall_ms": {"median": 20.0, "cv_pct": 1.0}, "peak_rss_bytes": {"median": 10 << 20}, "artifact_bytes": 100 << 10, "load_range": [0.5, 0.7]},
                    "wall_speedup": {"median": 2.5, "ci95_low": 2.4, "ci95_high": 2.6},
                    "inproc_speedup": {"median": 3.0, "ci95_low": 2.9, "ci95_high": 3.1},
                    "rss_ratio": {"median": 4.0, "ci95_low": 4.0, "ci95_high": 4.0},
                    "status": "faster",
                    "parity": {"max_rel_diff": 1e-12},
                }
            },
            "kernels_ab": cmp,
        }
        md = ps.render_markdown(ab_report)
        self.assertIn(ps.STICKY_MARKER, md)
        self.assertIn("population_1m", md)
        self.assertIn("2.50×", md)
        self.assertIn("Core Kernels", md)
        self.assertIn("KERNEL REGRESSION", md)
        self.assertIn("Noise notice", md)
        self.assertIn("Skipped cases", md)
        self.assertEqual(json.loads(json.dumps(ab_report))["mode"], "ab")

    def test_compare_kernel_reports_rejects_nan_checksum(self) -> None:
        base_k = {"kernels": [{"id": "k1", "label": "k1", "median_ms": 5.0, "samples_ms": [5.0], "checksum": 1.0}]}
        head_k = {"kernels": [{"id": "k1", "label": "k1", "median_ms": 5.0, "samples_ms": [5.0], "checksum": float("nan")}]}
        with self.assertRaises(AssertionError):
            ps.compare_kernel_reports(base_k, head_k, 15.0)

    def test_ab_git_cli_parser_defaults(self) -> None:
        parser = ps.build_parser()
        args = parser.parse_args(["ab-git", "--base-ref", "main", "--offline", "--repeat", "3"])
        self.assertEqual(args.command, "ab-git")
        self.assertEqual(args.base_ref, "main")
        self.assertTrue(args.offline)
        self.assertEqual(args.repeat, 3)

    def test_scientific_parity_spatial_tolerance(self) -> None:
        ps.verify_scientific_parity("sersic_ideal_1m", {"image_sum": 1000.0}, {"image_sum": 1000.5})
        with self.assertRaises(AssertionError):
            ps.verify_scientific_parity("sersic_ideal_1m", {"image_sum": 1000.0}, {"image_sum": 1010.0})


if __name__ == "__main__":
    unittest.main()
