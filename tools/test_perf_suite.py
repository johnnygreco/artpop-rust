"""Unit tests for tools/perf_suite.py (stdlib unittest, zero external deps)."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_suite as ps


class PerfSuiteTests(unittest.TestCase):
    def test_paired_ratio_ci_is_deterministic_and_bounded(self) -> None:
        base = [100.0, 102.0, 98.0, 101.0, 99.0, 100.5]
        head = [20.0, 20.5, 19.5, 20.2, 19.8, 20.1]
        a = ps.paired_ratio_ci(base, head)
        b = ps.paired_ratio_ci(base, head)
        self.assertEqual(a, b)
        self.assertEqual(a["n"], 6)
        self.assertAlmostEqual(a["median"], 5.0, places=2)
        self.assertGreater(a["ci95_low"], 4.8)
        self.assertLess(a["ci95_high"], 5.2)

    def test_classify_delta_all_regimes_and_low_n_guard(self) -> None:
        # Insufficient samples (n < 5) must never claim regression or faster.
        self.assertEqual(ps.classify_delta({"n": 1, "median": 0.50, "ci95_low": 0.50, "ci95_high": 0.50}, 15.0), "insufficient")
        self.assertEqual(ps.classify_delta({"n": 3, "median": 2.00, "ci95_low": 1.90, "ci95_high": 2.10}, 15.0), "insufficient")
        # Clear 25% regression with tight CI below 1.0 -> regression
        self.assertEqual(ps.classify_delta({"n": 6, "median": 0.78, "ci95_low": 0.75, "ci95_high": 0.82}, 15.0), "regression")
        # Tight 11% slowdown (below 15% regression gate, but clearly < 1.0) -> slower (NOT same!)
        self.assertEqual(ps.classify_delta({"n": 6, "median": 0.89, "ci95_low": 0.88, "ci95_high": 0.90}, 15.0), "slower")
        # Median 15% slower but CI crosses 1.0 slightly (not wide enough for noisy) -> inconclusive (NOT same!)
        self.assertEqual(ps.classify_delta({"n": 5, "median": 0.85, "ci95_low": 0.80, "ci95_high": 1.02}, 15.0), "inconclusive")
        # Wide CI crossing 1.0 -> noisy
        self.assertEqual(ps.classify_delta({"n": 6, "median": 0.85, "ci95_low": 0.75, "ci95_high": 1.12}, 15.0), "noisy")
        # Clear 20% speedup with CI above 1.0 -> faster
        self.assertEqual(ps.classify_delta({"n": 6, "median": 1.25, "ci95_low": 1.18, "ci95_high": 1.32}, 15.0), "faster")
        # Small difference inside noise floor -> same
        self.assertEqual(ps.classify_delta({"n": 6, "median": 1.01, "ci95_low": 0.98, "ci95_high": 1.04}, 15.0), "same")

    def test_combine_workflow_status_gates_wall_inproc_rss_and_parity(self) -> None:
        self.assertEqual(ps.combine_workflow_status("regression", "same", "same", True), ("regression", ["wall"]))
        self.assertEqual(ps.combine_workflow_status("same", "regression", "regression", True), ("regression", ["inproc", "rss"]))
        self.assertEqual(ps.combine_workflow_status("faster", "faster", "same", False), ("parity_fail", []))
        self.assertEqual(ps.combine_workflow_status("slower", "same", "same", True), ("slower", []))
        self.assertEqual(ps.combine_workflow_status("faster", "same", "same", True), ("faster", []))

    def test_scientific_parity_records_failures_missing_keys_and_nondeterminism(self) -> None:
        ok = ps.verify_scientific_parity(
            "population_1m",
            {"total_mag_g": 5.1234567, "total_mag_i": 4.2345678},
            {"total_mag_g": 5.12345671, "total_mag_i": 4.23456781},
            head_samples_checks=[
                {"total_mag_g": 5.12345671, "total_mag_i": 4.23456781},
                {"total_mag_g": 5.12345671, "total_mag_i": 4.23456781},
            ],
        )
        self.assertTrue(ok["ok"])
        self.assertLess(ok["max_rel_diff"], 1e-7)

        # Out-of-tolerance mismatch returns ok=False (does not raise)
        bad = ps.verify_scientific_parity("population_1m", {"total_mag_g": 5.1234567}, {"total_mag_g": 5.5})
        self.assertFalse(bad["ok"])
        self.assertEqual(len(bad["failures"]), 1)

        # Missing head key must fail, not be skipped silently
        missing = ps.verify_scientific_parity("population_1m", {"total_mag_g": 5.1}, {})
        self.assertFalse(missing["ok"])
        self.assertIn("missing", missing["failures"][0])

        # Intra-head non-determinism across repetitions must fail
        nondet = ps.verify_scientific_parity(
            "population_1m",
            {"total_mag_g": 5.1},
            {"total_mag_g": 5.1},
            head_samples_checks=[{"total_mag_g": 5.1}, {"total_mag_g": 5.2}],
        )
        self.assertFalse(nondet["ok"])
        self.assertIn("non-deterministic", nondet["failures"][0])

        # Tightened spatial tolerance (1e-3)
        self.assertTrue(ps.verify_scientific_parity("sersic_ideal_1m", {"image_sum": 1000.0}, {"image_sum": 1000.5})["ok"])
        self.assertFalse(ps.verify_scientific_parity("sersic_ideal_1m", {"image_sum": 1000.0}, {"image_sum": 1010.0})["ok"])

        # Analytic sky_counts tolerance (1e-9)
        self.assertFalse(ps.verify_scientific_parity("artificial_2k", {"sky_counts": 40627.39}, {"sky_counts": 40000.0})["ok"])

    def test_compare_kernel_reports_checksum_gates_and_null_handling(self) -> None:
        base_k = {
            "kernels": [
                {"id": "k1", "label": "kernel 1", "median_ms": 20.0, "samples_ms": [20.0, 20.1, 19.9, 20.2, 19.8, 20.0], "checksum": 1.25},
                {"id": "k2", "label": "kernel 2", "median_ms": 10.0, "samples_ms": [10.0, 10.1, 9.9, 10.0, 10.0, 10.0], "checksum": 42.0},
                {"id": "k3", "label": "kernel 3", "median_ms": 10.0, "samples_ms": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0], "checksum": 1.0},
                {"id": "k4", "label": "kernel 4", "median_ms": 10.0, "samples_ms": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0], "checksum": 1.0},
            ]
        }
        head_k = {
            "kernels": [
                {"id": "k1", "label": "kernel 1", "median_ms": 5.0, "samples_ms": [5.0, 5.1, 4.9, 5.0, 5.0, 5.0], "checksum": 1.2500001},
                {"id": "k2", "label": "kernel 2", "median_ms": 13.0, "samples_ms": [13.0, 13.1, 12.9, 13.0, 13.0, 13.0], "checksum": 42.0},
                {"id": "k3", "label": "kernel 3", "median_ms": 2.0, "samples_ms": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0], "checksum": 999.0},
                {"id": "k4", "label": "kernel 4", "median_ms": 2.0, "samples_ms": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0], "checksum": None},
            ]
        }
        cmp = ps.compare_kernel_reports(base_k, head_k, 15.0)
        self.assertEqual(cmp["regressions"], ["k2"])
        self.assertEqual(len(cmp["checksum_failures"]), 2)
        rows = {r["id"]: r for r in cmp["rows"]}
        self.assertEqual(rows["k1"]["status"], "faster")
        self.assertEqual(rows["k2"]["status"], "regression")
        self.assertEqual(rows["k3"]["status"], "parity_fail")
        self.assertEqual(rows["k4"]["status"], "parity_fail")

    def test_markdown_render_handles_no_overlapping_kernels_and_parity_fail(self) -> None:
        empty_k = ps.compare_kernel_reports({"kernels": [{"id": "a", "label": "a", "median_ms": 1.0, "samples_ms": [1.0]}]}, {"kernels": [{"id": "b", "label": "b", "median_ms": 1.0, "samples_ms": [1.0]}]}, 15.0)
        self.assertIsNone(empty_k["geomean_speedup"])

        ab_report = {
            "mode": "ab",
            "host": {"platform": "Linux", "cpu": "EPYC", "logical_cpus": 4},
            "rss_method": "Linux `VmHWM` (`wait4` fallback)",
            "threads": 4,
            "warmup": 1,
            "repeat": 6,
            "thresholds": {"max_time_regression_pct": 15.0, "max_rss_regression_pct": 15.0},
            "base": {"ref": "main", "sha256": "a" * 64, "size_bytes": 12_000_000},
            "head": {"ref": "pr", "sha256": "b" * 64, "size_bytes": 13_000_000},
            "summary": {
                "geomean_wall_speedup": 2.5,
                "geomean_inproc_speedup": 3.0,
                "geomean_rss_reduction": 4.0,
                "regressions": [],
                "kernel_regressions": [],
                "parity_failures": ["population_1m.total_mag_g: mismatch"],
                "kernel_parity_failures": [],
                "noisy_cases": ["population_1m"],
            },
            "skipped_cases": {"batch_artificial_2k": "base binary does not support streaming batch"},
            "cases": {
                "population_1m": {
                    "base": {"wall_ms": {"median": 50.0, "cv_pct": 12.2}, "peak_rss_bytes": {"median": 40 << 20}, "artifact_bytes": 20 << 20, "load_range": [0.5, 0.7]},
                    "head": {"wall_ms": {"median": 20.0, "cv_pct": 1.0}, "peak_rss_bytes": {"median": 10 << 20}, "artifact_bytes": 100 << 10, "load_range": [0.5, 0.7]},
                    "wall_speedup": {"n": 6, "median": 2.5, "ci95_low": 2.4, "ci95_high": 2.6},
                    "inproc_speedup": {"n": 6, "median": 3.0, "ci95_low": 2.9, "ci95_high": 3.1},
                    "rss_ratio": {"n": 6, "median": 4.0, "ci95_low": 4.0, "ci95_high": 4.0},
                    "regression_metrics": [],
                    "status": "parity_fail",
                    "parity": {"ok": False, "max_rel_diff": 0.1, "failures": ["population_1m.total_mag_g: mismatch"]},
                }
            },
            "kernels_ab": empty_k,
        }
        md = ps.render_markdown(ab_report)
        self.assertIn(ps.STICKY_MARKER, md)
        self.assertIn("PARITY FAIL", md)
        self.assertIn("In-Proc Speedup (95% CI)", md)
        self.assertIn("No overlapping kernel IDs", md)
        self.assertIn("Noise notice", md)
        self.assertIn("Skipped cases", md)
        self.assertEqual(json.loads(json.dumps(ab_report))["mode"], "ab")

    def test_make_env_strips_artpop_vars_and_validates_args(self) -> None:
        old = os.environ.get("ARTPOP_EPHEMERAL")
        os.environ["ARTPOP_EPHEMERAL"] = "1"
        try:
            env = ps.make_env(4)
            self.assertNotIn("ARTPOP_EPHEMERAL", env)
            self.assertEqual(env["RAYON_NUM_THREADS"], "4")
        finally:
            if old is None:
                os.environ.pop("ARTPOP_EPHEMERAL", None)
            else:
                os.environ["ARTPOP_EPHEMERAL"] = old

        parser = ps.build_parser()
        args = parser.parse_args(["ab-git", "--base-ref", "main", "--offline", "--repeat", "6", "--allow-parity-diff"])
        self.assertEqual(args.command, "ab-git")
        self.assertEqual(args.repeat, 6)
        self.assertTrue(args.allow_parity_diff)

        bad_args = parser.parse_args(["ab-git", "--repeat", "0"])
        with self.assertRaises(SystemExit):
            ps._validate_run_args(bad_args)


if __name__ == "__main__":
    unittest.main()
