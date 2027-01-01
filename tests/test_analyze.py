"""Offline consistency and regression tests for the published measurements."""
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import analyze as a


class Measurements(unittest.TestCase):
    def test_snapshot(self):
        counts = dict(decode=228, host=198, widths=166, proposals=55, kernels=34,
                      segments=120, pairs=36, ranks=56, layers=381, barriers=180,
                      cpu=18, bits=80, distribution=10, deployment=5, exam=10,
                      first_pass=20, hybrid=6, dispatch=3, cpu_dispatch=2, streaming=6, tails=2)
        for name, count in counts.items():
            with self.subTest(table=name):
                rows = a.read(name)
                self.assertEqual(len(rows), count)
                for r in rows:
                    for k, v in r.items():
                        if k in a.TEXT:
                            self.assertRegex(v, r"^[a-z0-9_]+$")
                        else:
                            self.assertTrue(math.isfinite(v) and v >= 0)
                text = (a.DATA / (name + ".csv")).read_text(encoding="ascii")
                self.assertIsNone(re.search(r"\d{8}|\.\d{7}", text))

    def test_requests(self):
        rows = a.read("decode")
        self.assertEqual(len(a.group(rows, "case")), 26)
        self.assertEqual(len(a.group(rows, "case", "bucket", "sample")), len(rows))
        for (_, bucket), group in a.group(rows, "case", "bucket").items():
            lengths = [r["fresh"] + r["cached"] for r in group]
            expected = [33, 32, 32] * 2 if bucket == "short" else [int(bucket)] * 2
            self.assertEqual(lengths, expected)
            self.assertEqual([r["sample"] for r in group], list(range(1, len(group)+1)))
            for r in group:
                self.assertEqual(r["tokens"], 192)
                self.assertLessEqual(r["accepted"], r["offered"])
                self.assertGreater(r["decode_ms"], 0)
                self.assertLessEqual(r["fresh"] + r["cached"] + r["tokens"], r["context"])

    def test_host_and_widths(self):
        requests = a.group(a.read("decode"), "case", "bucket", "sample")
        widths = a.group(a.read("widths"), "case", "bucket")
        branches = a.group(a.read("proposals"), "case", "bucket")
        for key, rows in a.group(a.read("host"), "case", "bucket").items():
            for r in rows:
                q, = requests[key + (r["sample"],)]
                self.assertEqual(r["windows"] + q["accepted"] + 1, q["tokens"])
                ms = sum(v for k, v in r.items() if k.endswith("_ms"))
                self.assertAlmostEqual(ms, q["decode_ms"], delta=0.15)
            w = widths[key]
            self.assertEqual(a.total(w, "windows"), a.total(rows, "windows"))
            self.assertEqual(a.total(w, "emitted"), 191 * len(rows))
            for x in w:
                self.assertEqual(x["windows"] + x["accepted"], x["emitted"])
                self.assertEqual(x["windows"] * (x["width"] - 1), x["offered"])
            for k, v in (("step_ms", 1), ("verify_ms", 2)):
                selected = [x for x in w if min(x["width"], 2) == v]
                self.assertAlmostEqual(a.total(selected, "main_ms"), a.total(rows, k), places=5)
            if key in branches:
                for field in ("windows", "accepted", "emitted", "draft_ms"):
                    self.assertAlmostEqual(a.total(branches[key], field), a.total(w, field), places=5)
                self.assertEqual(a.total(branches[key], "proposed"), a.total(w, "offered"))

    def test_trace_partition(self):
        keys = ("case", "bucket", "stage")
        kernels = a.group(a.read("kernels"), *keys)
        segments = a.group(a.read("segments"), *keys)
        self.assertEqual(sum(rows[0]["windows"] for rows in segments.values()), 4710)
        traced = [r for r in a.read("decode") if r["traced"]]
        for key, rows in a.group(traced, "case", "bucket").items():
            phases = [r for r in a.read("kernels") if (r["case"], r["bucket"]) == key]
            self.assertEqual(a.total(phases, "emitted"), 191*len(rows))
        for key, parts in segments.items():
            kernel, = kernels[key]
            self.assertEqual(kernel["ar_calls"], 80)
            self.assertEqual(kernel["score_calls"], 8)
            self.assertEqual([r["segment"] for r in parts], ["front", "attention", "ffn", "tail"])
            for r in parts:
                self.assertEqual(r["windows"], kernel["windows"])
                self.assertEqual(r["emitted"], kernel["emitted"])
                self.assertAlmostEqual(a.total(parts, "wall_ms"), r["main_ms"], delta=0.000003)
                self.assertAlmostEqual(a.total(parts, "to_post_ms"), r["main_ms"], delta=0.000003)
                components = sum(v for k, v in r.items() if k.endswith("_ms")
                                 and k not in ("wall_ms", "main_ms", "to_post_ms"))
                self.assertAlmostEqual(components, r["wall_ms"], delta=0.000006)
        for key, layers in a.group(a.read("layers"), *keys).items():
            kernel, = kernels[key]
            self.assertEqual(len(a.group(layers, "layer")), 40)
            for parts in a.group(layers, "layer").values():
                self.assertEqual(a.total(parts, "windows"), kernel["windows"])
            self.assertAlmostEqual(a.total(layers, "ar_raw_ms") / kernel["windows"],
                                   kernel["allreduce_ms"], delta=0.000002)
            inner = [r for r in segments[key] if r["segment"] in ("attention", "ffn")]
            self.assertAlmostEqual(a.total(layers, "wall_ms"), a.total(inner, "wall_ms"), places=4)

    def test_communication(self):
        kernels = a.group(a.read("kernels"), "case", "bucket", "stage")
        for key, rows in a.group(a.read("ranks"), "case", "bucket").items():
            kernel, = kernels[key + ("step",)]
            self.assertEqual(sorted(r["rank"] for r in rows), list(range(4)))
            for field in ("allreduce_ms", "router_ms", "cpu_wait_kernel_ms"):
                actual = a.total(rows, field) / (4 * kernel["windows"])
                self.assertAlmostEqual(actual, kernel[field], delta=0.000001)
        widths = a.group(a.read("widths"), "case", "width")
        for key, rows in a.group(a.read("barriers"), "case", "width").items():
            w, = widths[key]
            self.assertEqual(a.total(rows, "launches"), 4*80*w["windows"])
            for r in rows:
                core = sum(r[k+"_us"] for k in ("write", "fence_publish", "peer_barrier", "reduce_store"))
                self.assertAlmostEqual(core, r["core_us"], delta=0.00003)

    def test_five_packages(self):
        packages = {"native", "s", "m", "gsq", "fitq"}
        for table in ("bits", "deployment", "exam", "first_pass", "distribution"):
            self.assertEqual({r["case"] for r in a.read(table)}, packages)
        for rows in a.group(a.read("bits"), "case").values():
            parts = {r["component"]: r for r in rows}
            self.assertEqual(len(parts), 16)
            for r in rows:
                self.assertAlmostEqual(8*r["bytes_m"]/r["parameters_m"], r["bpw"], delta=0.000001)
            for k in ("parameters_m", "bytes_m"):
                text = parts["core_no_table"][k] + parts["engram_table"][k]
                self.assertAlmostEqual(text, parts["text_with_table"][k])
                self.assertAlmostEqual(text + parts["vision"][k] + parts["mtp"][k],
                                       parts["all_indexed"][k])
        for rows in a.group(a.read("first_pass"), "case").values():
            self.assertEqual([r["fresh"] for r in rows], [33, 32, 32, 1533])
            self.assertEqual(a.total(rows[:3], "tokens"), 576)
        for r in a.read("exam"):
            self.assertEqual(r["questions"], 80)
            self.assertLessEqual(r["correct"], r["questions"])
            self.assertEqual(r["cached"], 0)

    def test_weighted_rate_and_missing_denominator(self):
        rows = [dict(tokens=n, decode_ms=t, wall_ms=t, accepted=0, offered=0)
                for n, t in [(10, 1000), (30, 1000), (20, 4000)]]
        self.assertEqual(a.service(rows)["tok_s"], 10)
        self.assertIsNone(a.service(rows)["accept_pct"])

    def test_synthetic_scope(self):
        rows = list(a.synthetic())
        self.assertEqual([r["requests"] for r in rows], [6, 6, 2])
        for r in rows:
            self.assertAlmostEqual(r["observed_host_ms_tok"],
                                   r["removed_ms_tok"] + r["hypothetical_ms_tok"])
            self.assertAlmostEqual(r["hypothetical_ms_tok"] * r["hypothetical_tok_s"], 1000)
        self.assertGreater(rows[0]["hypothetical_ms_tok"], 10)
        self.assertLess(rows[-1]["hypothetical_ms_tok"], 10)

    def test_control_populations(self):
        stream = a.read("streaming")
        self.assertEqual(a.total(stream, "answers"), 120)
        self.assertEqual(a.total(stream, "packets"), 1728)
        self.assertEqual(a.total(stream, "late_packets"), 44)
        self.assertEqual([r["case"] for r in a.read("hybrid")], ["a1", "b1", "c1", "c2", "b2", "a2"])
        for r in a.read("dispatch"):
            self.assertLessEqual(r["changed_keys"], r["keys"])
            self.assertLessEqual(r["changed_layers"], r["layers"])
        for r in a.read("cpu_dispatch"):
            self.assertGreater(r["comparisons"], 0)
            self.assertEqual(r["mismatches"], 0)

    def test_cli(self):
        out = subprocess.check_output([sys.executable, "-B", str(ROOT / "tools/analyze.py"),
                                       "all", "--json"], encoding="utf8")
        data = json.loads(out)
        self.assertEqual(set(data), set(a.SECTIONS))
        self.assertAlmostEqual(data["decode"][0]["throughput_pct"], 40.16, places=2)
        self.assertEqual(data["decode"][0]["same_output"], 0)
        rows = {r["case"]: r for r in data["ablation"]}
        self.assertTrue(all(r["same_output"] == r["pairs"] == 6 for r in rows.values()))
        self.assertAlmostEqual(rows["idxall"]["saved_ms_step"], 0.873, places=3)
        self.assertLess(rows["restore"]["saved_ms_step"], 0)
        warm, = [r for r in data["controls"] if r.get("metric") == "warm_tps"]
        self.assertAlmostEqual(warm["geometric_pct"], 3.88, places=2)
        self.assertEqual(data["controls"][-1]["joint"], 0)


if __name__ == "__main__":
    unittest.main()
