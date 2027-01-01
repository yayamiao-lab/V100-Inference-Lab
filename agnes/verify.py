"""Recompute public Agnes aggregates from numeric records with Python 3.10+."""
import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / (name + ".csv")).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, what):
    if not ok:
        raise ValueError(what)


def count(value):
    return int(value.replace(",", ""))


def verify():
    layers = rows("layers")
    expected = list(range(16)) + list(range(16, 20)) * 3 + list(range(20, 40))
    check([int(r["agnes"]) for r in layers] == list(range(48)), "layer IDs")
    check([int(r["qwen_aligned"]) for r in layers] == expected, "layer alignment")
    items = rows("measured")
    check(len(items) == 2522, "comparison count")
    for kind, size, equal in (("repeat", 192, 192), ("adjacent", 192, 0),
                               ("aligned", 1658, 658), ("unshifted", 480, 0)):
        subset = [r for r in items if r["test"] == kind]
        matches = sum(r["source_sha256"] == r["target_sha256"] for r in subset)
        check((len(subset), matches) == (size, equal), kind)
        print(kind, matches, "/", len(subset))
        if kind == "repeat":
            check(sum(count(r["elements"]) for r in subset) == 6_799_051_392, "repeated elements")
            check(all(int(r["different"]) == 0 for r in subset), "repeat differences")
    bits = json.loads((HERE / "bits.json").read_text())
    for name, r in bits["averages"].items():
        bpw = 8 * count(r["quant_payload"]) / count(r["elements"])
        check(abs(bpw - r["quant_bpw"]) < 1e-9, name)
        print(name, round(bpw, 6), "bits")
    print("Expert savings (GiB)", count(bits["extra_two_passes_bytes"]["expert_only"]) / 2**30)
    pairs = rows("selector")
    check(len(pairs) == len({(r["before"], r["seq"]) for r in pairs}) == 152, "pairs")
    check(all(r["same_result"] == "True" for r in pairs), "response mismatch")
    for mode in sorted({r["before"] for r in pairs}):
        sample = [r for r in pairs if r["before"] == mode and r["input"] == "32644"]
        check(len(sample) == 3, "32K sample count")
        a, b = [median(float(r[k]) for r in sample)
                for k in ("reference_prefill", "batched_prefill")]
        print(f"{mode} prefill {a:.3f} -> {b:.3f} s, {a/b:.2f}x")
    bench = rows("selector_bench")
    cases = {(int(r["groups"]), int(r["rows"]), int(r["run"])) for r in bench}
    check(cases == {(g, t, i) for g in (2048, 2049, 4096, 4608, 5120, 8161, 8192)
                    for t in (16, 128, 1024) for i in range(6)} and len(bench) == 126,
          "operator sample coverage")
    check(all(int(r["matched_ids"]) == int(r["rows"]) * 2051 for r in bench), "ID counts")
    for g in sorted({g for g, _, _ in cases}):
        sample = [r for r in bench if int(r["groups"]) == g and r["rows"] == "1024"]
        old, new = [median(float(r[k]) for r in sample) for k in ("ordinary_ms", "paged_ms")]
        print(f"{g} groups x 1024 queries: {old:.3f} -> {new:.3f} ms")
    requests = rows("full-requests")
    check(len(requests) == 204, "full-budget requests")
    for r in requests:
        check(0 <= int(r["n_thought"]) <= 65536 and
              int(r["n_thought"]) <= int(r["n_out"]) <= 131072 and
              int(r["n_in"]) + int(r["n_out"]) <= 1048576, "token budget")
    for label, expected_count in (("mfsample", 93), ("mfdialog", 87)):
        group = [r for r in requests if r["label"] == label]
        completed = sum(r["finish"] == "stop" and int(r["visible_chars"]) > 0
                        and int(r["n_out"]) < 131072 for r in group)
        check((len(group), completed) == (96, expected_count), label)
        print(label, completed, "/", len(group))
    for clock in rows("clocks"):
        if float(clock["observed_mhz"]) > 700:
            continue
        mode = clock["mode"]
        sample = [r for r in requests if r["label"] == "mfsample"
                  and r["mode"] == mode and r["effort"] == "xhigh"]
        check(len(sample) == 12, mode)
        first = median(float(r["visible_s"]) for r in sample if r["visible_s"])
        print(f"{mode}: short decode {clock['decode_tps']} tok/s, "
              f"full-budget sampled first text {first:.3f} s")


if __name__ == "__main__":
    verify()
