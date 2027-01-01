"""Recompute descriptive statistics from the bundled V100 measurements."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean

DATA = Path(__file__).resolve().parents[1] / "data"
TEXT = {"case", "bucket", "stage", "segment", "component", "mode", "branch", "split", "policy"}


def read(name):
    with (DATA / (name + ".csv")).open(encoding="ascii", newline="") as stream:
        return [{k: v if k in TEXT else float(v) if "." in v else int(v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]


def group(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return dict(groups)


def total(rows, field):
    return sum(row[field] for row in rows)


def change(value, baseline):
    return 100 * (value / baseline - 1)


def service(rows):
    tokens = total(rows, "tokens")
    ms = total(rows, "decode_ms")
    offered = total(rows, "offered")
    accepted = total(rows, "accepted")
    return dict(requests=len(rows), tokens=tokens, tok_s=1000 * tokens / ms,
                ms_tok=ms / tokens, wall_ms_tok=total(rows, "wall_ms") / tokens,
                accepted=accepted, offered=offered,
                accept_pct=100 * accepted / offered if offered else None)


def decode():
    groups = group(read("decode"), "case", "bucket")
    off = service(groups["s_off_short_stock", "short"])
    on = service(groups["s_on_short_stock", "short"])
    yield dict(comparison="stock_on_vs_off", throughput_pct=change(on["tok_s"], off["tok_s"]),
               time_pct=change(on["ms_tok"], off["ms_tok"]),
               same_output=total([r for r in read("pairs") if r["case"] == "s_on_short_stock"],
                                 "same_output"))
    for (case, bucket), rows in groups.items():
        yield dict(case=case, bucket=bucket, fresh=total(rows, "fresh"),
                   cached=total(rows, "cached"), **service(rows))


def stages():
    groups = group(read("decode"), "case", "bucket")
    proposals = group(read("proposals"), "case", "bucket")
    for key, rows in group(read("host"), "case", "bucket").items():
        case, bucket = key
        if bucket not in ("short", "32000"):
            continue
        n = total(groups[key], "tokens")
        step, verify, draft = (total(rows, k + "_ms") for k in ("step", "verify", "draft"))
        rest = sum(total(rows, k + "_ms") for k in ("sample", "lookup", "extend", "other"))
        yield dict(case=case, bucket=bucket, step_ms_tok=step/n, verify_ms_tok=verify/n,
                   draft_ms_tok=draft/n, rest_ms_tok=rest/n,
                   after_first_per_window=(n - len(rows)) / total(rows, "windows"))
        if key in proposals:
            branches = proposals[key]
            empty = [b for b in branches if b["branch"] == "zero_step"]
            calls = total(branches, "calls")
            yield dict(case=case, bucket=bucket, draft_calls=calls,
                       empty_pct=100 * total(empty, "windows") / calls if calls else None,
                       empty_draft_ms_tok=total(empty, "draft_ms") / n)
    for row in read("widths"):
        if row["case"] == "s_on_short_phase":
            yield dict(case=row["case"], width=row["width"], windows=row["windows"],
                       emitted=row["emitted"], main_ms_window=row["main_ms"]/row["windows"],
                       main_ms_emitted=row["main_ms"]/row["emitted"],
                       round_ms_emitted=row["total_ms"]/row["emitted"])
    for key, rows in group(read("segments"), "case", "bucket", "stage").items():
        case, bucket, stage = key
        first = rows[0]
        n = first["windows"]
        yield dict(case=case, bucket=bucket, stage=stage, windows=n, emitted=first["emitted"],
                   **{r["segment"]+"_ms": r["wall_ms"]/n for r in rows},
                   main_ms_window=first["main_ms"]/n,
                   main_ms_emitted=first["main_ms"]/first["emitted"])
    kernels = group(read("kernels"), "case", "bucket", "stage")
    for (case, bucket, stage), (row,) in kernels.items():
        if bucket == "32000":
            base, = kernels[case, "short", stage]
            yield dict(case=case, stage=stage, comparison="32000_minus_short",
                       **{k: row[k] - base[k] for k in
                          ("index_score_ms", "index_select_ms", "sparse_attention_ms",
                           "router_ms", "shared_ms", "allreduce_ms")})
    for (case, stage), rows in group(read("cpu"), "case", "stage").items():
        n = total(rows, "windows")
        yield dict(case=case, stage=stage, cpu_hits_window=total(rows, "hits")/n,
                   cpu_ms_window=total(rows, "compute_ms")/n,
                   cpu_ms_emitted=total(rows, "compute_ms")/total(rows, "emitted"))


def communication():
    kernels = group(read("kernels"), "case", "bucket", "stage")
    for tail in read("tails"):
        row, = kernels[tail["case"], tail["bucket"], "step"]
        calls = row["windows"] * row["ar_calls"]
        yield dict(case=tail["case"], calls=calls, threshold_us=tail["threshold_us"],
                   slow_calls_pct=100 * tail["slow_calls"] / calls,
                   slow_time_pct=100 * tail["slow_ms_per_step"] / row["allreduce_ms"],
                   simultaneous_idle_ms=tail["simultaneous_idle_ms"])
    for (case, bucket, stage), rows in group(read("segments"), "case", "bucket", "stage").items():
        if bucket not in ("short", "32000"):
            continue
        for r in rows:
            if r["segment"] in ("attention", "ffn"):
                yield dict(case=case, bucket=bucket, stage=stage, segment=r["segment"],
                           gap_ms=r["gap_ms"]/r["windows"], ar_only_ms=r["ar_ms"]/r["windows"],
                           overlap_ms=r["overlap_ms"]/r["windows"],
                           ar_only_pct=100*r["ar_ms"]/r["wall_ms"])
    for (case, width), rows in group(read("barriers"), "case", "width").items():
        def weighted(field):
            return sum(r["ctas"] * r[field] for r in rows) / total(rows, "ctas")
        core = weighted("core_us")
        peer = weighted("peer_barrier_us")
        yield dict(case=case, width=width, ctas=total(rows, "ctas"), core_us=core,
                   peer_us=peer, peer_pct=100 * peer / core)
    for row in read("ranks"):
        if row["bucket"] == "short":
            yield dict(case=row["case"], rank=row["rank"],
                       **{k: v/row["windows"] for k, v in row.items() if k.endswith("_ms")})
    for key, rows in group(read("layers"), "case", "bucket", "stage").items():
        # Select the slowest layer before splitting by copy overlap.
        by_layer = group(rows, "layer")
        slowest = max(by_layer.values(), key=lambda g: total(g, "wall_ms")/total(g, "windows"))
        for r in slowest:
            yield dict(case=key[0], bucket=key[1], stage=key[2], layer=r["layer"],
                       copy=r["copy"], windows=r["windows"], layer_ms=r["wall_ms"]/r["windows"],
                       ar_ms=r["ar_raw_ms"]/r["windows"])


def ablation():
    host = group(read("host"), "case")
    requests = group(read("decode"), "case")
    matches = group(read("pairs"), "case")
    prefix = "gsq_off_contrast_"
    reference = (prefix+"idxbase",)
    baseline = service(requests[reference])
    base = {r["sample"]: r["step_ms"]/r["windows"] for r in host[reference]}
    for mode in ("idxbase", "idxall", "idxselect", "idxscore", "restore"):
        key = (prefix+mode,)
        rows = host[key]
        stats = service(requests[key])
        differences = [base[r["sample"]] - r["step_ms"]/r["windows"] for r in rows]
        step = total(rows, "step_ms") / total(rows, "windows")
        yield dict(case=mode, pairs=len(rows), same_output=total(matches[key], "same_output"),
                   tok_s=stats["tok_s"], throughput_pct=change(stats["tok_s"], baseline["tok_s"]),
                   ms_step=step, saved_ms_step=sum(differences)/len(rows),
                   min_saved=min(differences), max_saved=max(differences))


def synthetic():
    """Hold the observed trajectory fixed and remove only the verify forward time."""
    host = group(read("host"), "case", "bucket")
    requests = group(read("decode"), "case", "bucket")
    for case, subset in (("s_on_short_phase", "all"), ("s_on_sweep_phase", "all"),
                         ("s_on_short_phase", "code")):
        key = (case, "short")
        ids = {r["sample"] for r in requests[key] if subset == "all" or r["sample"] in (2, 5)}
        rows = [r for r in host[key] if r["sample"] in ids]
        n = sum(r["tokens"] for r in requests[key] if r["sample"] in ids)
        ms = sum(v for r in rows for k, v in r.items() if k.endswith("_ms"))
        removed = total(rows, "verify_ms")
        yield dict(case=case, subset=subset, assumption="zero_verify_forward",
                   requests=len(rows), tokens=n, observed_host_ms_tok=ms/n,
                   removed_ms_tok=removed/n, hypothetical_ms_tok=(ms-removed)/n,
                   hypothetical_tok_s=1000*n/(ms-removed))


def quant():
    for r in read("bits"):
        yield dict(case=r["case"], component=r["component"],
                   bpw=8 * r["bytes_m"]/r["parameters_m"], gb=r["bytes_m"]/1000)
    for (case,), rows in group(read("first_pass"), "case").items():
        yield dict(case=case, workload="first_three", **service([r for r in rows if r["sample"] <= 3]))
    for r in read("exam"):
        yield dict(case=r["case"], mode=r["mode"], accuracy_pct=100*r["correct"]/r["questions"],
                   tok_s=r["tokens"]/r["decode_s"], wall_s=r["wall_s"])
    for r in read("deployment"):
        yield dict(case=r["case"], gpu_avg_w=r["gpu_wh"]*3600/r["interval_s"],
                   anon_gb=r["anon_gb"], startup_s=r["startup_s"])
    for (split,), rows in group(read("distribution"), "split").items():
        native, = [r for r in rows if r["case"] == "native"]
        for r in rows:
            yield dict(case=r["case"], split=split, ppl_ratio=r["ppl"]/native["ppl"],
                       kl_nats=r["kl_nats"], top1_pct=100*r["agreement"])


def controls():
    runs = {r["case"]: r for r in read("hybrid")}
    for field in ("first_tps", "warm_tps", "recall_prefill_tps", "session_s", "warm_wh"):
        ratios = [runs["c"+i][field]/runs["b"+i][field] for i in ("1", "2")]
        yield dict(comparison="C_vs_B", metric=field, forward_pct=change(ratios[0], 1),
                   reverse_pct=change(ratios[1], 1), geometric_pct=change(geometric_mean(ratios), 1))
    for r in read("dispatch"):
        yield dict(case=r["case"], fused=r["fused"], key_change_pct=100*r["changed_keys"]/r["keys"],
                   layer_change_pct=100*r["changed_layers"]/r["layers"])
    yield from read("cpu_dispatch")
    stream = read("streaming")
    yield dict(sessions=total(stream, "sessions"), answers=total(stream, "answers"),
               joint=total(stream, "joint"), packets=total(stream, "packets"),
               late_packet_pct=100*total(stream, "late_packets")/total(stream, "packets"))


SECTIONS = {f.__name__: f for f in (decode, stages, communication, ablation, synthetic, quant, controls)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", nargs="?", choices=["all", *SECTIONS], default="all")
    parser.add_argument("--json", action="store_true", help="write a JSON object keyed by section")
    args = parser.parse_args()
    names = SECTIONS if args.section == "all" else [args.section]
    result = {}
    for name in names:
        result[name] = [{k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
                        for row in SECTIONS[name]()]
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        for name, rows in result.items():
            print(f"[{name}]")
            for row in rows:
                print("  ".join(f"{k}={v if v is not None else 'n/a'}" for k, v in row.items()))


if __name__ == "__main__":
    main()
