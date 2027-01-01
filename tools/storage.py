"""Compare indexed payload BPW with routed-expert storage scenarios.

Only the first five rows come from real packs. The scenarios replace routed
weights in the native pack, without padding or per-tensor global scales.
"""
import csv
from decimal import Decimal as D
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "data" / "bits.csv"
COLUMNS = ("router", "shared", "routed", "engram_table", "core_no_table",
           "text_with_table", "all_indexed")


def read_packs(path=SOURCE):
    packs = {}
    with path.open(newline="", encoding="ascii") as file:
        for row in csv.DictReader(file):
            key = row["component"]
            if key not in COLUMNS:
                continue
            group = packs.setdefault(row["case"], {})
            values = (D(row["parameters_m"]), D(row["bytes_m"]))
            if key in group or min(values) <= 0:
                raise ValueError(f"invalid entry: {row['case']} / {key}")
            group[key] = values
    for case, data in packs.items():
        if set(data) != set(COLUMNS):
            raise ValueError(f"incomplete pack: {case}")
    return packs


def scenario(native, routed_bpw):
    """Replace only the routed weight footprint. Keep the parameter count fixed."""
    if routed_bpw <= 0:
        raise ValueError("positive bit budget required")
    result = dict(native)
    params, size = native["routed"]
    delta = params * D(routed_bpw) / 8 - size
    for component in ("routed", "core_no_table", "text_with_table", "all_indexed"):
        count, original = native[component]
        result[component] = count, original + delta
    return result


def rows():
    packs = read_packs()
    for case in ("native", "s", "m", "gsq", "fitq"):
        yield case, "index", packs[case]
    # Standard 1D NVFP4 payload: eight scale bits per block of sixteen.
    nvfp4 = D(4) + D(8) / 16
    for name, bits in [("NVFP4", nvfp4), ("FP16", D(16)),
                       ("NVFP4 + full FP16", nvfp4 + 16)]:
        yield name, "estimate", scenario(packs["native"], bits)


def main():
    print("| Pack | Source | Router | Shared | Routed | Engram | Core | Text | All | GB |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, kind, group in rows():
        values = [f"{8 * group[k][1] / group[k][0]:.4f}" for k in COLUMNS]
        gb = group["all_indexed"][1] / 1000
        print("| " + " | ".join([name, kind, *values, f"{gb:.3f}"]) + " |")


if __name__ == "__main__":
    main()
