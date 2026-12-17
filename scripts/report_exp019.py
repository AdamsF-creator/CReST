"""Unified 8-method x 5-benchmark x 5-delay comparison for Experiment 019 (019A + 019B vs CReST)."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "experiment_019"

CITIES = ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double", "NY_triple")
DELAYS = ("D0", "D5", "D10", "D30", "R0_10")


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_name(name: str):
    for d in ("R0_10", "D0", "D5", "D10", "D30"):
        if name.endswith("_" + d):
            return name[: -(len(d) + 1)], d
    return name, "UNKNOWN"


def main():
    # data[(city, method, delay)] -> list of (comp, spill, p95, tt)
    data = defaultdict(list)

    # 1. Load Exp 018 (B2, MP, crest_b15) for Jinan, Hangzhou, Synthetic_4x4, NY_double
    for r in load_csv(R / "experiment_018/cross_city_crest_v1/cross_city_summary.csv"):
        c, m, dl = r["city"], r["method"], r["delay"]
        if m == "B2" and dl == "ALL":
            for d in DELAYS:
                data[(c, "B2", d)].append((float(r["completed"]), float(r["spillback"]), float(r["p95"]), float(r["travel_s"])))
        elif m in ("MP", "crest_b15") and dl in DELAYS:
            data[(c, m, dl)].append((float(r["completed"]), float(r["spillback"]), float(r["p95"]), float(r["travel_s"])))

    # 2. Load NY_triple archived baselines: B2 (Exp 014), MP (Exp 003), crest_b15 (Exp 016 crest_press_static)
    for d in DELAYS:
        data[("NY_triple", "B2", d)].append((3179.0, 159848.0, 2600.0, 795.4))
    for r in load_csv(R / "experiment_003/cross_city_v1/NY_triple/summary.csv"):
        if r["name"].startswith("MP_"):
            _, dl = parse_name(r["name"])
            if dl in DELAYS:
                data[("NY_triple", "MP", dl)].append((
                    float(r["completed_vehicles"]),
                    float(r["continuous_spillback_lane_seconds"]),
                    float(r["all_observed_vehicle_stopped_p95_s"]),
                    float(r["completed_mean_network_travel_s"]),
                ))
    for r in load_csv(R / "experiment_016/ny_crest_pressure_v1/evaluation/summary.csv"):
        if r["name"].startswith("crest_press_static_"):
            _, dl = parse_name(r["name"])
            if dl in DELAYS:
                data[("NY_triple", "crest_b15", dl)].append((
                    float(r["completed_vehicles"]),
                    float(r["continuous_spillback_lane_seconds"]),
                    float(r["all_observed_vehicle_stopped_p95_s"]),
                    float(r["completed_mean_network_travel_s"]),
                ))

    # 3. Load Exp 019A (efficient_mp, advanced_mp)
    for r in load_csv(R / "experiment_019/adv_mp_v1/formal/summary.csv"):
        m, dl = parse_name(r["name"])
        if dl in DELAYS:
            data[(r["city"], m, dl)].append((
                float(r["completed_vehicles"]),
                float(r["continuous_spillback_lane_seconds"]),
                float(r["all_observed_vehicle_stopped_p95_s"]),
                float(r["completed_mean_network_travel_s"]),
            ))

    # 4. Load Exp 019B (Advanced-CoLight, Efficient-CoLight, AttendLight)
    for stage in ("small", "large"):
        for r in load_csv(R / f"experiment_019/delayed_marl_v1/{stage}/summary.csv"):
            dl = r["delay_name"]
            if dl in DELAYS:
                data[(r["city"], r["method"], dl)].append((
                    float(r["completed_vehicles"]),
                    float(r["continuous_spillback_lane_seconds"]),
                    float(r["all_observed_vehicle_stopped_p95_s"]),
                    float(r["completed_mean_network_travel_s"]),
                ))

    methods = ("MP", "B2", "efficient_mp", "advanced_mp", "AttendLight", "Efficient-CoLight", "Advanced-CoLight", "crest_b15")
    out_rows = []
    for city in CITIES:
        for meth in methods:
            d_comp, d_spill, d_p95, d_tt = [], [], [], []
            by_d = {}
            for dl in DELAYS:
                vals = data.get((city, meth, dl), [])
                if not vals:
                    continue
                mc = mean(x[0] for x in vals)
                ms = mean(x[1] for x in vals)
                mp = mean(x[2] for x in vals)
                mtt = mean(x[3] for x in vals)
                sd_c = stdev(x[0] for x in vals) if len(vals) > 1 else 0.0
                d_comp.append(mc); d_spill.append(ms); d_p95.append(mp); d_tt.append(mtt)
                by_d[dl] = (mc, ms, mp, mtt, sd_c, len(vals))
                out_rows.append(dict(
                    city=city, method=meth, delay=dl, n=len(vals),
                    completed=round(mc, 2), completed_seed_sd=round(sd_c, 2),
                    spillback=round(ms, 1), p95=round(mp, 2), travel_s=round(mtt, 2),
                ))
            if d_comp:
                out_rows.append(dict(
                    city=city, method=meth, delay="ALL5", n=len(d_comp),
                    completed=round(mean(d_comp), 2),
                    completed_seed_sd=round(mean(by_d[dl][4] for dl in by_d), 2),
                    spillback=round(mean(d_spill), 1),
                    p95=round(mean(d_p95), 2),
                    travel_s=round(mean(d_tt), 2),
                ))

    csv_out = OUT / "unified_comparison.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote {csv_out} ({len(out_rows)} rows)\n")

    print("=== ALL5 SUMMARY ACROSS 5 BENCHMARKS ===")
    for city in CITIES:
        print(f"--- {city} ---")
        for r in out_rows:
            if r["city"] == city and r["delay"] == "ALL5":
                print(
                    f"  {r['method']:18s} | comp={r['completed']:7.1f} (sd={r['completed_seed_sd']:5.1f}) "
                    f"| spill={r['spillback']:8.1f} | p95={r['p95']:6.1f} | tt={r['travel_s']:6.1f}"
                )

    print("\n=== DELAY DEGRADATION CURVES (D0 -> D5 -> D10 -> D30 -> R0_10) ON NY_double & NY_triple ===")
    for city in ("NY_double", "NY_triple"):
        print(f"--- {city} ---")
        for meth in methods:
            vals = {r["delay"]: r for r in out_rows if r["city"] == city and r["method"] == meth and r["delay"] != "ALL5"}
            c0 = vals["D0"]["completed"]
            parts = [f"{dl}={vals[dl]['completed']:.0f}({vals[dl]['completed']-c0:+.0f})" for dl in DELAYS]
            print(f"  {meth:18s}: " + "  ".join(parts))


if __name__ == "__main__":
    main()
