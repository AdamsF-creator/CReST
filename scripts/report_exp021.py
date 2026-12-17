"""Compile Experiment 021 comparison tables: Delay-Aware Retrained MARL vs CReST v2 & Baselines."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "experiment_021/delay_aware_marl_v1"

CITIES = ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double", "NY_triple")
DELAYS = ("D0", "D5", "D10", "D30", "R0_10")
HELDOUT_GROUPS = ("test_0", "test_1", "test_2")
HELDOUT_DELAYS = ("D0", "D10", "D30", "R0_10")
EXP021_VARIANTS = ("DA_AdvCoLight_Syn", "DelayLight_Syn", "DelayLight_NY")


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    # ==========================================================
    # 1. STRICTLY UNSEEN NY_triple test_0..2 (3 demands x 4 delays)
    # ==========================================================
    e20_ho = load_csv(R / "experiment_020/platoon_crest_v2/heldout_comparison.csv")
    e21_ho_raw = load_csv(OUT / "heldout/summary.csv")

    by_v_gd = defaultdict(list)
    for r in e21_ho_raw:
        by_v_gd[(r["variant"], r["group"], r["delay"])].append(
            (
                float(r["completed_vehicles"]),
                float(r["continuous_spillback_lane_seconds"]),
                float(r["all_observed_vehicle_stopped_p95_s"]),
                float(r["completed_mean_network_travel_s"]),
            )
        )

    print("=== 1. STRICTLY UNSEEN NY_triple test_0..2 (N=12: 3 unseen demands x 4 delays) ===")
    ho_rows = []
    # Keep key Exp 020 reference methods first
    ref_ho = {}
    for r in e20_ho:
        ref_ho[r["method"]] = (
            float(r["completed_mean"]),
            float(r["spillback_mean"]),
            float(r["p95_mean"]),
            float(r["travel_s_mean"]),
        )
    # Add B2 baseline from Exp 014 heldout tests directly
    b2_ho = []
    for r in load_csv(R / "experiment_014/ny_road_b2_entry_v1/multidemand/summary.csv"):
        if r["name"].startswith("road_static_") and r["demand_id"] in HELDOUT_GROUPS:
            b2_ho.append(
                (
                    float(r["completed_vehicles"]),
                    float(r["continuous_spillback_lane_seconds"]),
                    float(r["all_observed_vehicle_stopped_p95_s"]),
                    float(r["completed_mean_network_travel_s"]),
                )
            )
    ref_ho["B2"] = (
        mean(x[0] for x in b2_ho),
        mean(x[1] for x in b2_ho),
        mean(x[2] for x in b2_ho),
        mean(x[3] for x in b2_ho),
    )
    for m in ("B2", "crest_b15", "advanced_mp", "v2_platoon_b15", "crest_adv_mp_s2"):
        c, sp, p95, tt = ref_ho[m]
        ho_rows.append(dict(method=m, comp=round(c, 2), seed_sd=0.0, spill=round(sp, 1), p95=round(p95, 2), travel_s=round(tt, 2)))
        print(f"  {m:20s}: comp={c:7.1f}  spill={sp:8.1f}  p95={p95:6.1f}s  tt={tt:5.1f}s")

    for v in EXP021_VARIANTS:
        cell_means = []
        seed_means = defaultdict(list)
        for r in e21_ho_raw:
            if r["variant"] == v:
                seed_means[r["train_seed"]].append(float(r["completed_vehicles"]))
        for g in HELDOUT_GROUPS:
            for d in HELDOUT_DELAYS:
                vals = by_v_gd[(v, g, d)]
                cell_means.append(
                    (
                        mean(x[0] for x in vals),
                        mean(x[1] for x in vals),
                        mean(x[2] for x in vals),
                        mean(x[3] for x in vals),
                    )
                )
        c = mean(x[0] for x in cell_means)
        sp = mean(x[1] for x in cell_means)
        p95 = mean(x[2] for x in cell_means)
        tt = mean(x[3] for x in cell_means)
        sd_seed = stdev([mean(vs) for vs in seed_means.values()]) if len(seed_means) > 1 else 0.0
        ho_rows.append(dict(method=v, comp=round(c, 2), seed_sd=round(sd_seed, 2), spill=round(sp, 1), p95=round(p95, 2), travel_s=round(tt, 2)))
        print(f"  {v:20s}: comp={c:7.1f} (seed_sd={sd_seed:5.1f})  spill={sp:8.1f}  p95={p95:6.1f}s  tt={tt:5.1f}s")

    with (OUT / "heldout_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "comp", "seed_sd", "spill", "p95", "travel_s"])
        w.writeheader()
        w.writerows(ho_rows)

    # ==========================================================
    # 2. ALL 5 OFFICIAL BENCHMARKS x 5 DELAYS (ALL5 MEAN + PER-DELAY)
    # ==========================================================
    e20_cc = load_csv(R / "experiment_020/platoon_crest_v2/cross_city_10method_comparison.csv")
    e21_cc_raw = load_csv(OUT / "cross_city/summary.csv")

    cc_by_cvd = defaultdict(list)
    for r in e21_cc_raw:
        cc_by_cvd[(r["group"], r["variant"], r["delay"])].append(
            (
                float(r["completed_vehicles"]),
                float(r["continuous_spillback_lane_seconds"]),
                float(r["all_observed_vehicle_stopped_p95_s"]),
                float(r["completed_mean_network_travel_s"]),
            )
        )

    out_cc_rows = []
    # Include reference ALL5 rows from Exp 020
    ref_methods = ("MP", "B2", "efficient_mp", "Advanced-CoLight", "crest_b15", "advanced_mp", "v2_platoon_b15", "crest_adv_mp_s2")
    ref_lookup = {}
    for r in e20_cc:
        if r["method"] in ref_methods:
            ref_lookup[(r["city"], r["method"], r["delay"])] = r

    print("\n=== 2. ALL 5 OFFICIAL BENCHMARKS (ALL5 MEAN: D0/D5/D10/D30/R0_10) ===")
    for c in CITIES:
        print(f"\n--- {c} ---")
        for m in ref_methods:
            r = ref_lookup[(c, m, "ALL5")]
            out_cc_rows.append(
                dict(
                    city=c,
                    method=m,
                    delay="ALL5",
                    completed=float(r["completed"]),
                    seed_sd=0.0,
                    spillback=float(r["spillback"]),
                    p95=float(r["p95"]),
                    travel_s=float(r["travel_s"]),
                )
            )
            print(
                f"  {m:20s}: comp={float(r['completed']):7.1f}  spill={float(r['spillback']):8.0f}  "
                f"p95={float(r['p95']):6.1f}s  tt={float(r['travel_s']):5.1f}s"
            )
        for v in EXP021_VARIANTS:
            d_means = []
            for d in DELAYS:
                vals = cc_by_cvd[(c, v, d)]
                cm = mean(x[0] for x in vals)
                sm = mean(x[1] for x in vals)
                pm = mean(x[2] for x in vals)
                tm = mean(x[3] for x in vals)
                sd = stdev([x[0] for x in vals]) if len(vals) > 1 else 0.0
                d_means.append((cm, sm, pm, tm))
                out_cc_rows.append(
                    dict(
                        city=c,
                        method=v,
                        delay=d,
                        completed=round(cm, 2),
                        seed_sd=round(sd, 2),
                        spillback=round(sm, 1),
                        p95=round(pm, 2),
                        travel_s=round(tm, 2),
                    )
                )
            # Across-seed sd of ALL5 mean per seed
            s_all5 = defaultdict(list)
            for r in e21_cc_raw:
                if r["group"] == c and r["variant"] == v:
                    s_all5[r["train_seed"]].append(float(r["completed_vehicles"]))
            sd_all5 = stdev([mean(vs) for vs in s_all5.values()]) if len(s_all5) > 1 else 0.0
            ac = mean(x[0] for x in d_means)
            asp = mean(x[1] for x in d_means)
            ap = mean(x[2] for x in d_means)
            att = mean(x[3] for x in d_means)
            out_cc_rows.append(
                dict(
                    city=c,
                    method=v,
                    delay="ALL5",
                    completed=round(ac, 2),
                    seed_sd=round(sd_all5, 2),
                    spillback=round(asp, 1),
                    p95=round(ap, 2),
                    travel_s=round(att, 2),
                )
            )
            print(
                f"  {v:20s}: comp={ac:7.1f} (sd={sd_all5:5.1f})  spill={asp:8.0f}  "
                f"p95={ap:6.1f}s  tt={att:5.1f}s"
            )

    with (OUT / "cross_city_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["city", "method", "delay", "completed", "seed_sd", "spillback", "p95", "travel_s"])
        w.writeheader()
        w.writerows(out_cc_rows)

    print("\n=== 3. NY_triple PER-DELAY CURVE (D0 / D5 / D10 / D30 / R0_10) ===")
    for v in EXP021_VARIANTS:
        vals = [f"{d}:{mean(x[0] for x in cc_by_cvd[('NY_triple', v, d)]):.1f}" for d in DELAYS]
        print(f"  {v:20s}: " + "  ".join(vals))


if __name__ == "__main__":
    main()
