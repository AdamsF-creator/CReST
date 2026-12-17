"""Compile Experiment 022 unified 2024 top-venue MARL comparison tables:
  - X-Light (IJCAI 2024)
  - CoSLight (KDD 2024)
  - DuaLight_D0 & DA_DuaLight (AAMAS 2024)
  compared head-to-head against CReST v2 (v2_platoon_b15), crest_adv_mp_s2, Advanced-MP, and Exp 021 MARL.
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
E22A = R / "experiment_022/marl_2024_v1"
E22B = R / "experiment_022/dualight_2024_v1"
OUT = R / "experiment_022"

CITIES = ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double", "NY_triple")
DELAYS = ("D0", "D5", "D10", "D30", "R0_10")
HELDOUT_GROUPS = ("test_0", "test_1", "test_2")
HELDOUT_DELAYS = ("D0", "D10", "D30", "R0_10")


def load_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    # Load 022A (X-Light + CoSLight)
    e22a_cc = load_csv(E22A / "small/summary.csv") + load_csv(E22A / "large/summary.csv")
    e22a_ho = load_csv(E22A / "heldout/summary.csv")
    # Load 022B (DuaLight_D0 + DA_DuaLight)
    e22b_cc = load_csv(E22B / "cross_city/summary.csv")
    e22b_ho = load_csv(E22B / "heldout/summary.csv")

    # Normalize into unified dicts: (group, method, delay) -> list of (comp, spill, p95, tt, seed)
    cc_map = defaultdict(list)
    for r in e22a_cc:
        cc_map[(r["group"], r["method"], r["delay"])].append(
            (float(r["completed_vehicles"]), float(r["continuous_spillback_lane_seconds"]), float(r["all_observed_vehicle_stopped_p95_s"]), float(r["completed_mean_network_travel_s"]), r["seed"])
        )
    for r in e22b_cc:
        cc_map[(r["group"], r["variant"], r["delay"])].append(
            (float(r["completed_vehicles"]), float(r["continuous_spillback_lane_seconds"]), float(r["all_observed_vehicle_stopped_p95_s"]), float(r["completed_mean_network_travel_s"]), r["train_seed"])
        )

    ho_map = defaultdict(list)
    for r in e22a_ho:
        ho_map[(r["group"], r["method"], r["delay"])].append(
            (float(r["completed_vehicles"]), float(r["continuous_spillback_lane_seconds"]), float(r["all_observed_vehicle_stopped_p95_s"]), float(r["completed_mean_network_travel_s"]), r["seed"])
        )
    for r in e22b_ho:
        ho_map[(r["group"], r["variant"], r["delay"])].append(
            (float(r["completed_vehicles"]), float(r["continuous_spillback_lane_seconds"]), float(r["all_observed_vehicle_stopped_p95_s"]), float(r["completed_mean_network_travel_s"]), r["train_seed"])
        )

    new_methods = ("X-Light", "CoSLight", "DuaLight_D0", "DA_DuaLight")

    print("=== 1. STRICTLY UNSEEN NY_triple test_0..2 (N=12) ===")
    ho_rows = []
    for r in load_csv(R / "experiment_021/delay_aware_marl_v1/heldout_comparison.csv"):
        if r["method"] in ("advanced_mp", "v2_platoon_b15", "crest_adv_mp_s2", "DA_AdvCoLight_Syn", "DelayLight_NY"):
            ho_rows.append(r)
            print(f"  {r['method']:20s}: comp={float(r['comp']):7.1f} (sd={float(r['seed_sd']):5.1f})  spill={float(r['spill']):8.1f}  p95={float(r['p95']):6.1f}s")

    for m in new_methods:
        cells = []
        s_vals = defaultdict(list)
        for g in HELDOUT_GROUPS:
            for d in HELDOUT_DELAYS:
                vals = ho_map.get((g, m, d), [])
                if not vals:
                    continue
                cells.append((mean(x[0] for x in vals), mean(x[1] for x in vals), mean(x[2] for x in vals), mean(x[3] for x in vals)))
                for x in vals:
                    s_vals[x[4]].append(x[0])
        if not cells:
            continue
        c = mean(x[0] for x in cells)
        sp = mean(x[1] for x in cells)
        p95 = mean(x[2] for x in cells)
        tt = mean(x[3] for x in cells)
        sd = stdev([mean(vs) for vs in s_vals.values()]) if len(s_vals) > 1 else 0.0
        ho_rows.append(dict(method=m, comp=round(c, 2), seed_sd=round(sd, 2), spill=round(sp, 1), p95=round(p95, 2), travel_s=round(tt, 2)))
        print(f"  {m:20s}: comp={c:7.1f} (sd={sd:5.1f})  spill={sp:8.1f}  p95={p95:6.1f}s  tt={tt:5.1f}s")

    with (OUT / "heldout_2024_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "comp", "seed_sd", "spill", "p95", "travel_s"])
        w.writeheader()
        w.writerows(ho_rows)

    print("\n=== 2. ALL 5 OFFICIAL BENCHMARKS (ALL5 MEAN: D0/D5/D10/D30/R0_10) ===")
    e21_cc = load_csv(R / "experiment_021/delay_aware_marl_v1/cross_city_comparison.csv")
    ref_lookup = {(r["city"], r["method"]): r for r in e21_cc if r["delay"] == "ALL5"}
    cc_rows = []
    for c in CITIES:
        print(f"\n--- {c} ---")
        for m in ("advanced_mp", "v2_platoon_b15", "crest_adv_mp_s2", "DA_AdvCoLight_Syn", "DelayLight_NY"):
            r = ref_lookup[(c, m)]
            cc_rows.append(r)
            print(f"  {m:20s}: comp={float(r['completed']):7.1f} (sd={float(r['seed_sd']):5.1f})  spill={float(r['spillback']):8.0f}  p95={float(r['p95']):6.1f}s")
        for m in new_methods:
            d_means = []
            s_all = defaultdict(list)
            for d in DELAYS:
                vals = cc_map.get((c, m, d), [])
                if not vals:
                    continue
                cm = mean(x[0] for x in vals)
                sm = mean(x[1] for x in vals)
                pm = mean(x[2] for x in vals)
                tm = mean(x[3] for x in vals)
                sd_d = stdev([x[0] for x in vals]) if len(vals) > 1 else 0.0
                d_means.append((cm, sm, pm, tm))
                for x in vals:
                    s_all[x[4]].append(x[0])
                cc_rows.append(dict(city=c, method=m, delay=d, completed=round(cm, 2), seed_sd=round(sd_d, 2), spillback=round(sm, 1), p95=round(pm, 2), travel_s=round(tm, 2)))
            if not d_means:
                continue
            sd_all = stdev([mean(vs) for vs in s_all.values()]) if len(s_all) > 1 else 0.0
            ac = mean(x[0] for x in d_means)
            asp = mean(x[1] for x in d_means)
            ap = mean(x[2] for x in d_means)
            att = mean(x[3] for x in d_means)
            cc_rows.append(dict(city=c, method=m, delay="ALL5", completed=round(ac, 2), seed_sd=round(sd_all, 2), spillback=round(asp, 1), p95=round(ap, 2), travel_s=round(att, 2)))
            d_str = " ".join(f"{d}:{mean(x[0] for x in cc_map[(c, m, d)]):.0f}" for d in DELAYS if cc_map.get((c, m, d)))
            print(f"  {m:20s}: comp={ac:7.1f} (sd={sd_all:5.1f})  spill={asp:8.0f}  p95={ap:6.1f}s | {d_str}")

    with (OUT / "cross_city_2024_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["city", "method", "delay", "completed", "seed_sd", "spillback", "p95", "travel_s"])
        w.writeheader()
        w.writerows(cc_rows)


if __name__ == "__main__":
    main()
