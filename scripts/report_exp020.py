"""Compile Experiment 020 held-out unseen test_0..2 and full 10-method x 5-benchmark tables."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "experiment_020/platoon_crest_v2"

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
    # ==========================================================
    # 1. STRICTLY UNSEEN NY_triple test_0..2 (N=12: 3 demands x 4 delays)
    # ==========================================================
    b2_ho = {}
    for r in load_csv(R / "experiment_014/ny_road_b2_entry_v1/multidemand/summary.csv"):
        if r["name"].startswith("road_static_") and r["demand_id"] in ("test_0", "test_1", "test_2"):
            b2_ho[r["demand_id"]] = (
                float(r["completed_vehicles"]),
                float(r["continuous_spillback_lane_seconds"]),
                float(r["all_observed_vehicle_stopped_p95_s"]),
                float(r["completed_mean_network_travel_s"]),
            )
    ho = defaultdict(dict)
    for r in load_csv(R / "experiment_016/ny_crest_pressure_v1/heldout_tests/summary.csv"):
        if r["name"].startswith("crest_press_static_"):
            _, dl = parse_name(r["name"])
            ho["crest_b15"][(r["demand_id"], dl)] = (
                float(r["completed_vehicles"]),
                float(r["continuous_spillback_lane_seconds"]),
                float(r["all_observed_vehicle_stopped_p95_s"]),
                float(r["completed_mean_network_travel_s"]),
            )
    for r in load_csv(OUT / "heldout/summary.csv"):
        m, dl = parse_name(r["name"])
        ho[m][(r["group"], dl)] = (
            float(r["completed_vehicles"]),
            float(r["continuous_spillback_lane_seconds"]),
            float(r["all_observed_vehicle_stopped_p95_s"]),
            float(r["completed_mean_network_travel_s"]),
        )

    print("=== STRICTLY UNSEEN test_0..2 (N=12, 3 demands x D0/D10/D30/R0_10) ===")
    ho_rows = []
    for m in ("crest_b15", "advanced_mp", "v2_platoon_b15", "crest_adv_mp_s2"):
        cs, ss, ps, tts, d_b2, d_adv = [], [], [], [], [], []
        w_adv = w_b2 = 0
        for d in ("test_0", "test_1", "test_2"):
            for dl in ("D0", "D10", "D30", "R0_10"):
                v = ho[m][(d, dl)]
                bv = b2_ho[d]
                av = ho["advanced_mp"][(d, dl)]
                cs.append(v[0]); ss.append(v[1]); ps.append(v[2]); tts.append(v[3])
                d_b2.append(v[0] - bv[0])
                d_adv.append(v[0] - av[0])
                if v[0] > bv[0]: w_b2 += 1
                if v[0] > av[0]: w_adv += 1
        print(
            f"  {m:16s} | comp={mean(cs):6.1f} (vsB2 {mean(d_b2):+6.1f}, vsAdvMP {mean(d_adv):+6.1f}, med_vsAdv {median(d_adv):+6.1f}, min_vsAdv {min(d_adv):+5.0f}) "
            f"| spill={mean(ss):8.1f} | p95={mean(ps):6.1f} | wins_vs_AdvMP={w_adv}/12"
        )
        ho_rows.append(dict(
            method=m, n=12, completed_mean=round(mean(cs), 2),
            delta_vs_b2=round(mean(d_b2), 2), delta_vs_adv_mp=round(mean(d_adv), 2),
            median_vs_adv_mp=round(median(d_adv), 2),
            spillback_mean=round(mean(ss), 1), p95_mean=round(mean(ps), 2),
            travel_s_mean=round(mean(tts), 2), wins_vs_adv_mp=f"{w_adv}/12",
        ))
    print("\n--- Per-cell test_0..2 (comp: B2 | crest_b15 | advanced_mp | v2_platoon_b15 | crest_adv_mp_s2) ---")
    for d in ("test_0", "test_1", "test_2"):
        for dl in ("D0", "D10", "D30", "R0_10"):
            print(
                f"  {d} {dl:5s} | B2={b2_ho[d][0]:4.0f} | b15={ho['crest_b15'][(d,dl)][0]:4.0f} "
                f"| advMP={ho['advanced_mp'][(d,dl)][0]:4.0f} | v2_b15={ho['v2_platoon_b15'][(d,dl)][0]:4.0f} "
                f"| c_adv_s2={ho['crest_adv_mp_s2'][(d,dl)][0]:4.0f}"
            )

    with (OUT / "heldout_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ho_rows[0]))
        w.writeheader()
        w.writerows(ho_rows)

    # ==========================================================
    # 2. FULL 10-METHOD x 5-BENCHMARK COMPARISON
    # ==========================================================
    e19 = defaultdict(dict)
    for r in load_csv(R / "experiment_019/unified_comparison.csv"):
        e19[(r["city"], r["method"])][r["delay"]] = (
            float(r["completed"]), float(r["spillback"]), float(r["p95"]), float(r["travel_s"])
        )
    cc_raw = defaultdict(list)
    for r in load_csv(OUT / "cross_city/summary.csv"):
        m, dl = parse_name(r["name"])
        cc_raw[(r["group"], m, dl)].append((
            float(r["completed_vehicles"]),
            float(r["continuous_spillback_lane_seconds"]),
            float(r["all_observed_vehicle_stopped_p95_s"]),
            float(r["completed_mean_network_travel_s"]),
        ))
    for city in CITIES:
        for m in ("v2_platoon_b15", "crest_adv_mp_s2"):
            cs, ss, ps, tts = [], [], [], []
            for dl in DELAYS:
                vals = cc_raw[(city, m, dl)]
                mc = mean(x[0] for x in vals); ms = mean(x[1] for x in vals)
                mp = mean(x[2] for x in vals); mtt = mean(x[3] for x in vals)
                e19[(city, m)][dl] = (mc, ms, mp, mtt)
                cs.append(mc); ss.append(ms); ps.append(mp); tts.append(mtt)
            e19[(city, m)]["ALL5"] = (mean(cs), mean(ss), mean(ps), mean(tts))

    methods = ("MP", "B2", "efficient_mp", "Advanced-CoLight", "crest_b15", "advanced_mp", "v2_platoon_b15", "crest_adv_mp_s2")
    print("\n=== FULL 5-BENCHMARK ALL5 SUMMARY (8 KEY METHODS) ===")
    cc_out = []
    for city in CITIES:
        print(f"--- {city} ---")
        for m in methods:
            mc, ms, mp, mtt = e19[(city, m)]["ALL5"]
            d_adv = mc - e19[(city, "advanced_mp")]["ALL5"][0]
            print(f"  {m:18s} | comp={mc:7.1f} (vsAdvMP {d_adv:+6.1f}) | spill={ms:8.1f} | p95={mp:6.1f} | tt={mtt:6.1f}")
            for dl in DELAYS + ("ALL5",):
                v = e19[(city, m)][dl]
                cc_out.append(dict(
                    city=city, method=m, delay=dl,
                    completed=round(v[0], 2), spillback=round(v[1], 1),
                    p95=round(v[2], 2), travel_s=round(v[3], 2),
                ))

    print("\n=== NY_double & NY_triple PER-DELAY (advanced_mp vs v2_platoon_b15 vs crest_adv_mp_s2) ===")
    for city in ("NY_double", "NY_triple"):
        print(f"--- {city} ---")
        for m in ("crest_b15", "advanced_mp", "v2_platoon_b15", "crest_adv_mp_s2"):
            parts = [f"{dl}={e19[(city, m)][dl][0]:.0f}" for dl in DELAYS]
            print(f"  {m:16s}: " + "  ".join(parts) + f"  | ALL5={e19[(city, m)]['ALL5'][0]:.1f}")

    with (OUT / "cross_city_10method_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cc_out[0]))
        w.writeheader()
        w.writerows(cc_out)


if __name__ == "__main__":
    main()
