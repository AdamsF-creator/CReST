"""Aggregate Experiment 018 cross-city results alongside archived Exp 002/003/016/017 baselines."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/experiment_018/cross_city_crest_v1"

ARCHIVED_MP = {
    "Jinan": ROOT / "results/experiment_002/20261209T112908139730Z_pilot_9154b3/summary.csv",
    "Hangzhou": ROOT / "results/experiment_003/cross_city_v1/Hangzhou/summary.csv",
    "NY_double": ROOT / "results/experiment_003/cross_city_v1/NY_double/summary.csv",
}
DELAYS = ("D0", "D5", "D10", "D30", "R0_10")


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def parse_name(name: str):
    for d in ("R0_10", "D0", "D5", "D10", "D30"):
        if name.endswith("_" + d):
            return name[: -(len(d) + 1)], d
    return name, "UNKNOWN"


def collect_city(city: str, stage: str):
    csv_path = RUN / stage / city / "summary.csv"
    if not csv_path.exists():
        return []
    grouped = defaultdict(list)
    for r in load_csv(csv_path):
        meth, delay = parse_name(r["name"])
        grouped[meth, delay].append(r)

    # Load archived MP if not run fresh
    if city in ARCHIVED_MP and not any(m == "MP" for m, _ in grouped):
        for r in load_csv(ARCHIVED_MP[city]):
            if r["name"].startswith("MP_"):
                meth, delay = parse_name(r["name"])
                if delay in DELAYS:
                    grouped[meth, delay].append(r)

    b2_rows = grouped.get(("B2", "D0"), [])
    assert b2_rows, f"Missing B2_D0 for {city}"
    b2_c = mean(float(x["completed_vehicles"]) for x in b2_rows)
    b2_s = mean(float(x["continuous_spillback_lane_seconds"]) for x in b2_rows)
    b2_p = mean(float(x["all_observed_vehicle_stopped_p95_s"]) for x in b2_rows)
    b2_tt = mean(float(x["completed_mean_network_travel_s"]) for x in b2_rows)

    out = []
    for meth in ("B2", "MP", "crest_linear", "crest_b15", "crest_b30"):
        if meth == "B2":
            out.append(dict(
                city=city, method="B2", delay="ALL", n=len(b2_rows),
                completed=round(b2_c, 2), delta_comp_vs_b2=0.0,
                spillback=round(b2_s, 1), delta_spill_vs_b2=0.0,
                p95=round(b2_p, 2), delta_p95_vs_b2=0.0,
                travel_s=round(b2_tt, 2), road_mae=0.0,
            ))
            continue
        all_c, all_s, all_p, all_tt, all_mae = [], [], [], [], []
        for delay in DELAYS:
            items = grouped.get((meth, delay), [])
            if not items:
                continue
            mc = mean(float(x["completed_vehicles"]) for x in items)
            ms = mean(float(x["continuous_spillback_lane_seconds"]) for x in items)
            mp = mean(float(x["all_observed_vehicle_stopped_p95_s"]) for x in items)
            mtt = mean(float(x["completed_mean_network_travel_s"]) for x in items)
            mmae = mean(float(x["mean_absolute_road_count_error"]) for x in items)
            all_c.append(mc); all_s.append(ms); all_p.append(mp); all_tt.append(mtt); all_mae.append(mmae)
            out.append(dict(
                city=city, method=meth, delay=delay, n=len(items),
                completed=round(mc, 2), delta_comp_vs_b2=round(mc - b2_c, 2),
                spillback=round(ms, 1), delta_spill_vs_b2=round(ms - b2_s, 1),
                p95=round(mp, 2), delta_p95_vs_b2=round(mp - b2_p, 2),
                travel_s=round(mtt, 2), road_mae=round(mmae, 3),
            ))
        if all_c:
            mc, ms, mp, mtt, mmae = mean(all_c), mean(all_s), mean(all_p), mean(all_tt), mean(all_mae)
            out.append(dict(
                city=city, method=meth, delay="ALL5", n=len(all_c),
                completed=round(mc, 2), delta_comp_vs_b2=round(mc - b2_c, 2),
                spillback=round(ms, 1), delta_spill_vs_b2=round(ms - b2_s, 1),
                p95=round(mp, 2), delta_p95_vs_b2=round(mp - b2_p, 2),
                travel_s=round(mtt, 2), road_mae=round(mmae, 3),
            ))
    return out


def main():
    rows = []
    for city in ("Jinan", "Hangzhou", "Synthetic_4x4"):
        rows.extend(collect_city(city, "stage_a"))
    rows.extend(collect_city("NY_double", "stage_b"))
    write_csv(RUN / "cross_city_summary.csv", rows)
    print(f"Wrote {RUN / 'cross_city_summary.csv'} ({len(rows)} rows)")
    for r in rows:
        if r["delay"] in ("ALL", "ALL5"):
            print(
                f"{r['city']:13s} {r['method']:12s} {r['delay']:4s} | "
                f"comp={r['completed']:7.1f} ({r['delta_comp_vs_b2']:+6.1f}) | "
                f"spill={r['spillback']:8.1f} ({r['delta_spill_vs_b2']:+8.1f}) | "
                f"p95={r['p95']:6.1f} ({r['delta_p95_vs_b2']:+5.1f}) | "
                f"tt={r['travel_s']:6.1f} | mae={r['road_mae']:.3f}"
            )


if __name__ == "__main__":
    main()
