"""Summarize Experiment 014 paired results against B2 and Exp 009/012/013."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/experiment_014/ny_road_b2_entry_v1"
E013 = ROOT / "results/experiment_013/ny_age_blend_v1"

DELAYS = ("D0", "D5", "D10", "D30", "R0_10")


def stopped_plus_buffer(case_dir, warmup=600):
    vals = []
    with gzip.open(case_dir / "network.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["time_s"]) >= warmup:
                vals.append(float(row["road_stopped"]) + float(row["entry_buffer"]))
    return mean(vals) if vals else 0.0


def load_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def parse_condition(name):
    for d in ("R0_10", "D0", "D5", "D10", "D30"):
        if name.endswith("_" + d):
            return name[: -(len(d) + 1)], d
    return name, "UNKNOWN"


def summarize_formal():
    eval_csv = RUN / "evaluation/summary.csv"
    if not eval_csv.exists():
        print("No formal evaluation/summary.csv yet.")
        return
    rows = load_csv(eval_csv)
    b2_ref = None
    for r in load_csv(E013 / "control_summary.csv"):
        if r["method"] == "B2" and r["delay"] == "ALL":
            b2_ref = {
                "completed": float(r["completed_mean"]),
                "spillback": float(r["spillback_lane_seconds_mean"]),
                "p95": float(r["stopped_p95_seconds_mean"]),
                "max_red": float(r["max_demanded_red_seconds_mean"]),
                "sb": float(r["stopped_plus_buffer_mean"]),
            }
    grouped = defaultdict(list)
    for r in rows:
        prefix, delay = parse_condition(r["name"])
        case_dir = RUN / "evaluation/cases" / f"{r['scenario']}_seed{r['seed']}_{r['name']}"
        r["stopped_plus_buffer"] = stopped_plus_buffer(case_dir)
        grouped[prefix, delay].append(r)

    summary_rows = []
    for prefix in ("road_static", "road_pred", "road_shrink", "road_clear"):
        all_items = []
        for delay in DELAYS:
            items = grouped.get((prefix, delay), [])
            if not items:
                continue
            all_items.extend(items)
            comp = mean(float(x["completed_vehicles"]) for x in items)
            sp = mean(float(x["continuous_spillback_lane_seconds"]) for x in items)
            p95 = mean(float(x["all_observed_vehicle_stopped_p95_s"]) for x in items)
            mr = mean(float(x["max_demanded_red_s"]) for x in items)
            sb = mean(float(x["stopped_plus_buffer"]) for x in items)
            summary_rows.append(dict(
                method=prefix,
                delay=delay,
                n=len(items),
                completed_mean=round(comp, 2),
                spillback_mean=round(sp, 2),
                p95_mean=round(p95, 2),
                max_red_mean=round(mr, 2),
                stopped_plus_buffer_mean=round(sb, 2),
                delta_completed_vs_b2=round(comp - b2_ref["completed"], 2) if b2_ref else "",
                delta_spillback_vs_b2=round(sp - b2_ref["spillback"], 2) if b2_ref else "",
                jointly_better_vs_b2=(comp >= b2_ref["completed"] and sp <= b2_ref["spillback"] and (comp > b2_ref["completed"] or sp < b2_ref["spillback"])) if b2_ref else "",
            ))
        if len(all_items) > 3:
            comp = mean(float(x["completed_vehicles"]) for x in all_items)
            sp = mean(float(x["continuous_spillback_lane_seconds"]) for x in all_items)
            p95 = mean(float(x["all_observed_vehicle_stopped_p95_s"]) for x in all_items)
            mr = mean(float(x["max_demanded_red_s"]) for x in all_items)
            sb = mean(float(x["stopped_plus_buffer"]) for x in all_items)
            summary_rows.append(dict(
                method=prefix,
                delay="ALL",
                n=len(all_items),
                completed_mean=round(comp, 2),
                spillback_mean=round(sp, 2),
                p95_mean=round(p95, 2),
                max_red_mean=round(mr, 2),
                stopped_plus_buffer_mean=round(sb, 2),
                delta_completed_vs_b2=round(comp - b2_ref["completed"], 2) if b2_ref else "",
                delta_spillback_vs_b2=round(sp - b2_ref["spillback"], 2) if b2_ref else "",
                jointly_better_vs_b2=(comp >= b2_ref["completed"] and sp <= b2_ref["spillback"] and (comp > b2_ref["completed"] or sp < b2_ref["spillback"])) if b2_ref else "",
            ))
    write_csv(RUN / "formal_control_summary.csv", summary_rows)
    print(f"Wrote {RUN / 'formal_control_summary.csv'} ({len(summary_rows)} rows)")


def summarize_multidemand():
    md_csv = RUN / "multidemand/summary.csv"
    if not md_csv.exists():
        print("No multidemand/summary.csv yet.")
        return
    rows = load_csv(md_csv)
    by_demand_b2 = {}
    for r in rows:
        prefix, _ = parse_condition(r["name"])
        if prefix == "road_static":
            by_demand_b2[r["demand_id"]] = r
    paired = []
    agg = defaultdict(list)
    for r in rows:
        prefix, delay = parse_condition(r["name"])
        if prefix == "road_static":
            continue
        base_r = by_demand_b2[r["demand_id"]]
        dc = float(r["completed_vehicles"]) - float(base_r["completed_vehicles"])
        ds = float(r["continuous_spillback_lane_seconds"]) - float(base_r["continuous_spillback_lane_seconds"])
        dp = float(r["all_observed_vehicle_stopped_p95_s"]) - float(base_r["all_observed_vehicle_stopped_p95_s"])
        jb = (dc >= 0 and ds <= 0 and (dc > 0 or ds < 0))
        entry = dict(
            demand_id=r["demand_id"],
            method=prefix,
            delay=delay,
            completed=float(r["completed_vehicles"]),
            b2_completed=float(base_r["completed_vehicles"]),
            delta_completed=round(dc, 2),
            spillback=float(r["continuous_spillback_lane_seconds"]),
            b2_spillback=float(base_r["continuous_spillback_lane_seconds"]),
            delta_spillback=round(ds, 2),
            delta_p95=round(dp, 2),
            jointly_better=jb,
        )
        paired.append(entry)
        agg[prefix, delay].append(entry)
    write_csv(RUN / "multidemand_paired.csv", paired)
    agg_rows = []
    for (prefix, delay), items in sorted(agg.items()):
        agg_rows.append(dict(
            method=prefix,
            delay=delay,
            demands=len(items),
            mean_delta_completed=round(mean(x["delta_completed"] for x in items), 2),
            mean_delta_spillback=round(mean(x["delta_spillback"] for x in items), 2),
            mean_delta_p95=round(mean(x["delta_p95"] for x in items), 2),
            win_completed=sum(x["delta_completed"] > 0 for x in items),
            win_spillback=sum(x["delta_spillback"] < 0 for x in items),
            jointly_better_count=sum(x["jointly_better"] for x in items),
        ))
    write_csv(RUN / "multidemand_summary.csv", agg_rows)
    print(f"Wrote {RUN / 'multidemand_summary.csv'} ({len(agg_rows)} rows)")


if __name__ == "__main__":
    summarize_formal()
    summarize_multidemand()
