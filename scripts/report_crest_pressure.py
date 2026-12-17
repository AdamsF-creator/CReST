"""Summarize Experiment 016 held-out unseen tests (test_0..2) and original NY formal matrix."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/experiment_016/ny_crest_pressure_v1"
E014 = ROOT / "results/experiment_014/ny_road_b2_entry_v1"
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


def summarize_heldout():
    ho_csv = RUN / "heldout_tests/summary.csv"
    if not ho_csv.exists():
        print("No heldout_tests/summary.csv yet.")
        return
    b2_by_dem = {}
    e14_by_key = {}
    for r in load_csv(E014 / "multidemand/summary.csv"):
        pref, d = parse_condition(r["name"])
        if pref == "road_static":
            b2_by_dem[r["demand_id"]] = r
        elif pref == "road_shrink":
            e14_by_key[r["demand_id"], d] = r

    paired = []
    agg = defaultdict(list)
    for r in load_csv(ho_csv):
        pref, delay = parse_condition(r["name"])
        dem = r["demand_id"]
        b2 = b2_by_dem[dem]
        e14 = e14_by_key.get((dem, delay))
        dc = float(r["completed_vehicles"]) - float(b2["completed_vehicles"])
        ds = float(r["continuous_spillback_lane_seconds"]) - float(b2["continuous_spillback_lane_seconds"])
        dp = float(r["all_observed_vehicle_stopped_p95_s"]) - float(b2["all_observed_vehicle_stopped_p95_s"])
        dc14 = round(float(r["completed_vehicles"]) - float(e14["completed_vehicles"]), 2) if e14 else ""
        ds14 = round(float(r["continuous_spillback_lane_seconds"]) - float(e14["continuous_spillback_lane_seconds"]), 2) if e14 else ""
        jb = (dc >= 0 and ds <= 0 and (dc > 0 or ds < 0))
        entry = dict(
            demand_id=dem,
            method=pref,
            delay=delay,
            completed=float(r["completed_vehicles"]),
            b2_completed=float(b2["completed_vehicles"]),
            delta_completed_vs_b2=round(dc, 2),
            delta_completed_vs_exp014=dc14,
            spillback=float(r["continuous_spillback_lane_seconds"]),
            b2_spillback=float(b2["continuous_spillback_lane_seconds"]),
            delta_spillback_vs_b2=round(ds, 2),
            delta_spillback_vs_exp014=ds14,
            delta_p95_vs_b2=round(dp, 2),
            jointly_better_vs_b2=jb,
        )
        paired.append(entry)
        agg[pref, delay].append(entry)
    write_csv(RUN / "heldout_paired.csv", paired)
    agg_rows = []
    for pref in ("crest_full", "crest_press_static", "crest_press_nofuture", "crest_b05"):
        all_items = []
        for delay in ("D0", "D10", "D30", "R0_10"):
            items = agg.get((pref, delay), [])
            if not items:
                continue
            all_items.extend(items)
            agg_rows.append(dict(
                method=pref,
                delay=delay,
                demands=len(items),
                mean_delta_completed=round(mean(x["delta_completed_vs_b2"] for x in items), 2),
                min_delta_completed=round(min(x["delta_completed_vs_b2"] for x in items), 2),
                mean_delta_spillback=round(mean(x["delta_spillback_vs_b2"] for x in items), 2),
                mean_delta_p95=round(mean(x["delta_p95_vs_b2"] for x in items), 2),
                win_completed=sum(x["delta_completed_vs_b2"] > 0 for x in items),
                win_spillback=sum(x["delta_spillback_vs_b2"] < 0 for x in items),
                jointly_better_count=sum(x["jointly_better_vs_b2"] for x in items),
            ))
        if all_items:
            agg_rows.append(dict(
                method=pref,
                delay="ALL_12",
                demands=len(all_items),
                mean_delta_completed=round(mean(x["delta_completed_vs_b2"] for x in all_items), 2),
                min_delta_completed=round(min(x["delta_completed_vs_b2"] for x in all_items), 2),
                mean_delta_spillback=round(mean(x["delta_spillback_vs_b2"] for x in all_items), 2),
                mean_delta_p95=round(mean(x["delta_p95_vs_b2"] for x in all_items), 2),
                win_completed=sum(x["delta_completed_vs_b2"] > 0 for x in all_items),
                win_spillback=sum(x["delta_spillback_vs_b2"] < 0 for x in all_items),
                jointly_better_count=sum(x["jointly_better_vs_b2"] for x in all_items),
            ))
    write_csv(RUN / "heldout_summary.csv", agg_rows)
    print(f"Wrote {RUN / 'heldout_summary.csv'} ({len(agg_rows)} rows)")


def summarize_formal():
    eval_csv = RUN / "evaluation/summary.csv"
    if not eval_csv.exists():
        print("No formal evaluation/summary.csv yet.")
        return
    b2_ref = None
    for r in load_csv(E013 / "control_summary.csv"):
        if r["method"] == "B2" and r["delay"] == "ALL":
            b2_ref = {
                "completed": float(r["completed_mean"]),
                "spillback": float(r["spillback_lane_seconds_mean"]),
            }
    grouped = defaultdict(list)
    for r in load_csv(eval_csv):
        pref, delay = parse_condition(r["name"])
        case_dir = RUN / "evaluation/cases" / f"{r['scenario']}_seed{r['seed']}_{r['name']}"
        r["stopped_plus_buffer"] = stopped_plus_buffer(case_dir)
        grouped[pref, delay].append(r)

    summary_rows = []
    for pref in ("crest_full", "crest_press_static", "crest_press_nofuture"):
        all_items = []
        for delay in DELAYS:
            items = grouped.get((pref, delay), [])
            if not items:
                continue
            all_items.extend(items)
            comp = mean(float(x["completed_vehicles"]) for x in items)
            sp = mean(float(x["continuous_spillback_lane_seconds"]) for x in items)
            p95 = mean(float(x["all_observed_vehicle_stopped_p95_s"]) for x in items)
            mr = mean(float(x["max_demanded_red_s"]) for x in items)
            sb = mean(float(x["stopped_plus_buffer"]) for x in items)
            summary_rows.append(dict(
                method=pref,
                delay=delay,
                n=len(items),
                completed_mean=round(comp, 2),
                spillback_mean=round(sp, 2),
                p95_mean=round(p95, 2),
                max_red_mean=round(mr, 2),
                stopped_plus_buffer_mean=round(sb, 2),
                delta_completed_vs_b2=round(comp - b2_ref["completed"], 2),
                delta_spillback_vs_b2=round(sp - b2_ref["spillback"], 2),
                jointly_better_vs_b2=(comp >= b2_ref["completed"] and sp <= b2_ref["spillback"] and (comp > b2_ref["completed"] or sp < b2_ref["spillback"])),
            ))
        if all_items:
            comp = mean(float(x["completed_vehicles"]) for x in all_items)
            sp = mean(float(x["continuous_spillback_lane_seconds"]) for x in all_items)
            p95 = mean(float(x["all_observed_vehicle_stopped_p95_s"]) for x in all_items)
            mr = mean(float(x["max_demanded_red_s"]) for x in all_items)
            sb = mean(float(x["stopped_plus_buffer"]) for x in all_items)
            summary_rows.append(dict(
                method=pref,
                delay="ALL",
                n=len(all_items),
                completed_mean=round(comp, 2),
                spillback_mean=round(sp, 2),
                p95_mean=round(p95, 2),
                max_red_mean=round(mr, 2),
                stopped_plus_buffer_mean=round(sb, 2),
                delta_completed_vs_b2=round(comp - b2_ref["completed"], 2),
                delta_spillback_vs_b2=round(sp - b2_ref["spillback"], 2),
                jointly_better_vs_b2=(comp >= b2_ref["completed"] and sp <= b2_ref["spillback"] and (comp > b2_ref["completed"] or sp < b2_ref["spillback"])),
            ))
    write_csv(RUN / "formal_control_summary.csv", summary_rows)
    print(f"Wrote {RUN / 'formal_control_summary.csv'} ({len(summary_rows)} rows)")


if __name__ == "__main__":
    summarize_heldout()
    summarize_formal()
