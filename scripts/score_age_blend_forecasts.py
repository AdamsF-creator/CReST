"""Score recorded lane-blockage forecasts in Experiment 013 trajectories."""
import csv, gzip, json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/experiment_013/ny_age_blend_v1"
HORIZONS = (5, 10, 20, 35)


def records(path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def age_bin(age):
    if age is None:
        return "no_message"
    if age <= 5:
        return "0-5s"
    if age <= 10:
        return "6-10s"
    if age <= 20:
        return "11-20s"
    return "21s+"


def main():
    verification = json.loads((RUN / "evaluation/verification.json").read_bytes())
    assert verification["status"] == "VERIFIED" and verification["verified_cases"] == 15
    sums = defaultdict(float)
    counts = defaultdict(int)
    positives = defaultdict(int)
    for case in sorted((RUN / "evaluation/cases").iterdir()):
        if not case.is_dir():
            continue
        summary = json.loads((case / "summary.json").read_bytes())
        warmup = int(summary["warmup_seconds"])
        config = json.loads((RUN / "evaluation/config.json").read_bytes())
        zone = float(config["outgoing_detector_m"])
        actual = {}
        for row in records(case / "detector_audit.csv.gz"):
            t = int(row["time_s"])
            positions = json.loads(row["lane_stopped_positions"])
            actual[t, row["road"]] = [any(float(p) <= zone for p in lane) for lane in positions]
        for row in records(case / "receiving_audit.csv.gz"):
            t = int(row["time_s"])
            if t < warmup:
                continue
            audit = json.loads(row["audit_json"])
            forecasts = {
                "neighbor": audit["risk_anchors_neighbor"],
                "local": audit["risk_anchors_local"],
                "age_blend": audit["risk_anchors"],
            }
            ages = audit["message_ages_s"]
            for road, p_horizons in forecasts["age_blend"].items():
                agegroup = age_bin(ages.get(road))
                for method, forecast in forecasts.items():
                    for hi, h in enumerate(HORIZONS):
                        future = actual.get((t + h, road))
                        if future is None:
                            continue
                        if len(p_horizons) != len(forecast[road]):
                            raise ValueError("forecast horizon schema mismatch")
                        for lane in range(3):
                            p = float(forecast[road][hi][lane])
                            y = float(future[lane])
                            for group in (("ALL",), (agegroup,)):
                                key = (case.name, method, group[0], h)
                                sums[key] += (p-y)**2
                                counts[key] += 1
                                positives[key] += int(y)
    rows = []
    for key, total in sorted(sums.items()):
        case, method, agegroup, horizon = key
        n = counts[key]
        prevalence = positives[key] / n
        null_brier = prevalence * (1.0 - prevalence)
        brier = total / n
        rows.append(dict(case=case, forecast=method, message_age=agegroup,
                         horizon_s=horizon, brier=brier, positive_rate=prevalence,
                         null_brier=null_brier,
                         brier_skill_score=(1.0-brier/null_brier) if null_brier else "",
                         positive_samples=positives[key], samples=n))
    out = RUN / "forecast_brier.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    # Combine cases by delay and across all closed-loop trajectories.
    aggregate = defaultdict(lambda: [0.0, 0, 0])
    for row in rows:
        delay = row["case"].split("_ageblend_", 1)[-1]
        key = (row["forecast"], row["message_age"], row["horizon_s"], delay)
        aggregate[key][0] += row["brier"] * row["samples"]
        aggregate[key][1] += row["samples"]
        aggregate[key][2] += row["positive_samples"]
    combined = []
    for key, (total, n, pos) in sorted(aggregate.items()):
        prevalence = pos/n
        null_brier = prevalence*(1-prevalence)
        brier = total/n
        combined.append(dict(forecast=key[0], message_age=key[1], horizon_s=key[2],
                             delay=key[3], brier=brier, positive_rate=prevalence,
                             null_brier=null_brier,
                             brier_skill_score=(1.0-brier/null_brier) if null_brier else "",
                             positive_samples=pos, samples=n))
    with (RUN / "forecast_brier_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=combined[0].keys())
        writer.writeheader(); writer.writerows(combined)
    print(json.dumps({"cases_scored": len(list((RUN / "evaluation/cases").iterdir())),
                      "rows": len(rows), "summary": str(RUN / "forecast_brier_summary.csv")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

