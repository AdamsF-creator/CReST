"""Exploratory check: can lane spillback coexist with aggregate road free slots?"""
import json
from report_ny_receiving import RUN, NEW, rows, write

if __name__ == "__main__":
    case = NEW / "cases/original_seed11_future_D10"
    physical = {}
    for row in rows(case / "detector_audit.csv.gz"):
        t = int(row["time_s"])
        if t >= 600 and t % 35 == 0:
            physical[t, row["road"]] = json.loads(row["continuous_spillback_flags"])
    examples = []
    samples = 0
    for row in rows(case / "state_errors.csv.gz"):
        t = int(row["time_s"])
        if t < 600:
            continue
        samples += 1
        flags = physical[t, row["road"]]
        if any(flags):
            capacity = int(row["capacity"])
            actual = int(row["true_count"])
            examples.append(dict(time_s=t, road=row["road"], spillback_lanes=sum(flags),
                capacity=capacity, true_count=actual, aggregate_free=max(0, capacity-actual),
                estimated_count=float(row["estimated_count"]), occupancy_ratio=actual/capacity))
    write(RUN / "storage_spatial_examples.csv", examples)
    result = dict(scope="Exploratory diagnostic of fixed future_D10 seed11; true counts used only offline",
        road_time_samples=samples, any_lane_spillback_samples=len(examples),
        any_spillback_with_aggregate_free_ge15=sum(r["aggregate_free"] >= 15 for r in examples),
        min_aggregate_free_with_spillback=min(r["aggregate_free"] for r in examples),
        max_aggregate_occupancy_ratio_with_spillback=max(r["occupancy_ratio"] for r in examples))
    (RUN / "storage_spatial_diagnostic.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
