"""Read experiment009 progress without importing WSL-only runner modules."""
import json
import csv
import zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/experiment_009/entry_ny_v1"
result = dict(experiment="009",run=str(RUN))
for stage, path in (("smoke",RUN/"smoke/verification.json"),
                    ("bridge",RUN/"bridge/bridge_verification.json"),
                    ("evaluation",RUN/"evaluation/progress.json"),
                    ("analysis",RUN/"progress.json")):
    if path.exists():
        result[stage] = json.loads(path.read_bytes())
        if stage=="evaluation":
            failures=result[stage].pop("failures",[])
            result[stage]["initial_audit_or_run_failures"]=len(failures)
result["complete_simulation_files"] = len(list((RUN/"evaluation/cases").glob("*/summary.json")))
result["complete_verification_files"] = len(list((RUN/"evaluation/cases").glob("*/independent_verification.json")))
result["amended_verification_files"] = sum(bool(json.loads(p.read_bytes()).get("verification_revision"))
    for p in (RUN/"evaluation/cases").glob("*/independent_verification.json"))
route=RUN/"verification_routing.json"
if route.exists():
    result["audit_executor_routing"]=json.loads(route.read_bytes())["status"]
partial = []
for case in (RUN/"evaluation/cases").glob("*"):
    if (case/"summary.json").exists():
        continue
    path = case/"network.csv.gz"
    time_s = 0
    if path.exists():
        try:
            value = zlib.decompressobj(16+zlib.MAX_WBITS).decompress(path.read_bytes()).decode()
            lines = value.splitlines()
            values = list(csv.DictReader(lines if value.endswith("\n") else lines[:-1]))
            time_s = int(values[-1]["time_s"]) if values else 0
        except (zlib.error,ValueError,KeyError):
            pass
    partial.append(dict(case=case.name,last_flushed_simulation_second=time_s))
if partial:
    result["in_progress"] = partial
print(json.dumps(result,ensure_ascii=False,indent=2))
