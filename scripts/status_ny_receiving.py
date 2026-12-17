"""Read resumable NY progress, including partial network logs."""
import csv
import json
import zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/experiment_008/ny_receiving_v2"
result={}
for name,folder in (("learning",RUN/"training_cases"),("evaluation",RUN/"evaluation/cases")):
    cases=[]
    for case in sorted(folder.glob("*")):
        if not case.is_dir():
            continue
        if (case/"summary.json").exists():
            cases.append(dict(case=case.name,time_s=3600,status="SIMULATED"))
            continue
        path=case/"network.csv.gz"
        t=0
        if path.exists():
            try:
                text=zlib.decompressobj(16+zlib.MAX_WBITS).decompress(path.read_bytes()).decode()
                lines=text.splitlines()
                records=list(csv.DictReader(lines[:-1] if not text.endswith("\n") else lines))
                t=int(records[-1]["time_s"]) if records else 0
            except (zlib.error,ValueError,KeyError):
                pass
        cases.append(dict(case=case.name,time_s=t,status="RUNNING"))
    if cases:
        result[name]=cases
progress=RUN/"evaluation/progress.json"
if progress.exists():
    result["progress"]=json.loads(progress.read_bytes())
print(json.dumps(result,ensure_ascii=False,indent=2))
