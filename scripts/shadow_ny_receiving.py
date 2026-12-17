"""Descriptive transfer check on an existing, completed NY trajectory."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/experiment_008/ny_receiving_v1"
OLD=ROOT/"results/experiment_003/cross_city_v1/NY_triple"
CASE=OLD/"cases/original_seed11_probe_D10"
os.environ["CREST_GRU_MODEL"]=str(RUN/"models/current")
os.environ["CREST_FUTURE_MODEL"]=str(RUN/"models/future")
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.core import Message,Outgoing,View,estimated_count
from delayed_tsc.receiving import departure_curves


def rows(path):
    with gzip.open(path,"rt",newline="") as file:
        yield from csv.DictReader(file)


net=json.loads((OLD/"data/roadnet.json").read_bytes())
nodes={n["id"]:n for n in net["intersections"]}
internal=[r["id"] for r in net["roads"] if not nodes[r["startIntersection"]]["virtual"] and not nodes[r["endIntersection"]]["virtual"]]
selected=set(sorted(internal,key=lambda r:hashlib.sha256(("ny-shadow-v1/"+r).encode()).hexdigest())[:32])
times=set(range(630,3501,175))
prior_times={t-20 for t in times}
messages={}
for row in rows(CASE/"messages.csv.gz"):
    if row["road"] in selected and int(row["sampled_at"]) in prior_times:
        messages[row["road"],int(row["sampled_at"])]=Message(row["road"],int(row["sequence"]),int(row["sampled_at"]),
            int(row["sent_at"]),int(row["arrived_at"]),int(row["departed"]),int(row["phase"]),int(row["phase_elapsed"]),
            tuple(json.loads(row["detector_queues"])))
truth={(int(r["time_s"]),r["road"]):int(r["true_count"]) for r in rows(CASE/"state_errors.csv.gz")
       if int(r["time_s"]) in times and r["road"] in selected}
active={r:{} for r in selected}
periods={r:[] for r in selected}
for row in rows(CASE/"boundary_events.csv.gz"):
    road=row["road"]
    if road not in selected:
        continue
    t=int(row["time_s"])
    for vehicle in json.loads(row["departed_ids"]):
        periods[road].append((active[road].pop(vehicle),t))
    for vehicle in json.loads(row["entered_ids"]):
        active[road][vehicle]=t
for road in selected:
    periods[road].extend((birth,3600) for birth in active[road].values())
    periods[road]=np.asarray(periods[road],dtype=int).reshape(-1,2)
errors={name:[] for name in ("cache","ledger","crest_linear","crest_gru","future","zero")}
for row in rows(CASE/"decisions.csv.gz"):
    t=int(row["time_s"])
    if t not in times:
        continue
    for raw in json.loads(row["input_json"])["outgoing"]:
        if raw["road"] not in selected:
            continue
        item=dict(raw)
        item["message"]=Message(**item["message"])
        item["previous_message"]=messages[item["road"],t-20]
        item=Outgoing(**item)
        for method in ("cache","ledger","crest_linear","crest_gru"):
            estimate=estimated_count(item,method,t)
            errors[method].append(abs(estimate-truth[t,item.road]))
        count=estimated_count(item,"crest_gru",t)
        view=View(t,"shadow",1,0,(),(item,))
        prediction=sum(departure_curves(view,{item.road:count})[item.road])
        birth,death=periods[item.road].T
        target=int(np.sum((birth<=t)&(death>t)&(death<=t+35)))
        errors["future"].append(abs(prediction-target))
        errors["zero"].append(target)
result=dict(status="VERIFIED_INPUT_SHADOW_CHECK",source_case=str(CASE),roads=sorted(selected),decisions=sorted(times),
            observations=len(errors["future"]),mean_absolute_errors={k:float(np.mean(v)) for k,v in errors.items()},
            scope="Frozen Jinan weights; static NY masks only. Existing NY trajectory; no parameter selection.")
(RUN/"shadow_check.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:result[k] for k in ("observations","mean_absolute_errors")}),flush=True)
