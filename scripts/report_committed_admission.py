import csv, json, statistics, gzip
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[1]/"results/experiment_011/ny_committed_admission_v1"
E=R.parents[1]/"experiment_009/entry_ny_v1"
L=R.parents[1]/"experiment_010/ny_admission_v1"
delays=("D0","D5","D10","D30","R0_10")
seeds=(11,42,1024)
methods=("old_b2","entry_future","entry_calibrated")
labels={"old_b2":"B2","entry_future":"Neighbor-enhanced (009)","entry_calibrated":"Committed-lane rate (011)"}

def read(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def mean(x):return statistics.mean(x)

assert json.loads((R/"evaluation/verification.json").read_bytes())["status"]=="VERIFIED"
rows={}
for q in read(E/"combined_summary.csv"):
    if q["kind"] in methods[:2]:
        rows[q["kind"],q["condition"],int(q["seed"])]=dict(completed=int(q["completed_vehicles"]),spill=int(float(q["continuous_spillback_lane_seconds"])),p95=float(q["all_observed_vehicle_stopped_p95_s"]),stopped_buffer=float(q["mean_stopped_plus_buffer_after_warmup"]))
for q in read(R/"evaluation/summary.csv"):
    rows[methods[2],q["name"].replace("committed_",""),int(q["seed"])]=dict(completed=int(q["completed_vehicles"]),spill=int(float(q["continuous_spillback_lane_seconds"])),p95=float(q["all_observed_vehicle_stopped_p95_s"]),stopped_buffer=mean([int(x["road_stopped"])+int(x["entry_buffer"]) for x in read(R/"evaluation/cases"/f"original_seed{q['seed']}_{q['name']}"/"network.csv.gz")[600:]]))
assert len(rows)==45
def avg(m,d,k):return mean([rows[m,x,s][k] for x in (delays if d=="ALL" else (d,)) for s in seeds])
summary=[dict(method=m,delay=d,completed=avg(m,d,"completed"),spillback_lane_s=avg(m,d,"spill"),stopped_p95_s=avg(m,d,"p95"),stopped_plus_buffer=avg(m,d,"stopped_buffer")) for m in methods for d in (*delays,"ALL")]
with (R/"control_summary.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
pairs=[]
for d in delays:
    for s in seeds:
        n=rows[methods[2],d,s]
        for m in methods[:2]:
            b=rows[m,d,s]
            pairs.append(dict(delay=d,seed=s,baseline=m,completed_delta=n["completed"]-b["completed"],spillback_delta=n["spill"]-b["spill"],joint_better=n["completed"]>b["completed"] and n["spill"]<b["spill"]))
with (R/"paired_differences.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=pairs[0]);w.writeheader();w.writerows(pairs)
fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for i,m in enumerate(methods):
    ax[0].plot(range(5),[avg(m,d,"completed") for d in delays],marker=("o","s","^")[i],label=labels[m])
    ax[1].plot(range(5),[avg(m,d,"spill") for d in delays],marker=("o","s","^")[i],label=labels[m])
for a,title in zip(ax,("Completed trips (higher is better)","Continuous spillback (lane-seconds, lower is better)")):
    a.set_xticks(range(5),delays);a.set_title(title);a.grid(axis="y",alpha=.25);a.set_xlabel("Neighbor message delay")
ax[0].legend(fontsize=8)
fig.suptitle("NY high demand, three-seed mean")
fig.savefig(R/"control_comparison.png",dpi=170);plt.close(fig)
print(json.dumps({m:{k:avg(m,"ALL",k) for k in ("completed","spill","p95","stopped_buffer")} for m in methods},ensure_ascii=False,indent=2))
