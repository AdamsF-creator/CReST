"""Validate per-road-lane admission estimates against global lane-index rates."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/experiment_011/ny_committed_admission_v1"
SOURCE=ROOT/"results/experiment_010/ny_admission_v1"
EPISODES=[f"learn_{i}" for i in range(8)]
PRIOR=500.0


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))


def count_episode(name):
    result=defaultdict(lambda:[0,0])
    for row in read(SOURCE/f"committed_vehicle_by_road_{name}.csv"):
        lane,blocked=row["target_lane"],int(row["initially_stopped"])
        result[lane,blocked][0]+=int(row["vehicle_window_exposures"])
        result[lane,blocked][1]+=int(row["entered_within_5s"])
    return result


def main():
    episode={name:count_episode(name) for name in EPISODES}
    train=defaultdict(lambda:[0,0]); validation=defaultdict(lambda:[0,0])
    for name in EPISODES:
        dest=train if int(name[-1])<6 else validation
        for key,value in episode[name].items():
            dest[key][0]+=value[0];dest[key][1]+=value[1]
    lane_index=lambda target:int(target.rsplit("_",1)[1])
    global_counts=defaultdict(lambda:[0,0])
    for (target,blocked),(n,s) in train.items():
        global_counts[lane_index(target),blocked][0]+=n
        global_counts[lane_index(target),blocked][1]+=s
    global_rate={key:s/n for key,(n,s) in global_counts.items() if n}
    blocked_ratio={lane:min(1,global_rate.get((lane,1),0)/max(1e-12,global_rate.get((lane,0),0))) for lane in range(3)}
    models={}
    train_rows=[]
    road_ratios={}
    for target in sorted({r[0] for r in train}):
        lane=lane_index(target)
        rates={}
        for blocked in (0,1):
            n,s=train[target,blocked]
            pooled=global_rate.get((lane,blocked),0.)
            rates[blocked]=(s+PRIOR*pooled)/(n+PRIOR)
        models[target]=rates
        road_ratios[target]=min(1,rates[1]/max(1e-12,rates[0]))
        n0,s0=train[target,0];n1,s1=train[target,1]
        train_rows.append(dict(target_lane=target,lane_index=lane,clear_exposures=n0,clear_entries=s0,
            blocked_exposures=n1,blocked_entries=s1,global_ratio=blocked_ratio[lane],
            local_clear_rate=rates[0],local_blocked_rate=rates[1],
            local_shrunk_ratio=min(1,rates[1]/max(1e-12,rates[0]))))
    def score(counts, local):
        total=loss=used=0
        for (target,blocked),(n,s) in counts.items():
            if n<=0:continue
            p=(models.get(target,{blocked:global_rate.get((lane_index(target),blocked),0.)})[blocked]
               if local else global_rate.get((lane_index(target),blocked),0.))
            loss+=s*(1-p)**2+(n-s)*p*p
            total+=n;used+=1
        return loss/total,total,used
    metrics={}
    for split,data in (("train",train),("validation",validation)):
        metrics[split]={"global_brier":score(data,False)[0],"road_lane_shrunk_brier":score(data,True)[0],
                        "exposures":score(data,False)[1],"road_lane_groups":score(data,False)[2]}
    with (RUN/"road_lane_rate_train.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=train_rows[0]);w.writeheader();w.writerows(train_rows)
    (RUN/"road_lane_rates.json").write_text(json.dumps(dict(pseudo_exposure_prior=PRIOR,
        global_blocked_ratios=blocked_ratio,per_target_lane_ratios=road_ratios,
        training_episodes=list(range(6))),indent=2))
    summary=dict(status="COMPLETED",method="Per exact target lane, shrink state-specific empirical five-second entry probability toward lane-index-wide training rate",
        pseudo_exposure_prior=PRIOR,global_blocked_ratios=blocked_ratio,validation_metrics=metrics,
        train_target_lanes=len(models),validation_target_lanes=len({r[0] for r in validation}),
        train_observations=sum(v[0] for v in train.values()),validation_observations=sum(v[0] for v in validation.values()))
    (RUN/"road_lane_validation.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
