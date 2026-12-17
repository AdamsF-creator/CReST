"""Train NY-calibrated predictors on separate resampled demand realizations."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import copy
import csv
import gzip
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.core import Message,Outgoing
from delayed_tsc.crest import gru_features,numpy_gru_predict
from delayed_tsc.realworld import save_json,sha
import run_ny_receiving as runner
RUN=runner.RUN


def rows(path):
    with gzip.open(path,"rt",newline="") as file:
        yield from csv.DictReader(file)


def collect():
    cfg=json.loads((RUN/"learning_base.json").read_bytes())
    source=json.loads(Path(cfg["source_flow"]).read_bytes())
    (RUN/"training_specs").mkdir(exist_ok=True)
    (RUN/"logs").mkdir(exist_ok=True)
    jobs=[]
    for i,factor in enumerate((.7,1.,1.3,.7,1.,1.3,.85,1.15)):
        rng=random.Random(81100+i)
        demand=[]
        for _ in range(round(len(source)*factor)):
            flow=copy.deepcopy(rng.choice(source))
            t=max(0,min(3599,int(flow["startTime"])+rng.randint(-120,120)))
            flow["startTime"]=flow["endTime"]=t
            demand.append(flow)
        demand.sort(key=lambda f:f["startTime"])
        folder=RUN/"training_demands"/f"learn_{i}"
        folder.mkdir(parents=True,exist_ok=True)
        import shutil
        if not (folder/"roadnet.json").exists():
            shutil.copy2(cfg["source_roadnet"],folder/"roadnet.json")
        if (folder/"original.json").exists():
            assert json.loads((folder/"original.json").read_bytes())==demand
        else:
            save_json(folder/"original.json",demand)
        condition=dict(name=f"learn_{i}",controller="probe",method="cache" if i%2==0 else "ledger",
                       delay_min=10 if i%2==0 else 30,delay_max=10 if i%2==0 else 30)
        spec=RUN/"training_specs"/f"learn_{i}.json"
        save_json(spec,dict(config=dict(cfg,dataset=f"NY_learn_{i}"),data=str(folder),
            output=str(RUN/"training_cases"/f"learn_{i}"),scenario="original",seed=81100+i,condition=condition))
        jobs.append(spec)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(runner.simulate_case,p):p for p in jobs}
        for future in as_completed(futures):
            future.result()
            print("COLLECTED",futures[future].stem,flush=True)
    save_json(RUN/"learning_manifest.json",dict(train=list(range(6)),validation=[6,7],
        demand_sha256={p.parent.name:sha(p) for p in (RUN/"training_demands").glob("*/original.json")},
        original_demand_sha256=sha(Path(cfg["source_flow"]))))


def cache_episode(i):
    cache=RUN/"learning_cache"/f"learn_{i}.npz"
    cache.parent.mkdir(exist_ok=True)
    if cache.exists():
        return cache
    case=RUN/"training_cases"/f"learn_{i}"
    matrices={}
    for r in rows(case/"counters.csv.gz"):
        matrices.setdefault(r["road"],np.zeros((3600,7),dtype=np.float32))[int(r["time_s"])]=[
            int(r["entered_cumulative"]),int(r["departed_cumulative"]),*json.loads(r["detector_queue"]),
            int(r["entrance_stopped"]),int(r["vehicles"])]
    masks=json.loads((RUN/"service_masks.json").read_bytes())
    cfg=json.loads((RUN/"learning_base.json").read_bytes())
    net=json.loads(Path(cfg["source_roadnet"]).read_bytes())
    nodes={n["id"]:n for n in net["intersections"]}
    internal=[r["id"] for r in net["roads"] if not nodes[r["startIntersection"]]["virtual"] and not nodes[r["endIntersection"]]["virtual"]]
    busiest=sorted(internal,key=lambda r:(-matrices[r][-1,0],r))[:32]
    other=sorted(set(internal)-set(busiest),key=lambda r:hashlib.sha256(f"ny-learn-{i}/{r}".encode()).hexdigest())[:32]
    selected=sorted(busiest+other)
    matrices={r:matrices[r] for r in selected}
    phases={r:np.zeros((3600,2),dtype=np.float32) for r in selected}
    for row in rows(case/"messages.csv.gz"):
        if row["road"] in phases:
            phases[row["road"]][int(row["sampled_at"])]=[int(row["phase"]),int(row["phase_elapsed"])]
    active={r:{} for r in selected}
    intervals={r:[] for r in selected}
    for row in rows(case/"boundary_events.csv.gz"):
        road=row["road"]
        if road not in active:
            continue
        t=int(row["time_s"])
        for vehicle in json.loads(row["departed_ids"]):
            intervals[road].append((active[road].pop(vehicle),t))
        for vehicle in json.loads(row["entered_ids"]):
            active[road][vehicle]=t
    payload={}
    for road in selected:
        intervals[road].extend((birth,3600) for birth in active[road].values())
        payload["c_"+road]=matrices[road]
        payload["p_"+road]=phases[road]
        payload["i_"+road]=np.asarray(intervals[road],dtype=int).reshape(-1,2)
    payload["roads"]=np.asarray(selected)
    np.savez_compressed(cache,**payload)
    print("CACHED",i,flush=True)
    return cache


def dataset(future):
    masks=json.loads((RUN/"service_masks.json").read_bytes())
    cfg=json.loads((RUN/"learning_base.json").read_bytes())
    net=json.loads(Path(cfg["source_roadnet"]).read_bytes())
    nodes={n["id"]:n for n in net["intersections"]}
    import math
    caps={}
    for road in net["roads"]:
        length=sum(math.hypot(b["x"]-a["x"],b["y"]-a["y"]) for a,b in zip(road["points"],road["points"][1:]))
        length-=nodes[road["startIntersection"]]["width"]+nodes[road["endIntersection"]]["width"]
        caps[road["id"]]=max(1,math.floor(length/7.5)*len(road["lanes"]))
    if future:
        folder=RUN/"learning/current/model"
        model=json.loads((folder/"model.json").read_bytes())
        weights=dict(np.load(folder/"weights.npz"))
    splits={k:([],[],[]) for k in ("train","validation")}
    for i in range(8):
        cached=dict(np.load(cache_episode(i)))
        xs,ys,limits=splits["train" if i<6 else "validation"]
        for t in range(630,3565,70):
            for road in cached["roads"]:
                counter,phases=cached["c_"+road],cached["p_"+road]
                intervals=cached["i_"+road]
                present=(intervals[:,0]<=t)&(intervals[:,1]>t)
                assert int(present.sum())==int(counter[t,6])
                for age in (0,1,3,5,10,20,30):
                    s=t-age
                    def message(k):
                        return Message(str(road),k,k,k,k+age,int(counter[k,1]),int(phases[k,0]),int(phases[k,1]),tuple(counter[k,2:5]))
                    item=Outgoing(str(road),caps[road],int(counter[t,0]),int(counter[s,0]),message(s),
                                  bool(counter[t,5]),False,message(s-10))
                    features=gru_features(item,t,masks)
                    available=item.entered_now-item.message.departed
                    if future:
                        n=available if age==0 else max(0,available-model["compensation_scale"]*numpy_gru_predict(features,weights))
                        for h in (5,10,20,35):
                            xs.append(np.concatenate((features,np.full((2,1),h/35,dtype=np.float32)),axis=1))
                            ys.append(int(np.sum(present&(intervals[:,1]<=t+h))))
                            limits.append(n)
                    else:
                        xs.append(features)
                        ys.append(counter[t,1]-counter[s,1])
                        limits.append(available)
        print("FEATURES",i,len(xs),flush=True)
    target=RUN/"learning"/("future" if future else "current")
    target.mkdir(parents=True,exist_ok=True)
    for split,(x,y,n) in splits.items():
        np.savez_compressed(target/(split+".npz"),x=np.asarray(x,dtype=np.float32),
                            y=np.asarray(y,dtype=np.float32),available=np.asarray(n,dtype=np.float32))
    save_json(target/"learning_data.json",dict(service_masks=masks,source_manifest_sha256=sha(RUN/"learning_manifest.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("collect","current_data","future_data","train_current","train_future"))
    args=parser.parse_args()
    runner.infra.seal()
    if args.stage=="collect":
        collect()
    elif args.stage.endswith("_data"):
        dataset(args.stage=="future_data")
    elif args.stage=="train_current":
        import train_crest_b1 as trainer
        trainer.RUN=RUN/"learning/current"
        trainer.main()
    else:
        import train_crest_b2 as trainer
        trainer.RUN=RUN/"learning/future"
        trainer.main()
