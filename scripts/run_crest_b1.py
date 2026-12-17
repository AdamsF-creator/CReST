"""Generate separate learning demands, then evaluate a frozen predictor on Jinan."""
import argparse
import copy
import csv
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.realworld import prepare_data,save_json,sha
from delayed_tsc.core import Message,Outgoing
from delayed_tsc.crest import gru_features
from run_crest_b0 import execute

RUN=ROOT/"results/experiment_006/b1_jinan_v1"
BASE=ROOT/"results/experiment_005/b0_jinan_pilot_v1"


def seal():
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/"code_sha256.json").exists():
        hashes=json.loads((RUN/"code_sha256.json").read_bytes())
        assert all(sha(RUN/"code"/p)==h for p,h in hashes.items())
        assert all(sha(ROOT/p)==h for p,h in hashes.items()),"Source changed after freeze"
        return
    hashes={}
    for folder in ("src","scripts","tests","docs","configs"):
        for path in (ROOT/folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative=path.relative_to(ROOT)
            target=RUN/"code"/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
            hashes[relative.as_posix()]=sha(path)
    save_json(RUN/"code_sha256.json",hashes)


def jobs_run(jobs,workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(execute,job) for job in jobs]
        for i,future in enumerate(as_completed(futures),1):
            result=future.result()
            save_json(RUN/"progress.json",dict(completed=i,planned=len(jobs),stage=jobs[0][0].parent.name))
            print(i,len(jobs),result["dataset"],result["name"],result["completed_vehicles"],flush=True)


def masks_for(net):
    masks={}
    for node in net["intersections"]:
        if node["virtual"]:
            continue
        incoming={link["startRoad"] for link in node["roadLinks"]}
        for road in incoming:
            masks.setdefault(road,{})
        for p,phase in enumerate(node["trafficLight"]["lightphases"]):
            for road in incoming:
                serving=set()
                for link_index in phase["availableRoadLinks"]:
                    link=node["roadLinks"][link_index]
                    if link["startRoad"]==road:
                        serving.update(x["startLaneIndex"] for x in link["laneLinks"])
                masks[road][str(p)]=[float(i in serving) for i in range(3)]
    return masks


def prepare(workers):
    import numpy as np
    cfg=json.loads((BASE/"config.json").read_bytes())
    data,manifest=prepare_data(ROOT,cfg)
    source=json.loads((data/"original.json").read_bytes())
    net=json.loads((data/"roadnet.json").read_bytes())
    masks=masks_for(net)
    specs=RUN/"training_specs"
    specs.mkdir(exist_ok=True)
    (RUN/"logs").mkdir(exist_ok=True)
    jobs=[]
    proportions=(.7,1.,1.3,.7,1.,1.3,.85,1.15)
    for i,proportion in enumerate(proportions):
        name=f"learn_{i}"
        rng=random.Random(71000+i)
        demand=[]
        for _ in range(round(len(source)*proportion)):
            flow=copy.deepcopy(rng.choice(source))
            departure=max(0,min(3599,int(flow["startTime"])+rng.randint(-120,120)))
            flow["startTime"]=flow["endTime"]=departure
            demand.append(flow)
        demand.sort(key=lambda f:f["startTime"])
        own=RUN/"training_demands"/name
        own.mkdir(parents=True,exist_ok=True)
        roadfile=own/"roadnet.json"
        if not roadfile.exists():
            shutil.copy2(data/"roadnet.json",roadfile)
        payload=json.dumps(demand,separators=(",",":"))
        demand_file=own/"original.json"
        if demand_file.exists():
            assert json.loads(demand_file.read_bytes())==demand
        else:
            demand_file.write_text(payload)
        assert sha(demand_file)!=sha(data/"original.json")
        case_cfg=dict(cfg,dataset=name,expected_intersections=12)
        condition=dict(name="learn",controller="probe",method="cache" if i%2==0 else "ledger",delay_min=10,delay_max=10)
        spec=specs/(name+".json")
        save_json(spec,dict(config=case_cfg,data=str(own),output=str(RUN/"training_cases"/name),
                            scenario="original",seed=71000+i,condition=condition))
        jobs.append((spec,RUN/"logs"/(name+".log")))
    jobs_run(jobs,workers)
    splits={"train":([],[],[]),"validation":([],[],[])}
    for i in range(8):
        case=RUN/"training_cases"/f"learn_{i}"
        matrices={}
        with gzip.open(case/"counters.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                matrices.setdefault(r["road"],np.zeros((3600,7),dtype=np.float32))[int(r["time_s"])]=[
                    int(r["entered_cumulative"]),int(r["departed_cumulative"]),
                    *json.loads(r["detector_queue"]),int(r["entrance_stopped"]),int(r["vehicles"])]
        messages={}
        with gzip.open(case/"messages.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                messages.setdefault(r["road"],{})[int(r["sampled_at"])]=(int(r["phase"]),int(r["phase_elapsed"]))
        xs,ys,available=splits["train" if i<6 else "validation"]
        for t in range(630,3600,35):
            for age in (0,1,3,5,10,20,30):
                s=t-age
                for road,reports in messages.items():
                    matrix=matrices[road]
                    def message(k):
                        phase,elapsed=reports[k]
                        return Message(road,k,k,k,k+age,int(matrix[k,1]),phase,elapsed,tuple(matrix[k,2:5]))
                    msg,prior=message(s),message(s-10)
                    # Match simulator's nominal capacity calculation.
                    roaddef=next(r for r in net["roads"] if r["id"]==road)
                    import math
                    nodes={n["id"]:n for n in net["intersections"]}
                    length=sum(math.hypot(b["x"]-a["x"],b["y"]-a["y"]) for a,b in zip(roaddef["points"],roaddef["points"][1:]))
                    length-=nodes[roaddef["startIntersection"]]["width"]+nodes[roaddef["endIntersection"]]["width"]
                    cap=max(1,math.floor(length/7.5)*len(roaddef["lanes"]))
                    item=Outgoing(road,cap,int(matrix[t,0]),int(matrix[s,0]),msg,bool(matrix[t,5]),False,prior)
                    xs.append(gru_features(item,t,masks))
                    ys.append(matrix[t,1]-matrix[s,1])
                    available.append(matrix[t,0]-matrix[s,1])
        print("features",i,len(xs),flush=True)
    for name,(x,y,a) in splits.items():
        np.savez_compressed(RUN/(name+".npz"),x=np.asarray(x),y=np.asarray(y),available=np.asarray(a))
    save_json(RUN/"learning_data.json",dict(train_demands=list(range(6)),validation_demands=[6,7],
        demand_files={str(p.relative_to(RUN)):sha(p) for p in (RUN/"training_demands").glob("*/original.json")},
        source_demand_sha256=sha(data/"original.json"),service_masks=masks))


def evaluate(workers,smoke):
    model=RUN/"model"
    metadata=json.loads((model/"model.json").read_bytes())
    assert sha(model/"weights.npz")==metadata["weights_sha256"]
    os.environ["CREST_GRU_MODEL"]=str(model)
    cfg=json.loads((BASE/"config.json").read_bytes())
    if smoke:
        cfg.update(simulation_seconds=140,warmup_seconds=35,seeds=[42])
    data,manifest=prepare_data(ROOT,cfg)
    destination=RUN/("smoke" if smoke else "evaluation")
    destination.mkdir(exist_ok=True)
    conditions=[dict(name="crest_gru_"+name,controller="probe",method="crest_gru",delay_min=a,delay_max=b)
                for name,a,b in ([("D0",0,0),("D10",10,10)] if smoke else
                                 [("D0",0,0),("D5",5,5),("D10",10,10),("D30",30,30),("R0_10",0,10)])]
    cfg["conditions"]=conditions
    save_json(destination/"config.json",cfg)
    save_json(destination/"data_manifest.json",manifest)
    # execute() runs the sealed case adapter under its containing run directory.
    code=destination/"code"
    if not code.exists():
        shutil.copytree(RUN/"code",code)
    hashes=json.loads((RUN/"code_sha256.json").read_bytes())
    save_json(destination/"code_sha256.json",hashes)
    specs=destination/"specs"
    specs.mkdir(exist_ok=True)
    (destination/"logs").mkdir(exist_ok=True)
    jobs=[]
    for seed in cfg["seeds"]:
        for condition in conditions:
            key=f"original_seed{seed}_{condition['name']}"
            spec=specs/(key+".json")
            save_json(spec,dict(config=cfg,data=str(data),output=str(destination/"cases"/key),
                                scenario="original",seed=seed,condition=condition))
            jobs.append((spec,destination/"logs"/(key+".log")))
    jobs_run(jobs,workers)
    summaries=[json.loads((Path(json.loads(spec.read_bytes())["output"])/"summary.json").read_bytes()) for spec,log in jobs]
    with (destination/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    save_json(destination/"manifest.json",dict(status="COMPLETED",cases_planned=len(jobs),cases_passed=len(jobs),
                                             model_sha256=sha(model/"weights.npz")))
    with (destination/"verification.log").open("w") as log:
        subprocess.run([sys.executable,str(ROOT/"scripts/verify_realworld.py"),"--run",str(destination)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    if not smoke:
        for seed in cfg["seeds"]:
            new=destination/"cases"/f"original_seed{seed}_crest_gru_D0"
            old=BASE/"cases"/f"original_seed{seed}_cache_D0"
            with gzip.open(new/"network.csv.gz","rb") as a,gzip.open(old/"network.csv.gz","rb") as b:
                assert a.read()==b.read()
    save_json(destination/"model_provenance.json",dict(metadata_sha256=sha(model/"model.json"),
                                                     weights_sha256=sha(model/"weights.npz")))
    print("VERIFIED",destination,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","smoke","evaluate"])
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    seal()
    if args.stage=="prepare":
        prepare(args.workers)
    else:
        evaluate(args.workers,args.stage=="smoke")
