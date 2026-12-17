"""Prepare cohort-departure labels and run receiving-capacity ablations."""
import argparse
import csv
import gzip
import json
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.core import Message,Outgoing
from delayed_tsc.crest import gru_features,numpy_gru_predict
from delayed_tsc.realworld import prepare_data,save_json,sha
import run_crest_b1 as infra

RUN=ROOT/"results/experiment_007/b2_jinan_v1"
LEARNING=ROOT/"results/experiment_006/b1_jinan_v1"
BASE=ROOT/"results/experiment_005/b0_jinan_pilot_v1"
infra.RUN=RUN


def rows(path):
    with gzip.open(path,"rt",newline="") as file:
        yield from csv.DictReader(file)


def prepare():
    meta=json.loads((LEARNING/"model/model.json").read_bytes())
    weights=dict(np.load(LEARNING/"model/weights.npz"))
    cfg=json.loads((BASE/"config.json").read_bytes())
    data,_=prepare_data(ROOT,cfg)
    net=json.loads((data/"roadnet.json").read_bytes())
    import math
    nodes={n["id"]:n for n in net["intersections"]}
    caps={}
    for road in net["roads"]:
        length=sum(math.hypot(b["x"]-a["x"],b["y"]-a["y"]) for a,b in zip(road["points"],road["points"][1:]))
        length-=nodes[road["startIntersection"]]["width"]+nodes[road["endIntersection"]]["width"]
        caps[road["id"]]=max(1,math.floor(length/7.5)*len(road["lanes"]))
    splits={"train":([],[],[]),"validation":([],[],[])}
    for i in range(8):
        case=LEARNING/"training_cases"/f"learn_{i}"
        matrices={}
        for row in rows(case/"counters.csv.gz"):
            matrices.setdefault(row["road"],np.zeros((3600,7),dtype=np.float32))[int(row["time_s"])]=[
                int(row["entered_cumulative"]),int(row["departed_cumulative"]),*json.loads(row["detector_queue"]),
                int(row["entrance_stopped"]),int(row["vehicles"])]
        reports={}
        for row in rows(case/"messages.csv.gz"):
            reports.setdefault(row["road"],{})[int(row["sampled_at"])]=(int(row["phase"]),int(row["phase_elapsed"]))
        active={r:{} for r in matrices}
        intervals={r:[] for r in matrices}
        for row in rows(case/"boundary_events.csv.gz"):
            road,t=row["road"],int(row["time_s"])
            for vehicle in json.loads(row["departed_ids"]):
                intervals[road].append((active[road].pop(vehicle),t))
            for vehicle in json.loads(row["entered_ids"]):
                assert vehicle not in active[road]
                active[road][vehicle]=t
        for road in matrices:
            intervals[road].extend((start,3600) for start in active[road].values())
            intervals[road]=np.asarray(intervals[road],dtype=int).reshape(-1,2)
        xs,ys,limits=splits["train" if i<6 else "validation"]
        for t in range(630,3565,70):
            for road,phases in reports.items():
                matrix=matrices[road]
                births,deaths=intervals[road].T
                present=(births<=t)&(deaths>t)
                assert int(present.sum())==int(matrix[t,6])
                targets={h:int(np.sum(present&(deaths<=t+h))) for h in (5,10,20,35)}
                for age in (0,1,3,5,10,20,30):
                    s=t-age
                    def message(k):
                        phase,elapsed=phases[k]
                        return Message(road,k,k,k,k+age,int(matrix[k,1]),phase,elapsed,tuple(matrix[k,2:5]))
                    item=Outgoing(road,caps[road],int(matrix[t,0]),int(matrix[s,0]),
                                  message(s),bool(matrix[t,5]),False,message(s-10))
                    features=gru_features(item,t,meta["service_masks"])
                    available=item.entered_now-item.message.departed
                    initial_n=available if age==0 else max(0,available-meta["compensation_scale"]*numpy_gru_predict(features,weights))
                    for h,target in targets.items():
                        xs.append(np.concatenate((features,np.full((2,1),h/35,dtype=np.float32)),axis=1))
                        ys.append(target)
                        limits.append(initial_n)
        print("cohort features",i,len(xs),flush=True)
    for name,(x,y,n) in splits.items():
        np.savez_compressed(RUN/(name+".npz"),x=np.asarray(x,dtype=np.float32),
                            y=np.asarray(y,dtype=np.float32),available=np.asarray(n,dtype=np.float32))
    save_json(RUN/"learning_data.json",dict(source_learning_manifest_sha256=sha(LEARNING/"learning_data.json"),
              current_model_sha256=sha(LEARNING/"model/weights.npz"),service_masks=meta["service_masks"],
              label="Vehicles on the road at decision t departing by t+h; future entries excluded"))


def evaluate(smoke,workers):
    os.environ["CREST_GRU_MODEL"]=str(LEARNING/"model")
    os.environ["CREST_FUTURE_MODEL"]=str(RUN/"model")
    cfg=json.loads((BASE/"config.json").read_bytes())
    if smoke:
        cfg.update(simulation_seconds=140,warmup_seconds=35,seeds=[42])
    cfg["conditions"]=[dict(name=kind+"_"+d,controller="receive_"+kind,method="crest_gru",delay_min=a,delay_max=b)
        for kind in ("unlimited","static","future")
        for d,a,b in ([("D0",0,0),("D10",10,10)] if smoke else
                     [("D0",0,0),("D5",5,5),("D10",10,10),("D30",30,30),("R0_10",0,10)])]
    data,manifest=prepare_data(ROOT,cfg)
    destination=RUN/("smoke" if smoke else "evaluation")
    destination.mkdir(exist_ok=True)
    if not (destination/"code").exists():
        shutil.copytree(RUN/"code",destination/"code")
    shutil.copy2(RUN/"code_sha256.json",destination/"code_sha256.json")
    save_json(destination/"config.json",cfg)
    save_json(destination/"data_manifest.json",manifest)
    specs=destination/"specs"
    specs.mkdir(exist_ok=True)
    (destination/"logs").mkdir(exist_ok=True)
    jobs=[]
    for seed in cfg["seeds"]:
        for condition in cfg["conditions"]:
            key=f"original_seed{seed}_{condition['name']}"
            spec=specs/(key+".json")
            save_json(spec,dict(config=cfg,data=str(data),output=str(destination/"cases"/key),
                                seed=seed,scenario="original",condition=condition))
            jobs.append((spec,destination/"logs"/(key+".log")))
    infra.jobs_run(jobs,workers)
    summaries=[json.loads((Path(json.loads(spec.read_bytes())["output"])/"summary.json").read_bytes()) for spec,log in jobs]
    with (destination/"summary.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    save_json(destination/"manifest.json",dict(status="COMPLETED",cases_planned=len(jobs),cases_passed=len(jobs)))
    with (destination/"verification.log").open("w") as log:
        subprocess.run([sys.executable,str(ROOT/"scripts/verify_realworld.py"),"--run",str(destination)],
                        stdout=log,stderr=subprocess.STDOUT,check=True)
    save_json(destination/"model_provenance.json",{variable:{name:sha(Path(os.environ[variable])/name)
               for name in ("model.json","weights.npz")} for variable in ("CREST_GRU_MODEL","CREST_FUTURE_MODEL")})
    print("VERIFIED",destination,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","smoke","evaluate"))
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    infra.seal()
    if args.stage=="prepare":
        prepare()
    else:
        evaluate(args.stage=="smoke",args.workers)
