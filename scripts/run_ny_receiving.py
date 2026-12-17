"""Frozen-model receiving-control comparison on the archived NY high demand."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import csv
import fcntl
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.realworld import prepare_data,save_json,sha
import run_crest_b1 as infra

RUN=ROOT/"results/experiment_008/ny_receiving_v2"
OLD=ROOT/"results/experiment_003/cross_city_v1/NY_triple"
infra.RUN=RUN


def configure(smoke):
    cfg=json.loads((OLD/"config.json").read_bytes())
    manifest=json.loads((OLD/"data_manifest.json").read_bytes())
    cfg.update(experiment="008_NY_high_receiving",
        source_roadnet=str(OLD/"data/roadnet.json"),source_flow=str(OLD/"data/original.json"))
    assert sha(Path(cfg["source_roadnet"]))==manifest["roadnet_sha256"]
    assert sha(Path(cfg["source_flow"]))==manifest["derived_flow_sha256"]
    if smoke:
        cfg.update(simulation_seconds=140,warmup_seconds=35,seeds=[42])
    cfg["conditions"]=[dict(name=kind+"_"+d,controller="receive_"+kind,method="crest_gru",delay_min=a,delay_max=b)
        for kind in ("unlimited","static","future") for d,a,b in
        ([("D0",0,0),("D10",10,10)] if smoke else
         [("D0",0,0),("D5",5,5),("D10",10,10),("D30",30,30),("R0_10",0,10)])]
    return cfg


def prepare_models():
    cfg=configure(False)
    data,manifest=prepare_data(ROOT,cfg)
    net=json.loads((data/"roadnet.json").read_bytes())
    masks=infra.masks_for(net)
    save_json(RUN/"service_masks.json",masks)
    save_json(RUN/"learning_base.json",cfg)
    save_json(RUN/"data_manifest.json",manifest)
    return data


def env_models():
    os.environ["CREST_GRU_MODEL"]=str(RUN/"learning/current/model")
    os.environ["CREST_FUTURE_MODEL"]=str(RUN/"learning/future/model")


def simulate_case(spec):
    saved=json.loads(spec.read_bytes())
    target=Path(saved["output"])
    if (target/"summary.json").exists():
        return
    if target.exists():
        raise RuntimeError(f"Incomplete output retained for inspection: {target}")
    log=spec.parents[1]/"logs"/(spec.stem+".log")
    with log.open("w") as file:
        subprocess.run([sys.executable,str(spec.parents[1]/"code/scripts/run_realworld_case.py"),"--spec",str(spec)],
            stdout=file,stderr=subprocess.STDOUT,check=True,timeout=1800)


def verify_case(spec):
    log=spec.parents[1]/"logs"/(spec.stem+".verify.log")
    with log.open("w") as file:
        subprocess.run([sys.executable,str(ROOT/"scripts/verify_ny_receiving_case.py"),"--spec",str(spec)],
            stdout=file,stderr=subprocess.STDOUT,check=True,timeout=1800)


def run(smoke,workers,verify_workers):
    env_models()
    cfg=configure(smoke)
    data,manifest=prepare_data(ROOT,cfg)
    destination=RUN/("smoke" if smoke else "evaluation")
    destination.mkdir(exist_ok=True)
    if not (destination/"code").exists():
        shutil.copytree(RUN/"code",destination/"code")
    shutil.copy2(RUN/"code_sha256.json",destination/"code_sha256.json")
    save_json(destination/"config.json",cfg)
    save_json(destination/"data_manifest.json",manifest)
    shutil.copy2(OLD/"data_manifest.json",destination/"original_filtering_manifest.json")
    specs=destination/"specs"
    specs.mkdir(exist_ok=True)
    (destination/"logs").mkdir(exist_ok=True)
    jobs=[]
    for seed in cfg["seeds"]:
        for condition in cfg["conditions"]:
            key=f"original_seed{seed}_{condition['name']}"
            spec=specs/(key+".json")
            save_json(spec,dict(config=cfg,data=str(data),output=str(destination/"cases"/key),
                                scenario="original",seed=seed,condition=condition))
            jobs.append(spec)
    progress=dict(status="RUNNING",planned=len(jobs),simulated=0,verified=0,pid=os.getpid())
    save_json(destination/"manifest.json",dict(status="RUNNING",cases_planned=len(jobs),cases_passed=0))
    failures=[]
    with ThreadPoolExecutor(max_workers=workers) as simulators,ThreadPoolExecutor(max_workers=verify_workers) as verifiers:
        pending={simulators.submit(simulate_case,spec):("simulate",spec) for spec in jobs}
        while pending:
            completed,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in completed:
                stage,spec=pending.pop(future)
                try:
                    future.result()
                    if stage=="simulate":
                        progress["simulated"]+=1
                        pending[verifiers.submit(verify_case,spec)]=("verify",spec)
                    else:
                        progress["verified"]+=1
                    print(stage,progress["simulated"],progress["verified"],"/",len(jobs),spec.stem,flush=True)
                except Exception as error:
                    failures.append(dict(stage=stage,spec=str(spec),error=str(error)))
                    print("FAILED",stage,spec.stem,str(error),flush=True)
            progress["failures"]=failures
            save_json(destination/"progress.json",progress)
    summaries=[json.loads((Path(json.loads(spec.read_bytes())["output"])/"summary.json").read_bytes()) for spec in jobs
               if (Path(json.loads(spec.read_bytes())["output"])/"summary.json").exists()]
    if summaries:
        with (destination/"summary.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=summaries[0])
            writer.writeheader()
            writer.writerows(summaries)
    status="FAILED" if failures else "VERIFIED"
    save_json(destination/"manifest.json",dict(status="INCOMPLETE" if failures else "COMPLETED",
        cases_planned=len(jobs),cases_passed=len(summaries),failures=failures))
    save_json(destination/"verification.json",dict(status=status,verified_cases=progress["verified"],failures=failures))
    save_json(destination/"model_provenance.json",{v:{name:sha(Path(os.environ[v])/name) for name in ("model.json","weights.npz")}
              for v in ("CREST_GRU_MODEL","CREST_FUTURE_MODEL")})
    progress["status"]=status
    save_json(destination/"progress.json",progress)
    if failures:
        raise RuntimeError(f"See {destination/'progress.json'}")
    print(status,destination,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","smoke","run"))
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--verify-workers",type=int,default=3)
    args=parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/"worker.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    infra.seal()
    if args.stage=="prepare":
        print("DATA",prepare_models(),flush=True)
    else:
        run(args.stage=="smoke",args.workers,args.verify_workers)
