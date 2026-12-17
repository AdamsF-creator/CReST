"""Run a sealed, resumable CReST-B0 pilot on the unchanged Jinan demand."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from delayed_tsc.realworld import prepare_data, save_json, sha


def execute(job):
    spec, log = job
    saved = json.loads(spec.read_bytes())
    target = Path(saved["output"])
    if (target/"summary.json").exists():
        return json.loads((target/"summary.json").read_bytes())
    if target.exists():
        raise RuntimeError(f"Incomplete case retained for inspection: {target}")
    with log.open("w") as out:
        subprocess.run([sys.executable,str(spec.parents[1]/"code/scripts/run_realworld_case.py"),
                        "--spec",str(spec)],stdout=out,stderr=subprocess.STDOUT,check=True,timeout=300)
    return json.loads((target/"summary.json").read_bytes())


def main():
    import cityflow
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    mode="smoke" if args.smoke else "pilot"
    run=ROOT/f"results/experiment_005/b0_jinan_{mode}_v1"
    run.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/"configs/jinan_v2.json").read_bytes())
    cfg.update(experiment="005_CReST_B0",seeds=[42] if args.smoke else [11,42,1024])
    if args.smoke:
        cfg.update(simulation_seconds=140,warmup_seconds=35)
    conditions=[]
    delays=[("D0",0,0),("D10",10,10)] if args.smoke else [("D0",0,0),("D5",5,5),("D10",10,10),("D30",30,30),("R0_10",0,10)]
    for method in ("cache","ledger","crest_linear"):
        for name,minimum,maximum in delays:
            conditions.append(dict(name=method+"_"+name,controller="probe",method=method,delay_min=minimum,delay_max=maximum))
    cfg["conditions"]=conditions
    data,manifest=prepare_data(ROOT,cfg)
    expected=ROOT.parent/"reproduction/CoLLMLight/environments/phase3-tf28/setup.json"
    assert sha(cityflow.__file__)==json.loads(expected.read_bytes())["core_versions"]["cityflow_module_sha256"]
    if (run/"config.json").exists():
        assert json.loads((run/"config.json").read_bytes())==cfg
        saved=json.loads((run/"code_sha256.json").read_bytes())
        assert all(sha(run/"code"/p)==value for p,value in saved.items())
        assert all(sha(ROOT/p)==value for p,value in saved.items()),"Code changed since sealing; start a new version"
    else:
        save_json(run/"config.json",cfg)
        save_json(run/"data_manifest.json",manifest)
        tracked=[p for folder in ("src","scripts","tests","configs","docs") for p in (ROOT/folder).rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts]+[ROOT/"README.md"]
        hashes={}
        for path in tracked:
            relative=path.relative_to(ROOT)
            dest=run/"code"/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dest)
            hashes[relative.as_posix()]=sha(path)
        save_json(run/"code_sha256.json",hashes)
    save_json(run/"environment.json",dict(python=sys.executable,cityflow=cityflow.__file__,cityflow_sha256=sha(cityflow.__file__)))
    with (run/"tests.log").open("w") as log:
        subprocess.run([sys.executable,"-m","unittest","discover","-s",str(run/"code/tests"),"-v"],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    jobs=[]
    for seed in cfg["seeds"]:
        for condition in conditions:
            key=f"original_seed{seed}_{condition['name']}"
            spec=run/"specs"/(key+".json")
            spec.parent.mkdir(exist_ok=True)
            (run/"logs").mkdir(exist_ok=True)
            save_json(spec,dict(config=cfg,data=str(data),output=str(run/"cases"/key),
                                scenario="original",seed=seed,condition=condition))
            jobs.append((spec,run/"logs"/(key+".log")))
    save_json(run/"manifest.json",dict(status="RUNNING",cases_planned=len(jobs),cases_passed=0))
    summaries=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,job) for job in jobs]
        for future in as_completed(futures):
            result=future.result()
            summaries.append(result)
            save_json(run/"progress.json",dict(status="RUNNING",completed=len(summaries),planned=len(jobs)))
            print(f"{len(summaries)}/{len(jobs)} seed{result['seed']} {result['name']} finished={result['completed_vehicles']}",flush=True)
    summaries.sort(key=lambda r:(r["seed"],r["name"]))
    with (run/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    by_key={(r["seed"],r["method"],r["name"].rsplit("_",1)[-1]):r for r in summaries}
    checks=[]
    import gzip
    for seed in cfg["seeds"]:
        paths=[run/"cases"/f"original_seed{seed}_{m}_D0" for m in ("cache","ledger","crest_linear")]
        networks=[]
        actions=[]
        for path in paths:
            with gzip.open(path/"network.csv.gz","rb") as f:
                networks.append(hashlib.sha256(f.read()).hexdigest())
            with gzip.open(path/"decisions.csv.gz","rt") as f:
                actions.append([(r["time_s"],r["intersection"],r["action"]) for r in csv.DictReader(f)])
        assert len(set(networks))==1 and actions[0]==actions[1]==actions[2]
        assert all(by_key[seed,m,"D0"]["mean_absolute_road_count_error"]==0 for m in ("cache","ledger","crest_linear"))
        checks.append(dict(seed=seed,identical_network_and_actions=True,zero_occupancy_error=True))
    save_json(run/"zero_delay_checks.json",checks)
    save_json(run/"manifest.json",dict(status="COMPLETED",cases_planned=len(jobs),cases_passed=len(summaries),zero_delay_checks_passed=True))
    with (run/"verification.log").open("w") as log:
        subprocess.run([sys.executable,str(ROOT/"scripts/verify_realworld.py"),"--run",str(run)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    save_json(run/"progress.json",dict(status="VERIFIED",completed=len(jobs),planned=len(jobs)))
    print("VERIFIED "+str(run),flush=True)


if __name__=="__main__":
    main()
