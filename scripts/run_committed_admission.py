"""Experiment 011. Calibrate lane admission from vehicles committed to that lane."""
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
import run_ny_receiving as base
from measure_lane_admission import ROOT,OLD,PRE

RUN=ROOT/"results/experiment_011/ny_committed_admission_v1"
ENTRY=ROOT/"results/experiment_010/ny_admission_v1"
original=base.configure


def env_models():
    frozen_models=json.loads((OLD/"frozen_models.json").read_bytes())
    for key,folder in (("CREST_GRU_MODEL",PRE/"learning/current/model"),("CREST_FUTURE_MODEL",PRE/"learning/future/model"),
                       ("ENTRY_LOCAL_MODEL",OLD/"models/local"),("ENTRY_FULL_MODEL",OLD/"models/full")):
        for name,h in frozen_models[key].items():
            assert base.sha(folder/name)==h
        os.environ[key]=str(folder)
    os.environ["ENTRY_CONTEXT"]=str(RUN/"context.json")
    assert len(json.loads((RUN/"context.json").read_bytes())["blocked_rate_ratios"])==3


def configure(smoke):
    cfg=original(smoke)
    cfg["experiment"]="011_NY_committed_lane_admission"
    delays=[("D10",10,10)] if smoke else [("D0",0,0),("D5",5,5),("D10",10,10),("D30",30,30),("R0_10",0,10)]
    cfg["conditions"]=[dict(name="committed_"+d,controller="entry_calibrated",method="crest_gru",delay_min=a,delay_max=b)
                       for d,a,b in delays]
    return cfg


def seal():
    source=ENTRY/"code"
    dest=RUN/"code"
    if not dest.exists():
        shutil.copytree(source,dest,ignore=shutil.ignore_patterns("__pycache__"))
        path=dest/"scripts/run_lane_admission.py"
        path.unlink(missing_ok=True)
        shutil.copy2(Path(__file__),dest/"scripts/run_committed_admission.py")
        shutil.copy2(ROOT/"docs/experiment_011_protocol.md",dest/"protocol.md")
        hashes={p.relative_to(dest).as_posix():base.sha(p) for p in dest.rglob("*") if p.is_file()}
        base.save_json(RUN/"code_sha256.json",hashes)
    hashes=json.loads((RUN/"code_sha256.json").read_bytes())
    assert all(base.sha(dest/k)==v for k,v in hashes.items())
    manifest=dict(status="SEALED",experiment="011_NY_committed_lane_admission",
        code_sha256=base.sha(RUN/"code_sha256.json"),context_sha256=base.sha(RUN/"context.json"),
        old_models_sha256=base.sha(OLD/"frozen_models.json"),
        train_episode_csv_sha256={p.name:base.sha(p) for p in RUN.glob("committed_vehicle_audit_learn_[0-5].csv")},
        validation_episode_csv_sha256={p.name:base.sha(p) for p in RUN.glob("committed_vehicle_audit_learn_[6-7].csv")},
        original_high_trajectory_used_for_fit=False)
    target=RUN/"frozen.json"
    if target.exists():
        assert json.loads(target.read_bytes())==manifest
    else:
        base.save_json(target,manifest)
    import cityflow
    assert base.sha(Path(cityflow.__file__))==json.loads((ENTRY/"frozen.json").read_bytes())["cityflow_sha256"]


def verify(spec):
    with (spec.parents[1]/"logs"/(spec.stem+".verify.log")).open("w") as file:
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts/verify_entry_case_v2.py"),"--spec",str(spec)],
                       stdout=file,stderr=subprocess.STDOUT,check=True,timeout=3600)


if __name__=="__main__":
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (RUN/"context.json").exists():
        shutil.copy2(ENTRY/"context.json",RUN/"context.json")
    env_models()
    seal()
    base.RUN=RUN
    base.infra.RUN=RUN
    base.env_models=env_models
    base.configure=configure
    base.verify_case=verify
    for smoke in (True,False):
        dest=RUN/("smoke" if smoke else "evaluation")
        if dest.joinpath("verification.json").exists() and json.loads(dest.joinpath("verification.json").read_bytes())["status"]=="VERIFIED":
            continue
        base.run(smoke,15,3)
