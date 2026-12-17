"""Experiment 010. Fork the archived 009 engine; only the risk-to-service map changes."""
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
from measure_lane_admission import ROOT, RUN, OLD, PRE

old_config = base.configure


def model_env():
    paths = dict(CREST_GRU_MODEL=PRE/"learning/current/model",CREST_FUTURE_MODEL=PRE/"learning/future/model",
                 ENTRY_LOCAL_MODEL=OLD/"models/local",ENTRY_FULL_MODEL=OLD/"models/full")
    manifest = json.loads((OLD/"frozen_models.json").read_bytes())
    for key,folder in paths.items():
        for name,h in manifest[key].items():
            assert base.sha(folder/name)==h
        os.environ[key]=str(folder)
    os.environ["ENTRY_CONTEXT"]=str(RUN/"context.json")


def seal():
    old = OLD/"code"
    hashes=json.loads((OLD/"code_sha256.json").read_bytes())
    dest=RUN/"code"
    if not dest.exists():
        for rel,h in hashes.items():
            if not (rel.startswith("src/") or rel in ("scripts/run_realworld_case.py","scripts/verify_realworld.py")):
                continue
            assert base.sha(old/rel)==h
            (dest/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(old/rel,dest/rel)
        # Only the 010 snapshot changes. The compatibility view uses the original
        # lane_rollout expression .5*(1-.9*x), including its fast path.
        path=dest/"src/delayed_tsc/entry_receiving.py"
        code=path.read_text()
        marker='assert controller in ("entry_static", "entry_local", "entry_future")'
        assert code.count(marker)==1
        code=code.replace(marker,'assert controller in ("entry_static", "entry_local", "entry_future", "entry_calibrated")')
        marker='details = {p: lane_rollout(view, links, counts, road_curves, risks, p, calibration["routing"])'
        assert code.count(marker)==1
        code=code.replace(marker,'''effective = risks.copy()
    if controller == "entry_calibrated":
        ratios = np.asarray(calibration["blocked_rate_ratios"], dtype=float)
        assert ratios.shape == (3,) and np.all((0 <= ratios) & (ratios <= 1))
        for item in view.outgoing:
            if not item.external_sink:
                effective[item.road] = risks[item.road] * ((1 - ratios) / .9)
    details = {p: lane_rollout(view, links, counts, road_curves, effective, p, calibration["routing"])''')
        path.write_text(code)
        for filename in ("run_lane_admission.py","fit_lane_admission.py","measure_lane_admission.py"):
            shutil.copy2(ROOT/"scripts"/filename,dest/"scripts"/filename)
        shutil.copy2(ROOT/"docs/experiment_010_protocol.md",dest/"protocol.md")
        frozen={p.relative_to(dest).as_posix():base.sha(p) for p in dest.rglob("*") if p.is_file()}
        base.save_json(RUN/"code_sha256.json",frozen)
    for rel,h in json.loads((RUN/"code_sha256.json").read_bytes()).items():
        assert base.sha(dest/rel)==h
    import cityflow
    manifest = dict(context_sha256=base.sha(RUN/"context.json"),code_manifest_sha256=base.sha(RUN/"code_sha256.json"),
                    cityflow_sha256=base.sha(Path(cityflow.__file__)),old_models_sha256=base.sha(OLD/"frozen_models.json"),
                    training_episodes=list(range(6)),validation_episodes=[6,7],original_high_used_for_fit=False)
    assert manifest["cityflow_sha256"]==json.loads((OLD/"environment.json").read_bytes())["simulation"]["cityflow_module_sha256"]
    target=RUN/"frozen.json"
    if target.exists():
        assert json.loads(target.read_bytes())==manifest
    else:
        base.save_json(target,manifest)


def config(smoke):
    cfg=old_config(smoke)
    cfg["experiment"]="010_NY_observed_lane_admission"
    delays=[("D10",10,10)] if smoke else [("D0",0,0),("D5",5,5),("D10",10,10),("D30",30,30),("R0_10",0,10)]
    cfg["conditions"]=[dict(name="cal_"+d,controller="entry_calibrated",method="crest_gru",delay_min=a,delay_max=b)
                       for d,a,b in delays]
    return cfg


def verify(spec):
    with (spec.parents[1]/"logs"/(spec.stem+".verify.log")).open("w") as log:
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts/verify_entry_case_v2.py"),"--spec",str(spec)],
                       check=True,stdout=log,stderr=subprocess.STDOUT,timeout=3600)


if __name__=="__main__":
    lock=(RUN/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    model_env()
    seal()
    base.RUN=RUN
    base.env_models=model_env
    base.configure=config
    base.verify_case=verify
    for smoke in (True,False):
        dest=RUN/("smoke" if smoke else "evaluation")
        check=dest/"verification.json"
        if check.exists() and json.loads(check.read_bytes())["status"]=="VERIFIED":
            continue
        base.run(smoke,15,3)
