"""Experiment 012. Replace three global ratios by shrunk exact target-lane ratios."""
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import fcntl,json,shutil,subprocess,sys
from pathlib import Path
import run_ny_receiving as base
from measure_lane_admission import ROOT,OLD,PRE

RUN=ROOT/"results/experiment_012/ny_road_lane_admission_v1"
ENTRY=ROOT/"results/experiment_009/entry_ny_v1"
E011=ROOT/"results/experiment_011/ny_committed_admission_v1"
SOURCE=ROOT/"results/experiment_010/ny_admission_v1"
original=base.configure


def env_models():
    models=json.loads((ENTRY/"frozen_models.json").read_bytes())
    for key,folder in (("CREST_GRU_MODEL",PRE/"learning/current/model"),("CREST_FUTURE_MODEL",PRE/"learning/future/model"),
                       ("ENTRY_LOCAL_MODEL",ENTRY/"models/local"),("ENTRY_FULL_MODEL",ENTRY/"models/full")):
        for name,digest in models[key].items():assert base.sha(folder/name)==digest
        os.environ[key]=str(folder)
    os.environ["ENTRY_CONTEXT"]=str(RUN/"context.json")


def configure(smoke):
    cfg=original(smoke)
    cfg["experiment"]="012_NY_road_lane_admission"
    ds=[("D10",10,10)] if smoke else [("D0",0,0),("D5",5,5),("D10",10,10),("D30",30,30),("R0_10",0,10)]
    cfg["conditions"]=[dict(name="road_lane_"+d,controller="entry_road_lane",method="crest_gru",delay_min=a,delay_max=b) for d,a,b in ds]
    return cfg


def seal():
    dest=RUN/"code"
    if not dest.exists():
        shutil.copytree(E011/"code",dest,ignore=shutil.ignore_patterns("__pycache__"))
        path=dest/"src/delayed_tsc/entry_receiving.py"
        code=path.read_text(encoding="utf8")
        code=code.replace('("entry_static", "entry_local", "entry_future", "entry_calibrated")',
                          '("entry_static", "entry_local", "entry_future", "entry_calibrated", "entry_road_lane")')
        code=code.replace('if controller == "entry_calibrated":',
                          'if controller in ("entry_calibrated", "entry_road_lane"):')
        code=code.replace('''        for item in view.outgoing:
            if not item.external_sink:
                effective[item.road] = risks[item.road] * ((1 - ratios) / .9)''',
'''        lane_rates = calibration.get("per_target_lane_ratios", {})
        for item in view.outgoing:
            if not item.external_sink:
                factors = np.asarray([
                    (1 - float(lane_rates.get(f"{item.road}_{idx}", ratios[idx]))) / .9
                    for idx in range(3)
                ], dtype=float)
                effective[item.road] = risks[item.road] * factors[None, :]''')
        assert "per_target_lane_ratios" in code and "entry_road_lane" in code
        path.write_text(code,encoding="utf8")
        shutil.copy2(ROOT/"scripts/run_road_lane_admission.py",dest/"scripts/run_road_lane_admission.py")
        shutil.copy2(ROOT/"docs/experiment_012_protocol.md",dest/"protocol.md")
        base.save_json(RUN/"code_sha256.json",{p.relative_to(dest).as_posix():base.sha(p) for p in dest.rglob("*") if p.is_file()})
    hashes=json.loads((RUN/"code_sha256.json").read_bytes())
    assert all(base.sha(dest/k)==v for k,v in hashes.items())
    import cityflow
    frozen=dict(status="SEALED",code_sha256=base.sha(RUN/"code_sha256.json"),context_sha256=base.sha(RUN/"context.json"),
        cityflow_sha256=base.sha(Path(cityflow.__file__)),experiment_011_context_sha256=base.sha(E011/"context.json"),
        train_fit_source_sha256={f"learn_{i}":base.sha(SOURCE/f"committed_vehicle_by_road_learn_{i}.csv") for i in range(6)},
        validation_source_sha256={f"learn_{i}":base.sha(SOURCE/f"committed_vehicle_by_road_learn_{i}.csv") for i in (6,7)},
        original_high_trajectory_used_for_fit=False,shrinkage_prior_vehicle_windows=500)
    if (RUN/"frozen.json").exists():assert json.loads((RUN/"frozen.json").read_bytes())==frozen
    else:base.save_json(RUN/"frozen.json",frozen)


def verify(spec):
    log=spec.parents[1]/"logs"/(spec.stem+".verify.log")
    with log.open("w") as f:
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts/verify_entry_case_v2.py"),"--spec",str(spec)],
                       stdout=f,stderr=subprocess.STDOUT,check=True,timeout=3600)


if __name__=="__main__":
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (RUN/"context.json").exists():
        ctx=json.loads((E011/"context.json").read_bytes())
        rates=json.loads((E011/"road_lane_rates.json").read_bytes())
        ctx["per_target_lane_ratios"]=rates["per_target_lane_ratios"]
        ctx["road_lane_shrinkage_prior"]=rates["pseudo_exposure_prior"]
        base.save_json(RUN/"context.json",ctx)
    env_models();seal()
    base.RUN=RUN;base.infra.RUN=RUN;base.env_models=env_models;base.configure=configure;base.verify_case=verify
    for smoke in (True,False):
        dest=RUN/("smoke" if smoke else "evaluation")
        if dest.joinpath("verification.json").exists() and json.loads(dest.joinpath("verification.json").read_bytes())["status"]=="VERIFIED":continue
        base.run(smoke,15,3)
