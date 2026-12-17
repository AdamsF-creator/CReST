"""Experiment009: frozen entry-risk models and same NY high-demand comparisons."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import fcntl
import json
import shutil
import subprocess
import sys
from pathlib import Path
import run_ny_receiving as base

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/experiment_009/entry_ny_v1"
PREVIOUS = ROOT / "results/experiment_008/ny_receiving_v2"
original_config = base.configure


def configure(smoke):
    cfg = original_config(smoke)
    cfg["experiment"] = "009_NY_lane_entrance"
    cfg["conditions"] = [dict(name=kind + "_" + d, controller="entry_" + kind, method="crest_gru", delay_min=a, delay_max=b)
        for kind in ("static", "local", "future") for d,a,b in
        ([("D0",0,0),("D10",10,10)] if smoke else
         [("D0",0,0),("D5",5,5),("D10",10,10),("D30",30,30),("R0_10",0,10)])]
    return cfg


def env_models():
    os.environ["CREST_GRU_MODEL"] = str(PREVIOUS / "learning/current/model")
    os.environ["CREST_FUTURE_MODEL"] = str(PREVIOUS / "learning/future/model")
    os.environ["ENTRY_LOCAL_MODEL"] = str(RUN / "models/local")
    os.environ["ENTRY_FULL_MODEL"] = str(RUN / "models/full")
    os.environ["ENTRY_CONTEXT"] = str(RUN / "context.json")


def seal_models():
    env_models()
    evidence = {variable:{name:base.sha(Path(os.environ[variable])/name) for name in ("model.json","weights.npz")}
        for variable in ("CREST_GRU_MODEL","CREST_FUTURE_MODEL","ENTRY_LOCAL_MODEL","ENTRY_FULL_MODEL")}
    evidence["ENTRY_CONTEXT"] = base.sha(Path(os.environ["ENTRY_CONTEXT"]))
    target = RUN / "frozen_models.json"
    if target.exists():
        assert json.loads(target.read_bytes()) == evidence, "Model changed after freeze"
    else:
        base.save_json(target,evidence)
    import cityflow, platform
    old = json.loads((PREVIOUS / "environment.json").read_bytes())
    assert base.sha(Path(cityflow.__file__)) == old["simulation"]["cityflow_module_sha256"]
    base.save_json(RUN / "environment.json",dict(simulation=old["simulation"],training=old["training"],
        source_environment_sha256=base.sha(PREVIOUS/"environment.json"), platform=platform.platform(),
        concurrency=dict(simulation_workers=12,verification_workers=6),
        note="Training environments unchanged; independent arrival lookup is faster, control conditions unchanged."))


def verify(spec):
    log = spec.parents[1] / "logs" / (spec.stem + ".verify.log")
    with log.open("w") as file:
        subprocess.run([sys.executable, str(ROOT / "scripts/verify_entry_case.py"), "--spec", str(spec)],
                       stdout=file, stderr=subprocess.STDOUT, check=True, timeout=1800)


def bridge():
    env_models()
    cfg = original_config(False)
    cfg["seeds"] = [11]
    cond = dict(name="bridge_D10", controller="receive_future", method="crest_gru", delay_min=10, delay_max=10)
    cfg["conditions"] = [cond]
    data, manifest = base.prepare_data(ROOT, cfg)
    dest = RUN / "bridge"
    for folder in ("specs", "logs"):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    if not (dest / "code").exists():
        shutil.copytree(RUN / "code", dest / "code")
    shutil.copy2(RUN / "code_sha256.json", dest / "code_sha256.json")
    base.save_json(dest / "config.json", cfg)
    spec = dest / "specs/bridge_D10.json"
    case = dest / "cases/bridge_D10"
    base.save_json(spec, dict(config=cfg, data=str(data), output=str(case), scenario="original", seed=11, condition=cond))
    base.simulate_case(spec)
    verify(spec)
    import gzip, hashlib
    old = PREVIOUS / "evaluation/cases/original_seed11_future_D10/network.csv.gz"
    def digest(p):
        with gzip.open(p, "rb") as file:
            return hashlib.sha256(file.read()).hexdigest()
    assert digest(old) == digest(case / "network.csv.gz")
    base.save_json(dest / "bridge_verification.json", dict(status="VERIFIED", identical_network_sha256=digest(old)))
    print("BRIDGE VERIFIED", flush=True)


def bind():
    base.RUN = RUN
    base.infra.RUN = RUN
    base.configure = configure
    base.env_models = env_models
    base.verify_case = verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("seal", "smoke", "bridge", "run"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-workers", type=int, default=6)
    args = parser.parse_args()
    bind()
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "worker.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    seal_models()
    base.infra.seal()
    if args.stage == "bridge":
        bridge()
    elif args.stage != "seal":
        if args.stage == "run":
            assert json.loads((RUN / "smoke/verification.json").read_bytes())["status"] == "VERIFIED"
            assert json.loads((RUN / "bridge/bridge_verification.json").read_bytes())["status"] == "VERIFIED"
        base.run(args.stage == "smoke", args.workers, args.verify_workers)
