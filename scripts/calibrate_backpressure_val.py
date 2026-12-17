"""Validation-only calibration for Experiment 017: Pure Conservation CReST (NO entry GRU).

Compares 5 age-shrunk pressure controllers (2 multiplicative, 3 signed backpressure) strictly
on val_learn_6 (0.85x) and val_learn_7 (1.15x) at D0 and D10 (20 runs total, ZERO test leakage).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import csv
import fcntl
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_ny_receiving as base
from delayed_tsc.realworld import save_json, sha

RUN = ROOT / "results/experiment_017/ny_crest_backpressure_v1"
E014 = ROOT / "results/experiment_014/ny_road_b2_entry_v1"
ENTRY = ROOT / "results/experiment_009/entry_ny_v1"
E008 = ROOT / "results/experiment_008/ny_receiving_v2"
configure_base = base.configure

CANDIDATES = (
    ("mul_age_b15", "entry_road_b2_mul_age_b15"),
    ("mul_age_b30", "entry_road_b2_mul_age_b30"),
    ("add_age_a25", "entry_road_b2_add_age_a25"),
    ("add_age_a30", "entry_road_b2_add_age_a30"),
    ("add_age_a40", "entry_road_b2_add_age_a40"),
)


def env_models():
    models = json.loads((ENTRY / "frozen_models.json").read_bytes())
    for key, folder in (
        ("CREST_GRU_MODEL", E008 / "learning/current/model"),
        ("CREST_FUTURE_MODEL", E008 / "learning/future/model"),
        ("ENTRY_LOCAL_MODEL", ENTRY / "models/local"),
        ("ENTRY_FULL_MODEL", ENTRY / "models/full"),
    ):
        for name, digest in models[key].items():
            assert sha(folder / name) == digest, f"Model hash mismatch for {key}/{name}"
        os.environ[key] = str(folder)
    os.environ["ENTRY_CONTEXT"] = str(RUN / "context.json")


def seal_code():
    dest = RUN / "code"
    if not dest.exists():
        (dest / "src/delayed_tsc").mkdir(parents=True, exist_ok=True)
        (dest / "scripts").mkdir(parents=True, exist_ok=True)
        for p in (ROOT / "src/delayed_tsc").glob("*.py"):
            shutil.copy2(p, dest / "src/delayed_tsc" / p.name)
        for name in ("run_realworld_case.py", "verify_realworld.py", "calibrate_backpressure_val.py"):
            shutil.copy2(ROOT / "scripts" / name, dest / "scripts" / name)
        save_json(
            RUN / "code_sha256.json",
            {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()},
        )
    hashes = json.loads((RUN / "code_sha256.json").read_bytes())
    assert all(sha(dest / key) == value for key, value in hashes.items())


def verify(spec):
    log = spec.parents[1] / "logs" / (spec.stem + ".verify.log")
    with log.open("w") as f:
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/verify_entry_case_v2.py"), "--spec", str(spec)],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-workers", type=int, default=3)
    args = parser.parse_args()

    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "val_worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    if not (RUN / "context.json").exists():
        ctx = json.loads((ENTRY / "context.json").read_bytes())
        ctx["road_blocked_supply_ratio"] = 0.1
        ctx["road_pressure_half_life_s"] = 15.0
        save_json(RUN / "context.json", ctx)

    env_models()
    seal_code()

    manifest = json.loads((E014 / "multidemand_inputs/manifest.json").read_bytes())
    val_demands = {k: manifest[k] for k in ("val_learn_6", "val_learn_7")}

    dest = RUN / "val_calibration"
    dest.mkdir(exist_ok=True)
    if not (dest / "code").exists():
        shutil.copytree(RUN / "code", dest / "code")
    shutil.copy2(RUN / "code_sha256.json", dest / "code_sha256.json")
    specs = dest / "specs"
    specs.mkdir(exist_ok=True)
    (dest / "logs").mkdir(exist_ok=True)

    base_cfg = configure_base(False)
    delays = [("D0", 0, 0), ("D10", 10, 10)]
    conds = [
        dict(name=f"{prefix}_{d}", controller=ctrl, method="crest_gru", delay_min=lo, delay_max=hi)
        for prefix, ctrl in CANDIDATES
        for d, lo, hi in delays
    ]
    cfg = dict(base_cfg, experiment="017_NY_crest_backpressure_val_calibration", seeds=[11], conditions=conds)
    save_json(dest / "config.json", cfg)

    jobs = []
    for dname, info in val_demands.items():
        flow_path = Path(info["flow"])
        assert sha(flow_path) == info["flow_sha256"]
        d_cfg = dict(cfg, source_flow=str(flow_path))
        for cond in conds:
            key = f"{dname}_seed11_{cond['name']}"
            spec = specs / (key + ".json")
            save_json(
                spec,
                dict(
                    config=d_cfg,
                    data=str(flow_path.parent),
                    output=str(dest / "cases" / key),
                    scenario="original",
                    demand_id=dname,
                    seed=11,
                    condition=cond,
                ),
            )
            jobs.append(spec)

    progress = dict(status="RUNNING", planned=len(jobs), simulated=0, verified=0, pid=os.getpid())
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as sims, ThreadPoolExecutor(max_workers=args.verify_workers) as vers:
        pending = {sims.submit(base.simulate_case, sp): ("simulate", sp) for sp in jobs}
        while pending:
            done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for fut in done:
                stage, sp = pending.pop(fut)
                try:
                    fut.result()
                    if stage == "simulate":
                        progress["simulated"] += 1
                        pending[vers.submit(verify, sp)] = ("verify", sp)
                    else:
                        progress["verified"] += 1
                    print(stage, progress["simulated"], progress["verified"], "/", len(jobs), sp.stem, flush=True)
                except Exception as err:
                    failures.append(dict(stage=stage, spec=str(sp), error=str(err)))
                    print("FAILED", stage, sp.stem, str(err), flush=True)
            progress["failures"] = failures
            save_json(dest / "progress.json", progress)

    summaries = []
    for sp in jobs:
        info = json.loads(sp.read_bytes())
        sfile = Path(info["output"]) / "summary.json"
        if sfile.exists():
            row = json.loads(sfile.read_bytes())
            row["demand_id"] = info["demand_id"]
            summaries.append(row)
    if summaries:
        with (dest / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0]))
            w.writeheader()
            w.writerows(summaries)
    status = "FAILED" if failures else "VERIFIED"
    save_json(dest / "verification.json", dict(status=status, verified_cases=progress["verified"], failures=failures))
    progress["status"] = status
    save_json(dest / "progress.json", progress)
    if failures:
        raise RuntimeError(f"Validation calibration failures: {dest / 'progress.json'}")
    print("VAL_CALIBRATION", status, dest, flush=True)


if __name__ == "__main__":
    main()
