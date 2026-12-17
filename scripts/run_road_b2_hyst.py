"""Experiment 015: Double-sided hysteresis confidence gate on road-level B2 CReST."""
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

RUN = ROOT / "results/experiment_015/ny_road_b2_hyst_v1"
E014 = ROOT / "results/experiment_014/ny_road_b2_entry_v1"
ENTRY = ROOT / "results/experiment_009/entry_ny_v1"
E008 = ROOT / "results/experiment_008/ny_receiving_v2"
configure_base = base.configure

LOCKED_TAU = 0.20
LOCKED_HALF_LIFE_S = 15.0
LOCKED_BLOCKED_RATIO = 0.1
LOCKED_PMAX_50 = 0.50
LOCKED_PMAX_30 = 0.30

VARIANTS = (
    ("hyst50", "entry_road_b2_hyst50"),
    ("hyst30", "entry_road_b2_hyst30"),
    ("hyst30_clear", "entry_road_b2_hyst30_clear"),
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


def configure_smoke():
    cfg = configure_base(True)
    cfg["experiment"] = "015_NY_road_b2_hyst_smoke"
    cfg["conditions"] = [
        dict(name=f"{prefix}_{d}", controller=ctrl, method="crest_gru", delay_min=lo, delay_max=hi)
        for prefix, ctrl in VARIANTS
        for d, lo, hi in (("D0", 0, 0), ("D10", 10, 10))
    ]
    return cfg


def configure_formal():
    cfg = configure_base(False)
    cfg["experiment"] = "015_NY_road_b2_hyst"
    delays = [("D0", 0, 0), ("D5", 5, 5), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10)]
    cfg["conditions"] = [
        dict(name=f"{prefix}_{d}", controller=ctrl, method="crest_gru", delay_min=lo, delay_max=hi)
        for prefix, ctrl in VARIANTS
        for d, lo, hi in delays
    ]
    return cfg


def seal():
    dest = RUN / "code"
    if not dest.exists():
        (dest / "src/delayed_tsc").mkdir(parents=True, exist_ok=True)
        (dest / "scripts").mkdir(parents=True, exist_ok=True)
        for p in (ROOT / "src/delayed_tsc").glob("*.py"):
            shutil.copy2(p, dest / "src/delayed_tsc" / p.name)
        for name in ("run_realworld_case.py", "verify_realworld.py", "run_road_b2_hyst.py"):
            shutil.copy2(ROOT / "scripts" / name, dest / "scripts" / name)
        shutil.copy2(ROOT / "docs/experiment_015_protocol.md", dest / "protocol.md")
        save_json(
            RUN / "code_sha256.json",
            {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()},
        )
    hashes = json.loads((RUN / "code_sha256.json").read_bytes())
    assert all(sha(dest / key) == value for key, value in hashes.items())
    import cityflow
    frozen = dict(
        status="SEALED",
        experiment="015_NY_road_b2_hyst",
        code_sha256=sha(RUN / "code_sha256.json"),
        context_sha256=sha(RUN / "context.json"),
        entry_009_models_sha256=sha(ENTRY / "frozen_models.json"),
        source_exp014_multidemand_manifest_sha256=sha(E014 / "multidemand_inputs/manifest.json"),
        cityflow_sha256=sha(Path(cityflow.__file__)),
        road_deadzone_tau=LOCKED_TAU,
        road_shrink_half_life_s=LOCKED_HALF_LIFE_S,
        road_blocked_supply_ratio=LOCKED_BLOCKED_RATIO,
        road_clear_pmax_50=LOCKED_PMAX_50,
        road_clear_pmax_30=LOCKED_PMAX_30,
        parameter_tuned_on_formal_runs=False,
    )
    target = RUN / "frozen.json"
    if target.exists():
        assert json.loads(target.read_bytes()) == frozen
    else:
        save_json(target, frozen)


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


def run_multidemand(workers, verify_workers):
    manifest = json.loads((E014 / "multidemand_inputs/manifest.json").read_bytes())
    dest = RUN / "multidemand"
    if dest.joinpath("verification.json").exists() and json.loads(dest.joinpath("verification.json").read_bytes())["status"] == "VERIFIED":
        print("MULTIDEMAND ALREADY VERIFIED", dest, flush=True)
        return
    dest.mkdir(exist_ok=True)
    if not (dest / "code").exists():
        shutil.copytree(RUN / "code", dest / "code")
    shutil.copy2(RUN / "code_sha256.json", dest / "code_sha256.json")
    specs = dest / "specs"
    specs.mkdir(exist_ok=True)
    (dest / "logs").mkdir(exist_ok=True)

    base_cfg = configure_base(False)
    delays = [("D0", 0, 0), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10)]
    conds = [
        dict(name=f"{prefix}_{d}", controller=ctrl, method="crest_gru", delay_min=lo, delay_max=hi)
        for prefix, ctrl in VARIANTS
        for d, lo, hi in delays
    ]
    cfg = dict(base_cfg, experiment="015_NY_road_b2_hyst_multidemand", seeds=[11], conditions=conds)
    save_json(dest / "config.json", cfg)

    jobs = []
    for dname, info in manifest.items():
        flow_path = Path(info["flow"])
        assert sha(flow_path) == info["flow_sha256"], f"Demand hash mismatch: {dname}"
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
    with ThreadPoolExecutor(max_workers=workers) as sims, ThreadPoolExecutor(max_workers=verify_workers) as vers:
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
        raise RuntimeError(f"Multidemand failures: {dest / 'progress.json'}")
    print("MULTIDEMAND", status, dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "multidemand", "formal", "all"), default="smoke")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-workers", type=int, default=3)
    args = parser.parse_args()

    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    if not (RUN / "context.json").exists():
        ctx = json.loads((ENTRY / "context.json").read_bytes())
        ctx["road_deadzone_tau"] = LOCKED_TAU
        ctx["road_shrink_half_life_s"] = LOCKED_HALF_LIFE_S
        ctx["road_blocked_supply_ratio"] = LOCKED_BLOCKED_RATIO
        ctx["road_clear_pmax_50"] = LOCKED_PMAX_50
        ctx["road_clear_pmax_30"] = LOCKED_PMAX_30
        save_json(RUN / "context.json", ctx)

    env_models()
    seal()
    base.RUN = RUN
    base.infra.RUN = RUN
    base.env_models = env_models
    base.verify_case = verify

    if args.stage in ("smoke", "all"):
        base.configure = lambda _s: configure_smoke()
        dest = RUN / "smoke"
        if not (dest.joinpath("verification.json").exists() and json.loads(dest.joinpath("verification.json").read_bytes())["status"] == "VERIFIED"):
            base.run(True, min(args.workers, 6), args.verify_workers)

    # Run Stage C (multidemand) BEFORE Stage B so cross-demand robustness is verified first!
    if args.stage in ("multidemand", "all"):
        run_multidemand(args.workers, args.verify_workers)

    if args.stage in ("formal", "all"):
        base.configure = lambda _s: configure_formal()
        dest = RUN / "evaluation"
        if not (dest.joinpath("verification.json").exists() and json.loads(dest.joinpath("verification.json").read_bytes())["status"] == "VERIFIED"):
            base.run(False, args.workers, args.verify_workers)
