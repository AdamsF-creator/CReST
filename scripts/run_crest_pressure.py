"""Experiment 016: CReST-Full (conservation pressure + future departures + road_shrink entry)."""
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

RUN = ROOT / "results/experiment_016/ny_crest_pressure_v1"
E014 = ROOT / "results/experiment_014/ny_road_b2_entry_v1"
ENTRY = ROOT / "results/experiment_009/entry_ny_v1"
E008 = ROOT / "results/experiment_008/ny_receiving_v2"
configure_base = base.configure

LOCKED_TAU = 0.20
LOCKED_HALF_LIFE_S = 15.0
LOCKED_BLOCKED_RATIO = 0.1
LOCKED_PRESSURE_BETA = 1.5  # Selected strictly on val_learn_6 + val_learn_7 (4/4 joint wins, +433.5 comp, -14279 spill)

CORE_VARIANTS = (
    ("crest_full", "entry_road_b2_press_locked"),
    ("crest_press_static", "entry_road_b2_press_static"),
    ("crest_press_nofuture", "entry_road_b2_press_nofuture"),
)

TEST_VARIANTS = CORE_VARIANTS + (
    ("crest_b05", "entry_road_b2_press_b05"),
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
    os.environ["ENTRY_CONTEXT"] = str(RUN / "context_eval.json")


def configure_smoke():
    cfg = configure_base(True)
    cfg["experiment"] = "016_NY_crest_pressure_smoke"
    cfg["conditions"] = [
        dict(name=f"{prefix}_D10", controller=ctrl, method="crest_gru", delay_min=10, delay_max=10)
        for prefix, ctrl in TEST_VARIANTS
    ]
    return cfg


def configure_formal():
    cfg = configure_base(False)
    cfg["experiment"] = "016_NY_crest_pressure"
    delays = [("D0", 0, 0), ("D5", 5, 5), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10)]
    cfg["conditions"] = [
        dict(name=f"{prefix}_{d}", controller=ctrl, method="crest_gru", delay_min=lo, delay_max=hi)
        for prefix, ctrl in CORE_VARIANTS
        for d, lo, hi in delays
    ]
    return cfg


def seal():
    # Seal a clean eval_code directory (leaving val_calibration code untouched!)
    dest = RUN / "eval_code"
    if not dest.exists():
        (dest / "src/delayed_tsc").mkdir(parents=True, exist_ok=True)
        (dest / "scripts").mkdir(parents=True, exist_ok=True)
        for p in (ROOT / "src/delayed_tsc").glob("*.py"):
            shutil.copy2(p, dest / "src/delayed_tsc" / p.name)
        for name in ("run_realworld_case.py", "verify_realworld.py", "run_crest_pressure.py"):
            shutil.copy2(ROOT / "scripts" / name, dest / "scripts" / name)
        shutil.copy2(ROOT / "docs/experiment_016_protocol.md", dest / "protocol.md")
        save_json(
            RUN / "eval_code_sha256.json",
            {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()},
        )
    hashes = json.loads((RUN / "eval_code_sha256.json").read_bytes())
    assert all(sha(dest / key) == value for key, value in hashes.items())
    import cityflow
    frozen = dict(
        status="SEALED",
        experiment="016_NY_crest_pressure",
        eval_code_sha256=sha(RUN / "eval_code_sha256.json"),
        context_eval_sha256=sha(RUN / "context_eval.json"),
        val_calibration_verification_sha256=sha(RUN / "val_calibration/verification.json"),
        entry_009_models_sha256=sha(ENTRY / "frozen_models.json"),
        source_exp014_multidemand_manifest_sha256=sha(E014 / "multidemand_inputs/manifest.json"),
        cityflow_sha256=sha(Path(cityflow.__file__)),
        road_deadzone_tau=LOCKED_TAU,
        road_shrink_half_life_s=LOCKED_HALF_LIFE_S,
        road_blocked_supply_ratio=LOCKED_BLOCKED_RATIO,
        road_pressure_beta=LOCKED_PRESSURE_BETA,
        beta_selected_strictly_on_validation_demands=True,
        parameter_tuned_on_test_or_original_runs=False,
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


def run_heldout_tests(workers, verify_workers):
    """Run strictly unseen held-out demands test_0, test_1, test_2 (48 runs)."""
    manifest = json.loads((E014 / "multidemand_inputs/manifest.json").read_bytes())
    dest = RUN / "heldout_tests"
    if dest.joinpath("verification.json").exists() and json.loads(dest.joinpath("verification.json").read_bytes())["status"] == "VERIFIED":
        print("HELDOUT_TESTS ALREADY VERIFIED", dest, flush=True)
        return
    dest.mkdir(exist_ok=True)
    if not (dest / "code").exists():
        shutil.copytree(RUN / "eval_code", dest / "code")
    shutil.copy2(RUN / "eval_code_sha256.json", dest / "code_sha256.json")
    specs = dest / "specs"
    specs.mkdir(exist_ok=True)
    (dest / "logs").mkdir(exist_ok=True)

    base_cfg = configure_base(False)
    delays = [("D0", 0, 0), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10)]
    conds = [
        dict(name=f"{prefix}_{d}", controller=ctrl, method="crest_gru", delay_min=lo, delay_max=hi)
        for prefix, ctrl in TEST_VARIANTS
        for d, lo, hi in delays
    ]
    cfg = dict(base_cfg, experiment="016_NY_crest_pressure_heldout_tests", seeds=[11], conditions=conds)
    save_json(dest / "config.json", cfg)

    jobs = []
    for dname in ("test_0", "test_1", "test_2"):
        info = manifest[dname]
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
        raise RuntimeError(f"Heldout test failures: {dest / 'progress.json'}")
    print("HELDOUT_TESTS", status, dest, flush=True)


def run_base_stage(smoke, cfg_fn, workers, verify_workers):
    """Wrap base.run using RUN/eval_code and RUN/eval_code_sha256.json."""
    dest = RUN / ("smoke" if smoke else "evaluation")
    if dest.joinpath("verification.json").exists() and json.loads(dest.joinpath("verification.json").read_bytes())["status"] == "VERIFIED":
        print("ALREADY VERIFIED", dest, flush=True)
        return
    dest.mkdir(exist_ok=True)
    if not (dest / "code").exists():
        shutil.copytree(RUN / "eval_code", dest / "code")
    shutil.copy2(RUN / "eval_code_sha256.json", dest / "code_sha256.json")
    # Temporarily point RUN/code_sha256.json? No — copy directly inside dest before base.run,
    # and patch base.run only copies RUN/code if dest/code doesn't exist, and overwrites dest/code_sha256.json from RUN/code_sha256.json!
    # So run cleanly right here without touching val_calibration's RUN/code_sha256.json!
    cfg = cfg_fn()
    data, manifest = base.prepare_data(ROOT, cfg)
    save_json(dest / "config.json", cfg)
    save_json(dest / "data_manifest.json", manifest)
    shutil.copy2(base.OLD / "data_manifest.json", dest / "original_filtering_manifest.json")
    specs = dest / "specs"
    specs.mkdir(exist_ok=True)
    (dest / "logs").mkdir(exist_ok=True)
    jobs = []
    for seed in cfg["seeds"]:
        for condition in cfg["conditions"]:
            key = f"original_seed{seed}_{condition['name']}"
            sp = specs / (key + ".json")
            save_json(sp, dict(config=cfg, data=str(data), output=str(dest / "cases" / key),
                               scenario="original", seed=seed, condition=condition))
            jobs.append(sp)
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
    summaries = [json.loads((Path(json.loads(sp.read_bytes())["output"]) / "summary.json").read_bytes())
                 for sp in jobs if (Path(json.loads(sp.read_bytes())["output"]) / "summary.json").exists()]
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
        raise RuntimeError(f"See {dest / 'progress.json'}")
    print(status, dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "heldout", "formal", "all"), default="all")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-workers", type=int, default=3)
    args = parser.parse_args()

    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "eval_worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    assert json.loads((RUN / "val_calibration/verification.json").read_bytes())["status"] == "VERIFIED"
    if not (RUN / "context_eval.json").exists():
        ctx = json.loads((ENTRY / "context.json").read_bytes())
        ctx["road_deadzone_tau"] = LOCKED_TAU
        ctx["road_shrink_half_life_s"] = LOCKED_HALF_LIFE_S
        ctx["road_blocked_supply_ratio"] = LOCKED_BLOCKED_RATIO
        ctx["road_pressure_beta"] = LOCKED_PRESSURE_BETA
        save_json(RUN / "context_eval.json", ctx)

    env_models()
    seal()

    if args.stage in ("smoke", "all"):
        run_base_stage(True, configure_smoke, min(args.workers, 4), args.verify_workers)
    if args.stage in ("heldout", "all"):
        run_heldout_tests(args.workers, args.verify_workers)
    if args.stage in ("formal", "all"):
        run_base_stage(False, configure_formal, args.workers, args.verify_workers)
