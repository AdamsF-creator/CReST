"""Experiment 014: Road-level B2-anchored entry prediction, deadzone, and age shrink."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import csv
import fcntl
import json
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_ny_receiving as base
from delayed_tsc.realworld import prepare_data, save_json, sha

RUN = ROOT / "results/experiment_014/ny_road_b2_entry_v1"
ENTRY = ROOT / "results/experiment_009/entry_ny_v1"
E008 = ROOT / "results/experiment_008/ny_receiving_v2"
configure_base = base.configure

LOCKED_TAU = 0.20
LOCKED_HALF_LIFE_S = 15.0
LOCKED_BLOCKED_RATIO = 0.1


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
    cfg["experiment"] = "014_NY_road_b2_entry_smoke"
    cfg["conditions"] = [
        dict(name="road_static_D0", controller="entry_road_b2_static", method="crest_gru", delay_min=0, delay_max=0),
        dict(name="road_pred_D0", controller="entry_road_b2_pred", method="crest_gru", delay_min=0, delay_max=0),
        dict(name="road_pred_D10", controller="entry_road_b2_pred", method="crest_gru", delay_min=10, delay_max=10),
        dict(name="road_pred_D30", controller="entry_road_b2_pred", method="crest_gru", delay_min=30, delay_max=30),
        dict(name="road_shrink_D0", controller="entry_road_b2_shrink", method="crest_gru", delay_min=0, delay_max=0),
        dict(name="road_shrink_D10", controller="entry_road_b2_shrink", method="crest_gru", delay_min=10, delay_max=10),
        dict(name="road_shrink_D30", controller="entry_road_b2_shrink", method="crest_gru", delay_min=30, delay_max=30),
        dict(name="road_clear_D10", controller="entry_road_b2_clear", method="crest_gru", delay_min=10, delay_max=10),
    ]
    return cfg


def configure_formal():
    cfg = configure_base(False)
    cfg["experiment"] = "014_NY_road_b2_entry"
    delays = [("D0", 0, 0), ("D5", 5, 5), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10)]
    conds = [
        dict(name="road_static_D0", controller="entry_road_b2_static", method="crest_gru", delay_min=0, delay_max=0),
    ]
    for prefix, ctrl in (
        ("road_pred", "entry_road_b2_pred"),
        ("road_shrink", "entry_road_b2_shrink"),
        ("road_clear", "entry_road_b2_clear"),
    ):
        for d, lo, hi in delays:
            conds.append(dict(name=f"{prefix}_{d}", controller=ctrl, method="crest_gru", delay_min=lo, delay_max=hi))
    cfg["conditions"] = conds
    return cfg


def seal():
    dest = RUN / "code"
    if not dest.exists():
        (dest / "src/delayed_tsc").mkdir(parents=True, exist_ok=True)
        (dest / "scripts").mkdir(parents=True, exist_ok=True)
        for p in (ROOT / "src/delayed_tsc").glob("*.py"):
            shutil.copy2(p, dest / "src/delayed_tsc" / p.name)
        for name in ("run_realworld_case.py", "verify_realworld.py", "run_road_b2_entry.py"):
            shutil.copy2(ROOT / "scripts" / name, dest / "scripts" / name)
        shutil.copy2(ROOT / "docs/experiment_014_protocol.md", dest / "protocol.md")
        save_json(
            RUN / "code_sha256.json",
            {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()},
        )
    hashes = json.loads((RUN / "code_sha256.json").read_bytes())
    assert all(sha(dest / key) == value for key, value in hashes.items())
    import cityflow
    frozen = dict(
        status="SEALED",
        experiment="014_NY_road_b2_entry",
        code_sha256=sha(RUN / "code_sha256.json"),
        context_sha256=sha(RUN / "context.json"),
        entry_009_models_sha256=sha(ENTRY / "frozen_models.json"),
        cityflow_sha256=sha(Path(cityflow.__file__)),
        road_deadzone_tau=LOCKED_TAU,
        road_shrink_half_life_s=LOCKED_HALF_LIFE_S,
        road_blocked_supply_ratio=LOCKED_BLOCKED_RATIO,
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


def verify_static_matches_b2(smoke):
    """Bridge check: confirm road_static_D0 matches B2 on the same inputs."""
    dest = RUN / ("smoke" if smoke else "evaluation")
    seed = 42 if smoke else 11
    got = json.loads((dest / f"cases/original_seed{seed}_road_static_D0/summary.json").read_bytes())
    ref_dir = E008 / ("smoke" if smoke else "evaluation") / f"cases/original_seed{seed}_future_D0"
    if ref_dir.exists():
        ref = json.loads((ref_dir / "summary.json").read_bytes())
        for key in (
            "completed_vehicles",
            "continuous_spillback_lane_seconds",
            "all_observed_vehicle_stopped_p95_s",
            "mean_road_stopped_after_warmup",
            "entry_buffer_at_end",
        ):
            assert got[key] == ref[key], f"Static bridge mismatch on {key}: got={got[key]} vs B2={ref[key]}"
        print(f"STATIC_B2_BRIDGE_VERIFIED (smoke={smoke}, seed={seed}): completed={got['completed_vehicles']}, spillback={got['continuous_spillback_lane_seconds']}", flush=True)


def prepare_multidemand_files():
    """Reuse archived validation demands (learn_6, learn_7) + 3 fresh unseen test demands (test_0..2)."""
    folder = RUN / "multidemand_inputs"
    folder.mkdir(parents=True, exist_ok=True)
    base_cfg = configure_base(False)
    roadnet = Path(base_cfg["source_roadnet"])
    source_flow = json.loads(Path(base_cfg["source_flow"]).read_bytes())
    demands = {}
    for idx in (6, 7):
        src = E008 / f"training_demands/learn_{idx}/original.json"
        if src.exists():
            demands[f"val_learn_{idx}"] = src
    for idx in range(3):
        name = f"test_{idx}"
        out = folder / name / "original.json"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            rng = random.Random(2026121400 + idx)
            sampled = []
            for _ in range(len(source_flow)):
                item = json.loads(json.dumps(rng.choice(source_flow)))
                t0 = int(item["startTime"])
                t_new = max(0, min(3599, t0 + rng.randint(-120, 120)))
                item["startTime"] = t_new
                item["endTime"] = t_new
                sampled.append(item)
            sampled.sort(key=lambda x: (x["startTime"], tuple(x["route"])))
            out.write_text(json.dumps(sampled), encoding="utf-8")
            shutil.copy2(roadnet, out.parent / "roadnet.json")
        demands[name] = out
    save_json(
        folder / "manifest.json",
        {k: dict(flow=str(v), flow_sha256=sha(v), roadnet_sha256=sha(roadnet)) for k, v in demands.items()},
    )
    return demands


def run_multidemand(workers, verify_workers):
    demands = prepare_multidemand_files()
    dest = RUN / "multidemand"
    dest.mkdir(exist_ok=True)
    if not (dest / "code").exists():
        shutil.copytree(RUN / "code", dest / "code")
    shutil.copy2(RUN / "code_sha256.json", dest / "code_sha256.json")
    specs = dest / "specs"
    specs.mkdir(exist_ok=True)
    (dest / "logs").mkdir(exist_ok=True)
    base_cfg = configure_base(False)
    delays = [("D0", 0, 0), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10)]
    ctrls = [
        ("road_static", "entry_road_b2_static"),
        ("road_shrink", "entry_road_b2_shrink"),
        ("road_pred", "entry_road_b2_pred"),
    ]
    conds = []
    for prefix, ctrl in ctrls:
        if prefix == "road_static":
            conds.append(dict(name="road_static_D0", controller=ctrl, method="crest_gru", delay_min=0, delay_max=0))
        else:
            for d, lo, hi in delays:
                conds.append(dict(name=f"{prefix}_{d}", controller=ctrl, method="crest_gru", delay_min=lo, delay_max=hi))
    cfg = dict(base_cfg, experiment="014_NY_road_b2_entry_multidemand", seeds=[11], conditions=conds)
    save_json(dest / "config.json", cfg)
    jobs = []
    for dname, flow_path in demands.items():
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
    parser.add_argument("--stage", choices=("smoke", "formal", "multidemand", "all"), default="smoke")
    parser.add_argument("--workers", type=int, default=8)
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
            base.run(True, min(args.workers, 8), args.verify_workers)
        verify_static_matches_b2(True)

    if args.stage in ("formal", "all"):
        base.configure = lambda _s: configure_formal()
        dest = RUN / "evaluation"
        if not (dest.joinpath("verification.json").exists() and json.loads(dest.joinpath("verification.json").read_bytes())["status"] == "VERIFIED"):
            base.run(False, args.workers, args.verify_workers)
        verify_static_matches_b2(False)

    if args.stage in ("multidemand", "all"):
        run_multidemand(args.workers, args.verify_workers)
