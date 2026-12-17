"""Experiment 022A runner: Evaluate sealed 2024 top-venue MARL checkpoints (X-Light IJCAI 2024 & CoSLight KDD 2024)
under exact 1 Hz causal communication delays across all supported benchmarks & unseen NY_triple test_0..2.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from delayed_tsc.realworld import save_json, sha

RUN = ROOT / "results/experiment_022/marl_2024_v1"
E018_DATA = ROOT / "results/experiment_018/cross_city_crest_v1/data"
E014_MULTI = ROOT / "results/experiment_014/ny_road_b2_entry_v1/multidemand_inputs"
NY_TRIPLE_DATA = ROOT / "data/derived/ny_triple_f5ba78b1d8db_ae3ceef6e8f3_exact_v2"

XLIGHT_CKPTS = {
    11: "/home/seekr/traffic-reproduction/runs/phase6/20261208T073007347861Z_XLight_training/X-Light_seed11/models/round_99_inter_0.pt",
    42: "/home/seekr/traffic-reproduction/runs/phase6/20261208T073007347861Z_XLight_training/X-Light_seed42/models/round_99_inter_0.pt",
}
COSLIGHT_CKPTS = {
    11: "/home/seekr/traffic-reproduction/runs/phase6/20261208T073030780770Z_CoSLight_training/CoSLight_seed11/models/round_099.pt",
    42: "/home/seekr/traffic-reproduction/runs/phase6/20261208T073030780770Z_CoSLight_training/CoSLight_seed42/models/round_099.pt",
    1024: "/home/seekr/traffic-reproduction/runs/phase6/20261208T073030780770Z_CoSLight_training/CoSLight_seed1024/models/round_099.pt",
}

DATASET_META = {
    "Jinan": {"name": "Jinan", "rows": 3, "cols": 4, "roadnet": "roadnet.json", "flow": "original.json"},
    "Hangzhou": {"name": "Hangzhou", "rows": 4, "cols": 4, "roadnet": "roadnet.json", "flow": "original.json"},
    "Synthetic_4x4": {"name": "Synthetic_4x4", "rows": 4, "cols": 4, "roadnet": "roadnet.json", "flow": "original.json"},
    "NY_double": {"name": "NY_double", "rows": 28, "cols": 7, "roadnet": "roadnet.json", "flow": "original.json"},
    "NY_triple": {"name": "NY_triple", "rows": 28, "cols": 7, "roadnet": "roadnet.json", "flow": "original.json"},
    "test_0": {"name": "test_0", "rows": 28, "cols": 7, "roadnet": "roadnet.json", "flow": "original.json"},
    "test_1": {"name": "test_1", "rows": 28, "cols": 7, "roadnet": "roadnet.json", "flow": "original.json"},
    "test_2": {"name": "test_2", "rows": 28, "cols": 7, "roadnet": "roadnet.json", "flow": "original.json"},
}

DELAYS = (("D0", 0, 0), ("D5", 5, 5), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10))
HELDOUT_DELAYS = (("D0", 0, 0), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10))


def data_dir_for(group: str) -> Path:
    if group in ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double"):
        return E018_DATA / group
    if group == "NY_triple":
        return NY_TRIPLE_DATA
    if group in ("test_0", "test_1", "test_2"):
        return E014_MULTI / group
    raise ValueError(group)


def seal_code() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    code_dir = RUN / "code"
    hash_path = RUN / "code_sha256.json"
    if hash_path.exists():
        hashes = json.loads(hash_path.read_bytes())
        assert all(sha(code_dir / p) == h for p, h in hashes.items()), "Sealed code corrupted"
        return
    hashes = {}
    for folder in ("src", "scripts", "docs"):
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(ROOT)
            dst = code_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
            hashes[rel.as_posix()] = sha(path)
    save_json(hash_path, hashes)


def run_worker(spec_path: Path) -> dict:
    spec = json.loads(spec_path.read_bytes())
    out = Path(spec["output"])
    ver = out / "verified.json"
    sm = out / "summary.json"
    if ver.exists() and sm.exists():
        v = json.loads(ver.read_bytes())
        if v.get("status") == "VERIFIED":
            return json.loads(sm.read_bytes())

    worker = ROOT / "scripts/delayed_2024_marl_worker.py"
    # CoSLight uses traffic-torch (PyTorch 1.11 / same as trained) if needed; traffic-torch-gpu works for X-Light
    py = "/home/seekr/venvs/traffic-torch-gpu/bin/python"
    if spec["method"] == "CoSLight" and Path("/home/seekr/venvs/traffic-torch/bin/python").exists():
        py = "/home/seekr/venvs/traffic-torch/bin/python"

    proc = subprocess.run([py, "-B", "-u", str(worker), "--spec", str(spec_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed ({spec_path.name}):\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}")
    return json.loads(sm.read_bytes())


def build_jobs(stage: str) -> list:
    stage_dir = RUN / stage
    specs_dir = stage_dir / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    jobs = []

    def add_job(method: str, seed: int, ckpt: str, group: str, dname: str, dmin: int, dmax: int, secs: int, warmup: int):
        key = f"{method}_seed{seed}_{group}_{dname}"
        sp = specs_dir / f"{key}.json"
        save_json(
            sp,
            {
                "method": method,
                "seed": seed,
                "checkpoint": ckpt,
                "group": group,
                "delay": dname,
                "delay_min": dmin,
                "delay_max": dmax,
                "simulation_seconds": secs,
                "warmup_seconds": warmup,
                "data": str(data_dir_for(group)),
                "dataset_meta": DATASET_META[group],
                "output": str(stage_dir / "cases" / key),
            },
        )
        jobs.append(sp)

    if stage == "smoke":
        for dname, dmin, dmax in (("D0", 0, 0), ("D10", 10, 10)):
            add_job("X-Light", 11, XLIGHT_CKPTS[11], "Jinan", dname, dmin, dmax, 180, 60)
            add_job("X-Light", 11, XLIGHT_CKPTS[11], "NY_triple", dname, dmin, dmax, 180, 60)
            add_job("CoSLight", 11, COSLIGHT_CKPTS[11], "Hangzhou", dname, dmin, dmax, 180, 60)
    elif stage == "small":
        for s, ckpt in XLIGHT_CKPTS.items():
            for g in ("Jinan", "Hangzhou", "Synthetic_4x4"):
                for dname, dmin, dmax in DELAYS:
                    add_job("X-Light", s, ckpt, g, dname, dmin, dmax, 3600, 600)
        for s, ckpt in COSLIGHT_CKPTS.items():
            for g in ("Hangzhou", "Synthetic_4x4"):
                for dname, dmin, dmax in DELAYS:
                    add_job("CoSLight", s, ckpt, g, dname, dmin, dmax, 3600, 600)
    elif stage == "large":
        for s, ckpt in XLIGHT_CKPTS.items():
            for g in ("NY_double", "NY_triple"):
                for dname, dmin, dmax in DELAYS:
                    add_job("X-Light", s, ckpt, g, dname, dmin, dmax, 3600, 600)
    elif stage == "heldout":
        for s, ckpt in XLIGHT_CKPTS.items():
            for g in ("test_0", "test_1", "test_2"):
                for dname, dmin, dmax in HELDOUT_DELAYS:
                    add_job("X-Light", s, ckpt, g, dname, dmin, dmax, 3600, 600)
    else:
        raise ValueError(stage)
    return jobs


def execute_stage(stage: str, workers: int) -> None:
    jobs = build_jobs(stage)
    stage_dir = RUN / stage
    print(f"=== Starting 022A:{stage}: {len(jobs)} frozen evals (workers={workers}) ===", flush=True)
    t0 = time.monotonic()
    results = []
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_worker, sp): sp for sp in jobs}
        done = 0
        for fut in as_completed(futs):
            sp = futs[fut]
            done += 1
            try:
                res = fut.result()
                results.append(res)
                print(
                    f"[022A:{stage}] {done}/{len(jobs)} {res['method']}_s{res['seed']} "
                    f"{res['group']}/{res['delay']} comp={res['completed_vehicles']} "
                    f"spill={res['continuous_spillback_lane_seconds']} p95={res['all_observed_vehicle_stopped_p95_s']:.1f}s "
                    f"age={res['mean_message_age_at_decision_s']} ({time.monotonic()-t0:.0f}s)",
                    flush=True,
                )
            except Exception as exc:
                failures.append({"spec": sp.name, "error": repr(exc)})
                print(f"[022A:{stage}] FAIL {sp.name}: {exc}", flush=True)

    results.sort(key=lambda r: (r["group"], r["method"], r["delay"], r["seed"]))
    fields = [
        "group", "method", "delay", "seed", "completed_vehicles",
        "continuous_spillback_lane_seconds", "all_observed_vehicle_stopped_p95_s",
        "completed_mean_network_travel_s", "mean_message_age_at_decision_s",
        "wall_seconds", "checkpoint_sha256",
    ]
    with (stage_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    save_json(
        stage_dir / "verification.json",
        {
            "status": "VERIFIED" if not failures and len(results) == len(jobs) else "FAILED",
            "stage": stage,
            "total": len(jobs),
            "verified": len(results),
            "failures": failures,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    assert not failures, f"Stage 022A:{stage} failed with {len(failures)} errors"
    print(f"=== Completed 022A:{stage}: {len(results)}/{len(jobs)} VERIFIED ({time.monotonic()-t0:.0f}s) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "small", "large", "heldout", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seal_code()
    if args.stage == "all":
        for st in ("smoke", "small", "large", "heldout"):
            execute_stage(st, args.workers)
    else:
        execute_stage(args.stage, args.workers)


if __name__ == "__main__":
    main()
