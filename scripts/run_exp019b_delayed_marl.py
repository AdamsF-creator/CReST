"""Experiment 019B runner: Evaluate frozen 100-round MARL checkpoints under causal communication delays."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPRO_P6 = ROOT.parent / "reproduction/CoLLMLight/results/phase6"
sys.path.insert(0, str(ROOT / "src"))
from delayed_tsc.realworld import save_json, sha

RUN = ROOT / "results/experiment_019/delayed_marl_v1"

METHODS = ("Advanced-CoLight", "Efficient-CoLight", "AttendLight")
SEEDS = (11, 42, 1024)
DELAYS = (
    ("D0", 0, 0),
    ("D5", 5, 5),
    ("D10", 10, 10),
    ("D30", 30, 30),
    ("R0_10", 0, 10),
)
CITIES_SMALL = ("Jinan", "Hangzhou", "Synthetic_4x4")
CITIES_LARGE = ("NY_double", "NY_triple")
ALL_CITIES = CITIES_SMALL + CITIES_LARGE

DATASET_META = {
    "Jinan": {"name": "Jinan", "rows": 3, "cols": 4, "roadnet": "roadnet.json", "flow": "original.json"},
    "Hangzhou": {"name": "Hangzhou", "rows": 4, "cols": 4, "roadnet": "roadnet.json", "flow": "original.json"},
    "Synthetic_4x4": {"name": "Synthetic_4x4", "rows": 4, "cols": 4, "roadnet": "roadnet.json", "flow": "original.json"},
    "NY_double": {"name": "NY_double", "rows": 28, "cols": 7, "roadnet": "roadnet.json", "flow": "original.json"},
    "NY_triple": {"name": "NY_triple", "rows": 28, "cols": 7, "roadnet": "roadnet.json", "flow": "original.json"},
}


def find_checkpoint(method: str, seed: int) -> Path:
    cands = sorted(REPRO_P6.glob(f"*/{method}_seed{seed}/artifacts/models/round_99_inter_0.h5"))
    assert cands, f"Missing round_99 checkpoint for {method} seed {seed}"
    return cands[-1]


def data_dir_for(city: str) -> Path:
    if city in ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double"):
        return ROOT / "results/experiment_018/cross_city_crest_v1/data" / city
    if city == "NY_triple":
        return ROOT / "data/derived/ny_triple_f5ba78b1d8db_ae3ceef6e8f3_exact_v2"
    raise ValueError(city)


def build_jobs(stage: str, cities: tuple, smoke: bool):
    stage_dir = RUN / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for city in cities:
        city_dir = stage_dir / city
        specs_dir = city_dir / "specs"
        logs_dir = city_dir / "logs"
        specs_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        d_dir = data_dir_for(city)
        assert (d_dir / "roadnet.json").exists() and (d_dir / "original.json").exists()

        if smoke:
            combos = [
                (m, 11, dname, dmin, dmax)
                for m in METHODS
                for (dname, dmin, dmax) in (("D0", 0, 0), ("D10", 10, 10))
            ]
        else:
            combos = [
                (m, s, dname, dmin, dmax)
                for m in METHODS
                for s in SEEDS
                for (dname, dmin, dmax) in DELAYS
            ]

        for method, seed, dname, dmin, dmax in combos:
            ckpt = find_checkpoint(method, seed)
            key = f"{method}_seed{seed}_{dname}"
            spec_path = specs_dir / f"{key}.json"
            payload = dict(
                city=city,
                method=method,
                seed=seed,
                delay_name=dname,
                delay_min=dmin,
                delay_max=dmax,
                simulation_seconds=120 if smoke else 3600,
                warmup_seconds=30 if smoke else 600,
                data=str(d_dir),
                dataset_meta=DATASET_META[city],
                checkpoint=str(ckpt),
                output=str(city_dir / "cases" / key),
                check_d0_equivalence=smoke and dname == "D0",
            )
            save_json(spec_path, payload)
            jobs.append((city, spec_path))
    return stage_dir, jobs


def run_one(spec_path: Path):
    spec = json.loads(spec_path.read_bytes())
    target = Path(spec["output"])
    if (target / "summary.json").exists():
        s = json.loads((target / "summary.json").read_bytes())
        if s.get("status") == "PASSED" and s.get("vehicle_conservation_passed"):
            return s
    if target.exists():
        shutil.rmtree(target)
    log_path = spec_path.parents[1] / "logs" / f"{spec_path.stem}.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/delayed_marl_worker.py"), "--spec", str(spec_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )
    return json.loads((target / "summary.json").read_bytes())


def collect_stage(stage_dir: Path, cities: tuple, jobs: list):
    all_rows = []
    verified = 0
    failures = []
    for city in cities:
        city_rows = []
        for sp in [sp for c, sp in jobs if c == city]:
            spec = json.loads(sp.read_bytes())
            sf = Path(spec["output"]) / "summary.json"
            if sf.exists():
                s = json.loads(sf.read_bytes())
                if s.get("status") == "PASSED" and s.get("vehicle_conservation_passed") and s.get("weights_frozen_verified"):
                    verified += 1
                    city_rows.append(s)
                    all_rows.append(s)
                else:
                    failures.append(f"{city}/{sp.stem}")
            else:
                failures.append(f"{city}/{sp.stem}")
        if city_rows:
            with (stage_dir / city / "summary.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(city_rows[0]))
                w.writeheader()
                w.writerows(city_rows)
    if all_rows:
        with (stage_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
    ver = dict(
        status="VERIFIED" if not failures and verified == len(jobs) else "FAILED",
        verified_cases=verified,
        planned_cases=len(jobs),
        failures=failures,
        updated_utc=datetime.now(timezone.utc).isoformat(),
    )
    save_json(stage_dir / "verification.json", ver)
    assert ver["status"] == "VERIFIED", f"Verification failed: {ver}"
    print(f"STAGE 019B:{stage_dir.name}: {verified}/{len(jobs)} VERIFIED", flush=True)


def execute_stage(stage: str, cities: tuple, smoke: bool, workers: int):
    stage_dir, jobs = build_jobs(stage, cities, smoke)
    print(f"=== Starting 019B {stage}: {len(jobs)} cases across {cities} (workers={workers}) ===", flush=True)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_one, sp): (city, sp) for city, sp in jobs}
        done_n = 0
        for fut in as_completed(futs):
            city, sp = futs[fut]
            res = fut.result()
            done_n += 1
            save_json(stage_dir / "progress.json", dict(stage=stage, done=done_n, total=len(jobs), last=f"{city}/{sp.stem}"))
            print(
                f"[019B:{stage}] {done_n}/{len(jobs)} {city}/{sp.stem} "
                f"comp={res['completed_vehicles']} spill={res['continuous_spillback_lane_seconds']:.0f} "
                f"({time.monotonic()-t0:.0f}s)",
                flush=True,
            )
    collect_stage(stage_dir, cities, jobs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "small", "large", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    RUN.mkdir(parents=True, exist_ok=True)
    if args.stage in ("smoke", "all"):
        execute_stage("smoke", ("Jinan", "NY_double"), True, args.workers)
    if args.stage in ("small", "all"):
        execute_stage("small", CITIES_SMALL, False, args.workers)
    if args.stage in ("large", "all"):
        execute_stage("large", CITIES_LARGE, False, args.workers)


if __name__ == "__main__":
    main()
