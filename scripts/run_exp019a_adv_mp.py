"""Experiment 019A: Delayed Efficient-MaxPressure and Advanced-MaxPressure across all 5 benchmarks."""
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
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from delayed_tsc.realworld import save_json, sha

RUN = ROOT / "results/experiment_019/adv_mp_v1"
JINAN_BASE_CFG = ROOT / "results/experiment_002/20261209T112908139730Z_pilot_9154b3/config.json"

ALL_CITIES = ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double", "NY_triple")
DET_DELAYS = (("D0", 0, 0), ("D5", 5, 5), ("D10", 10, 10), ("D30", 30, 30))
STOCH_SEEDS = (11, 42, 1024)


def seal_code():
    RUN.mkdir(parents=True, exist_ok=True)
    code_dir = RUN / "code"
    hash_path = RUN / "code_sha256.json"
    if hash_path.exists():
        hashes = json.loads(hash_path.read_bytes())
        assert all(sha(code_dir / p) == h for p, h in hashes.items()), "Sealed snapshot corrupted"
        return
    hashes = {}
    for folder in ("src", "scripts", "tests", "docs", "configs"):
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(ROOT)
            dst = code_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
            hashes[rel.as_posix()] = sha(path)
    save_json(hash_path, hashes)


def prepare_city_data(city: str):
    data_dir = RUN / "data" / city
    data_dir.mkdir(parents=True, exist_ok=True)
    net_dst = data_dir / "roadnet.json"
    flow_dst = data_dir / "original.json"

    if city in ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double"):
        src_dir = ROOT / "results/experiment_018/cross_city_crest_v1/data" / city
        src_net, src_flow = src_dir / "roadnet.json", src_dir / "original.json"
        expected_map = {"Jinan": (12, 4365), "Hangzhou": (16, 2983), "Synthetic_4x4": (16, 7995), "NY_double": (196, 10661)}
        expected_n, expected_flows = expected_map[city]
    elif city == "NY_triple":
        src_dir = ROOT / "data/derived/ny_triple_f5ba78b1d8db_ae3ceef6e8f3_exact_v2"
        src_net, src_flow = src_dir / "roadnet.json", src_dir / "original.json"
        expected_n, expected_flows = 196, 15841
    else:
        raise ValueError(city)

    if not net_dst.exists():
        shutil.copy2(src_net, net_dst)
    if not flow_dst.exists():
        shutil.copy2(src_flow, flow_dst)
    assert sha(net_dst) == sha(src_net)
    assert sha(flow_dst) == sha(src_flow)
    flows = json.loads(flow_dst.read_bytes())
    assert len(flows) == expected_flows, (city, len(flows), expected_flows)
    return data_dir, expected_n


def base_config(city: str, intersections: int, smoke: bool):
    cfg = json.loads(JINAN_BASE_CFG.read_bytes())
    cfg.update(
        experiment="019a_adv_mp",
        dataset=city,
        expected_intersections=intersections,
        case_timeout_seconds=3600,
    )
    if smoke:
        cfg.update(simulation_seconds=140, warmup_seconds=35)
    return cfg


def build_jobs(stage: str, cities: tuple, smoke: bool):
    stage_dir = RUN / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for city in cities:
        data_dir, n_int = prepare_city_data(city)
        cfg = base_config(city, n_int, smoke)
        city_dir = stage_dir / city
        specs_dir = city_dir / "specs"
        logs_dir = city_dir / "logs"
        specs_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        conds = []
        variants = (("efficient_mp", "efficient_mp"), ("advanced_mp", "advanced_mp"))
        if smoke:
            for pref, ctrl in variants:
                conds.append((11, dict(name=f"{pref}_D10", controller=ctrl, method="cache", delay_min=10, delay_max=10)))
        else:
            for pref, ctrl in variants:
                for dname, dmin, dmax in DET_DELAYS:
                    conds.append((11, dict(name=f"{pref}_{dname}", controller=ctrl, method="cache", delay_min=dmin, delay_max=dmax)))
                for s in STOCH_SEEDS:
                    conds.append((s, dict(name=f"{pref}_R0_10", controller=ctrl, method="cache", delay_min=0, delay_max=10)))

        cfg["conditions"] = [c for _, c in conds]
        save_json(city_dir / "config.json", cfg)
        for seed, cond in conds:
            key = f"original_seed{seed}_{cond['name']}"
            spec_path = specs_dir / f"{key}.json"
            payload = dict(
                config=cfg,
                data=str(data_dir),
                output=str(city_dir / "cases" / key),
                scenario="original",
                seed=seed,
                condition=cond,
                city=city,
            )
            save_json(spec_path, payload)
            jobs.append((city, spec_path))
    return stage_dir, jobs


def run_case(spec_path: Path):
    spec = json.loads(spec_path.read_bytes())
    target = Path(spec["output"])
    if (target / "summary.json").exists():
        return
    if target.exists():
        shutil.rmtree(target)
    log_path = spec_path.parents[1] / "logs" / f"{spec_path.stem}.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-B", str(RUN / "code/scripts/run_realworld_case.py"), "--spec", str(spec_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )


def verify_case(spec_path: Path):
    log_path = spec_path.parents[1] / "logs" / f"{spec_path.stem}.verify.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-B", str(RUN / "code/scripts/verify_exp019a.py"), "--spec", str(spec_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )


def collect_outputs(stage_dir: Path, cities: tuple, jobs: list):
    all_rows = []
    verified = 0
    failures = []
    for city in cities:
        city_rows = []
        for sp in [sp for c, sp in jobs if c == city]:
            spec = json.loads(sp.read_bytes())
            case = Path(spec["output"])
            s = json.loads((case / "summary.json").read_bytes())
            s["city"] = city
            city_rows.append(s)
            all_rows.append(s)
            vf = case / "independent_verification.json"
            if vf.exists() and json.loads(vf.read_bytes()).get("result", {}).get("status") == "VERIFIED":
                verified += 1
            else:
                failures.append(f"{city}/{case.name}")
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
    print(f"STAGE {stage_dir.name}: {verified}/{len(jobs)} VERIFIED", flush=True)


def execute_stage(stage: str, cities: tuple, smoke: bool, workers: int, verify_workers: int):
    stage_dir, jobs = build_jobs(stage, cities, smoke)
    print(f"=== Starting 019A {stage}: {len(jobs)} cases across {cities} (workers={workers}) ===", flush=True)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as sim_pool, ThreadPoolExecutor(max_workers=verify_workers) as ver_pool:
        sim_futs = {sim_pool.submit(run_case, sp): (city, sp) for city, sp in jobs}
        ver_futs = {}
        sim_done = ver_done = 0
        while sim_futs or ver_futs:
            done, _ = wait(list(sim_futs) + list(ver_futs), return_when=FIRST_COMPLETED)
            for fut in done:
                if fut in sim_futs:
                    city, sp = sim_futs.pop(fut)
                    fut.result()
                    sim_done += 1
                    print(f"[019A:{stage}] SIM {sim_done}/{len(jobs)} {city}/{sp.stem} ({time.monotonic()-t0:.0f}s)", flush=True)
                    ver_futs[ver_pool.submit(verify_case, sp)] = (city, sp)
                else:
                    city, sp = ver_futs.pop(fut)
                    fut.result()
                    ver_done += 1
                    save_json(stage_dir / "progress.json", dict(stage=stage, sim_done=sim_done, ver_done=ver_done, total=len(jobs), last=f"{city}/{sp.stem}"))
                    print(f"[019A:{stage}] VER {ver_done}/{len(jobs)} {city}/{sp.stem} ({time.monotonic()-t0:.0f}s)", flush=True)
    collect_outputs(stage_dir, cities, jobs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "formal", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-workers", type=int, default=2)
    args = parser.parse_args()

    seal_code()
    if args.stage in ("smoke", "all"):
        execute_stage("smoke", ALL_CITIES, True, args.workers, args.verify_workers)
    if args.stage in ("formal", "all"):
        execute_stage("formal", ALL_CITIES, False, args.workers, args.verify_workers)


if __name__ == "__main__":
    main()
