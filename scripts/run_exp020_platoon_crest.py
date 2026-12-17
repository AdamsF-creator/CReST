"""Experiment 020: Platoon-Aware Pure Conservation CReST v2 & CReST-Plugged Advanced-MP."""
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
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from delayed_tsc.realworld import save_json, sha

RUN = ROOT / "results/experiment_020/platoon_crest_v2"
JINAN_BASE_CFG = ROOT / "results/experiment_002/20261209T112908139730Z_pilot_9154b3/config.json"
E014_MULTI = ROOT / "results/experiment_014/ny_road_b2_entry_v1/multidemand_inputs"
E018_DATA = ROOT / "results/experiment_018/cross_city_crest_v1/data"
E018_MODELS = ROOT / "results/experiment_018/cross_city_crest_v1/models"
NY_CURRENT_MODEL = ROOT / "results/experiment_008/ny_receiving_v2/learning/current/model"
NY_FUTURE_MODEL = ROOT / "results/experiment_008/ny_receiving_v2/learning/future/model"
NY_TRIPLE_DATA = ROOT / "data/derived/ny_triple_f5ba78b1d8db_ae3ceef6e8f3_exact_v2"

CANDIDATES = {
    "advanced_mp": ("advanced_mp", "cache"),
    "v2_platoon_b15": ("entry_road_b2_v2_platoon_b15", "crest_gru"),
    "v2_platoon_b30": ("entry_road_b2_v2_platoon_b30", "crest_gru"),
    "v2_platoon_hold": ("entry_road_b2_v2_platoon_hold", "crest_gru"),
    "crest_adv_mp": ("crest_adv_mp", "crest_gru"),
    "crest_adv_mp_s2": ("crest_adv_mp_s2", "crest_gru"),
}

ALL_CITIES = ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double", "NY_triple")
CITY_INT = {"Jinan": 12, "Hangzhou": 16, "Synthetic_4x4": 16, "NY_double": 196, "NY_triple": 196}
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


def models_for(city: str):
    if city == "NY_triple" or city.startswith(("val_", "test_")):
        return str(NY_CURRENT_MODEL), str(NY_FUTURE_MODEL)
    return str(E018_MODELS / city / "current"), str(E018_MODELS / city / "future")


def data_for_city(city: str):
    if city == "NY_triple":
        return str(NY_TRIPLE_DATA), "original", 196
    if city in ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double"):
        return str(E018_DATA / city), "original", CITY_INT[city]
    if city == "val_learn_6":
        return str(ROOT / "results/experiment_008/ny_receiving_v2/training_demands/learn_6"), "original", 196
    if city == "val_learn_7":
        return str(ROOT / "results/experiment_008/ny_receiving_v2/training_demands/learn_7"), "original", 196
    # test_0, test_1, test_2
    return str(E014_MULTI / city), "original", 196


def base_cfg(label: str, intersections: int, smoke: bool):
    cfg = json.loads(JINAN_BASE_CFG.read_bytes())
    cfg.update(
        experiment="020_platoon_crest_v2",
        dataset=label,
        expected_intersections=intersections,
        case_timeout_seconds=3600,
    )
    if smoke:
        cfg.update(simulation_seconds=140, warmup_seconds=35)
    return cfg


def build_stage_jobs(stage: str, groups: tuple, method_names: tuple, delay_mode: str, smoke: bool):
    stage_dir = RUN / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for grp in groups:
        data_dir, scenario, n_int = data_for_city(grp)
        cur_m, fut_m = models_for(grp)
        cfg = base_cfg(grp, n_int, smoke)
        grp_dir = stage_dir / grp
        specs_dir = grp_dir / "specs"
        logs_dir = grp_dir / "logs"
        specs_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        conds = []
        for mname in method_names:
            ctrl, meth = CANDIDATES[mname]
            if smoke:
                conds.append((11, dict(name=f"{mname}_D10", controller=ctrl, method=meth, delay_min=10, delay_max=10)))
            elif delay_mode == "val":
                for dname, dmin, dmax in (("D0", 0, 0), ("D10", 10, 10)):
                    conds.append((11, dict(name=f"{mname}_{dname}", controller=ctrl, method=meth, delay_min=dmin, delay_max=dmax)))
            elif delay_mode == "heldout":
                for dname, dmin, dmax in (("D0", 0, 0), ("D10", 10, 10), ("D30", 30, 30), ("R0_10", 0, 10)):
                    conds.append((11, dict(name=f"{mname}_{dname}", controller=ctrl, method=meth, delay_min=dmin, delay_max=dmax)))
            elif delay_mode == "cross_city":
                for dname, dmin, dmax in DET_DELAYS:
                    conds.append((11, dict(name=f"{mname}_{dname}", controller=ctrl, method=meth, delay_min=dmin, delay_max=dmax)))
                for s in STOCH_SEEDS:
                    conds.append((s, dict(name=f"{mname}_R0_10", controller=ctrl, method=meth, delay_min=0, delay_max=10)))
            else:
                raise ValueError(delay_mode)

        cfg["conditions"] = [c for _, c in conds]
        save_json(grp_dir / "config.json", cfg)
        for seed, cond in conds:
            key = f"{scenario}_seed{seed}_{cond['name']}"
            spec_path = specs_dir / f"{key}.json"
            payload = dict(
                config=cfg,
                data=data_dir,
                output=str(grp_dir / "cases" / key),
                scenario=scenario,
                seed=seed,
                condition=cond,
                group=grp,
                crest_gru_model=cur_m,
                crest_future_model=fut_m,
            )
            save_json(spec_path, payload)
            jobs.append((grp, spec_path))
    return stage_dir, jobs


def run_case(spec_path: Path):
    spec = json.loads(spec_path.read_bytes())
    target = Path(spec["output"])
    if (target / "summary.json").exists():
        return
    if target.exists():
        shutil.rmtree(target)
    log_path = spec_path.parents[1] / "logs" / f"{spec_path.stem}.log"
    env = dict(os.environ)
    env.pop("ENTRY_CONTEXT", None)
    env["CREST_GRU_MODEL"] = spec["crest_gru_model"]
    env["CREST_FUTURE_MODEL"] = spec["crest_future_model"]
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-B", str(RUN / "code/scripts/run_realworld_case.py"), "--spec", str(spec_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
            env=env,
        )


def verify_case(spec_path: Path):
    log_path = spec_path.parents[1] / "logs" / f"{spec_path.stem}.verify.log"
    env = dict(os.environ)
    env.pop("ENTRY_CONTEXT", None)
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-B", str(RUN / "code/scripts/verify_exp020.py"), "--spec", str(spec_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
            env=env,
        )


def collect_stage(stage_dir: Path, groups: tuple, jobs: list):
    all_rows = []
    verified = 0
    failures = []
    for grp in groups:
        grp_rows = []
        for sp in [sp for g, sp in jobs if g == grp]:
            spec = json.loads(sp.read_bytes())
            case = Path(spec["output"])
            s = json.loads((case / "summary.json").read_bytes())
            s["group"] = grp
            grp_rows.append(s)
            all_rows.append(s)
            vf = case / "independent_verification.json"
            if vf.exists() and json.loads(vf.read_bytes()).get("result", {}).get("status") == "VERIFIED":
                verified += 1
            else:
                failures.append(f"{grp}/{case.name}")
        if grp_rows:
            with (stage_dir / grp / "summary.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(grp_rows[0]))
                w.writeheader()
                w.writerows(grp_rows)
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
    print(f"STAGE 020:{stage_dir.name}: {verified}/{len(jobs)} VERIFIED", flush=True)


def execute_stage(stage: str, groups: tuple, method_names: tuple, delay_mode: str, smoke: bool, workers: int, verify_workers: int):
    stage_dir, jobs = build_stage_jobs(stage, groups, method_names, delay_mode, smoke)
    print(f"=== Starting 020:{stage}: {len(jobs)} cases across {groups} methods={method_names} ===", flush=True)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as sim_pool, ThreadPoolExecutor(max_workers=verify_workers) as ver_pool:
        sim_futs = {sim_pool.submit(run_case, sp): (grp, sp) for grp, sp in jobs}
        ver_futs = {}
        sim_done = ver_done = 0
        while sim_futs or ver_futs:
            done, _ = wait(list(sim_futs) + list(ver_futs), return_when=FIRST_COMPLETED)
            for fut in done:
                if fut in sim_futs:
                    grp, sp = sim_futs.pop(fut)
                    fut.result()
                    sim_done += 1
                    print(f"[020:{stage}] SIM {sim_done}/{len(jobs)} {grp}/{sp.stem} ({time.monotonic()-t0:.0f}s)", flush=True)
                    ver_futs[ver_pool.submit(verify_case, sp)] = (grp, sp)
                else:
                    grp, sp = ver_futs.pop(fut)
                    fut.result()
                    ver_done += 1
                    save_json(stage_dir / "progress.json", dict(stage=stage, sim_done=sim_done, ver_done=ver_done, total=len(jobs), last=f"{grp}/{sp.stem}"))
                    print(f"[020:{stage}] VER {ver_done}/{len(jobs)} {grp}/{sp.stem} ({time.monotonic()-t0:.0f}s)", flush=True)
    collect_stage(stage_dir, groups, jobs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "val", "heldout", "cross_city"), required=True)
    parser.add_argument("--methods", nargs="+", default=list(CANDIDATES.keys()))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-workers", type=int, default=2)
    args = parser.parse_args()

    seal_code()
    meths = tuple(args.methods)
    if args.stage == "smoke":
        execute_stage("smoke", ("Jinan", "NY_triple"), meths, "val", True, args.workers, args.verify_workers)
    elif args.stage == "val":
        execute_stage("val", ("val_learn_6", "val_learn_7"), meths, "val", False, args.workers, args.verify_workers)
    elif args.stage == "heldout":
        execute_stage("heldout", ("test_0", "test_1", "test_2"), meths, "heldout", False, args.workers, args.verify_workers)
    elif args.stage == "cross_city":
        execute_stage("cross_city", ALL_CITIES, meths, "cross_city", False, args.workers, args.verify_workers)


if __name__ == "__main__":
    main()
