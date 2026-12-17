"""Experiment 018: Cross-city & cross-regime zero-shot generalization of pure-conservation CReST."""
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

RUN = ROOT / "results/experiment_018/cross_city_crest_v1"
NY_CURRENT_SRC = ROOT / "results/experiment_008/ny_receiving_v2/learning/current/model"
NY_FUTURE_SRC = ROOT / "results/experiment_008/ny_receiving_v2/learning/future/model"
JINAN_BASE_CFG = ROOT / "results/experiment_002/20261209T112908139730Z_pilot_9154b3/config.json"

CITIES_STAGE_A = ("Jinan", "Hangzhou", "Synthetic_4x4")
CITIES_STAGE_B = ("NY_double",)
ALL_CITIES = CITIES_STAGE_A + CITIES_STAGE_B

DET_DELAYS = (("D0", 0, 0), ("D5", 5, 5), ("D10", 10, 10), ("D30", 30, 30))
STOCH_SEEDS = (11, 42, 1024)


def masks_for(net):
    masks = {}
    for node in net["intersections"]:
        if node["virtual"]:
            continue
        incoming = {link["startRoad"] for link in node["roadLinks"]}
        for road in incoming:
            masks.setdefault(road, {})
        for p, phase in enumerate(node["trafficLight"]["lightphases"]):
            for road in incoming:
                serving = set()
                for link_index in phase["availableRoadLinks"]:
                    link = node["roadLinks"][link_index]
                    if link["startRoad"] == road:
                        serving.update(x["startLaneIndex"] for x in link["laneLinks"])
                masks[road][str(p)] = [float(i in serving) for i in range(3)]
    return masks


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
    manifest_dst = data_dir / "data_manifest.json"

    if city == "Jinan":
        src_dir = ROOT / "data/derived/jinan_93e6dfd16f18_f03754c9b09a_exact_v2"
        src_net, src_flow = src_dir / "roadnet.json", src_dir / "original.json"
        expected_n, expected_flows = 12, 4365
    elif city == "Hangzhou":
        src_dir = ROOT / "results/experiment_003/cross_city_v1/Hangzhou/data"
        src_net, src_flow = src_dir / "roadnet.json", src_dir / "original.json"
        expected_n, expected_flows = 16, 2983
    elif city == "Synthetic_4x4":
        src_dir = ROOT.parent / "CoLLMLight/data/Synthetic/4_4"
        src_net, src_flow = src_dir / "roadnet_4_4.json", src_dir / "anon_4_4_synthetic_8000.json"
        expected_n, expected_flows = 16, 7995
    elif city == "NY_double":
        src_dir = ROOT / "results/experiment_003/cross_city_v1/NY_double/data"
        src_net, src_flow = src_dir / "roadnet.json", src_dir / "original.json"
        expected_n, expected_flows = 196, 10661
    else:
        raise ValueError(city)

    if not net_dst.exists():
        shutil.copy2(src_net, net_dst)
    assert sha(net_dst) == sha(src_net)

    net = json.loads(net_dst.read_bytes())
    nodes = {n["id"]: n for n in net["intersections"]}
    roads = {r["id"]: r for r in net["roads"]}
    assert sum(not n["virtual"] for n in nodes.values()) == expected_n
    assert all(len(r["lanes"]) == 3 for r in roads.values())
    legal = {(l["startRoad"], l["endRoad"]) for n in nodes.values() for l in n["roadLinks"]}

    raw_flows = json.loads(src_flow.read_bytes())
    kept, excluded = [], []
    for idx, flow in enumerate(raw_flows):
        t = flow["startTime"]
        route = flow["route"]
        assert flow["endTime"] == t and nodes[roads[route[0]]["startIntersection"]]["virtual"]
        invalid = [list(pair) for pair in zip(route, route[1:]) if pair not in legal]
        if 0 <= t < 3600 and not invalid:
            kept.append(flow)
        else:
            excluded.append(dict(index=idx, time=t, route=route, invalid_turns=invalid, outside_hour=not (0 <= t < 3600)))
    assert len(kept) == expected_flows, (city, len(kept), expected_flows)

    if not flow_dst.exists():
        if excluded:
            save_json(flow_dst, kept)
        else:
            shutil.copy2(src_flow, flow_dst)

    manifest = dict(
        city=city,
        source_roadnet=str(src_net),
        source_flow=str(src_flow),
        roadnet_sha256=sha(net_dst),
        source_flow_sha256=sha(src_flow),
        derived_flow_sha256=sha(flow_dst),
        intersections=expected_n,
        source_records=len(raw_flows),
        included=len(kept),
        excluded=excluded,
    )
    save_json(manifest_dst, manifest)
    return data_dir, net, manifest


def prepare_transfer_models(city: str, net: dict, roadnet_sha: str):
    """Zero-shot transfer of frozen NY CReST weights to target city by recomputing geometric service_masks ONLY."""
    masks = masks_for(net)
    out = {}
    for kind, src_dir in (("current", NY_CURRENT_SRC), ("future", NY_FUTURE_SRC)):
        dst_dir = RUN / "models" / city / kind
        dst_dir.mkdir(parents=True, exist_ok=True)
        w_src = src_dir / "weights.npz"
        w_dst = dst_dir / "weights.npz"
        if not w_dst.exists():
            shutil.copy2(w_src, w_dst)
        assert sha(w_dst) == sha(w_src), "Zero-shot transfer must keep weights byte-identical"
        src_meta = json.loads((src_dir / "model.json").read_bytes())
        assert sha(w_dst) == src_meta["weights_sha256"]
        meta = dict(src_meta)
        meta["service_masks"] = masks
        meta["transfer_target"] = city
        meta["target_roadnet_sha256"] = roadnet_sha
        meta["original_metadata_sha256"] = sha(src_dir / "model.json")
        save_json(dst_dir / "model.json", meta)
        out[kind] = dst_dir
    return out


def base_config(city: str, intersections: int, smoke: bool):
    cfg = json.loads(JINAN_BASE_CFG.read_bytes())
    cfg.update(
        experiment="018_cross_city_crest",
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
        data_dir, net, manifest = prepare_city_data(city)
        models = prepare_transfer_models(city, net, manifest["roadnet_sha256"])
        cfg = base_config(city, manifest["intersections"], smoke)
        city_dir = stage_dir / city
        specs_dir = city_dir / "specs"
        logs_dir = city_dir / "logs"
        specs_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        conds = []
        if smoke:
            conds.append((11, dict(name="B2_D0", controller="receive_unlimited", method="local_only", delay_min=0, delay_max=0)))
            conds.append((11, dict(name="crest_b15_D10", controller="entry_road_b2_press_b15_static", method="crest_gru", delay_min=10, delay_max=10)))
            conds.append((11, dict(name="crest_b30_D10", controller="entry_road_b2_press_b30_static", method="crest_gru", delay_min=10, delay_max=10)))
            conds.append((11, dict(name="crest_linear_D10", controller="entry_road_b2_press_linear_b15", method="crest_linear", delay_min=10, delay_max=10)))
        else:
            # Delay-invariant local B2 baseline (1 run)
            conds.append((11, dict(name="B2_D0", controller="receive_unlimited", method="local_only", delay_min=0, delay_max=0)))
            # MP fresh only for Synthetic_4x4 (Jinan/Hangzhou/NY_double already verified in Exp 002/003)
            variants = [
                ("crest_b15", "entry_road_b2_press_b15_static", "crest_gru"),
                ("crest_b30", "entry_road_b2_press_b30_static", "crest_gru"),
                ("crest_linear", "entry_road_b2_press_linear_b15", "crest_linear"),
            ]
            if city == "Synthetic_4x4":
                variants.insert(0, ("MP", "max_pressure", "cache"))
            for pref, ctrl, meth in variants:
                for dname, dmin, dmax in DET_DELAYS:
                    conds.append((11, dict(name=f"{pref}_{dname}", controller=ctrl, method=meth, delay_min=dmin, delay_max=dmax)))
                for s in STOCH_SEEDS:
                    conds.append((s, dict(name=f"{pref}_R0_10", controller=ctrl, method=meth, delay_min=0, delay_max=10)))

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
                crest_gru_model=str(models["current"]),
                crest_future_model=str(models["future"]),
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
            [sys.executable, "-B", str(RUN / "code/scripts/verify_cross_city_crest.py"), "--spec", str(spec_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
            env=env,
        )


def collect_stage_outputs(stage_dir: Path, cities: tuple, jobs: list):
    all_rows = []
    verified_count = 0
    failures = []
    for city in cities:
        city_rows = []
        city_jobs = [sp for c, sp in jobs if c == city]
        for sp in city_jobs:
            spec = json.loads(sp.read_bytes())
            case = Path(spec["output"])
            s = json.loads((case / "summary.json").read_bytes())
            s["city"] = city
            city_rows.append(s)
            all_rows.append(s)
            vf = case / "independent_verification.json"
            if vf.exists() and json.loads(vf.read_bytes()).get("result", {}).get("status") == "VERIFIED":
                verified_count += 1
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
    ver_payload = dict(
        status="VERIFIED" if not failures and verified_count == len(jobs) else "FAILED",
        verified_cases=verified_count,
        planned_cases=len(jobs),
        failures=failures,
        updated_utc=datetime.now(timezone.utc).isoformat(),
    )
    save_json(stage_dir / "verification.json", ver_payload)
    assert ver_payload["status"] == "VERIFIED", f"Verification failed: {ver_payload}"
    print(f"STAGE {stage_dir.name}: {verified_count}/{len(jobs)} VERIFIED", flush=True)


def execute_stage(stage: str, cities: tuple, smoke: bool, workers: int, verify_workers: int):
    stage_dir, jobs = build_jobs(stage, cities, smoke)
    print(f"=== Starting {stage}: {len(jobs)} cases across {cities} (workers={workers}) ===", flush=True)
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
                    print(f"[{stage}] SIM {sim_done}/{len(jobs)} {city}/{sp.stem} ({time.monotonic()-t0:.0f}s)", flush=True)
                    ver_futs[ver_pool.submit(verify_case, sp)] = (city, sp)
                else:
                    city, sp = ver_futs.pop(fut)
                    fut.result()
                    ver_done += 1
                    save_json(
                        stage_dir / "progress.json",
                        dict(stage=stage, sim_done=sim_done, ver_done=ver_done, total=len(jobs), last=f"{city}/{sp.stem}"),
                    )
                    print(f"[{stage}] VER {ver_done}/{len(jobs)} {city}/{sp.stem} ({time.monotonic()-t0:.0f}s)", flush=True)
    collect_stage_outputs(stage_dir, cities, jobs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "stage_a", "stage_b", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-workers", type=int, default=2)
    args = parser.parse_args()

    seal_code()
    if args.stage in ("smoke", "all"):
        execute_stage("smoke", ALL_CITIES, True, args.workers, args.verify_workers)
    if args.stage in ("stage_a", "all"):
        execute_stage("stage_a", CITIES_STAGE_A, False, args.workers, args.verify_workers)
    if args.stage in ("stage_b", "all"):
        execute_stage("stage_b", CITIES_STAGE_B, False, args.workers, args.verify_workers)


if __name__ == "__main__":
    main()
