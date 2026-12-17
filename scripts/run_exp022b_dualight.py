"""Experiment 022B runner: AAMAS 2024 DuaLight (Standard D0-trained & Delay-Retrained)
on exact my_paper 35s physics, local 100m sensors, and 1 Hz causal delayed channels.

Models (100 rounds x 3 seeds: 11, 42, 1024 on Syn-Train):
  1. DuaLight_D0   : Standard AAMAS 2024 DuaLight trained under D0 (zero delay), evaluated under all 5 delays.
  2. DA_DuaLight   : Delay-Retrained DuaLight trained under mixed causal delays {D0, D5, D10, D30, R0_10}.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import shutil
import sys
import time
from typing import List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delayed_tsc.delay_aware_marl import (
    CompactReplayBuffer,
    DELAY_REGIMES,
    GenericChannel,
    RoadnetTopology,
    compute_lane_100m_counts,
    extract_node_features,
)
from delayed_tsc.dualight_marl import build_dualight_network, compute_neighbor_distances
from delayed_tsc.policies_v2 import connected_queue_to_entrance
from delayed_tsc.realworld import percentile, save_json, sha

RUN = ROOT / "results/experiment_022/dualight_2024_v1"
E014_MULTI = ROOT / "results/experiment_014/ny_road_b2_entry_v1/multidemand_inputs"
E018_DATA = ROOT / "results/experiment_018/cross_city_crest_v1/data"
NY_TRIPLE_DATA = ROOT / "data/derived/ny_triple_f5ba78b1d8db_ae3ceef6e8f3_exact_v2"

VARIANTS = {
    "DuaLight_D0": {"train_delays": ("D0",)},
    "DA_DuaLight": {"train_delays": ("D0", "D5", "D10", "D30", "R0_10")},
}
SEEDS = (11, 42, 1024)
DELAY_LIST = ("D0", "D5", "D10", "D30", "R0_10")
HELDOUT_DELAYS = ("D0", "D10", "D30", "R0_10")
ALL_CITIES = ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double", "NY_triple")


def data_dir_for_city(city: str) -> Tuple[Path, str]:
    if city in ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double"):
        return E018_DATA / city, "original.json"
    if city == "NY_triple":
        return NY_TRIPLE_DATA, "original.json"
    if city in ("test_0", "test_1", "test_2"):
        return E014_MULTI / city, "original.json"
    raise ValueError(city)


def seal_code() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    code_dir = RUN / "code"
    hash_path = RUN / "code_sha256.json"
    if hash_path.exists():
        hashes = json.loads(hash_path.read_bytes())
        assert all(sha(code_dir / p) == h for p, h in hashes.items()), "Sealed code corrupted"
        return
    hashes = {}
    for folder in ("src", "scripts", "tests", "docs"):
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(ROOT)
            dst = code_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
            hashes[rel.as_posix()] = sha(path)
    save_json(hash_path, hashes)


def assemble_dualight_ego(
    topo: RoadnetTopology,
    feats: np.ndarray,
    node_ch: GenericChannel,
    nb_dists: np.ndarray,
    nb_masks: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ego_seq [N, 5, 1, 32] and ego_aux [N, 5] (neighbor dist km or -1.0 if missing/unreceived)."""
    N = topo.num_agents
    ego_seq = np.zeros((N, 5, 1, 32), dtype=np.float32)
    ego_aux = np.full((N, 5), -1.0, dtype=np.float32)
    ego_aux[:, 0] = 0.0
    for i in range(N):
        ego_seq[i, 0, 0] = feats[i]
        for slot in range(4):
            if nb_masks[i, slot] < 0.5:
                nb_idx = int(topo.ego_indices[i, slot + 1])
                rec = node_ch.cache.get(f"node_{nb_idx}")
                if rec is not None:
                    ego_seq[i, slot + 1, 0] = rec[3]
                    ego_aux[i, slot + 1] = nb_dists[i, slot]
    return ego_seq, ego_aux


def run_dualight_episode(
    data_dir: Path,
    flow_filename: str,
    model,
    delay_min: int,
    delay_max: int,
    seed: int,
    seconds: int = 3600,
    warmup: int = 600,
    epsilon: float = 0.0,
    device: str = "cpu",
    work_dir: Optional[Path] = None,
    collect_transitions: bool = False,
) -> Tuple[dict, Optional[List[tuple]]]:
    import cityflow
    import torch

    t0 = time.monotonic()
    net = json.loads((data_dir / "roadnet.json").read_text(encoding="utf-8"))
    flows = json.loads((data_dir / flow_filename).read_text(encoding="utf-8"))
    planned_vehicles = sum(1 for f in flows if float(f["startTime"]) < seconds)
    topo = RoadnetTopology(net)
    nb_dists, nb_masks = compute_neighbor_distances(topo)

    tmp_cleanup = False
    if work_dir is None:
        work_dir = Path("/tmp") / f"exp022b_ep_{seed}_{os.getpid()}_{int(time.time()*1000)}"
        tmp_cleanup = True
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / "cityflow_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "interval": 1.0,
                "seed": int(seed),
                "dir": str(data_dir) + "/",
                "roadnetFile": "roadnet.json",
                "flowFile": flow_filename,
                "rlTrafficLight": True,
                "laneChange": True,
                "saveReplay": False,
            }
        ),
        encoding="utf-8",
    )

    eng = cityflow.Engine(str(cfg_path), thread_num=1)
    N = topo.num_agents
    cur_phases = [1] * N
    pending_target: List[Optional[int]] = [None] * N
    pending_until: List[int] = [0] * N
    prev_actions = [0] * N
    for a in topo.agents:
        eng.set_tl_phase(a, 1)

    link_ch = GenericChannel(delay_min, delay_max, seed + 100003)
    node_ch = GenericChannel(delay_min, delay_max, seed + 200003)
    act_rng = random.Random(seed + 300003)

    spillback_lane_s = 0
    vehicle_stopped_s = defaultdict(int)
    actual_entry = {}
    completed_map = {}
    seen_all = set()
    previous_all = set()
    decision_ages = []

    transitions = [] if collect_transitions else None
    last_ego_s = None
    last_aux_s = None
    last_act = None

    model.eval()
    for t in range(seconds):
        for i, a in enumerate(topo.agents):
            if pending_target[i] is not None and t >= pending_until[i]:
                cur_phases[i] = pending_target[i]
                eng.set_tl_phase(a, cur_phases[i])
                pending_target[i] = None

        lane_vehicles = eng.get_lane_vehicles()
        speeds = eng.get_vehicle_speed()
        distances = eng.get_vehicle_distance()
        is_decision = (t % 35 == 0)
        need_eval_metrics = (not collect_transitions) and (t >= warmup)
        waiting, running, stopped_pos = compute_lane_100m_counts(
            topo, lane_vehicles, speeds, distances, need_running=is_decision, need_stopped_pos=need_eval_metrics
        )

        for r in topo.internal_roads:
            w_sum = sum(waiting.get(lid, 0) for lid in topo.lanes[r])
            link_ch.send(r, t, w_sum)
        link_ch.deliver(t)

        if is_decision:
            feats, mean_age, local_q = extract_node_features(
                topo, cur_phases, prev_actions, waiting, running, link_ch, t, use_delay=False
            )
            if t >= warmup:
                decision_ages.append(mean_age)
            for i in range(N):
                node_ch.send(f"node_{i}", t, feats[i].copy())
            node_ch.deliver(t)

            ego_seq, ego_aux = assemble_dualight_ego(topo, feats, node_ch, nb_dists, nb_masks)
            if collect_transitions and last_ego_s is not None:
                rew = -0.25 * local_q
                transitions.append((last_ego_s, last_aux_s, last_act, rew, ego_seq, ego_aux, 0.0))

            with torch.no_grad():
                q_vals = model(torch.from_numpy(ego_seq).to(device), torch.from_numpy(ego_aux).to(device)).cpu().numpy()
            actions = np.argmax(q_vals, axis=1)
            if epsilon > 0.0:
                for i in range(N):
                    if act_rng.random() < epsilon:
                        actions[i] = act_rng.randint(0, 3)

            for i, a in enumerate(topo.agents):
                target_phase = int(actions[i]) + 1
                prev_actions[i] = int(actions[i])
                if target_phase != cur_phases[i]:
                    eng.set_tl_phase(a, 0)
                    pending_target[i] = target_phase
                    pending_until[i] = t + 5

            if collect_transitions:
                last_ego_s = ego_seq
                last_aux_s = ego_aux
                last_act = actions.copy()
        else:
            node_ch.deliver(t)

        if need_eval_metrics:
            for v, sp in speeds.items():
                if sp < 0.1:
                    vehicle_stopped_s[v] += 1
            for r in topo.internal_roads:
                rlen = topo.road_lengths[r]
                for lid in topo.lanes[r]:
                    spos = stopped_pos.get(lid)
                    if spos and connected_queue_to_entrance(spos, rlen):
                        spillback_lane_s += 1

        eng.next_step()
        active_now = set(eng.get_vehicles(include_waiting=False))
        all_ids = set(eng.get_vehicles(include_waiting=True))
        for v in active_now:
            actual_entry.setdefault(v, t + 1)
        for v in previous_all - all_ids:
            completed_map[v] = t + 1
        seen_all.update(all_ids)
        previous_all = all_ids

    if collect_transitions and last_ego_s is not None:
        lane_vehicles = eng.get_lane_vehicles()
        speeds = eng.get_vehicle_speed()
        distances = eng.get_vehicle_distance()
        waiting, running, _ = compute_lane_100m_counts(topo, lane_vehicles, speeds, distances, need_running=True, need_stopped_pos=False)
        feats, _, local_q = extract_node_features(topo, cur_phases, prev_actions, waiting, running, link_ch, seconds, use_delay=False)
        ego_seq, ego_aux = assemble_dualight_ego(topo, feats, node_ch, nb_dists, nb_masks)
        transitions.append((last_ego_s, last_aux_s, last_act, -0.25 * local_q, ego_seq, ego_aux, 1.0))

    active_end = set(eng.get_vehicles(include_waiting=False))
    completed = len(completed_map)
    assert completed + len(previous_all) == planned_vehicles == len(seen_all)
    stops = [vehicle_stopped_s.get(v, 0) for v in seen_all]
    p95 = percentile(stops, 0.95) if stops else 0.0
    tt_list = [float(ct - actual_entry[v]) for v, ct in completed_map.items()]
    mean_tt = float(sum(tt_list) / len(tt_list)) if tt_list else 0.0

    if tmp_cleanup:
        shutil.rmtree(work_dir, ignore_errors=True)

    return (
        {
            "arch": "dualight",
            "delay_min": int(delay_min),
            "delay_max": int(delay_max),
            "seed": int(seed),
            "simulation_seconds": int(seconds),
            "warmup_seconds": int(warmup),
            "planned_vehicles": int(planned_vehicles),
            "completed_vehicles": int(completed),
            "conservation_exact": True,
            "continuous_spillback_lane_seconds": int(spillback_lane_s),
            "all_observed_vehicle_stopped_p95_s": round(float(p95), 4),
            "completed_mean_network_travel_s": round(mean_tt, 4),
            "mean_message_age_at_decision_s": round(float(sum(decision_ages) / len(decision_ages)) if decision_ages else 0.0, 4),
            "wall_seconds": round(time.monotonic() - t0, 2),
        },
        transitions,
    )


def train_one(variant: str, seed: int, num_rounds: int = 100, seconds: int = 3600, warmup: int = 600, out_root: Path = None) -> dict:
    import torch
    import torch.nn as nn

    out_dir = (out_root or (RUN / "models")) / f"{variant}_seed{seed}"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / f"round_{num_rounds - 1}.pt"
    manifest_path = out_dir / "train_manifest.json"
    if final_ckpt.exists() and manifest_path.exists():
        m = json.loads(manifest_path.read_bytes())
        if m.get("status") == "COMPLETED" and m.get("final_checkpoint_sha256") == sha(final_ckpt):
            print(f"[022B:TRAIN] CACHED {variant}_seed{seed}", flush=True)
            return m

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    online = build_dualight_network(device=device)
    target = build_dualight_network(device=device)
    target.load_state_dict(online.state_dict())
    target.eval()
    opt = torch.optim.Adam(online.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss()
    buf = CompactReplayBuffer(80000, history_len=1, feat_dim=32)
    np_rng = np.random.default_rng(seed + 777)
    sched_rng = random.Random(seed + 555)

    train_delays = VARIANTS[variant]["train_delays"]
    delay_schedule = []
    while len(delay_schedule) < num_rounds:
        blk = list(train_delays)
        sched_rng.shuffle(blk)
        delay_schedule.extend(blk)
    delay_schedule = delay_schedule[:num_rounds]

    d_dir, flow_file = data_dir_for_city("Synthetic_4x4")
    state_ckpt = ckpt_dir / "latest_train_state.pt"
    rounds_log = []
    start_round = 0
    if state_ckpt.exists() and manifest_path.exists():
        prev_m = json.loads(manifest_path.read_bytes())
        saved = torch.load(state_ckpt, map_location=device)
        online.load_state_dict(saved["online"])
        target.load_state_dict(saved["target"])
        opt.load_state_dict(saved["optimizer"])
        start_round = int(saved["next_round"])
        rounds_log = prev_m.get("rounds", [])[:start_round]

    t_start = time.monotonic()
    for r in range(start_round, num_rounds):
        r_t0 = time.monotonic()
        dname = delay_schedule[r]
        dmin, dmax = DELAY_REGIMES[dname]
        eps = max(0.05, 0.80 * (0.95 ** r))
        ep_s, trans = run_dualight_episode(
            d_dir, flow_file, online, dmin, dmax, seed * 1000 + r, seconds, warmup, eps, device, collect_transitions=True
        )
        for item in trans:
            buf.add_batch(*item)

        online.train()
        losses = []
        if buf.size >= 256:
            for _ in range(40):
                bs, baux, bact, brew, bns, bnaux, bdone = buf.sample(256, np_rng)
                t_s = torch.from_numpy(bs).to(device)
                t_aux = torch.from_numpy(baux).to(device)
                t_act = torch.from_numpy(bact).to(device)
                t_rew = torch.from_numpy(brew).to(device)
                t_ns = torch.from_numpy(bns).to(device)
                t_naux = torch.from_numpy(bnaux).to(device)
                t_done = torch.from_numpy(bdone).to(device)
                q_pred = online(t_s, t_aux).gather(1, t_act.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    na = online(t_ns, t_naux).argmax(dim=1, keepdim=True)
                    qn = target(t_ns, t_naux).gather(1, na).squeeze(1)
                    qt = t_rew + 0.8 * (1.0 - t_done) * qn
                loss = loss_fn(q_pred, qt)
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
                opt.step()
                losses.append(float(loss.item()))
        if (r + 1) % 5 == 0:
            target.load_state_dict(online.state_dict())

        row = {
            "round": r, "delay": dname, "epsilon": round(eps, 4),
            "completed_vehicles": ep_s["completed_vehicles"],
            "mean_loss": round(float(np.mean(losses)) if losses else 0.0, 5),
            "round_wall_s": round(time.monotonic() - r_t0, 2),
        }
        rounds_log.append(row)
        if (r + 1) % 10 == 0 or r == num_rounds - 1:
            torch.save({"online": online.state_dict(), "target": target.state_dict(), "optimizer": opt.state_dict(), "next_round": r + 1}, state_ckpt)
            save_json(manifest_path, {"status": "RUNNING" if r < num_rounds - 1 else "COMPLETED", "variant": variant, "seed": seed, "rounds_done": r + 1, "rounds": rounds_log})
            print(f"[022B:TRAIN] {variant}_seed{seed} round {r+1}/{num_rounds} ({dname}) comp={row['completed_vehicles']} loss={row['mean_loss']:.4f} ({row['round_wall_s']}s)", flush=True)

    torch.save({"arch": "dualight", "variant": variant, "seed": seed, "round": num_rounds - 1, "state_dict": online.state_dict()}, final_ckpt)
    final_sha = sha(final_ckpt)
    manifest = {
        "status": "COMPLETED", "variant": variant, "seed": seed, "device": device, "num_rounds": num_rounds,
        "total_wall_s": round(time.monotonic() - t_start, 2), "final_checkpoint": str(final_ckpt),
        "final_checkpoint_sha256": final_sha, "rounds": rounds_log,
    }
    save_json(manifest_path, manifest)
    print(f"[022B:TRAIN] DONE {variant}_seed{seed} in {manifest['total_wall_s']}s sha={final_sha[:12]}", flush=True)
    return manifest


def eval_one(job: dict) -> dict:
    import torch

    out_dir = Path(job["output"])
    ver_p = out_dir / "verified.json"
    sm_p = out_dir / "summary.json"
    ckpt = Path(job["checkpoint"])
    ckpt_sha_before = sha(ckpt)
    if ver_p.exists() and sm_p.exists():
        v = json.loads(ver_p.read_bytes())
        if v.get("status") == "VERIFIED" and v.get("checkpoint_sha256") == ckpt_sha_before:
            return json.loads(sm_p.read_bytes())

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    payload = torch.load(ckpt, map_location="cpu")
    model = build_dualight_network(device="cpu")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    before_b = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    d_dir, flow_file = data_dir_for_city(job["group"])
    summary, _ = run_dualight_episode(
        d_dir, flow_file, model, int(job["delay_min"]), int(job["delay_max"]), int(job["eval_seed"]),
        int(job["seconds"]), int(job["warmup"]), 0.0, "cpu", work_dir=out_dir / "tmp_env", collect_transitions=False
    )
    shutil.rmtree(out_dir / "tmp_env", ignore_errors=True)
    after_b = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    ckpt_sha_after = sha(ckpt)
    assert ckpt_sha_before == ckpt_sha_after and before_b == after_b and summary["conservation_exact"]

    summary.update({"variant": job["variant"], "group": job["group"], "delay": job["delay"], "train_seed": int(job["train_seed"]), "eval_seed": int(job["eval_seed"]), "checkpoint_sha256": ckpt_sha_after, "weights_frozen_verified": True})
    save_json(sm_p, summary)
    save_json(ver_p, {"status": "VERIFIED", "checkpoint_sha256": ckpt_sha_after, "weights_sha256": after_b, "conservation_exact": True, "verified_at_utc": datetime.now(timezone.utc).isoformat()})
    return summary


def run_eval_stage(stage_name: str, jobs: list, workers: int) -> None:
    stage_dir = RUN / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Starting 022B:{stage_name}: {len(jobs)} frozen evals (workers={workers}) ===", flush=True)
    t0 = time.monotonic()
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(eval_one, j): j for j in jobs}
        done = 0
        for fut in as_completed(futs):
            j = futs[fut]
            done += 1
            try:
                res = fut.result()
                results.append(res)
                if done % 15 == 0 or done == len(jobs):
                    print(f"[022B:{stage_name}] {done}/{len(jobs)} {j['variant']}_s{j['train_seed']} {j['group']}/{j['delay']} comp={res['completed_vehicles']} ({time.monotonic()-t0:.0f}s)", flush=True)
            except Exception as exc:
                failures.append({"job": j, "error": repr(exc)})
                print(f"[022B:{stage_name}] FAIL {j['variant']} {j['group']}/{j['delay']}: {exc}", flush=True)

    results.sort(key=lambda r: (r["group"], r["variant"], r["delay"], r["train_seed"]))
    fields = ["group", "variant", "delay", "train_seed", "eval_seed", "completed_vehicles", "continuous_spillback_lane_seconds", "all_observed_vehicle_stopped_p95_s", "completed_mean_network_travel_s", "mean_message_age_at_decision_s", "wall_seconds", "checkpoint_sha256"]
    with (stage_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    save_json(stage_dir / "verification.json", {"status": "VERIFIED" if not failures and len(results) == len(jobs) else "FAILED", "stage": stage_name, "total": len(jobs), "verified": len(results), "failures": failures, "completed_at_utc": datetime.now(timezone.utc).isoformat()})
    assert not failures
    print(f"=== Completed 022B:{stage_name}: {len(results)}/{len(jobs)} VERIFIED ({time.monotonic()-t0:.0f}s) ===", flush=True)


def build_jobs(stage_name: str, groups: tuple, delays: tuple) -> list:
    jobs = []
    for v in VARIANTS:
        for s in SEEDS:
            ckpt = RUN / "models" / f"{v}_seed{s}" / "round_99.pt"
            assert ckpt.exists(), ckpt
            for g in groups:
                for dname in delays:
                    dmin, dmax = DELAY_REGIMES[dname]
                    jobs.append({"variant": v, "group": g, "delay": dname, "delay_min": dmin, "delay_max": dmax, "train_seed": s, "eval_seed": s, "seconds": 3600, "warmup": 600, "checkpoint": str(ckpt), "output": str(RUN / stage_name / g / f"{v}_seed{s}_{dname}")})
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "train", "eval_cross_city", "eval_heldout", "all"), required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--eval-workers", type=int, default=4)
    args = parser.parse_args()
    seal_code()

    if args.stage in ("smoke", "all"):
        smoke_m = RUN / "smoke/models"
        ej = []
        for v in VARIANTS:
            m = train_one(v, 11, num_rounds=2, seconds=210, warmup=70, out_root=smoke_m)
            for c in ("Jinan", "NY_triple"):
                for dn in ("D0", "D10"):
                    dmin, dmax = DELAY_REGIMES[dn]
                    ej.append({"variant": v, "group": c, "delay": dn, "delay_min": dmin, "delay_max": dmax, "train_seed": 11, "eval_seed": 11, "seconds": 210, "warmup": 70, "checkpoint": m["final_checkpoint"], "output": str(RUN / f"smoke/evals/{v}_{c}_{dn}")})
        run_eval_stage("smoke", ej, workers=4)

    if args.stage in ("train", "all"):
        tasks = [(v, s) for v in VARIANTS for s in SEEDS]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            futs = [pool.submit(train_one, v, s, 100, 3600, 600, None) for v, s in tasks]
            for fut in as_completed(futs):
                fut.result()

    if args.stage in ("eval_cross_city", "all"):
        run_eval_stage("cross_city", build_jobs("cross_city", ALL_CITIES, DELAY_LIST), workers=args.eval_workers)

    if args.stage in ("eval_heldout", "all"):
        run_eval_stage("heldout", build_jobs("heldout", ("test_0", "test_1", "test_2"), HELDOUT_DELAYS), workers=args.eval_workers)


if __name__ == "__main__":
    main()
