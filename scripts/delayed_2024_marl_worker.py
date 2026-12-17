"""Single-case causal delayed-communication evaluator for 2024 MARL checkpoints (Experiment 022A).

Supports:
  - X-Light  (IJCAI 2024, Transformer-on-Transformer, cross-city N=12/16/196)
  - CoSLight (KDD 2024,   Collaborator-Selection Transformer, fixed N=16: Hangzhou & Synthetic_4x4)

Guarantees:
  - Frozen checkpoint SHA-256 & tensor-byte equality verified before and after rollout.
  - Exact 1 Hz causal message delivery via GenericChannel (sampled_at <= arrived_at <= t).
  - Exact my_paper canonical metrics: completed_vehicles, continuous_spillback_lane_seconds
    (after 600s warmup, using effective road length raw_len - start_w - end_w),
    all_observed_vehicle_stopped_p95_s, completed_mean_network_travel_s, mean_message_age_at_decision_s.
  - Exact vehicle conservation: completed + active + entry_buffer == planned_vehicles.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT.parent / "reproduction/CoLLMLight"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPRO / "src"))

from delayed_tsc.delay_aware_marl import GenericChannel
from delayed_tsc.policies_v2 import connected_queue_to_entrance
from delayed_tsc.realworld import percentile, physical_vehicles, save_json, sha


def build_local_rows(adapter) -> np.ndarray:
    """Compute per-intersection local 65-dim state rows (0..55 detectors, 56 reward, 57..64 pre_action)."""
    env = adapter.env
    t = float(env.get_current_time())
    dt = t - adapter.previous_time
    lane_info = {lane: adapter._lane(lane) for inter in adapter.intersections for lane in inter.list_lanes}
    rows = np.zeros((adapter.n, 65), np.float32)
    rewards = np.zeros((adapter.n, 1), np.float32)
    from traffic_repro.xlight_bridge import CITYFLOW_TO_NATIVE

    for i, inter in enumerate(adapter.intersections):
        now_incoming = set().union(*(set(env.system_states["get_lane_vehicles"].get(lane, [])) for lane in inter.list_entering_lanes))
        for k, lanes in enumerate(adapter.movements[i]):
            if not lanes:
                rows[i, 48 + k] = 1.0
                continue
            rows[i, k] = float(
                inter.current_phase_index > 0
                and k in {0: {3, 7}, 3: {2, 6}, 4: {1, 5}, 7: {0, 4}}[CITYFLOW_TO_NATIVE[inter.current_phase_index - 1]]
            )
            rows[i, 8 + k] = np.mean([lane_info[l][0] for l in lanes])
            rows[i, 16 + k] = np.mean([lane_info[l][1] for l in lanes])
            rows[i, 24 + k] = np.mean([lane_info[l][2] for l in lanes])
            rows[i, 32 + k] = np.mean([len(set(adapter.old_lanes.get(l, [])) - now_incoming) / dt if dt else 0.0 for l in lanes])
            rows[i, 40 + k] = np.mean([lane_info[l][3] for l in lanes])
        if dt:
            waits = []
            delays = []
            for lane in inter.list_entering_lanes + inter.list_exiting_lanes:
                wait = 0.0
                delay = 0.0
                for v in env.system_states["get_lane_vehicles"].get(lane, []):
                    key = (i, v)
                    previous = adapter.previous_reward_vehicle.get(key)
                    current = (t, adapter.cumulative_wait.get(v, 0), adapter.cumulative_distance.get(v, 0))
                    if lane in inter.list_entering_lanes:
                        wait += current[1] - (previous[1] if previous else 0)
                    if previous:
                        vmax = float(adapter.vehicle_types.get(v, {}).get("maxSpeed", 11.111))
                        delay += (current[0] - previous[0]) - (current[2] - previous[2]) / (vmax + 1e-8)
                    adapter.previous_reward_vehicle[key] = current
                if lane in inter.list_entering_lanes:
                    waits.append(wait)
                delays.append(delay)
            queue = np.mean([lane_info[l][1] for l in inter.list_entering_lanes])
            pressure = abs(
                sum(lane_info[l][3] for l in inter.list_entering_lanes)
                - sum(lane_info[l][3] for l in inter.list_exiting_lanes)
            )
            rewards[i, 0] = -queue / 1000.0 - np.mean(waits) / 1000.0 - np.mean(delays) / 1e4 - pressure / 5000.0
    adapter.pre_reward = rewards
    rows[:, 56:57] = rewards
    rows[:, 57:65] = adapter.pre_action
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_bytes())

    t0 = time.monotonic()
    method = spec["method"]
    delay_min = int(spec["delay_min"])
    delay_max = int(spec["delay_max"])
    seed = int(spec["seed"])
    seconds = int(spec["simulation_seconds"])
    warmup = int(spec["warmup_seconds"])
    checkpoint = Path(spec["checkpoint"])
    output = Path(spec["output"])
    data_dir = Path(spec["data"])
    dataset_meta = spec["dataset_meta"]

    output.mkdir(parents=True, exist_ok=True)
    ckpt_sha_before = sha(checkpoint)
    torch.set_num_threads(1)

    # Set up CoLLMLight's CityFlowEnv pointing strictly to our canonical data_dir
    setup = json.loads((REPRO / "environments/phase3-tf28/setup.json").read_text())
    source = Path(setup["source_copy"])
    sys.path.insert(0, str(source))
    from utils.cityflow_env import CityFlowEnv
    from traffic_repro import experiment_core as repro_core
    from traffic_repro.xlight_bridge import CityFlowStateAdapter, NATIVE_TO_CITYFLOW

    env_dir = output / "env"
    if env_dir.exists():
        shutil.rmtree(env_dir)
    env_dir.mkdir(parents=True)
    shutil.copy2(data_dir / "roadnet.json", env_dir / "roadnet.json")
    shutil.copy2(data_dir / "original.json", env_dir / "original.json")

    net = json.loads((env_dir / "roadnet.json").read_text(encoding="utf-8"))
    flows = json.loads((env_dir / "original.json").read_text(encoding="utf-8"))
    planned_vehicles = sum(1 for f in flows if float(f["startTime"]) < seconds)
    nodes = {n["id"]: n for n in net["intersections"]}
    roads = {r["id"]: r for r in net["roads"]}
    internal_roads = tuple(
        r
        for r, road in roads.items()
        if not nodes[road["startIntersection"]]["virtual"]
        and not nodes[road["endIntersection"]]["virtual"]
    )
    eff_lengths = {}
    road_lanes = {}
    for r, road in roads.items():
        pts = road["points"]
        raw_len = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(pts, pts[1:]))
        eff_lengths[r] = (
            raw_len
            - float(nodes[road["startIntersection"]]["width"])
            - float(nodes[road["endIntersection"]]["width"])
        )
        road_lanes[r] = tuple(f"{r}_{i}" for i in range(len(road["lanes"])))

    os.chdir(output)
    runtime = {
        "source": source,
        "Env": CityFlowEnv,
        "np": np,
        "spec": {"method": method, "state_feature": "traffic_movement_pressure_num"},
    }
    conf, _ = repro_core.configuration(runtime, dataset_meta, seed, seconds)
    conf["ROADNET_FILE"] = "roadnet.json"
    conf["TRAFFIC_FILE"] = "original.json"
    paths = {
        "PATH_TO_DATA": "env",
        "PATH_TO_WORK_DIRECTORY": str(env_dir),
        "PATH_TO_MODEL": str(output / "empty_model"),
    }
    (output / "empty_model").mkdir(exist_ok=True)
    env = CityFlowEnv(str(env_dir), str(env_dir), conf, paths)
    env.log = lambda cur_time, before_action_feature, action: None
    env.reset()

    n_agents = len(env.list_intersection)
    adapter = CityFlowStateAdapter(env, np)

    if method == "X-Light":
        from traffic_repro.xlight_bridge import XLightLearner

        learner = XLightLearner(n_agents, steps=max(1, seconds // 30), seed=seed, device="cpu")
        learner.load(checkpoint)
        weights_before = learner.weights()
        trans_per_agent = None
    elif method == "CoSLight":
        assert n_agents == 16, f"CoSLight only supports N=16, got {n_agents}"
        from traffic_repro.coslight_bridge import CoSLightLearner

        learner = CoSLightLearner(seed=seed, steps=max(1, seconds // 30))
        learner.load(checkpoint)
        weights_before = learner.weights()
        trans_per_agent = [np.ones((16, 16), np.float32) for _ in range(16)]
    else:
        raise ValueError(f"Unsupported 022A method: {method}")

    node_ch = GenericChannel(delay_min, delay_max, seed + 200003)

    # Canonical my_paper metrics hooked cleanly at every 1-second CityFlow tick
    spillback_lane_s = 0
    vehicle_stopped_s = defaultdict(int)
    actual_entry = {}
    completed_map = {}
    seen_all = set()
    previous_all = set()
    decision_ages = []
    cur_t_box = [0]

    prev_inner = env._inner_step

    def monitored_inner_step(actions):
        nonlocal spillback_lane_s
        t = cur_t_box[0]
        # Exact 1 Hz causal emission whenever a packet sampled at t can be newest at the next 30s decision
        rem_to_next = (30 - (t % 30)) % 30
        need_emit = (
            (delay_min == delay_max and delay_min > 0 and (t + delay_min) % 30 == 0)
            or (delay_min != delay_max and t % 30 != 0 and rem_to_next <= delay_max)
        )
        if need_emit:
            env.system_states = {
                "get_lane_vehicles": env.eng.get_lane_vehicles(),
                "get_lane_waiting_vehicle_count": env.eng.get_lane_waiting_vehicle_count(),
                "get_vehicle_speed": env.eng.get_vehicle_speed(),
                "get_vehicle_distance": env.eng.get_vehicle_distance(),
            }
            live_rows_1hz = build_local_rows(adapter)
            for j in range(n_agents):
                node_ch.send(f"node_{j}", t, live_rows_1hz[j].copy())
            node_ch.deliver(t)

        if t >= warmup:
            speeds = env.eng.get_vehicle_speed()
            dists = env.eng.get_vehicle_distance()
            lane_vehs = env.eng.get_lane_vehicles()
            for v, sp in speeds.items():
                if sp < 0.1:
                    vehicle_stopped_s[v] += 1
            for r in internal_roads:
                rlen = eff_lengths[r]
                for lid in road_lanes[r]:
                    vehs = physical_vehicles(lane_vehs.get(lid, ()), speeds)
                    spos = [dists[v] for v in vehs if speeds[v] < 0.1]
                    if spos and connected_queue_to_entrance(spos, rlen):
                        spillback_lane_s += 1

        prev_inner(actions)
        cur_t_box[0] = t + 1
        active_now = set(env.eng.get_vehicles(include_waiting=False))
        all_ids = set(env.eng.get_vehicles(include_waiting=True))
        for v in active_now:
            actual_entry.setdefault(v, t + 1)
        for v in previous_all - all_ids:
            completed_map[v] = t + 1
        seen_all.update(all_ids)
        previous_all.clear()
        previous_all.update(all_ids)

    env._inner_step = monitored_inner_step

    n_steps = seconds // 30
    for step in range(n_steps):
        t_now = cur_t_box[0]
        # Refresh system_states and compute live rows for self slot at decision instant t_now
        env.system_states = {
            "get_lane_vehicles": env.eng.get_lane_vehicles(),
            "get_lane_waiting_vehicle_count": env.eng.get_lane_waiting_vehicle_count(),
            "get_vehicle_speed": env.eng.get_vehicle_speed(),
            "get_vehicle_distance": env.eng.get_vehicle_distance(),
        }
        live_rows = build_local_rows(adapter)
        if delay_min == 0:
            # For D0 and R0_10, packets sampled at t_now with delay 0 can arrive immediately at t_now
            for j in range(n_agents):
                node_ch.send(f"node_{j}", t_now, live_rows[j].copy())
        node_ch.deliver(t_now)

        # Assemble causally delayed observations
        ages_step = []
        if method == "X-Light":
            frame = np.zeros((n_agents, 332), np.float32)
            for i, nbs in enumerate(adapter.neighbors):
                frame[i, 0:65] = live_rows[i]
                for slot, nb in enumerate(nbs, 1):
                    if nb == -1:
                        frame[i, 326 + slot] = 1.0
                    else:
                        rec = node_ch.cache.get(f"node_{nb}")
                        if rec is not None:
                            sampled, _, _, payload = rec
                            assert sampled <= t_now
                            ages_step.append(float(t_now - sampled))
                            frame[i, 65 * slot : 65 * (slot + 1)] = payload
                frame[i, 325] = 0.0
                frame[i, 326] = 0.0
                frame[i, 331] = 1.0
            adapter.history = np.concatenate([adapter.history[1:], frame[None]])
            _, native_actions = learner.probe(adapter.history, adapter.available)
            native_actions = native_actions.reshape(n_agents).astype(int)
        else:  # CoSLight (N=16)
            native_actions = np.zeros((16,), dtype=int)
            # Pre-fetch delayed 56-dim peer rows
            delayed_obs = np.zeros((16, 56), np.float32)
            for j in range(16):
                rec = node_ch.cache.get(f"node_{j}")
                if rec is not None:
                    sampled, _, _, payload = rec
                    assert sampled <= t_now
                    delayed_obs[j] = payload[:56]
            for i in range(16):
                obs_i = delayed_obs.copy()
                obs_i[i] = live_rows[i, :56]
                for j in range(16):
                    if j != i:
                        rec = node_ch.cache.get(f"node_{j}")
                        if rec is not None:
                            ages_step.append(float(t_now - rec[0]))
                r = learner.probe(obs_i, adapter.available, trans_per_agent[i])
                native_actions[i] = int(r["actions"].reshape(16)[i])
                sel = r["scores"].astype(int)
                new_trans = np.full((16, 16), -np.inf, np.float32)
                for k in range(16):
                    new_trans[k, sel[k]] = 1.0
                trans_per_agent[i] = new_trans

        if t_now >= warmup and ages_step:
            decision_ages.append(float(sum(ages_step) / len(ages_step)))

        adapter.old_lanes = {k: list(v) for k, v in env.system_states["get_lane_vehicles"].items()}
        adapter.previous_time = float(t_now)
        adapter.set_action(native_actions)
        cf_actions = [NATIVE_TO_CITYFLOW[int(x)] for x in native_actions]
        env.step(cf_actions)

    # Verify frozen weights & exact conservation
    weights_after = learner.weights()
    assert all(torch.equal(v, weights_after[k]) for k, v in weights_before.items()), "Weights mutated during eval!"
    ckpt_sha_after = sha(checkpoint)
    assert ckpt_sha_before == ckpt_sha_after, "Checkpoint file modified!"

    active_end = set(env.eng.get_vehicles(include_waiting=False))
    entry_buffer = len(previous_all - active_end)
    completed = len(completed_map)
    assert completed + len(previous_all) == planned_vehicles == len(seen_all), (
        f"Conservation violated: comp={completed} + rem={len(previous_all)} != planned={planned_vehicles} / seen={len(seen_all)}"
    )

    stops = [vehicle_stopped_s.get(v, 0) for v in seen_all]
    p95 = percentile(stops, 0.95) if stops else 0.0
    tt_list = [float(ct - actual_entry[v]) for v, ct in completed_map.items()]
    mean_tt = float(sum(tt_list) / len(tt_list)) if tt_list else 0.0
    mean_age = float(sum(decision_ages) / len(decision_ages)) if decision_ages else 0.0

    # Clean env copy to save disk space
    shutil.rmtree(env_dir, ignore_errors=True)
    shutil.rmtree(output / "empty_model", ignore_errors=True)

    summary = {
        "method": method,
        "group": spec["group"],
        "delay": spec["delay"],
        "delay_min": delay_min,
        "delay_max": delay_max,
        "seed": seed,
        "simulation_seconds": seconds,
        "warmup_seconds": warmup,
        "planned_vehicles": int(planned_vehicles),
        "completed_vehicles": int(completed),
        "active_end_vehicles": int(len(active_end)),
        "entry_buffer_end_vehicles": int(entry_buffer),
        "conservation_exact": True,
        "continuous_spillback_lane_seconds": int(spillback_lane_s),
        "all_observed_vehicle_stopped_p95_s": round(float(p95), 4),
        "completed_mean_network_travel_s": round(mean_tt, 4),
        "mean_message_age_at_decision_s": round(mean_age, 4),
        "checkpoint_sha256": ckpt_sha_after,
        "weights_frozen_verified": True,
        "timing_note": "Native 30s+5s checkpoint timing with exact 1 Hz causal delay injection",
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    save_json(output / "summary.json", summary)
    save_json(
        output / "verified.json",
        {
            "status": "VERIFIED",
            "checkpoint_sha256": ckpt_sha_after,
            "weights_frozen_verified": True,
            "conservation_exact": True,
            "mean_message_age_at_decision_s": round(mean_age, 4),
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(
        f"[022A] {method}_s{seed} {spec['group']}/{spec['delay']} "
        f"comp={completed} spill={spillback_lane_s} p95={p95:.1f}s age={mean_age:.2f}s ({summary['wall_seconds']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
