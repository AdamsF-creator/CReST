"""Single-case causal delayed-communication evaluator for frozen MARL checkpoints (Experiment 019B).

Supports:
  - Advanced-CoLight (1-layer GAT, 5-node ego-graph exact equivalence)
  - Efficient-CoLight (1-layer GAT, 5-node ego-graph exact equivalence)
  - AttendLight (local incoming segments + delayed outgoing neighbor segments)

Guarantees:
  - Frozen checkpoint SHA-256 verified before and after rollout (zero weight updates).
  - Exact causal message delivery via DelayChannel(delay_min, delay_max, seed): sampled_at <= arrived_at <= t.
  - Exact vehicle conservation check: completed + active + entry_buffer == planned_vehicles.
  - Exact my_paper canonical metrics: completed_vehicles, continuous_spillback_lane_seconds (after warmup 600s),
    all_observed_vehicle_stopped_p95_s, completed_mean_network_travel_s, mean_message_age_at_decision_s.
  - Optional D0 equivalence assertion against full N-agent CoLightAgent (max abs Q-diff < 1e-4, 100% action match).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import heapq
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT.parent / "reproduction/CoLLMLight"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPRO / "src"))

from delayed_tsc.policies_v2 import connected_queue_to_entrance
from delayed_tsc.realworld import percentile, physical_vehicles, save_json, sha


class GenericChannel:
    """Causal delayed message channel matching delayed_tsc.core.Channel semantics."""

    def __init__(self, delay_min: int, delay_max: int, seed: int):
        self.minimum = int(delay_min)
        self.maximum = int(delay_max)
        self.rng = random.Random(seed)
        self.pending = []
        self.cache = {}
        self.sequence = 0
        self.delivered = 0
        self.rejected = 0

    def send(self, key, now: int, payload):
        self.sequence += 1
        delay = self.rng.randint(self.minimum, self.maximum)
        arrived = now + delay
        msg = (arrived, self.sequence, key, now, payload)
        heapq.heappush(self.pending, msg)

    def deliver(self, now: int):
        while self.pending and self.pending[0][0] <= now:
            arrived, seq, key, sampled, payload = heapq.heappop(self.pending)
            assert sampled <= arrived <= now
            old = self.cache.get(key)
            if old is None or (sampled, seq) > (old[0], old[1]):
                self.cache[key] = (sampled, seq, arrived, payload)
                self.delivered += 1
            else:
                self.rejected += 1


def efficient_pressure_from(waiting_in, waiting_out):
    """Exact replica of Intersection._get_traffic_movement_pressure_efficient."""
    approaches = ("W", "E", "N", "S")
    index_maps = {"W": (0, 1, 2), "E": (3, 4, 5), "N": (6, 7, 8), "S": (9, 10, 11)}
    outs_maps = {a: sum(waiting_out[i] for i in index_maps[a]) for a in approaches}
    turn_maps = ("S", "W", "N", "N", "E", "S", "W", "N", "E", "E", "S", "W")
    return [float(waiting_in[j]) - outs_maps[turn_maps[j]] / 3.0 for j in range(12)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_bytes())

    t0 = time.monotonic()
    method = spec["method"]
    city = spec["city"]
    delay_min = int(spec["delay_min"])
    delay_max = int(spec["delay_max"])
    seed = int(spec["seed"])
    seconds = int(spec["simulation_seconds"])
    warmup = int(spec["warmup_seconds"])
    checkpoint = Path(spec["checkpoint"])
    output = Path(spec["output"])
    check_d0_equiv = bool(spec.get("check_d0_equivalence", False))

    output.mkdir(parents=True, exist_ok=True)
    ckpt_sha_before = sha(checkpoint)

    # Boot TF 2.8 + patched CoLLMLight runtime from read-only reproduction setup
    from traffic_repro import experiment_core as repro_core
    runtime = repro_core.boot(method, seed)
    np = runtime["np"]
    tf = runtime["tf"]

    dataset_meta = spec["dataset_meta"]
    conf, agent_conf = repro_core.configuration(runtime, dataset_meta, seed, seconds)
    conf["ROADNET_FILE"] = "roadnet.json"
    conf["TRAFFIC_FILE"] = "original.json"

    env_dir = output / "env"
    if env_dir.exists():
        shutil.rmtree(env_dir)
    env_dir.mkdir(parents=True)
    data_dir = Path(spec["data"])
    shutil.copy2(data_dir / "roadnet.json", env_dir / "roadnet.json")
    shutil.copy2(data_dir / "original.json", env_dir / "original.json")
    models_dir = output / "empty_models"
    models_dir.mkdir(exist_ok=True)
    os.chdir(output)
    paths = {
        "PATH_TO_DATA": "env",
        "PATH_TO_WORK_DIRECTORY": str(env_dir),
        "PATH_TO_MODEL": str(models_dir),
    }
    env = runtime["Env"](str(env_dir), str(env_dir), conf, paths)
    env.log = lambda cur_time, before_action_feature, action: None

    # Load frozen checkpoint: for CoLight family use mathematically equivalent 5-node ego-graph!
    is_graph = method in ("Advanced-CoLight", "Efficient-CoLight")
    settings = deepcopy(agent_conf)
    settings.update({"EPSILON": 0.0, "MIN_EPSILON": 0.0})

    full_agent = None
    if is_graph:
        ego_conf = deepcopy(conf)
        ego_conf["NUM_INTERSECTIONS"] = 5
        ego_conf["TOP_K_ADJACENCY"] = 5
        agent = runtime["Agent"](settings, ego_conf, paths, cnt_round=0, intersection_id="0")
        agent.q_network.load_weights(str(checkpoint))
        assert repro_core.weight_fingerprints(agent.q_network.get_weights()) == repro_core.weight_fingerprints(
            repro_core.checkpoint_arrays(checkpoint, np)
        )
        if check_d0_equiv and delay_min == 0 and delay_max == 0:
            full_agent = runtime["Agent"](deepcopy(settings), conf, paths, cnt_round=0, intersection_id="0")
            full_agent.q_network.load_weights(str(checkpoint))
    else:
        agent = runtime["Agent"](settings, conf, paths, cnt_round=0, intersection_id="0")
        agent.q_network.load_weights(str(checkpoint))
        assert repro_core.weight_fingerprints(agent.q_network.get_weights()) == repro_core.weight_fingerprints(
            repro_core.checkpoint_arrays(checkpoint, np)
        )

    weights_before = [w.copy() for w in agent.q_network.get_weights()]

    # Roadnet geometry for exact my_paper spillback + internal/sink mapping
    net = json.loads((data_dir / "roadnet.json").read_text(encoding="utf-8"))
    flows = json.loads((data_dir / "original.json").read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in net["intersections"]}
    roads = {r["id"]: r for r in net["roads"]}
    lanes_by_road = {r: tuple(f"{r}_{i}" for i in range(len(road["lanes"]))) for r, road in roads.items()}
    lengths = {}
    for r, road in roads.items():
        total_len = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(road["points"], road["points"][1:]))
        lengths[r] = total_len - nodes[road["startIntersection"]]["width"] - nodes[road["endIntersection"]]["width"]
    internal_roads = {
        r for r in roads
        if not nodes[roads[r]["startIntersection"]]["virtual"] and not nodes[roads[r]["endIntersection"]]["virtual"]
    }
    # Reset environment first so env.list_intersection and dic_feature are initialized
    state = env.reset()

    inter_name_to_idx = {inter.inter_name: idx for idx, inter in enumerate(env.list_intersection)}
    n_agents = len(env.list_intersection)

    # Precompute outgoing lane -> (road_id, lane_idx, is_internal) for every intersection
    exiting_meta = []
    for inter in env.list_intersection:
        meta = []
        for lane in inter.list_exiting_lanes:
            r_id, l_idx = lane.rsplit("_", 1)
            meta.append((r_id, int(l_idx), r_id in internal_roads))
        exiting_meta.append(meta)

    # Precompute GAT neighbor list (self + up to 4 distinct neighbors)
    gat_neighbors = []
    for i, inter in enumerate(env.list_intersection):
        raw_adj = [int(x) for x in inter.dic_feature["adjacency_matrix"]]
        others = [j for j in raw_adj if j != i]
        while len(others) < 4:
            others.append(i)
        gat_neighbors.append((i, others[:4]))

    # Causal channels: one for road-level downstream states, one for GAT node feature vectors
    link_channel = GenericChannel(delay_min, delay_max, seed + 100003)
    node_channel = GenericChannel(delay_min, delay_max, seed + 200003)

    # Canonical my_paper trackers
    planned_count = sum(1 for f in flows if f["startTime"] < seconds)
    previous_running = set()
    actual_entry = {}
    completed_at = {}
    vehicle_stopped_after_warmup = defaultdict(int)
    seen_after_warmup = set()
    spillback_after_warmup = 0
    road_stopped_sum = 0.0
    after_warmup_steps = 0
    msg_ages = []
    d0_max_q_diff = 0.0
    d0_checked_steps = 0

    phase_table = conf["PHASE"]
    use_running_part = method == "Advanced-CoLight"

    def compute_own_feature(i, inter):
        """Build intersection i's own causal feature vector at current time using arrived link messages."""
        w_in = [float(x) for x in inter.dic_feature["lane_num_waiting_vehicle_in"]]
        w_out = []
        for k, (r_id, l_idx, is_int) in enumerate(exiting_meta[i]):
            if not is_int:
                w_out.append(float(inter.dic_feature["lane_num_waiting_vehicle_out"][k]))
            else:
                entry = link_channel.cache.get(r_id)
                if entry is None:
                    w_out.append(0.0)
                else:
                    w_out.append(float(entry[3]["waiting"][l_idx]))
        eff_p = efficient_pressure_from(w_in, w_out)
        cur_p = list(phase_table.get(inter.dic_feature["cur_phase"][0], [0] * 8))
        if use_running_part:
            run_p = [float(x) for x in inter.dic_feature["lane_enter_running_part"]]
            return cur_p + eff_p + run_p
        return cur_p + eff_p

    def broadcast_at(now_t: int):
        """Send every internal road's current queues/segments and every node's current causal feature."""
        # 1. Link messages (each road r's waiting queue & AttendLight segments from its endIntersection)
        lane_wait = env.system_states["get_lane_waiting_vehicle_count"]
        if method == "AttendLight":
            # Read exact per-lane segment tuples from each intersection's own entering lanes
            for inter in env.list_intersection:
                seg = inter.dic_feature["num_in_seg_attend"]
                by_road = defaultdict(lambda: [None, None, None])
                by_wait = defaultdict(lambda: [0.0, 0.0, 0.0])
                for k, lane in enumerate(inter.list_entering_lanes[:12]):
                    r_id, l_idx = lane.rsplit("_", 1)
                    if r_id in internal_roads:
                        idx_i = int(l_idx)
                        by_road[r_id][idx_i] = tuple(float(x) for x in seg[4 * k : 4 * k + 4])
                        by_wait[r_id][idx_i] = float(seg[4 * k + 3])
                for r_id, seg_lanes in by_road.items():
                    link_channel.send(r_id, now_t, {"waiting": tuple(by_wait[r_id]), "seg": tuple(seg_lanes)})
        else:
            for r_id in internal_roads:
                w3 = tuple(float(lane_wait.get(l, 0)) for l in lanes_by_road[r_id])
                link_channel.send(r_id, now_t, {"waiting": w3})

        # Deliver link messages at t so D0 has zero-delay link states before node broadcast
        link_channel.deliver(now_t)

        # 2. Node messages (for CoLight GAT neighbors)
        if is_graph:
            own_feats = [compute_own_feature(i, inter) for i, inter in enumerate(env.list_intersection)]
            for i, (_, others) in enumerate(gat_neighbors):
                # Intersection j sends its feature to neighbor i
                for j in set(others):
                    if j != i:
                        node_channel.send((j, i), now_t, own_feats[j])
            node_channel.deliver(now_t)

    # Broadcast t=0 initial state
    broadcast_at(0)

    # Wrap _inner_step to record exact my_paper metrics & broadcast messages every second
    original_inner_step = env._inner_step

    def measured_inner_step(actions):
        nonlocal previous_running, spillback_after_warmup, road_stopped_sum, after_warmup_steps
        original_inner_step(actions)
        now_t = int(env.get_current_time())

        # Refresh intersection features every second for accurate causal messaging
        # (env._inner_step already updated env.system_states; update dic_feature for broadcast)
        for inter in env.list_intersection:
            inter.update_current_measurements(env.system_states)
        broadcast_at(now_t)

        # Vehicle conservation & travel/stopped tracking
        running_now = set(env.eng.get_vehicles(include_waiting=False))
        all_now = set(env.eng.get_vehicles(include_waiting=True))
        assert running_now <= all_now
        for v in running_now - previous_running:
            actual_entry[v] = now_t
        for v in previous_running - running_now:
            completed_at[v] = now_t
        previous_running = running_now

        speeds = env.system_states["get_vehicle_speed"]
        if now_t > warmup:
            after_warmup_steps += 1
            seen_after_warmup.update(running_now)
            for v in running_now:
                if speeds.get(v, 0.0) < 0.1:
                    vehicle_stopped_after_warmup[v] += 1
                    road_stopped_sum += 1.0
            lane_vehs = env.system_states["get_lane_vehicles"]
            dists = env.system_states["get_vehicle_distance"]
            for r_id in roads:
                rlen = lengths[r_id]
                for lane in lanes_by_road[r_id]:
                    vehs = physical_vehicles(lane_vehs.get(lane, ()), speeds)
                    stopped_pos = [dists[v] for v in vehs if speeds[v] < 0.1]
                    if stopped_pos and connected_queue_to_entrance(stopped_pos, rlen, 20.0, 10.0, 12.0):
                        spillback_after_warmup += 1

    env._inner_step = measured_inner_step

    # Prebuild constant 5x5 identity adjacency for batched ego-graph inference
    ego_adj_batch = np.broadcast_to(np.eye(5, dtype=np.float32)[None, None, :, :], (n_agents, 5, 5, 5)).copy()

    n_steps = seconds // 30
    for step in range(n_steps):
        now_t = int(env.get_current_time())
        if is_graph:
            feat_dim = agent.len_feature
            ego_feats = np.zeros((n_agents, 5, feat_dim), dtype=np.float32)
            for i, inter in enumerate(env.list_intersection):
                # Record link message age on internal outgoing roads
                for r_id, _, is_int in exiting_meta[i]:
                    if is_int:
                        entry = link_channel.cache.get(r_id)
                        if entry is not None and now_t >= warmup:
                            msg_ages.append(now_t - entry[0])
                ego_feats[i, 0, :] = compute_own_feature(i, inter)
                _, others = gat_neighbors[i]
                for slot, j in enumerate(others, start=1):
                    if j == i:
                        ego_feats[i, slot, :] = ego_feats[i, 0, :]
                    else:
                        n_entry = node_channel.cache.get((j, i))
                        if n_entry is not None:
                            ego_feats[i, slot, :] = n_entry[3]
                            if now_t >= warmup:
                                msg_ages.append(now_t - n_entry[0])
            q_all = agent.q_network([ego_feats, ego_adj_batch]).numpy()
            q_ego = q_all[:, 0, :]
            actions = np.argmax(q_ego, axis=1).astype(int).tolist()

            if full_agent is not None and step < 4:
                xs_full = full_agent.convert_state_to_input(state)
                q_full = full_agent.q_network(xs_full).numpy()[0]
                diff = float(np.max(np.abs(q_ego - q_full)))
                d0_max_q_diff = max(d0_max_q_diff, diff)
                d0_checked_steps += 1
                full_actions = np.argmax(q_full, axis=1).astype(int).tolist()
                assert diff < 1e-4, f"Ego-graph vs full-graph Q mismatch at step {step}: {diff}"
                assert actions == full_actions, f"Ego-graph vs full-graph action mismatch at step {step}"
        else:
            # AttendLight: local incoming segments (first 48) + delayed outgoing neighbor segments (last 48)
            delayed_states = []
            for i, inter in enumerate(env.list_intersection):
                s_copy = deepcopy(state[i])
                orig_seg = list(s_copy["num_in_seg_attend"])
                new_out = []
                for k, (r_id, l_idx, is_int) in enumerate(exiting_meta[i]):
                    if not is_int:
                        new_out.extend(orig_seg[48 + 4 * k : 48 + 4 * k + 4])
                    else:
                        entry = link_channel.cache.get(r_id)
                        if entry is None or entry[3]["seg"][l_idx] is None:
                            new_out.extend([0.0, 0.0, 0.0, 0.0])
                        else:
                            new_out.extend(entry[3]["seg"][l_idx])
                            if now_t >= warmup:
                                msg_ages.append(now_t - entry[0])
                s_copy["num_in_seg_attend"] = orig_seg[:48] + new_out
                delayed_states.append(s_copy)
            actions = [int(a) for a in agent.choose_action(step, delayed_states)]

        state, _, _, _ = env.step(actions)

    # Final integrity assertions
    running_end = set(env.eng.get_vehicles(include_waiting=False))
    all_end = set(env.eng.get_vehicles(include_waiting=True))
    completed_cnt = len(completed_at)
    active_cnt = len(running_end)
    buffer_cnt = len(all_end - running_end)
    assert completed_cnt + active_cnt + buffer_cnt == planned_count, (
        completed_cnt, active_cnt, buffer_cnt, planned_count
    )
    assert sha(checkpoint) == ckpt_sha_before
    assert all(np.array_equal(a, b) for a, b in zip(weights_before, agent.q_network.get_weights()))

    travel_times = [completed_at[v] - actual_entry[v] for v in completed_at if v in actual_entry]
    obs_stopped = [vehicle_stopped_after_warmup[v] for v in seen_after_warmup]

    summary = dict(
        status="PASSED",
        city=city,
        method=method,
        delay_name=spec["delay_name"],
        delay_min=delay_min,
        delay_max=delay_max,
        seed=seed,
        checkpoint=str(checkpoint),
        checkpoint_sha256=ckpt_sha_before,
        weights_frozen_verified=True,
        vehicle_conservation_passed=True,
        simulation_seconds=seconds,
        warmup_seconds=warmup,
        planned_vehicles=planned_count,
        completed_vehicles=completed_cnt,
        active_at_end=active_cnt,
        entry_buffer_at_end=buffer_cnt,
        completed_mean_network_travel_s=sum(travel_times) / len(travel_times) if travel_times else 0.0,
        all_observed_vehicle_stopped_p95_s=percentile(obs_stopped, 0.95) or 0.0,
        all_observed_vehicle_stopped_p99_s=percentile(obs_stopped, 0.99) or 0.0,
        mean_road_stopped_after_warmup=road_stopped_sum / max(1, after_warmup_steps),
        continuous_spillback_lane_seconds=float(spillback_after_warmup),
        mean_message_age_at_decision_s=sum(msg_ages) / len(msg_ages) if msg_ages else 0.0,
        link_messages_delivered=link_channel.delivered,
        link_messages_rejected=link_channel.rejected,
        node_messages_delivered=node_channel.delivered,
        node_messages_rejected=node_channel.rejected,
        d0_equiv_checked_steps=d0_checked_steps,
        d0_equiv_max_q_diff=d0_max_q_diff,
        wall_time_s=round(time.monotonic() - t0, 2),
    )
    save_json(output / "summary.json", summary)
    # Clean temporary env folder to keep disk clean (summary + spec preserved)
    shutil.rmtree(env_dir, ignore_errors=True)
    shutil.rmtree(models_dir, ignore_errors=True)
    print(
        f"PASSED {city}/{method}_seed{seed}_{spec['delay_name']}: "
        f"comp={completed_cnt} spill={spillback_after_warmup} p95={summary['all_observed_vehicle_stopped_p95_s']:.1f} "
        f"age={summary['mean_message_age_at_decision_s']:.2f}s ({summary['wall_time_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
