"""Experiment 021: Delay-Aware Retrained MARL (DA_AdvCoLight & 2024 DelayLight-style)
running on exact my_paper 35-second physics, local 100m sensors, and causal delayed channels.

Supports:
  - DA_AdvCoLight: Standard Advanced-CoLight GAT architecture (32d node features + 8-head 5-node GAT)
    retrained directly inside the causal delayed communication channel.
  - DelayLight: 2024 DelayLight / eMARLIN+-inspired delay-aware MARL adding explicit per-link &
    per-neighbor message-age features, previous action encoding, and a temporal GRU encoder over
    the last H=4 delayed decision steps, trained directly under mixed causal delays.
"""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import heapq
import json
import math
from pathlib import Path
import random
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .policies_v2 import connected_queue_to_entrance
from .realworld import percentile, physical_vehicles, save_json, sha

APPROACHES = ("W", "E", "N", "S")
INCOMING_SUFFIX = {"W": 0, "E": 2, "N": 3, "S": 1}
OUTGOING_SUFFIX = {"W": 0, "E": 2, "N": 3, "S": 1}

PHASE_MASK_8D = {
    1: (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    2: (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
    3: (1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    4: (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
}

DELAY_REGIMES = {
    "D0": (0, 0),
    "D5": (5, 5),
    "D10": (10, 10),
    "D30": (30, 30),
    "R0_10": (0, 10),
}


class GenericChannel:
    """Exact causal delayed message channel (sampled_at <= arrived_at <= now)."""

    def __init__(self, delay_min: int, delay_max: int, seed: int):
        self.minimum = int(delay_min)
        self.maximum = int(delay_max)
        self.rng = random.Random(int(seed))
        self.pending: List[Tuple[int, int, str, int, object]] = []
        self.cache: Dict[str, Tuple[int, int, int, object]] = {}
        self.sequence = 0
        self.delivered = 0
        self.rejected = 0

    def send(self, key: str, now: int, payload: object) -> None:
        self.sequence += 1
        delay = self.rng.randint(self.minimum, self.maximum)
        arrived = now + delay
        heapq.heappush(self.pending, (arrived, self.sequence, key, now, payload))

    def deliver(self, now: int) -> None:
        while self.pending and self.pending[0][0] <= now:
            arrived, seq, key, sampled, payload = heapq.heappop(self.pending)
            assert sampled <= arrived <= now, (sampled, arrived, now)
            old = self.cache.get(key)
            if old is None or (sampled, seq) > (old[0], old[1]):
                self.cache[key] = (sampled, seq, arrived, payload)
                self.delivered += 1
            else:
                self.rejected += 1


class RoadnetTopology:
    """Precomputed static topology for canonical 12-lane Advanced-CoLight features & 5-node ego-graphs."""

    def __init__(self, roadnet: dict):
        nodes = {n["id"]: n for n in roadnet["intersections"]}
        roads = {r["id"]: r for r in roadnet["roads"]}
        self.agents: List[str] = sorted(n for n in nodes if not nodes[n]["virtual"])
        self.agent_to_idx: Dict[str, int] = {a: i for i, a in enumerate(self.agents)}
        self.num_agents = len(self.agents)
        self.roads = roads
        self.nodes = nodes

        self.lanes: Dict[str, Tuple[str, ...]] = {
            r: tuple(f"{r}_{i}" for i in range(len(road["lanes"]))) for r, road in roads.items()
        }
        self.road_lengths: Dict[str, float] = {}
        for r, road in roads.items():
            pts = road["points"]
            raw_len = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(pts, pts[1:]))
            # Exact realworld.py effective length (subtracts start & end intersection widths!)
            self.road_lengths[r] = (
                raw_len
                - float(nodes[road["startIntersection"]]["width"])
                - float(nodes[road["endIntersection"]]["width"])
            )
        self.lane_det_start: Dict[str, float] = {
            lid: max(0.0, self.road_lengths[r] - 100.0)
            for r, rl in self.lanes.items()
            for lid in rl
        }

        self.internal_roads: Tuple[str, ...] = tuple(
            r
            for r, road in roads.items()
            if not nodes[road["startIntersection"]]["virtual"]
            and not nodes[road["endIntersection"]]["virtual"]
        )
        self.internal_set = set(self.internal_roads)
        self.sinks = {r for r, road in roads.items() if nodes[road["endIntersection"]]["virtual"]}

        # Incoming / outgoing roads ordered by canonical approaches (W, E, N, S)
        self.incoming_by_app: List[List[Optional[str]]] = []
        self.outgoing_by_app: List[List[Optional[str]]] = []
        self.incoming_lanes_12: List[List[Optional[str]]] = []
        # For each agent i and incoming lane slot j (0..11), which outgoing approach index (0..3) / road it enters
        self.lane_target_out_road: List[List[Optional[str]]] = []
        self.lane_target_out_app: List[List[int]] = []
        # 5-node ego-graph indices: [self, W_neighbor, E_neighbor, N_neighbor, S_neighbor] (self-padded on boundary)
        self.ego_indices: np.ndarray = np.zeros((self.num_agents, 5), dtype=np.int64)
        self.ego_is_neighbor: np.ndarray = np.zeros((self.num_agents, 5), dtype=np.float32)

        for idx, a in enumerate(self.agents):
            in_roads = [r for r in roads if roads[r]["endIntersection"] == a]
            out_roads = [r for r in roads if roads[r]["startIntersection"] == a]
            in_by_suf = {int(r.rsplit("_", 1)[1]): r for r in in_roads}
            out_by_suf = {int(r.rsplit("_", 1)[1]): r for r in out_roads}

            app_in = [in_by_suf.get(INCOMING_SUFFIX[app]) for app in APPROACHES]
            app_out = [out_by_suf.get(OUTGOING_SUFFIX[app]) for app in APPROACHES]
            self.incoming_by_app.append(app_in)
            self.outgoing_by_app.append(app_out)

            # Map (startRoad, startLaneIndex) -> endRoad directly from roadLinks
            link_map: Dict[Tuple[str, int], str] = {}
            for link in nodes[a]["roadLinks"]:
                sr = link["startRoad"]
                er = link["endRoad"]
                for ll in link["laneLinks"]:
                    link_map[(sr, int(ll["startLaneIndex"]))] = er

            out_road_to_app = {r: k for k, r in enumerate(app_out) if r is not None}
            lanes12: List[Optional[str]] = []
            target_roads: List[Optional[str]] = []
            target_apps: List[int] = []
            for r in app_in:
                for lane_i in range(3):
                    if r is None:
                        lanes12.append(None)
                        target_roads.append(None)
                        target_apps.append(-1)
                    else:
                        lanes12.append(f"{r}_{lane_i}")
                        er = link_map.get((r, lane_i))
                        target_roads.append(er)
                        target_apps.append(out_road_to_app.get(er, -1))
            self.incoming_lanes_12.append(lanes12)
            self.lane_target_out_road.append(target_roads)
            self.lane_target_out_app.append(target_apps)

            # 5-node ego-graph: self + neighbors reachable via incoming/outgoing approaches (W, E, N, S)
            # Matches CoLight adjacency ordering: self plus 4 spatial neighbors (self-padded if virtual)
            self.ego_indices[idx, 0] = idx
            self.ego_is_neighbor[idx, 0] = 0.0
            for k, r in enumerate(app_in):
                nb = None
                if r is not None:
                    start_node = roads[r]["startIntersection"]
                    if start_node in self.agent_to_idx:
                        nb = self.agent_to_idx[start_node]
                if nb is None:
                    self.ego_indices[idx, k + 1] = idx
                    self.ego_is_neighbor[idx, k + 1] = 0.0
                else:
                    self.ego_indices[idx, k + 1] = nb
                    self.ego_is_neighbor[idx, k + 1] = 1.0


def build_marl_network(arch: str, device: str = "cpu"):
    """Build PyTorch Delay-Aware GAT Q-Network.

    arch:
      - 'da_adv_colight': 32d node state -> MLP(32->128->128) -> 8-head 5-node GAT -> Q(4)
      - 'delaylight':     44d node state (32d + 4d link ages + 4d link avail + 4d prev action)
                          over H=4 steps -> GRU(44->64) -> Linear(64->128) -> Age-aware 8-head
                          5-node GAT (appends neighbor msg age) -> Q(4)
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DelayAwareGATQNet(nn.Module):
        def __init__(self, arch_name: str):
            super().__init__()
            self.arch_name = arch_name
            self.use_delay = arch_name == "delaylight"
            self.history_len = 4 if self.use_delay else 1
            self.feat_dim = 44 if self.use_delay else 32
            self.embed_dim = 128
            self.num_heads = 8
            self.head_dim = 16

            if self.use_delay:
                self.gru = nn.GRU(input_size=self.feat_dim, hidden_size=64, batch_first=True)
                self.embed_proj = nn.Sequential(
                    nn.Linear(64, self.embed_dim),
                    nn.ReLU(),
                    nn.Linear(self.embed_dim, self.embed_dim),
                    nn.ReLU(),
                )
                kv_in = self.embed_dim + 1  # append normalized neighbor message age
            else:
                self.embed_proj = nn.Sequential(
                    nn.Linear(self.feat_dim, self.embed_dim),
                    nn.ReLU(),
                    nn.Linear(self.embed_dim, self.embed_dim),
                    nn.ReLU(),
                )
                kv_in = self.embed_dim

            self.q_proj = nn.Linear(self.embed_dim, self.num_heads * self.head_dim)
            self.k_proj = nn.Linear(kv_in, self.num_heads * self.head_dim)
            self.v_proj = nn.Linear(kv_in, self.num_heads * self.head_dim)
            self.out_proj = nn.Sequential(
                nn.Linear(self.num_heads * self.head_dim, self.embed_dim),
                nn.ReLU(),
            )
            self.q_head = nn.Linear(self.embed_dim, 4)

        def encode_nodes(self, node_seq: torch.Tensor) -> torch.Tensor:
            """node_seq: [B, H, F] -> [B, 128]."""
            if self.use_delay:
                _, h_n = self.gru(node_seq)  # [1, B, 64]
                return self.embed_proj(h_n.squeeze(0))
            return self.embed_proj(node_seq[:, -1, :])

        def forward(self, ego_seq: torch.Tensor, ego_ages: torch.Tensor) -> torch.Tensor:
            """
            ego_seq:  [B, 5, H, F]  (slot 0 = self, slots 1..4 = delayed neighbors)
            ego_ages: [B, 5]        (normalized neighbor message age delta/30.0; slot 0 == 0)
            returns:  [B, 4]        (Q-values for green phases 1..4)
            """
            B, K, H, Fdim = ego_seq.shape
            flat = ego_seq.reshape(B * K, H, Fdim)
            emb = self.encode_nodes(flat).reshape(B, K, self.embed_dim)  # [B, 5, 128]
            self_emb = emb[:, 0:1, :]  # [B, 1, 128]

            if self.use_delay:
                kv_in = torch.cat([emb, ego_ages.unsqueeze(-1)], dim=-1)  # [B, 5, 129]
            else:
                kv_in = emb

            q = F.relu(self.q_proj(self_emb)).reshape(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k = F.relu(self.k_proj(kv_in)).reshape(B, K, self.num_heads, self.head_dim).transpose(1, 2)
            v = F.relu(self.v_proj(kv_in)).reshape(B, K, self.num_heads, self.head_dim).transpose(1, 2)

            # Attention over the 5 ego-graph nodes: [B, heads, 1, 5]
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn = torch.softmax(scores, dim=-1)
            agg = torch.matmul(attn, v).squeeze(2).reshape(B, self.num_heads * self.head_dim)
            h = self.out_proj(agg) + self_emb.squeeze(1)
            return self.q_head(h)

    return DelayAwareGATQNet(arch).to(device)


class CompactReplayBuffer:
    """Memory-efficient float16 ring buffer storing per-agent ego-graph transitions."""

    def __init__(self, capacity: int, history_len: int, feat_dim: int):
        self.capacity = int(capacity)
        self.history_len = int(history_len)
        self.feat_dim = int(feat_dim)
        self.ego_s = np.zeros((capacity, 5, history_len, feat_dim), dtype=np.float16)
        self.age_s = np.zeros((capacity, 5), dtype=np.float16)
        self.act = np.zeros((capacity,), dtype=np.int64)
        self.rew = np.zeros((capacity,), dtype=np.float32)
        self.ego_ns = np.zeros((capacity, 5, history_len, feat_dim), dtype=np.float16)
        self.age_ns = np.zeros((capacity, 5), dtype=np.float16)
        self.done = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, ego_s, age_s, act, rew, ego_ns, age_ns, done_flag: float):
        n = ego_s.shape[0]
        idx = (np.arange(n) + self.ptr) % self.capacity
        self.ego_s[idx] = ego_s.astype(np.float16, copy=False)
        self.age_s[idx] = age_s.astype(np.float16, copy=False)
        self.act[idx] = act
        self.rew[idx] = rew
        self.ego_ns[idx] = ego_ns.astype(np.float16, copy=False)
        self.age_ns[idx] = age_ns.astype(np.float16, copy=False)
        self.done[idx] = done_flag
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.ego_s[idx].astype(np.float32),
            self.age_s[idx].astype(np.float32),
            self.act[idx],
            self.rew[idx],
            self.ego_ns[idx].astype(np.float32),
            self.age_ns[idx].astype(np.float32),
            self.done[idx],
        )


def compute_lane_100m_counts(
    topo: RoadnetTopology,
    lane_vehicles: dict,
    speeds: dict,
    distances: dict,
    need_running: bool = True,
    need_stopped_pos: bool = True,
):
    """Exact my_paper 100m detector: waiting (speed < 0.1) and running (speed >= 0.1) per lane."""
    waiting: Dict[str, int] = {}
    running: Dict[str, int] = {}
    stopped_pos: Dict[str, List[float]] = {}
    det_starts = topo.lane_det_start
    for lane_id, raw_vehs in lane_vehicles.items():
        if not raw_vehs:
            continue
        det_start = det_starts.get(lane_id)
        if det_start is None:
            continue
        w = 0
        run = 0
        spos = [] if need_stopped_pos else None
        for v in raw_vehs:
            sp = speeds.get(v)
            if sp is None:
                continue  # CityFlow lane-change shadow object
            d = distances[v]
            if sp < 0.1:
                if need_stopped_pos:
                    spos.append(d)
                if d >= det_start:
                    w += 1
            elif need_running and d >= det_start:
                run += 1
        if w:
            waiting[lane_id] = w
        if run:
            running[lane_id] = run
        if need_stopped_pos and spos:
            stopped_pos[lane_id] = spos
    return waiting, running, stopped_pos


def extract_node_features(
    topo: RoadnetTopology,
    cur_phases: List[int],
    prev_actions: List[int],
    waiting: Dict[str, int],
    running: Dict[str, int],
    link_channel: GenericChannel,
    now: int,
    use_delay: bool,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Build per-agent node feature vector strictly from local 100m sensors + causal link channel.

    Returns:
      feats: [N, F] float32 (F=32 for da_adv_colight, F=44 for delaylight)
      mean_link_age: float (mean message age across received internal links at this step)
      local_queues: [N] float32 (sum of local 100m waiting queues across all 12 incoming lanes)
    """
    Fdim = 44 if use_delay else 32
    feats = np.zeros((topo.num_agents, Fdim), dtype=np.float32)
    local_queues = np.zeros((topo.num_agents,), dtype=np.float32)
    ages_sum = 0.0
    ages_cnt = 0

    for i in range(topo.num_agents):
        # 1. Current phase mask (8d)
        feats[i, 0:8] = PHASE_MASK_8D[cur_phases[i]]

        # 2. Outgoing road delayed waiting sums (strictly from causal link_channel!)
        out_waiting_sum = [0.0, 0.0, 0.0, 0.0]
        out_age_norm = [0.0, 0.0, 0.0, 0.0]
        out_avail = [1.0, 1.0, 1.0, 1.0]
        for k, out_r in enumerate(topo.outgoing_by_app[i]):
            if out_r is None or out_r not in topo.internal_set:
                out_waiting_sum[k] = 0.0
                out_age_norm[k] = 0.0
                out_avail[k] = 1.0
            else:
                rec = link_channel.cache.get(out_r)
                if rec is None:
                    out_waiting_sum[k] = 0.0
                    out_age_norm[k] = 1.0
                    out_avail[k] = 0.0
                else:
                    sampled, _, _, payload = rec
                    age = float(now - sampled)
                    ages_sum += age
                    ages_cnt += 1
                    out_waiting_sum[k] = float(payload)
                    out_age_norm[k] = min(2.0, age / 30.0)
                    out_avail[k] = 1.0

        # 3. Efficient pressure (12d) & local running queues (12d)
        q_sum = 0.0
        lanes12 = topo.incoming_lanes_12[i]
        t_apps = topo.lane_target_out_app[i]
        for j in range(12):
            lid = lanes12[j]
            if lid is None:
                continue
            w_in = float(waiting.get(lid, 0))
            r_in = float(running.get(lid, 0))
            q_sum += w_in
            t_app = t_apps[j]
            w_out = out_waiting_sum[t_app] / 3.0 if t_app >= 0 else 0.0
            feats[i, 8 + j] = w_in - w_out
            feats[i, 20 + j] = r_in
        local_queues[i] = q_sum

        if use_delay:
            feats[i, 32:36] = out_age_norm
            feats[i, 36:40] = out_avail
            feats[i, 40 + prev_actions[i]] = 1.0

    mean_age = ages_sum / ages_cnt if ages_cnt > 0 else 0.0
    return feats, mean_age, local_queues


def assemble_ego_inputs(
    topo: RoadnetTopology,
    node_hist: List[deque],
    node_channel: GenericChannel,
    now: int,
    history_len: int,
    feat_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble [N, 5, H, F] ego-graph histories & [N, 5] normalized neighbor message ages.

    Slot 0 uses the agent's own up-to-date history; slots 1..4 strictly use the delayed
    history snapshots delivered by `node_channel` (sampled_at <= arrived_at <= now).
    """
    N = topo.num_agents
    ego_seq = np.zeros((N, 5, history_len, feat_dim), dtype=np.float32)
    ego_ages = np.zeros((N, 5), dtype=np.float32)

    for i in range(N):
        self_arr = np.stack(list(node_hist[i]), axis=0)  # [H, F]
        ego_seq[i, 0] = self_arr
        ego_ages[i, 0] = 0.0
        for slot in range(1, 5):
            nb_idx = int(topo.ego_indices[i, slot])
            if topo.ego_is_neighbor[i, slot] < 0.5:
                ego_seq[i, slot] = self_arr
                ego_ages[i, slot] = 0.0
            else:
                rec = node_channel.cache.get(f"node_{nb_idx}")
                if rec is None:
                    ego_seq[i, slot] = 0.0
                    ego_ages[i, slot] = 1.0
                else:
                    sampled, _, _, nb_hist_arr = rec
                    ego_seq[i, slot] = nb_hist_arr
                    ego_ages[i, slot] = min(2.0, float(now - sampled) / 30.0)
    return ego_seq, ego_ages


def run_episode(
    data_dir: Path,
    flow_filename: str,
    model,
    arch: str,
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
    """Run one CityFlow episode on exact my_paper 35s physics & causal delayed channels."""
    import cityflow
    import torch

    t0 = time.monotonic()
    net = json.loads((data_dir / "roadnet.json").read_text(encoding="utf-8"))
    flows = json.loads((data_dir / flow_filename).read_text(encoding="utf-8"))
    planned_vehicles = sum(1 for f in flows if float(f["startTime"]) < seconds)
    topo = RoadnetTopology(net)

    use_delay = arch == "delaylight"
    history_len = 4 if use_delay else 1
    feat_dim = 44 if use_delay else 32

    tmp_cleanup = False
    if work_dir is None:
        work_dir = Path("/tmp") / f"exp021_ep_{seed}_{os.getpid()}_{int(time.time()*1000)}"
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
    for i, a in enumerate(topo.agents):
        eng.set_tl_phase(a, 1)

    link_ch = GenericChannel(delay_min, delay_max, seed + 100003)
    node_ch = GenericChannel(delay_min, delay_max, seed + 200003)
    act_rng = random.Random(seed + 300003)

    zero_feat = np.zeros((feat_dim,), dtype=np.float32)
    node_hist = [deque([zero_feat.copy() for _ in range(history_len)], maxlen=history_len) for _ in range(N)]

    # Metrics accumulators (exact realworld.py canonical definitions)
    spillback_lane_s = 0
    vehicle_stopped_s: Dict[str, int] = defaultdict(int)
    actual_entry: Dict[str, int] = {}
    completed_map: Dict[str, int] = {}
    seen_all: set = set()
    previous_all: set = set()
    decision_ages: List[float] = []
    total_decisions = 0
    total_switches = 0

    transitions: Optional[List[tuple]] = [] if collect_transitions else None
    last_ego_s = None
    last_age_s = None
    last_act = None

    model.eval()
    for t in range(seconds):
        # 1. Finish any 5s phase-0 transition due at t
        for i, a in enumerate(topo.agents):
            if pending_target[i] is not None and t >= pending_until[i]:
                cur_phases[i] = pending_target[i]
                eng.set_tl_phase(a, cur_phases[i])
                pending_target[i] = None

        # 2. Read local state from CityFlow
        lane_vehicles = eng.get_lane_vehicles()
        speeds = eng.get_vehicle_speed()
        distances = eng.get_vehicle_distance()
        is_decision = (t % 35 == 0)
        need_eval_metrics = (not collect_transitions) and (t >= warmup)
        waiting, running, stopped_pos = compute_lane_100m_counts(
            topo,
            lane_vehicles,
            speeds,
            distances,
            need_running=is_decision,
            need_stopped_pos=need_eval_metrics,
        )

        # 3. Emit 1 Hz link messages (road waiting sum) & deliver due messages
        for r in topo.internal_roads:
            w_sum = sum(waiting.get(lid, 0) for lid in topo.lanes[r])
            link_ch.send(r, t, w_sum)
        link_ch.deliver(t)

        # 4. At decision boundary (every 35s), emit node histories, deliver, & choose actions
        if is_decision:
            feats, mean_age, local_q = extract_node_features(
                topo, cur_phases, prev_actions, waiting, running, link_ch, t, use_delay
            )
            if t >= warmup:
                decision_ages.append(mean_age)
            for i in range(N):
                node_hist[i].append(feats[i])
                node_ch.send(f"node_{i}", t, np.stack(list(node_hist[i]), axis=0))
            node_ch.deliver(t)

            ego_seq, ego_ages = assemble_ego_inputs(topo, node_hist, node_ch, t, history_len, feat_dim)

            # Record previous transition (reward = -0.25 * current local_q, matching CoLight)
            if collect_transitions and last_ego_s is not None:
                rew = -0.25 * local_q
                transitions.append((last_ego_s, last_age_s, last_act, rew, ego_seq, ego_ages, 0.0))

            with torch.no_grad():
                t_seq = torch.from_numpy(ego_seq).to(device)
                t_age = torch.from_numpy(ego_ages).to(device)
                q_vals = model(t_seq, t_age).cpu().numpy()

            actions = np.argmax(q_vals, axis=1)
            if epsilon > 0.0:
                for i in range(N):
                    if act_rng.random() < epsilon:
                        actions[i] = act_rng.randint(0, 3)

            for i, a in enumerate(topo.agents):
                target_phase = int(actions[i]) + 1
                prev_actions[i] = int(actions[i])
                total_decisions += 1
                if target_phase != cur_phases[i]:
                    total_switches += 1
                    eng.set_tl_phase(a, 0)
                    pending_target[i] = target_phase
                    pending_until[i] = t + 5

            if collect_transitions:
                last_ego_s = ego_seq
                last_age_s = ego_ages
                last_act = actions.copy()
        else:
            # Non-decision seconds: still deliver any delayed node messages due at t
            node_ch.deliver(t)

        # 5. Record canonical spillback & vehicle stopped time (t >= warmup, exact realworld.py match)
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

        # 6. Step CityFlow 1 second & track completions (exact realworld.py match)
        eng.next_step()
        active_now = set(eng.get_vehicles(include_waiting=False))
        all_ids = set(eng.get_vehicles(include_waiting=True))
        for v in active_now:
            actual_entry.setdefault(v, t + 1)
        for v in previous_all - all_ids:
            completed_map[v] = t + 1
        seen_all.update(all_ids)
        previous_all = all_ids

    # Terminal transition for RL buffer
    if collect_transitions and last_ego_s is not None:
        lane_vehicles = eng.get_lane_vehicles()
        speeds = eng.get_vehicle_speed()
        distances = eng.get_vehicle_distance()
        waiting, running, _ = compute_lane_100m_counts(topo, lane_vehicles, speeds, distances)
        feats, _, local_q = extract_node_features(
            topo, cur_phases, prev_actions, waiting, running, link_ch, seconds, use_delay
        )
        for i in range(N):
            node_hist[i].append(feats[i])
        ego_seq, ego_ages = assemble_ego_inputs(topo, node_hist, node_ch, seconds, history_len, feat_dim)
        rew = -0.25 * local_q
        transitions.append((last_ego_s, last_age_s, last_act, rew, ego_seq, ego_ages, 1.0))

    # Exact vehicle conservation check (matching realworld.py line 372)!
    active_end = set(eng.get_vehicles(include_waiting=False))
    entry_buffer = len(previous_all - active_end)
    completed = len(completed_map)
    assert completed + len(previous_all) == planned_vehicles == len(seen_all), (
        f"Conservation violated: completed={completed} + rem={len(previous_all)} "
        f"!= planned={planned_vehicles} / seen={len(seen_all)}"
    )

    all_stopped_samples = [vehicle_stopped_s.get(v, 0) for v in seen_all]
    p95 = percentile(all_stopped_samples, 0.95) if all_stopped_samples else 0.0
    completed_travel_times = [float(ct - actual_entry[v]) for v, ct in completed_map.items()]
    mean_tt = float(sum(completed_travel_times) / len(completed_travel_times)) if completed_travel_times else 0.0

    if tmp_cleanup:
        shutil.rmtree(work_dir, ignore_errors=True)

    summary = {
        "arch": arch,
        "delay_min": int(delay_min),
        "delay_max": int(delay_max),
        "seed": int(seed),
        "simulation_seconds": int(seconds),
        "warmup_seconds": int(warmup),
        "planned_vehicles": int(planned_vehicles),
        "completed_vehicles": int(completed),
        "active_end_vehicles": int(len(active_end)),
        "entry_buffer_end_vehicles": int(entry_buffer),
        "conservation_exact": True,
        "continuous_spillback_lane_seconds": int(spillback_lane_s),
        "all_observed_vehicle_stopped_p95_s": round(float(p95), 4),
        "completed_mean_network_travel_s": round(mean_tt, 4),
        "mean_message_age_at_decision_s": round(
            float(sum(decision_ages) / len(decision_ages)) if decision_ages else 0.0, 4
        ),
        "total_decisions": int(total_decisions),
        "total_switches": int(total_switches),
        "link_messages_delivered": int(link_ch.delivered),
        "link_messages_rejected_out_of_order": int(link_ch.rejected),
        "node_messages_delivered": int(node_ch.delivered),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    return summary, transitions


import os  # noqa: E402
