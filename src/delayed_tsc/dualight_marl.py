"""Experiment 022B: AAMAS 2024 DuaLight architecture adapted to exact my_paper 35s CityFlow & causal delays.

Faithfully implements the dual-knowledge architecture from:
  Lu et al., "DuaLight: Enhancing Traffic Signal Control by Leveraging Scenario-Specific
  and Scenario-Shared Knowledge", AAMAS 2024 (official vendor/external/DuaLight/tsc/multi_agent/model.py):
    1. Feature-wise Sigmoid Encoders + Scenario-Specific Experiential Weighting (feature-wise &
       neighbor-distance / direction-aware weighting).
    2. Scenario-Shared 4-head GATLayer with neighbor mask + dual-branch concatenation
       [agent_embed, neighbor_gat_embed] -> Q-head (4 green phases).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def compute_neighbor_distances(topo) -> Tuple[np.ndarray, np.ndarray]:
    """Compute normalized spatial distances [N, 4] (in km) and missing masks [N, 4] for 4 neighbor slots."""
    N = topo.num_agents
    nodes = topo.nodes
    dists = np.zeros((N, 4), dtype=np.float32)
    masks = np.ones((N, 4), dtype=np.float32)  # 1.0 = missing/masked, 0.0 = valid neighbor
    for i, a in enumerate(topo.agents):
        pa = nodes[a]["point"]
        for slot in range(4):
            if topo.ego_is_neighbor[i, slot + 1] > 0.5:
                nb_idx = int(topo.ego_indices[i, slot + 1])
                pb = nodes[topo.agents[nb_idx]]["point"]
                d_m = math.hypot(pb["x"] - pa["x"], pb["y"] - pa["y"])
                dists[i, slot] = float(d_m) / 1000.0
                masks[i, slot] = 0.0
    return dists, masks


def build_dualight_network(device: str = "cpu"):
    """Build PyTorch AAMAS 2024 DuaLight Q-Network compatible with run_episode's (ego_seq, ego_ages) API.

    Note: `ego_seq` has shape [B, 5, 1, 32] (slot 0 = self, slots 1..4 = delayed neighbors)
          `ego_ages` is repurposed here as optional metadata (unused by vanilla DuaLight;
          neighbor distances & masks are packed cleanly via `ego_meta` or passed inside forward!).
    To keep 100% compatibility with `run_episode` AND faithfully feed DuaLight's exact neighbor
    distance & missing-neighbor mask, `DualLightQNet.forward(ego_seq, ego_dists_and_masks)` accepts:
      - ego_seq:   [B, 5, 1, 32]  (cur_phase 8d, efficient_pressure 12d, running_queues 12d)
      - ego_aux:   [B, 5]         (slot 0 = 0.0; slots 1..4 = neighbor_dist_km if valid else -1.0)
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DuaLightGATLayer(nn.Module):
        """Matches vendor/external/DuaLight/tsc/multi_agent/model.py GATLayer."""

        def __init__(self, agent_size: int = 128, neigh_size: int = 128, num_head: int = 4, mid_size: int = 32):
            super().__init__()
            self.num_head = num_head
            self.mid_size = mid_size
            self.agent_repr = nn.Sequential(nn.Linear(agent_size, num_head * mid_size), nn.ReLU())
            self.neigh_repr = nn.Sequential(nn.Linear(neigh_size, num_head * mid_size), nn.ReLU())
            self.neigh_hidden_repr = nn.Sequential(nn.Linear(neigh_size, num_head * mid_size), nn.ReLU())
            self.out_fc = nn.Sequential(nn.Linear(num_head * mid_size, agent_size), nn.ReLU())

        def forward(self, agent: torch.Tensor, neighbor: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
            B = agent.shape[0]
            q = self.agent_repr(agent).reshape(B, 1, self.num_head, self.mid_size).permute(0, 2, 1, 3)  # [B, H, 1, D]
            k = self.neigh_repr(neighbor).reshape(B, 4, self.num_head, self.mid_size).permute(0, 2, 1, 3)  # [B, H, 4, D]
            v = self.neigh_hidden_repr(neighbor).reshape(B, 4, self.num_head, self.mid_size).permute(0, 2, 1, 3)

            att = torch.matmul(q, k.transpose(-2, -1)).squeeze(2) / math.sqrt(self.mid_size)  # [B, H, 4]
            mask_h = neighbor_mask.unsqueeze(1)  # [B, 1, 4] (1.0 where missing)
            att_score = torch.softmax(mask_h * (-1e8) + att, dim=-1)
            att_score = (1.0 - mask_h) * att_score
            out = (att_score.unsqueeze(-1) * v).sum(dim=2).reshape(B, -1)  # [B, H*D]
            return self.out_fc(out)

    class DuaLightQNet(nn.Module):
        """AAMAS 2024 DuaLight: Scenario-Specific Experiential Weights + Scenario-Shared GAT."""

        def __init__(self):
            super().__init__()
            self.arch_name = "dualight"
            self.history_len = 1
            self.feat_dim = 32

            # 1. Per-stream Sigmoid feature encoders (DuaLight ModelBody design)
            self.fc_phase = nn.Sequential(nn.Linear(8, 32), nn.Sigmoid())
            self.fc_pressure = nn.Sequential(nn.Linear(12, 48), nn.Sigmoid())
            self.fc_running = nn.Sequential(nn.Linear(12, 48), nn.Sigmoid())
            # 2. Scenario-Specific Experiential Feature-wise Weight Module
            self.exp_feature_gate = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 128),
                nn.Sigmoid(),
            )
            # 3. Neighbor distance + 4-direction one-hot experiential context
            self.fc_nei_dis = nn.Sequential(nn.Linear(1, 8), nn.Sigmoid())
            self.register_buffer("dir_eye", torch.eye(4, dtype=torch.float32))
            self.neigh_fc = nn.Sequential(nn.Linear(128 + 8 + 4, 128), nn.ReLU())
            self.agent_fc = nn.Sequential(nn.Linear(128, 128), nn.ReLU())

            # 4. Scenario-Shared 4-head GAT + Dual-Branch Concatenation [agent, neighbor] -> 256 -> Q(4)
            self.gat = DuaLightGATLayer(agent_size=128, neigh_size=128, num_head=4, mid_size=32)
            self.q_head = nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 4),
            )

        def encode_node(self, x32: torch.Tensor) -> torch.Tensor:
            e_p = self.fc_phase(x32[..., 0:8])
            e_pr = self.fc_pressure(x32[..., 8:20])
            e_r = self.fc_running(x32[..., 20:32])
            raw = torch.cat([e_p, e_pr, e_r], dim=-1)  # [..., 128]
            gate = self.exp_feature_gate(raw)
            return raw * (0.5 + gate)

        def forward(self, ego_seq: torch.Tensor, ego_aux: torch.Tensor) -> torch.Tensor:
            """
            ego_seq: [B, 5, 1, 32]
            ego_aux: [B, 5] where slots 1..4 store neighbor distance in km (>=0) or -1.0 if missing.
            """
            B = ego_seq.shape[0]
            x = ego_seq[:, :, -1, :]  # [B, 5, 32]
            enc = self.encode_node(x)  # [B, 5, 128]
            self_enc = self.agent_fc(enc[:, 0, :])  # [B, 128]

            nb_dist = ego_aux[:, 1:5]  # [B, 4]
            nb_mask = (nb_dist < 0.0).float()  # 1.0 where missing
            nb_dist_clean = torch.clamp(nb_dist, min=0.0).unsqueeze(-1)  # [B, 4, 1]
            dis_emb = self.fc_nei_dis(nb_dist_clean)  # [B, 4, 8]
            dir_emb = self.dir_eye.unsqueeze(0).expand(B, 4, 4)  # [B, 4, 4]

            nb_in = torch.cat([enc[:, 1:5, :], dis_emb, dir_emb], dim=-1)  # [B, 4, 140]
            nb_emb = self.neigh_fc(nb_in)  # [B, 4, 128]

            nb_agg = self.gat(self_enc, nb_emb, nb_mask)  # [B, 128]
            dual_emb = torch.cat([self_enc, nb_agg], dim=-1)  # [B, 256]
            return self.q_head(dual_emb)

    return DuaLightQNet().to(device)
