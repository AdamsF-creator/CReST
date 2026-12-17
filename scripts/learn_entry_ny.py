"""Causal entrance-risk datasets from separate NY learning episodes; no test tuning."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from delayed_tsc.core import Message, Outgoing
from delayed_tsc.entry_receiving import features, probabilities
from delayed_tsc.realworld import save_json, sha
PREVIOUS = ROOT / "results/experiment_008/ny_receiving_v2"
RUN = ROOT / "results/experiment_009/entry_ny_v1"


def rows(path):
    with gzip.open(path, "rt", newline="") as file:
        yield from csv.DictReader(file)


def prepare_context():
    cfg = json.loads((PREVIOUS / "learning_base.json").read_bytes())
    net = json.loads(Path(cfg["source_roadnet"]).read_bytes())
    nodes = {n["id"]: n for n in net["intersections"]}
    roads = {r["id"]: r for r in net["roads"]}
    begins, eligible = {}, defaultdict(set)
    for node in nodes.values():
        for link in node["roadLinks"]:
            begins[link["startRoad"], link["endRoad"]] = sorted({ll["startLaneIndex"] for ll in link["laneLinks"]})
            for ll in link["laneLinks"]:
                eligible[f"{link['startRoad']}_{ll['startLaneIndex']}|{link['endRoad']}"].add(ll["endLaneIndex"])
    demands = defaultdict(lambda: np.zeros(3, dtype=float))
    for i in range(6):
        flow = json.loads((PREVIOUS / f"training_demands/learn_{i}/original.json").read_bytes())
        for f in flow:
            route = f["route"]
            for j in range(1, len(route)):
                before, road = route[j-1], route[j]
                targets = begins[road, route[j+1]] if j+1 < len(route) else list(range(3))
                demands[before, road][targets] += 1 / len(targets)
    routing = {}
    for key, valid in eligible.items():
        lane, road = key.split("|")
        before = lane.rsplit("_", 1)[0]
        prior = np.asarray([demands[before, road][k] + 1 if k in valid else 0 for k in range(3)])
        routing[key] = (prior / prior.sum()).tolist()
    save_json(RUN / "context.json", dict(routing=routing,
        service_masks=json.loads((PREVIOUS / "service_masks.json").read_bytes()),
        training_manifest_sha256=sha(PREVIOUS / "learning_manifest.json"),
        routing_description="Fixed training-demand next-turn proportions; legal laneLink restriction; add-one smoothing"))


def cache_episode(i):
    target = RUN / "learning_cache" / f"learn_{i}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    original = dict(np.load(PREVIOUS / f"learning_cache/learn_{i}.npz"))
    roads = set(original["roads"])
    entrance = {road: np.zeros((3600, 3), dtype=np.int16) for road in roads}
    for row in rows(PREVIOUS / f"training_cases/learn_{i}/detector_audit.csv.gz"):
        if row["road"] in roads:
            entrance[row["road"]][int(row["time_s"])] = [sum(p <= 20 for p in ps) for ps in json.loads(row["lane_stopped_positions"])]
    payload = {"roads": original["roads"]}
    for road in roads:
        payload["c_" + road] = original["c_" + road]
        payload["p_" + road] = original["p_" + road]
        payload["e_" + road] = entrance[road]
        assert np.all((np.max(entrance[road], axis=1) > 0) == original["c_" + road][:, 5].astype(bool))
    np.savez_compressed(target, **payload)
    print("CACHE", i, flush=True)


def datasets():
    calibration = json.loads((RUN / "context.json").read_bytes())
    masks = calibration["service_masks"]
    cfg = json.loads((PREVIOUS / "learning_base.json").read_bytes())
    import math
    net = json.loads(Path(cfg["source_roadnet"]).read_bytes())
    nodes = {n["id"]: n for n in net["intersections"]}
    capacities = {road["id"]: max(1, math.floor((sum(math.hypot(b["x"]-a["x"], b["y"]-a["y"]) for a,b in zip(road["points"], road["points"][1:]))
                    - nodes[road["startIntersection"]]["width"] - nodes[road["endIntersection"]]["width"]) / 7.5) * 3) for road in net["roads"]}
    for split, episodes in (("train", range(6)), ("validation", range(6, 8))):
        n = len(episodes) * 42 * 64 * 4 * 3 * 4
        x = np.empty((n, 2, 38), dtype=np.float32)
        y = np.empty(n, dtype=np.float32)
        current = np.empty(n, dtype=np.float32)
        index = 0
        for i in episodes:
            data = dict(np.load(RUN / f"learning_cache/learn_{i}.npz"))
            for road in data["roads"]:
                c, p, e = (data[prefix + road] for prefix in ("c_", "p_", "e_"))
                for t in range(630, 3565, 70):
                    for age in (0, 5, 10, 30):
                        s = t - age
                        def message(k):
                            return Message(str(road), k, k, k, k + age, int(c[k, 1]), int(p[k, 0]), int(p[k, 1]), tuple(c[k, 2:5]))
                        item = Outgoing(str(road), capacities[road], int(c[t, 0]), int(c[s, 0]), message(s), bool(c[t, 5]), False,
                            message(s-10), tuple(e[t]), ((t-20, tuple(e[t-20])), (t-10, tuple(e[t-10]))))
                        for lane in range(3):
                            for h in (5, 10, 20, 35):
                                x[index] = features(item, t, masks, lane, h)
                                y[index] = e[t+h, lane] > 0
                                current[index] = e[t, lane] > 0
                                index += 1
            print("FEATURES", split, i, index, flush=True)
        assert index == n
        target = RUN / "learning"
        target.mkdir(exist_ok=True)
        np.savez_compressed(target / (split + ".npz"), x=x, y=y, current=current)
    save_json(RUN / "learning/data_provenance.json", dict(context_sha256=sha(RUN / "context.json"),
        episode_cache_sha256={p.name: sha(p) for p in (RUN / "learning_cache").glob("*.npz")},
        train_episodes=list(range(6)), validation_episodes=[6, 7], ages=[0,5,10,30], horizons=[5,10,20,35]))


def train(kind):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(20261210)
    rng = np.random.RandomState(20261210)
    data = {s: dict(np.load(RUN / "learning" / (s + ".npz"))) for s in ("train", "validation")}
    if kind == "local":
        for d in data.values():
            d["x"] = d["x"][:, :, 22:].copy()
    tensors = {s: {k: torch.tensor(v) for k,v in d.items()} for s,d in data.items()}
    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(16 if kind == "local" else 38, 16, batch_first=True)
            self.head = nn.Linear(16, 1)
        def forward(self, x):
            return self.head(self.gru(x)[0][:, -1]).squeeze(-1)
    model = Predictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    best, state, history = float("inf"), None, []
    training, validation = tensors["train"], tensors["validation"]
    for epoch in range(40):
        order = rng.permutation(len(training["y"]))
        model.train()
        for start in range(0, len(order), 2048):
            idx = order[start:start+2048]
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(training["x"][idx]), training["y"][idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(validation["x"][start:start+8192]).sigmoid() for start in range(0,len(validation["y"]),8192)]).numpy()
        squared = (pred-data["validation"]["y"])**2
        initial = data["validation"]["current"] > 0
        metric = float(.5*(squared[initial].mean()+squared[~initial].mean()))
        history.append(dict(epoch=epoch+1, balanced_brier=metric, brier=float(squared.mean())))
        if metric < best:
            best, state = metric, {k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch % 5 == 0:
            print(kind, epoch+1, metric, flush=True)
    model.load_state_dict(state)
    with torch.no_grad():
        pred = torch.cat([model(validation["x"][start:start+8192]).sigmoid() for start in range(0,len(validation["y"]),8192)]).numpy()
    state = model.state_dict()
    weights = dict(ih=state["gru.weight_ih_l0"].numpy(), hh=state["gru.weight_hh_l0"].numpy(),
        bi=state["gru.bias_ih_l0"].numpy(), bh=state["gru.bias_hh_l0"].numpy(), out=state["head.weight"].numpy()[0], bias=state["head.bias"].numpy()[0])
    parity = float(np.max(np.abs(probabilities(data["validation"]["x"][:1000],weights)-pred[:1000])))
    assert parity < 1e-5
    folder = RUN / "models" / kind
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder / "weights.npz", **weights)
    metrics = {}
    for label, mask in (("all",np.ones(len(pred),dtype=bool)),("initial_blocked",initial),("initial_clear",~initial)):
        metrics[label] = dict(samples=int(mask.sum()), brier=float(np.mean((pred[mask]-data["validation"]["y"][mask])**2)),
            persistence_brier=float(np.mean((data["validation"]["current"][mask]-data["validation"]["y"][mask])**2)))
    save_json(folder / "model.json", dict(kind=kind, architecture=f"GRU({16 if kind=='local' else 38},16),2 steps,sigmoid",
        training_samples=len(training["y"]), validation_samples=len(validation["y"]), metrics=metrics,
        selected_balanced_brier=best, numpy_torch_max_error=parity, weights_sha256=sha(folder / "weights.npz"),
        training_sha256=sha(RUN / "learning/train.npz"), validation_sha256=sha(RUN / "learning/validation.npz"),
        context_sha256=sha(RUN / "context.json"), training_seed=20261210))
    save_json(folder / "training_history.json", history)
    print("MODEL", kind, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cache", "data", "train"))
    parser.add_argument("--kind", choices=("local", "full"), default="full")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if args.stage == "cache":
        prepare_context()
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(cache_episode,i) for i in range(8)]
            for future in as_completed(futures):
                future.result()
    elif args.stage == "data":
        datasets()
    else:
        train(args.kind)
