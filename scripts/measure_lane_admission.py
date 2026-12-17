"""Replay archived signal schedules to recover the receiving lane of each road entry."""
import csv
import gzip
import hashlib
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "results/experiment_008/ny_receiving_v2"
OLD = ROOT / "results/experiment_009/entry_ny_v1"
RUN = ROOT / "results/experiment_010/ny_admission_v1"


def records(path):
    with gzip.open(path, "rt", newline="") as stream:
        yield from csv.DictReader(stream)


def measure(name):
    import cityflow
    case = (PRE / "training_cases" / name if name.startswith("learn_") else
            OLD / "evaluation/cases/original_seed11_future_D10")
    folder = RUN / "measurement" / name
    folder.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((case / "cityflow_config.json").read_bytes())
    for key in ("roadnetLogFile", "replayLogFile"):
        cfg[key] = str(folder / Path(cfg[key]).name)
    engine_config = folder / "cityflow_config.json"
    engine_config.write_text(json.dumps(cfg))
    net = json.loads((Path(cfg["dir"]) / cfg["roadnetFile"]).read_bytes())
    nodes = {n["id"]: n for n in net["intersections"]}
    internal = [r["id"] for r in net["roads"] if all(not nodes[r[k]]["virtual"] for k in ("startIntersection","endIntersection"))]
    roads = {r: i for i, r in enumerate(internal)}
    lane_names = [f"{r}_{i}" for r in internal for i in range(3)]
    length = {}
    for r in net["roads"]:
        distance = sum(math.hypot(b["x"]-a["x"], b["y"]-a["y"]) for a,b in zip(r["points"],r["points"][1:]))
        length[r["id"]] = distance - sum(nodes[r[key]]["width"] for key in ("startIntersection","endIntersection"))
    incoming = {}
    for a, node in nodes.items():
        if node["virtual"]:
            continue
        for phase, table in enumerate(node["trafficLight"]["lightphases"]):
            sources = defaultdict(set)
            for idx in table["availableRoadLinks"]:
                link = node["roadLinks"][idx]
                if link["endRoad"] not in roads:
                    continue
                for ll in link["laneLinks"]:
                    target = 3*roads[link["endRoad"]]+ll["endLaneIndex"]
                    sources[link["startRoad"],ll["startLaneIndex"]].add(target)
            incoming[a,phase] = [(f"{r}_{k}",length[r]-20,list(targets)) for (r,k),targets in sources.items()]
    schedule = defaultdict(list)
    for row in records(case / "decisions.csv.gz"):
        if row["phase_before"] != row["action"]:
            t = int(row["time_s"])
            schedule[t].append((row["intersection"],0))
            schedule[t+5].append((row["intersection"],int(row["action"])))
    events = iter(records(case / "boundary_events.csv.gz"))
    event = next(events,None)
    network = iter(records(case / "network.csv.gz"))
    engine = cityflow.Engine(str(engine_config),thread_num=1)
    native = {a:1 for a,n in nodes.items() if not n["virtual"]}
    since = dict.fromkeys(native,0)
    for a in native:
        engine.set_tl_phase(a,1)
    indices = np.arange(len(lane_names))
    hist = np.zeros((len(indices),2,4,16),dtype=np.int32)
    counts = np.zeros_like(indices)
    matched = windows = 0
    blocked = opportunity = None
    for t in range(3600):
        for a,p in schedule[t]:
            native[a],since[a] = p,t
            engine.set_tl_phase(a,p)
        lanes = engine.get_lane_vehicles()
        while event and int(event["time_s"])==t:
            road = event["road"]
            ids = set(json.loads(event["entered_ids"]))
            if road in roads and ids:
                recovered = set()
                for k in range(3):
                    found = ids.intersection(lanes[road+"_"+str(k)])
                    assert not recovered.intersection(found)
                    recovered.update(found)
                    counts[3*roads[road]+k] += len(found)
                assert recovered==ids,(name,t,road,ids-recovered)
                matched += len(ids)
            event = next(events,None)
        if t>=600 and t%5==0:
            if blocked is not None:
                assert counts.max()<hist.shape[-1]
                hist[indices,blocked,opportunity,counts] += 1
                windows += 1
            counts.fill(0)
            speed,position = engine.get_vehicle_speed(),engine.get_vehicle_distance()
            blocked = np.fromiter((any(v in speed and speed[v]<.1 and position[v]<=20 for v in lanes[lane])
                                   for lane in lane_names),dtype=np.int8,count=len(indices))
            opportunity = np.zeros(len(indices),dtype=np.int8)
            for a,phase in native.items():
                settled = t-since[a]>=5
                for lane,lower,targets in incoming[a,phase]:
                    demand = any(v in speed and speed[v]<.1 and position[v]>=lower for v in lanes[lane])
                    group = (3 if settled else 2) if demand else 1
                    opportunity[targets] = np.maximum(opportunity[targets],group)
        engine.next_step()
        expected = next(network)
        if t%5==4:
            assert len(engine.get_vehicles(False))==int(expected["active"]),(name,t,"active")
            assert len(engine.get_vehicles(True))==int(expected["active"])+int(expected["entry_buffer"])
    assert windows==599 and event is None and np.all(hist.sum(axis=(1,2,3))==windows)
    np.savez_compressed(folder/"windows.npz",lanes=lane_names,hist=hist)
    result = dict(episode=name,matched_internal_entries=matched,windows_per_lane=windows,lanes=len(indices),
                  checked_network_frames=720,demand_sha256=hashlib.sha256((Path(cfg["dir"])/cfg["flowFile"]).read_bytes()).hexdigest(),
                  summary=json.loads((case/"summary.json").read_bytes())["completed_vehicles"])
    (folder/"verification.json").write_text(json.dumps(result,indent=2))
    print(name,matched,windows,flush=True)


if __name__ == "__main__":
    names = [f"learn_{i}" for i in range(8)]+["original_high_D10"]
    with ProcessPoolExecutor(max_workers=9) as pool:
        list(pool.map(measure,[name for name in names if not (RUN/"measurement"/name/"verification.json").exists()]))
