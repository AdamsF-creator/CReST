"""Experiment 004: compare delayed and timely MP choices on identical road states."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import tempfile
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "results/experiment_003/cross_city_v1"
OUTPUT = ROOT / "results/experiment_004"
CITIES = ("Jinan", "Hangzhou", "NY_double", "NY_triple")
SEEDS = (11, 42, 1024)
GROUPS = ("growing", "stable", "clearing")
CAP = 24


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with gzip.open(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def save(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def road_layout(net):
    nodes = {n["id"]: n for n in net["intersections"]}
    roads = {r["id"]: r for r in net["roads"]}
    incoming, exits, lane_map, lengths = {}, {}, {}, {}
    for name, road in roads.items():
        points = road["points"]
        lengths[name] = (sum(math.hypot(b["x"]-a["x"], b["y"]-a["y"])
                             for a, b in zip(points, points[1:]))
                         - nodes[road["startIntersection"]]["width"]
                         - nodes[road["endIntersection"]]["width"])
        lane_map[name] = [f"{name}_{i}" for i in range(len(road["lanes"]))]
    for node, spec in nodes.items():
        if spec["virtual"]:
            continue
        incoming[node] = [r for r in roads if roads[r]["endIntersection"] == node]
        controlled = set()
        for phase in spec["trafficLight"]["lightphases"][1:5]:
            for i in phase["availableRoadLinks"]:
                link = spec["roadLinks"][i]
                road = link["endRoad"]
                if link["type"] != "turn_right" and not nodes[roads[road]["endIntersection"]]["virtual"]:
                    controlled.add(road)
        exits[node] = sorted(controlled)
    return incoming, exits, lane_map, lengths


def read_queues(case, roads):
    # A compact per-road array also supplies the independent factual validation series.
    queues = {road: array("H") for road in roads}
    with gzip.open(case / "counters.csv.gz", "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert header[0:2] == ["time_s", "road"] and header[5] == "detector_queue"
        for row in reader:
            series = queues[row[1]]
            assert len(series) == int(row[0])
            series.append(sum(map(int, row[5][1:-1].split(","))))
    assert all(len(q) == 3600 for q in queues.values())
    return queues


def select(case, city, seed, exits, queues):
    schedule, candidates, counts, mixed = defaultdict(dict), defaultdict(list), Counter(), Counter()
    excluded = 0
    for r in rows(case / "decisions.csv.gz"):
        t, node = int(r["time_s"]), r["intersection"]
        before, action, ref = (int(r[k]) for k in ("phase_before", "action", "reference_action"))
        schedule[t][node] = (before, action)
        if not 600 <= t <= 3565:
            continue
        if not exits[node]:
            excluded += 1
            continue
        packets = {o["road"]: o["message"] for o in json.loads(r["input_json"])["outgoing"]}
        changes = {}
        for road in exits[node]:
            packet = packets[road]
            assert packet["sampled_at"] == t-10
            old = sum(packet["detector_queues"])
            assert old == queues[road][t-10]
            changes[road] = queues[road][t] - old
        road = min(changes, key=lambda key: (-abs(changes[key]), key))
        delta = changes[road]
        group = "growing" if delta >= 2 else "clearing" if delta <= -2 else "stable"
        counts[group] += 1
        both = min(changes.values()) <= -2 and max(changes.values()) >= 2
        mixed[group] += both
        if action != ref:
            key = f"exp004-v1/{city}/{seed}/{t}/{node}"
            candidates[group].append(dict(city=city, seed=seed, group=group, t=t, node=node,
                road=road, delta=delta, mixed=int(both), phase_old=action, phase_timely=ref,
                rank=hashlib.sha256(key.encode()).hexdigest()))
    stats, selected = [], defaultdict(list)
    for group in GROUPS:
        pool = sorted(candidates[group], key=lambda e: e["rank"])
        for event in pool[:CAP]:
            selected[event["t"]].append(event)
        stats.append(dict(city=city, seed=seed, group=group, eligible=counts[group],
                          mixed=mixed[group], disagreements=len(pool), sampled=min(CAP, len(pool))))
    assert sum(counts.values()) + excluded == 84 * len(exits)
    return schedule, stats, selected, excluded


def apply_choices(engine, actions, override=None):
    switched = {}
    for node, (before, factual) in actions.items():
        action = override[1] if override and node == override[0] else factual
        if action != before:
            switched[node] = action
            engine.set_tl_phase(node, 0)
    return switched


def finish_switch(engine, switched):
    for node, phase in switched.items():
        engine.set_tl_phase(node, phase)


def replay(engine, actions, targets, incoming, lanes, lengths, override=None):
    switched = apply_choices(engine, actions, override)
    series = {node: [] for node in targets}
    for offset in range(35):
        if offset == 5:
            finish_switch(engine, switched)
        raw = engine.get_lane_vehicles()
        speed = engine.get_vehicle_speed()
        position = engine.get_vehicle_distance()
        for node in targets:
            n = 0
            for road in incoming[node]:
                vehicles = {v for lane in lanes[road] for v in raw[lane] if v in speed}
                n += sum(speed[v] < 0.1 and lengths[road] - position[v] <= 100 for v in vehicles)
            series[node].append(n)
        engine.next_step()
    return series


def run_case(job):
    import cityflow
    city, seed = job
    folder = OUTPUT / f"{city}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "verified.json").is_file():
        return (city, seed, "verified previously")
    provenance = load(PREVIOUS / "provenance.json")
    assert hashlib.sha256(Path(cityflow.__file__).read_bytes()).hexdigest() == provenance["cityflow_sha256"]
    source = Path(provenance["jinan"]) if city == "Jinan" else PREVIOUS / city
    case = source / "cases" / f"original_seed{seed}_MP_D10"
    verification = (load(case / "independent_verification.json")["result"] if city == "Jinan"
                    else load(case / "verified.json"))
    assert verification["status"] == "VERIFIED"
    cfg = load(case / "cityflow_config.json")
    net = load(Path(cfg["dir"]) / cfg["roadnetFile"])
    incoming, exits, lanes, lengths = road_layout(net)
    queues = read_queues(case, lanes)
    schedule, stats, selected, excluded = select(case, city, seed, exits, queues)
    save(folder / "strata.csv", stats)
    manifest = [event for t in sorted(selected) for event in selected[t]]
    save(folder / "sample.csv", manifest)
    print(city, seed, "selected", len(manifest), flush=True)
    results = []
    checkpoint = folder / "replays_in_progress.csv"
    done = set()
    if checkpoint.exists():
        with checkpoint.open(newline="", encoding="utf-8") as f:
            results = list(csv.DictReader(f))
        for result in results:
            done.add(result["rank"])
        assert len(done) == len(results) and done <= {e["rank"] for e in manifest}
    with tempfile.TemporaryDirectory(prefix="traffic_exp004_") as tmp:
        working = Path(tmp)
        cfg.update(roadnetLogFile=str(working/"roadnet.log"), replayLogFile=str(working/"replay.log"))
        config = working / "config.json"
        config.write_text(json.dumps(cfg))
        primary = cityflow.Engine(str(config), thread_num=1)
        for node in sorted(exits):
            primary.set_tl_phase(node, 1)
        snap = working / "checkpoint.json"
        for t in range(0, max(selected)+1, 35):
            assert int(primary.get_current_time()) == t and set(schedule[t]) == set(exits)
            actions = schedule[t]
            pending = [e for e in selected.get(t, ()) if e["rank"] not in done]
            if pending:
                primary.snapshot().dump(str(snap))
                # Independent engine per branch, restoring RNG and in-flight vehicles.
                def branch(targets, override=None):
                    engine = cityflow.Engine(str(config), thread_num=1)
                    engine.load_from_file(str(snap))
                    assert engine.get_current_time() == t
                    return replay(engine, actions, targets, incoming, lanes, lengths, override)
                factual = branch([e["node"] for e in pending])
                for event in pending:
                    node = event["node"]
                    expected = [sum(queues[r][s] for r in incoming[node]) for s in range(t,t+35)]
                    assert factual[node] == expected, (city, seed, t, node, factual[node], expected)
                    alternative = branch([node], (node,event["phase_timely"]))[node]
                    old, timely = sum(expected), sum(alternative)
                    results.append(dict(**event, old_queue_seconds=old, timely_queue_seconds=timely,
                                        old_minus_timely=old-timely))
                save(checkpoint, results)
            switched = apply_choices(primary, actions)
            for offset in range(35):
                if offset == 5:
                    finish_switch(primary, switched)
                primary.next_step()
    assert len(results) == len(manifest)
    save(folder / "replays.csv", results)
    if checkpoint.exists():
        checkpoint.unlink()
    verified = dict(sampled=len(results), verified_seconds=35*len(results),
                    excluded_no_internal_exit=excluded, implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    verified.update(protocol_sha256=hashlib.sha256((ROOT/"docs/experiment_004_protocol.md").read_bytes()).hexdigest())
    (folder / "verified.json").write_text(json.dumps(verified))
    return (city, seed, verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cities", nargs="+", choices=CITIES, default=CITIES)
    args = parser.parse_args()
    jobs = [(city, seed) for city in args.cities for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for outcome in pool.map(run_case, jobs):
            print(outcome, flush=True)
