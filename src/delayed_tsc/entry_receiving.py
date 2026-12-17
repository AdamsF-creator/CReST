"""Lane-specific entrance supply from local camera history and arrived messages."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np
from .core import estimated_count
from .crest import gru_features
from .receiving import batch_gru, departure_curves, free_service, select


@lru_cache(maxsize=8)
def load_model(path):
    import hashlib
    folder = Path(path)
    meta = json.loads((folder / "model.json").read_bytes())
    assert hashlib.sha256((folder / "weights.npz").read_bytes()).hexdigest() == meta["weights_sha256"]
    return dict(np.load(folder / "weights.npz")), meta


@lru_cache(maxsize=4)
def context(path):
    return json.loads(Path(path).read_bytes())


def features(item, now, masks, lane, horizon, local=False):
    assert len(item.entrance_lane_queues) == 3
    history = {int(t): q for t, q in item.entrance_history}
    assert all(t <= now for t in history)
    history[now] = item.entrance_lane_queues
    values, valid = [], []
    for t in (now - 20, now - 10, now):
        values.extend(float(v) / 4 for v in history.get(t, (0, 0, 0)))
        valid.append(float(t in history))
    tail = np.asarray(values + valid + [float(lane == k) for k in range(3)] + [horizon / 35], dtype=np.float32)
    extra = np.tile(tail, (2, 1))
    if local:
        return extra
    base = gru_features(item, now, masks) if item.message else np.zeros((2, 22), dtype=np.float32)
    return np.concatenate((base, extra), axis=1)


def probabilities(x, weights):
    # batch_gru returns softplus(logit); sigmoid(logit) = 1-exp(-softplus(logit)).
    return -np.expm1(-batch_gru(x, weights))


def risk_curves(view, controller, calibration):
    curves = {item.road: np.tile(np.asarray(item.entrance_lane_queues, dtype=float) > 0, (35, 1)).astype(float)
              for item in view.outgoing}
    if controller == "entry_static":
        return curves
    local = controller == "entry_local"
    weights, meta = load_model(os.environ["ENTRY_LOCAL_MODEL" if local else "ENTRY_FULL_MODEL"])
    items = [item for item in view.outgoing if not item.external_sink and (local or item.message)]
    if not items:
        return curves
    x = np.asarray([features(item, view.time, calibration["service_masks"], lane, h, local)
                    for item in items for lane in range(3) for h in (5, 10, 20, 35)])
    predictions = probabilities(x, weights).reshape(len(items), 3, 4)
    for j, item in enumerate(items):
        for lane in range(3):
            current = float(item.entrance_lane_queues[lane] > 0)
            # Five-second local gate shared by every predictive variant; no immediate learned override.
            curves[item.road][:, lane] = np.interp(np.arange(1, 36), [0, 5, 10, 20, 35],
                [current, current, *predictions[j, lane, 1:]])
    return curves


def lane_rollout(view, movements, counts, road_curves, risks, phase, routing, fast=True):
    items = {item.road: item for item in view.outgoing}
    demand = {lane: float(q) for lane, q, wait in view.queues}
    background = {lane: road for lane, road, q in view.background}
    demand.update({lane: float(q) for lane, road, q in view.background})
    routes = defaultdict(set)
    for lane, road in movements:
        routes[lane].add(road)
    all_routes = {lane: (road,) for lane, road in background.items()}
    all_routes.update({lane: tuple(sorted(roads)) for lane, roads in routes.items()})
    if fast:
        rates = defaultdict(float)
        for lane, destinations in all_routes.items():
            for road in destinations:
                for idx, share in enumerate(routing[lane + "|" + road]):
                    rates[road, idx] += min(demand[lane], .5) * share / len(destinations)
        if all(rate <= float(np.min(.5 * (1 - .9 * risks[road][:, idx]))) + 1e-12
               for (road, idx), rate in rates.items()):
            unblocked = replace(view, outgoing=tuple(replace(item, entrance_stopped=False) for item in view.outgoing))
            result = free_service(unblocked, movements, counts, phase, False)
            if result is not None:
                return result
    remaining, served, n = dict(demand), dict.fromkeys(demand, 0.), dict(counts)
    target_remaining = {(lane, road, idx): demand[lane] * share / len(destinations)
                        for lane, destinations in all_routes.items() for road in destinations
                        for idx, share in enumerate(routing[lane + "|" + road])}
    accepted = blocked = right = score = 0.
    for h in range(35):
        active = {lane: (road,) for lane, road in background.items()}
        if phase == view.phase or h >= 5:
            active.update({lane: tuple(sorted(roads)) for lane, roads in routes.items()})
        requests = defaultdict(list)
        for lane, destinations in active.items():
            amount = max(0., min(remaining[lane], 15 - served[lane], .5))
            for road in destinations:
                for idx, share in enumerate(routing[lane + "|" + road]):
                    if share:
                        request = min(target_remaining[lane, road, idx], amount * share / len(destinations))
                        requests[road, idx].append((lane, request, lane in background))
        for road, item in items.items():
            if not item.external_sink:
                n[road] -= min(n[road], road_curves[road][h])
            proposed = []
            for idx in range(3):
                flows = requests.get((road, idx), ())
                total = sum(q for lane, q, bg in flows)
                supply = .5 * (1 - .9 * float(risks[road][h, idx]))
                fraction = min(1., supply / total) if total else 1.
                proposed.extend((lane, idx, q, q * fraction, bg) for lane, q, bg in flows)
            total = sum(q for lane, idx, asked, q, bg in proposed)
            fraction = 1. if item.external_sink or not total else min(1., max(0., item.capacity - n[road]) / total)
            entering = 0.
            for lane, idx, asked, proposed_q, bg in proposed:
                actual = proposed_q * fraction
                target_remaining[lane, road, idx] = max(0., target_remaining[lane, road, idx] - actual)
                remaining[lane] = max(0., remaining[lane] - actual)
                served[lane] += actual
                entering += actual
                if bg:
                    right += actual
                else:
                    accepted += actual
                    blocked += asked - actual
                    score += actual * (35 - h)
            if not item.external_sink:
                n[road] += entering
                if counts[road] <= item.capacity:
                    assert n[road] <= item.capacity + 1e-8
    return dict(score=score, accepted=accepted, blocked=blocked, background=right)


def choose_entry(view, moves, method, controller):
    from .road_entry_receiving import ROAD_CONTROLLERS, choose_road_entry
    if controller in ROAD_CONTROLLERS:
        calibration = context(os.environ["ENTRY_CONTEXT"]) if os.environ.get("ENTRY_CONTEXT") else {}
        return choose_road_entry(view, moves, method, controller, calibration, risk_curves)
    assert controller in ("entry_static", "entry_local", "entry_future")
    calibration = context(os.environ["ENTRY_CONTEXT"])
    counts = {item.road: float(estimated_count(item, method, view.time)) for item in view.outgoing}
    # Existing road-cohort predictor is held identical in all new variants.
    road_curves = departure_curves(view, counts)
    risks = risk_curves(view, controller, calibration)
    details = {p: lane_rollout(view, links, counts, road_curves, risks, p, calibration["routing"])
               for p, links in moves.items()}
    scores = {p: detail["score"] for p, detail in details.items()}
    action = select(view, moves, scores)
    audit = dict(phases=details, estimated_counts=counts,
        risk_anchors={road: values[[4, 9, 19, 34]].tolist() for road, values in risks.items()},
        expected_unblocked_seconds={road: np.sum(1 - values, axis=0).tolist() for road, values in risks.items()})
    return action, scores, audit
