"""Road-level B2-anchored receiving supply with deadzone and age-conservative shrink."""
from collections import defaultdict
from dataclasses import replace
import os
import numpy as np
from .core import estimated_count
from .receiving import departure_curves, free_service, select

ROAD_CONTROLLERS = (
    "entry_road_b2_static",
    "entry_road_b2_pred",
    "entry_road_b2_shrink",
    "entry_road_b2_clear",
    "entry_road_b2_hyst50",
    "entry_road_b2_hyst30",
    "entry_road_b2_hyst30_clear",
    "entry_road_b2_press_b05",
    "entry_road_b2_press_b10",
    "entry_road_b2_press_b15",
    "entry_road_b2_press_b20",
    "entry_road_b2_press_locked",
    "entry_road_b2_press_static",
    "entry_road_b2_press_nofuture",
    # Experiment 017: Pure Conservation CReST (static B2 entrance + age-shrunk pressure, NO entry GRU)
    "entry_road_b2_mul_age_b15",
    "entry_road_b2_mul_age_b30",
    "entry_road_b2_add_age_a25",
    "entry_road_b2_add_age_a30",
    "entry_road_b2_add_age_a40",
    "entry_road_b2_bp_locked",
    "entry_road_b2_bp_locked_nofuture",
    "entry_road_b2_mul_locked",
    # Experiment 018: Cross-city pure conservation CReST (NO entry GRU, NO age shrink, context-free)
    "entry_road_b2_press_b15_static",
    "entry_road_b2_press_b30_static",
    "entry_road_b2_press_linear_b15",
    # Experiment 020: Platoon-Aware Pure Conservation CReST v2 (local 100m running platoon, zero new sensors)
    "entry_road_b2_v2_platoon_b15",
    "entry_road_b2_v2_platoon_b30",
    "entry_road_b2_v2_platoon_hold",
)

PRESSURE_BETA_FIXED = {
    "entry_road_b2_press_b05": 0.5,
    "entry_road_b2_press_b10": 1.0,
    "entry_road_b2_press_b15": 1.5,
    "entry_road_b2_press_b20": 2.0,
    "entry_road_b2_mul_age_b15": 1.5,
    "entry_road_b2_mul_age_b30": 3.0,
    "entry_road_b2_add_age_a25": 2.5,
    "entry_road_b2_add_age_a30": 3.0,
    "entry_road_b2_add_age_a40": 4.0,
    "entry_road_b2_press_b15_static": 1.5,
    "entry_road_b2_press_b30_static": 3.0,
    "entry_road_b2_press_linear_b15": 1.5,
    "entry_road_b2_v2_platoon_b15": 1.5,
    "entry_road_b2_v2_platoon_b30": 3.0,
    "entry_road_b2_v2_platoon_hold": 1.5,
}

STATIC_ENTRANCE_CONTROLLERS = {
    "entry_road_b2_static",
    "entry_road_b2_press_static",
    "entry_road_b2_mul_age_b15",
    "entry_road_b2_mul_age_b30",
    "entry_road_b2_add_age_a25",
    "entry_road_b2_add_age_a30",
    "entry_road_b2_add_age_a40",
    "entry_road_b2_bp_locked",
    "entry_road_b2_bp_locked_nofuture",
    "entry_road_b2_mul_locked",
    "entry_road_b2_press_b15_static",
    "entry_road_b2_press_b30_static",
    "entry_road_b2_press_linear_b15",
    "entry_road_b2_v2_platoon_b15",
    "entry_road_b2_v2_platoon_b30",
    "entry_road_b2_v2_platoon_hold",
}

AGE_SHRUNK_PRESSURE_CONTROLLERS = {
    "entry_road_b2_mul_age_b15",
    "entry_road_b2_mul_age_b30",
    "entry_road_b2_add_age_a25",
    "entry_road_b2_add_age_a30",
    "entry_road_b2_add_age_a40",
    "entry_road_b2_bp_locked",
    "entry_road_b2_bp_locked_nofuture",
    "entry_road_b2_mul_locked",
}

SIGNED_PRESSURE_CONTROLLERS = {
    "entry_road_b2_add_age_a25",
    "entry_road_b2_add_age_a30",
    "entry_road_b2_add_age_a40",
    "entry_road_b2_bp_locked",
    "entry_road_b2_bp_locked_nofuture",
}

PRESSURE_CONTROLLERS = set(PRESSURE_BETA_FIXED) | {
    "entry_road_b2_press_locked",
    "entry_road_b2_press_static",
    "entry_road_b2_press_nofuture",
    "entry_road_b2_bp_locked",
    "entry_road_b2_bp_locked_nofuture",
    "entry_road_b2_mul_locked",
    "entry_road_b2_press_b15_static",
    "entry_road_b2_press_b30_static",
    "entry_road_b2_press_linear_b15",
    "entry_road_b2_v2_platoon_b15",
    "entry_road_b2_v2_platoon_b30",
    "entry_road_b2_v2_platoon_hold",
}


def road_risk_curves(view, controller, calibration, lane_risks_fn):
    """Aggregate 3-lane entrance risks to road-level risk in [0, 1].

    Static limit (`entry_road_b2_static`) reproduces B2's `entrance_stopped`
    road throttle identically across all 35 seconds.
    """
    assert controller in ROAD_CONTROLLERS, f"Unknown road controller: {controller}"
    tau = float(calibration.get("road_deadzone_tau", 0.20))
    half_life = float(calibration.get("road_shrink_half_life_s", 15.0))
    p_max_50 = float(calibration.get("road_clear_pmax_50", 0.50))
    p_max_30 = float(calibration.get("road_clear_pmax_30", 0.30))
    assert 0.0 <= tau <= 1.0 and half_life > 0.0
    assert 0.0 <= p_max_30 <= 1.0 and 0.0 <= p_max_50 <= 1.0

    lane_risks = None
    is_static = controller in STATIC_ENTRANCE_CONTROLLERS
    if not is_static:
        lane_risks = lane_risks_fn(view, "entry_future", calibration)

    effective, raw_map, ages, weights = {}, {}, {}, {}
    for item in view.outgoing:
        cur_blk = 1.0 if item.entrance_stopped else 0.0
        age = None if item.message is None else max(0, view.time - item.message.sampled_at)
        ages[item.road] = age

        if item.external_sink or is_static:
            arr = np.full(35, cur_blk, dtype=float)
            raw_map[item.road] = arr.copy()
            effective[item.road] = arr
            weights[item.road] = 0.0
            continue

        # Road-level probability that at least one receiving lane has entrance stopped vehicles.
        p = np.clip(np.asarray(lane_risks[item.road], dtype=float), 0.0, 1.0)
        raw = 1.0 - np.prod(1.0 - p, axis=1)
        raw[:5] = cur_blk
        raw_map[item.road] = raw.copy()

        # Double-sided hysteresis confidence gate BEFORE age shrink.
        if cur_blk == 0.0:
            if controller in ("entry_road_b2_clear", "entry_road_b2_hyst30_clear"):
                dz = np.zeros(35, dtype=float)
            else:
                dz = np.where(raw < tau, 0.0, raw)
        else:
            if controller == "entry_road_b2_hyst50":
                dz = np.where(raw > p_max_50, 1.0, raw)
            elif controller in ("entry_road_b2_hyst30", "entry_road_b2_hyst30_clear"):
                dz = np.where(raw > p_max_30, 1.0, raw)
            else:
                dz = raw

        # Conservative age shrink toward local static B2 state.
        if controller != "entry_road_b2_pred":
            w = 0.0 if age is None else 2.0 ** (-age / half_life)
            eff = w * dz + (1.0 - w) * cur_blk
        else:
            # entry_road_b2_pred: no external age shrink (falls back to static when message is None).
            w = 0.0 if age is None else 1.0
            eff = dz if age is not None else np.full(35, cur_blk, dtype=float)

        eff[:5] = cur_blk
        effective[item.road] = np.clip(eff, 0.0, 1.0)
        weights[item.road] = w

    return effective, raw_map, ages, weights


def road_rollout(
    view, movements, counts, road_curves, road_risks, phase,
    r_min=0.1, pressure_beta=0.0, pressure_signed=False, pressure_weights=None, fast=True, include_running=False,
):
    """B2 road-level 35s rollout generalized to time-varying road risk and conservation pressure.

    When `road_risks[r] == cur_blk`, `r_min == 0.1`, and `pressure_beta == 0.0`,
    this is mathematically identical to `delayed_tsc.receiving.rollout(..., unlimited=False)`.
    When `pressure_beta > 0.0`, each accepted vehicle entering internal road `r` at second `h`
    is weighted by:
      - Multiplicative (`pressure_signed=False`): `max(0, 1 - w_r * pressure_beta * n_r(h) / K_r)`
      - Signed backpressure (`pressure_signed=True`): `1 - w_r * pressure_beta * n_r(h) / K_r`
    where `w_r` is an optional per-road message-age weight in [0, 1] (default 1.0).
    """
    assert pressure_beta >= 0.0
    if fast and r_min == 0.1 and pressure_beta == 0.0 and not include_running:
        if all(float(np.max(road_risks[item.road])) == 0.0 for item in view.outgoing):
            unblocked = replace(
                view,
                outgoing=tuple(replace(item, entrance_stopped=False) for item in view.outgoing),
            )
            result = free_service(unblocked, movements, counts, phase, False)
            if result is not None:
                return result
        elif all(
            bool(np.all(road_risks[item.road] == (1.0 if item.entrance_stopped else 0.0)))
            for item in view.outgoing
        ):
            result = free_service(view, movements, counts, phase, False)
            if result is not None:
                return result

    outgoing = {item.road: item for item in view.outgoing}
    run_map = {lane: float(r) for lane, r in view.running_queues} if include_running else {}
    remaining = {lane: float(q) + run_map.get(lane, 0.0) for lane, q, _ in view.queues}
    for lane, road, q in view.background:
        remaining[lane] = float(q)
    served = dict.fromkeys(remaining, 0.0)
    n = dict(counts)
    original = dict(counts)
    accepted = blocked = background = score = 0.0
    links = defaultdict(set)
    for lane, road in movements:
        links[lane].add(road)
    backgrounds = {lane: road for lane, road, _ in view.background}

    for h in range(35):
        active = dict(backgrounds)
        if phase == view.phase or h >= 5:
            for lane, destinations in links.items():
                active[lane] = tuple(sorted(destinations))
        requests = defaultdict(list)
        for lane, destinations in active.items():
            destinations = (destinations,) if isinstance(destinations, str) else destinations
            request = max(0.0, min(remaining[lane], max(0.0, 15.0 - served[lane]), 0.5))
            for road in destinations:
                requests[road].append((lane, request / len(destinations), lane in backgrounds))
        for road, item in outgoing.items():
            departed = 0.0 if item.external_sink else min(n[road], road_curves[road][h])
            n[road] -= departed
            flows = requests.get(road, ())
            total = sum(amount for _, amount, _ in flows)
            supply = 1.5 * (1.0 - (1.0 - r_min) * float(road_risks[road][h]))
            if not item.external_sink:
                supply = min(supply, max(0.0, item.capacity - n[road]))
            fraction = min(1.0, supply / total) if total else 1.0
            headroom = 1.0
            if pressure_beta > 0.0 and not item.external_sink and item.capacity > 0:
                w_p = 1.0 if pressure_weights is None else float(pressure_weights.get(road, 1.0))
                occ = max(0.0, n[road]) / float(item.capacity)
                raw_h = 1.0 - w_p * pressure_beta * occ
                headroom = raw_h if pressure_signed else max(0.0, raw_h)
            entering = 0.0
            for lane, amount, bg in flows:
                actual = amount * fraction
                remaining[lane] = max(0.0, remaining[lane] - actual)
                served[lane] += actual
                entering += actual
                if bg:
                    background += actual
                else:
                    accepted += actual
                    blocked += amount - actual
                    score += actual * (35 - h) * headroom
            if not item.external_sink:
                n[road] += entering
                if original[road] <= item.capacity:
                    assert n[road] <= item.capacity + 1e-8
    return dict(score=score, accepted=accepted, blocked=blocked, background=background)


def resolve_pressure_beta(controller, calibration):
    if controller in PRESSURE_BETA_FIXED:
        return PRESSURE_BETA_FIXED[controller]
    if controller in ("entry_road_b2_bp_locked", "entry_road_b2_bp_locked_nofuture"):
        return float(calibration.get("road_bp_alpha", 3.0))
    if controller == "entry_road_b2_mul_locked":
        return float(calibration.get("road_mul_beta", 1.5))
    if controller in PRESSURE_CONTROLLERS:
        return float(calibration.get("road_pressure_beta", 1.0))
    return 0.0


def choose_road_entry(view, moves, method, controller, calibration, lane_risks_fn):
    counts = {item.road: float(estimated_count(item, method, view.time)) for item in view.outgoing}
    if controller in (
        "entry_road_b2_press_nofuture",
        "entry_road_b2_bp_locked_nofuture",
        "entry_road_b2_press_linear_b15",
    ):
        road_curves = {r: [0.0] * 35 for r in counts}
    else:
        road_curves = departure_curves(view, counts)
    r_min = float(calibration.get("road_blocked_supply_ratio", 0.1))
    pressure_beta = resolve_pressure_beta(controller, calibration)
    pressure_signed = controller in SIGNED_PRESSURE_CONTROLLERS
    if controller == "entry_road_b2_bp_locked":
        pressure_signed = bool(calibration.get("road_bp_signed", True))
    elif controller == "entry_road_b2_bp_locked_nofuture":
        pressure_signed = bool(calibration.get("road_bp_signed", True))
    road_risks, raw_risks, ages, weights = road_risk_curves(view, controller, calibration, lane_risks_fn)
    pressure_weights = None
    if controller in AGE_SHRUNK_PRESSURE_CONTROLLERS:
        p_hl = float(calibration.get("road_pressure_half_life_s", 15.0))
        assert p_hl > 0.0
        pressure_weights = {
            item.road: (0.0 if ages[item.road] is None else 2.0 ** (-ages[item.road] / p_hl))
            for item in view.outgoing
        }
    include_running = controller in (
        "entry_road_b2_v2_platoon_b15",
        "entry_road_b2_v2_platoon_b30",
        "entry_road_b2_v2_platoon_hold",
    )
    details = {
        p: road_rollout(
            view, links, counts, road_curves, road_risks, p,
            r_min=r_min, pressure_beta=pressure_beta,
            pressure_signed=pressure_signed, pressure_weights=pressure_weights,
            include_running=include_running,
        )
        for p, links in moves.items()
    }
    scores = {p: detail["score"] for p, detail in details.items()}
    platoon_hold_triggered = False
    if controller == "entry_road_b2_v2_platoon_hold":
        red_map = {lane: (q, wait) for lane, q, wait in view.queues}
        oldest = {
            p: max((red_map[lane][1] for lane, _ in links if red_map[lane][0] > 0), default=0)
            for p, links in moves.items()
        }
        priority = [p for p in moves if oldest[p] >= 120]
        if not priority and view.phase in moves:
            outgoing_map = {item.road: item for item in view.outgoing}
            run_map = {lane: float(r) for lane, r in view.running_queues}
            def hf(road):
                it = outgoing_map[road]
                if it.external_sink or it.capacity <= 0:
                    return 1.0
                guard = r_min if it.entrance_stopped else 1.0
                return guard * max(0.0, 1.0 - pressure_beta * max(0.0, counts[road]) / float(it.capacity))
            cur_d = sum(run_map.get(lane, 0.0) * hf(road) for lane, road in moves[view.phase])
            max_q_eff = max(
                sum(float(red_map[lane][0]) * hf(road) for lane, road in links)
                for links in moves.values()
            )
            if cur_d > 0.0 and cur_d >= max_q_eff:
                action = view.phase
                platoon_hold_triggered = True
            else:
                action = select(view, moves, scores)
        else:
            action = select(view, moves, scores)
    else:
        action = select(view, moves, scores)
    audit = dict(
        phases=details,
        estimated_counts=counts,
        pressure_beta=pressure_beta,
        pressure_signed=pressure_signed,
        pressure_weights=pressure_weights,
        include_running=include_running,
        platoon_hold_triggered=platoon_hold_triggered,
        forecast_departures={r: float(sum(v)) for r, v in road_curves.items()},
        road_risk_anchors={road: values[[4, 9, 19, 34]].tolist() for road, values in road_risks.items()},
        raw_road_risk_anchors={road: values[[4, 9, 19, 34]].tolist() for road, values in raw_risks.items()},
        message_ages_s=ages,
        shrink_weights=weights,
        expected_unblocked_seconds={road: float(np.sum(1.0 - values)) for road, values in road_risks.items()},
    )
    return action, scores, audit
