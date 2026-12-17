"""Explicitly scoped detector-limited MP and fixed-time baselines; no global state."""
from .core import choose as probe_choose


def choose_policy(view, phase_movements, method, controller):
    if controller.startswith('entry_'):
        from .entry_receiving import choose_entry
        return choose_entry(view,phase_movements,method,controller)[:2]
    if controller.startswith('receive_'):
        from .receiving import choose_receiving
        return choose_receiving(view,phase_movements,method,controller)[:2]
    if controller == 'probe':
        return probe_choose(view, phase_movements, method)
    if controller == 'fixed_time':
        phase = 1 + (view.time//35)%4
        return phase, {p:float(p==phase) for p in phase_movements}
    if controller in ('crest_adv_mp', 'crest_adv_mp_s2'):
        from .core import estimated_count
        q = {lane: count for lane, count, _ in view.queues}
        run_q = {lane: count for lane, count in view.running_queues}
        outgoing = {item.road: item for item in view.outgoing}
        scale = 26.666666666666668 if controller == 'crest_adv_mp_s2' else 13.333333333333334
        scores = {}
        for phase, movements in phase_movements.items():
            pressure = 0.0
            for lane, road in movements:
                item = outgoing[road]
                if item.external_sink or method == 'local_only' or item.capacity <= 0:
                    downstream_q = 0.0
                else:
                    est_n = float(estimated_count(item, method, view.time))
                    downstream_q = scale * (max(0.0, est_n) / float(item.capacity))
                pressure += q[lane] - downstream_q
            scores[phase] = pressure
        if not any(q.values()) and not any(run_q.values()):
            action = view.phase
        else:
            cur_d = sum(
                run_q.get(lane, 0.0) * (0.1 if outgoing[road].entrance_stopped else 1.0)
                for lane, road in phase_movements.get(view.phase, ())
            )
            best_p = max(scores.values())
            if view.phase in phase_movements and cur_d > 0.0 and cur_d >= best_p:
                action = view.phase
            else:
                action = max(scores, key=lambda p: (scores[p], p == view.phase, -p))
        return action, scores
    if controller not in ('max_pressure', 'efficient_mp', 'advanced_mp'):
        raise ValueError(controller)
    assert method in ('cache','local_only')
    q = {lane:count for lane,count,_ in view.queues}
    outgoing = {item.road:item for item in view.outgoing}
    eff = controller in ('efficient_mp', 'advanced_mp')
    scores = {}
    for phase,movements in phase_movements.items():
        pressure = 0.0
        for lane,road in movements:
            item = outgoing[road]
            if item.external_sink or method == 'local_only':
                downstream_q = 0.0
            elif item.message is None:
                # Same explicit conservative missing-message convention in every delayed MP case.
                downstream_q = item.capacity / 3.0 if eff else float(item.capacity)
            else:
                downstream_q = sum(item.message.detector_queues) / 3.0 if eff else float(sum(item.message.detector_queues))
            pressure += q[lane] - downstream_q
        scores[phase] = pressure
    if controller == 'advanced_mp':
        run_q = {lane: count for lane, count in view.running_queues}
        if not any(q.values()) and not any(run_q.values()):
            action = view.phase
        else:
            cur_d = sum(run_q.get(lane, 0.0) for lane, _ in phase_movements.get(view.phase, ()))
            best_p = max(scores.values())
            if view.phase in phase_movements and cur_d > 0 and cur_d >= best_p:
                action = view.phase
            else:
                action = max(scores, key=lambda p:(scores[p],p==view.phase,-p))
        return action,scores
    # CoLLMLight-style movement pressure q_in - sum(q_out) (or /3 for efficient_mp); partial detectors and hold-on-tie.
    action = view.phase if not any(q.values()) else max(scores, key=lambda p:(scores[p],p==view.phase,-p))
    return action,scores


def connected_queue_to_entrance(positions, length, entrance_m=20.0, stopline_m=10.0, max_gap_m=12.0):
    """Strictly spatial predicate, used ONLY in the evaluator, not policy inputs."""
    ordered = sorted(positions, reverse=True)
    if not ordered or ordered[0] < length-stopline_m:
        return False
    tail = ordered[0]
    for position in ordered[1:]:
        if tail-position > max_gap_m:
            break
        tail = position
    return tail <= entrance_m
