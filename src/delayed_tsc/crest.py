"""Causal, simulator-free CReST-B0 occupancy estimator."""


def linear_occupancy(item, now):
    newest = item.message
    previous = item.previous_message
    if newest is None:
        return float(item.capacity)
    assert newest.arrived_at <= now and newest.sampled_at <= now
    available = item.entered_now - newest.departed
    assert available >= 0, "Cumulative counts have incompatible origins"
    if previous is None:
        return float(available)
    assert previous.road == newest.road == item.road
    assert previous.arrived_at <= now
    span = newest.sampled_at - previous.sampled_at
    assert span >= 10, "Slope uses messages at least 10 seconds apart"
    departed = newest.departed - previous.departed
    assert departed >= 0, "Departure counter reset without a new epoch"
    rate = departed / span
    predicted_departures = min(available, rate * (now-newest.sampled_at))
    return available - predicted_departures


def gru_features(item, now, masks):
    """Only arrived messages and locally observed counters enter these features."""
    import numpy as np
    newest, previous = item.message, item.previous_message
    assert newest.arrived_at<=now
    assert previous is None or previous.arrived_at<=now
    anchor=max(0,item.entered_at_sample-newest.departed)
    added=item.entered_now-item.entered_at_sample
    span=newest.sampled_at-previous.sampled_at if previous else 10
    rate=(newest.departed-previous.departed)/span if previous else 0
    static=[item.capacity/200,anchor/100,added/30,(now-newest.sampled_at)/35,float(item.entrance_stopped),rate/3]
    sequence=[]
    for message in (previous,newest):
        if message is None:
            sequence.append([0.0]*22)
            continue
        permission=masks[item.road][str(message.phase)]
        sequence.append([1.0]+[q/20 for q in message.detector_queues]+
                        [float(message.phase==p) for p in range(5)]+
                        [message.phase_elapsed/70,(now-message.sampled_at)/35]+permission+static+
                        [float(message is newest),span/35])
    return np.asarray(sequence,dtype=np.float32)


def numpy_gru_predict(sequence, weights):
    import numpy as np
    hidden=np.zeros(weights["hh"].shape[1],dtype=np.float32)
    def sigmoid(x):
        return 1/(1+np.exp(-np.clip(x,-40,40)))
    for step in sequence:
        gi=weights["ih"]@step+weights["bi"]
        gh=weights["hh"]@hidden+weights["bh"]
        ir,iz,inn=np.split(gi,3)
        hr,hz,hn=np.split(gh,3)
        reset,update=sigmoid(ir+hr),sigmoid(iz+hz)
        candidate=np.tanh(inn+reset*hn)
        hidden=(1-update)*candidate+update*hidden
    return float(np.logaddexp(0,float(weights["out"]@hidden+weights["bias"])))


_MODEL={}


def load_gru_model():
    import os
    import json
    import numpy as np
    from pathlib import Path
    key=os.environ["CREST_GRU_MODEL"]
    if key not in _MODEL:
        path=Path(key).resolve()
        metadata=json.loads((path/"model.json").read_bytes())
        import hashlib
        assert hashlib.sha256((path/"weights.npz").read_bytes()).hexdigest()==metadata["weights_sha256"]
        _MODEL[key]=(dict(np.load(path/"weights.npz")),metadata)
    return _MODEL[key]


def gru_occupancy(item, now):
    available=item.entered_now-item.message.departed
    assert available>=0 and item.message.arrived_at<=now
    if item.message.sampled_at==now:
        return float(available)
    weights,metadata=load_gru_model()
    prediction=numpy_gru_predict(gru_features(item,now,metadata["service_masks"]),weights)
    departures=min(available,metadata["compensation_scale"]*prediction)
    return available-departures
