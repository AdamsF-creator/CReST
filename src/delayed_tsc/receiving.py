"""Candidate-phase service under shared finite road storage."""
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
from .core import estimated_count
from .crest import gru_features


@lru_cache(maxsize=4)
def load_future_model(path):
    import numpy as np
    import hashlib
    folder=Path(path)
    meta=json.loads((folder/"model.json").read_bytes())
    assert hashlib.sha256((folder/"weights.npz").read_bytes()).hexdigest()==meta["weights_sha256"]
    return dict(np.load(folder/"weights.npz")),meta


def batch_gru(sequence,weights):
    import numpy as np
    state=np.zeros((len(sequence),weights["hh"].shape[1]),dtype=np.float32)
    for k in range(sequence.shape[1]):
        gi=sequence[:,k]@weights["ih"].T+weights["bi"]
        gh=state@weights["hh"].T+weights["bh"]
        ir,iz,inn=np.split(gi,3,axis=1)
        hr,hz,hn=np.split(gh,3,axis=1)
        reset=1/(1+np.exp(-np.clip(ir+hr,-40,40)))
        update=1/(1+np.exp(-np.clip(iz+hz,-40,40)))
        candidate=np.tanh(inn+reset*hn)
        state=(1-update)*candidate+update*state
    return np.logaddexp(0,state@weights["out"]+weights["bias"])


def departure_curves(view,counts):
    import numpy as np
    weights,meta=load_future_model(os.environ["CREST_FUTURE_MODEL"])
    internal=[item for item in view.outgoing if not item.external_sink and item.message]
    curves={item.road:[0.0]*35 for item in view.outgoing}
    samples=[]
    for item in internal:
        base=gru_features(item,view.time,meta["service_masks"])
        for h in range(1,36):
            samples.append(np.concatenate((base,np.full((2,1),h/35,dtype=np.float32)),axis=1))
    if not samples:
        return curves
    samples=np.asarray(samples,dtype=np.float32)
    predictions=batch_gru(samples,weights)*(samples[:,-1,22]*35)*meta["compensation_scale"]
    for j,item in enumerate(internal):
        before=0.
        for h,value in enumerate(predictions[j*35:(j+1)*35]):
            cumulative=min(counts[item.road],max(before,float(value)),before+1.5)
            curves[item.road][h]=cumulative-before
            before=cumulative
    return curves


def free_service(view,movements,counts,phase,unlimited):
    """Exact no-binding solution for dedicated-lane constant-rate service."""
    import math
    outgoing={item.road:item for item in view.outgoing}
    demand={lane:float(q) for lane,q,red in view.queues}
    routes={}
    for lane,road in movements:
        if lane in routes and routes[lane]!=road:
            return None
        routes[lane]=road
    background={}
    for lane,road,q in view.background:
        background[lane]=road
        demand[lane]=float(q)
    rate=defaultdict(float)
    volume=defaultdict(float)
    for lane,road in {**background,**routes}.items():
        if not demand[lane].is_integer():
            return None
        rate[road]+=min(demand[lane],.5)
        volume[road]+=min(demand[lane],15.)
    for road,item in outgoing.items():
        if rate[road]>1.5*(.1 if item.entrance_stopped else 1.):
            return None
        if not unlimited and not item.external_sink and volume[road]>max(0.,item.capacity-counts[road]):
            return None
    accepted=score=0.
    start=0 if phase==view.phase else 5
    for lane in routes:
        amount=min(demand[lane],15.,.5*(35-start))
        steps=math.floor(amount/.5)
        remainder=amount-.5*steps
        accepted+=amount
        score+=.5*(steps*(35-start)-steps*(steps-1)/2)+remainder*(35-start-steps)
    return dict(score=score,accepted=accepted,blocked=0.,
                background=sum(min(demand[lane],15.) for lane in background))


def rollout(view,movements,counts,curves,phase,unlimited=False,fast=True):
    if fast:
        result=free_service(view,movements,counts,phase,unlimited)
        if result is not None:
            return result
    outgoing={item.road:item for item in view.outgoing}
    remaining={lane:float(q) for lane,q,red in view.queues}
    for lane,road,q in view.background:
        remaining[lane]=float(q)
    served=dict.fromkeys(remaining,0.)
    n=dict(counts)
    original=dict(counts)
    accepted=blocked=background=score=0.
    links=defaultdict(set)
    for lane,road in movements:
        links[lane].add(road)
    backgrounds={lane:road for lane,road,q in view.background}
    for h in range(35):
        active=dict(backgrounds)
        if phase==view.phase or h>=5:
            for lane,destinations in links.items():
                active[lane]=tuple(sorted(destinations))
        requests=defaultdict(list)
        for lane,destinations in active.items():
            destinations=(destinations,) if isinstance(destinations,str) else destinations
            request=max(0.,min(remaining[lane],max(0.,15-served[lane]),.5))
            for road in destinations:
                requests[road].append((lane,request/len(destinations),lane in backgrounds))
        for road,item in outgoing.items():
            departed=0. if item.external_sink else min(n[road],curves[road][h])
            n[road]-=departed
            flows=requests.get(road,())
            total=sum(amount for lane,amount,bg in flows)
            supply=1.5*(.1 if item.entrance_stopped else 1.)
            if not unlimited and not item.external_sink:
                supply=min(supply,max(0.,item.capacity-n[road]))
            fraction=min(1.,supply/total) if total else 1.
            entering=0.
            for lane,amount,bg in flows:
                actual=amount*fraction
                remaining[lane]=max(0.,remaining[lane]-actual)
                served[lane]+=actual
                entering+=actual
                if bg:
                    background+=actual
                else:
                    accepted+=actual
                    blocked+=amount-actual
                    score+=actual*(35-h)
            if not item.external_sink:
                n[road]+=entering
                if not unlimited and original[road]<=item.capacity:
                    assert n[road]<=item.capacity+1e-8
    return dict(score=score,accepted=accepted,blocked=blocked,background=background)


def select(view,moves,scores):
    red={lane:(q,wait) for lane,q,wait in view.queues}
    oldest={p:max((red[lane][1] for lane,road in links if red[lane][0]>0),default=0)
            for p,links in moves.items()}
    priority=[p for p in moves if oldest[p]>=120]
    return max(priority or list(moves),key=lambda p:(oldest[p] if priority else 0,scores[p],p==view.phase,-p))


def choose_receiving(view,moves,method,controller):
    counts={item.road:float(estimated_count(item,method,view.time)) for item in view.outgoing}
    curves=departure_curves(view,counts) if controller=="receive_future" else {r:[0.]*35 for r in counts}
    details={}
    nominal={}
    for phase,links in moves.items():
        details[phase]=rollout(view,links,counts,curves,phase,controller=="receive_unlimited")
        nominal[phase]=rollout(view,links,counts,curves,phase,True)["score"]
    scores={p:d["score"] for p,d in details.items()}
    action=select(view,moves,scores)
    audit=dict(phases=details,estimated_counts=counts,forecast_departures={r:sum(x) for r,x in curves.items()},
               nominal_scores=nominal,receiving_changes_action=action!=select(view,moves,nominal))
    return action,scores,audit
