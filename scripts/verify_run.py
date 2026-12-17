"""Reconstruct counters and policy inputs from saved data, without CityFlow."""
from array import array
from bisect import bisect_right
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from delayed_tsc.core import Message, Outgoing, View, choose, estimated_count
from delayed_tsc.simulation import sha, save_json


def rows(path):
    with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
        yield from csv.DictReader(f)


def verify_case(case, config, net):
    summary = json.loads((case/'summary.json').read_text())
    roads = {r['id']:r for r in net['roads']}
    nodes = {n['id']:n for n in net['intersections']}
    controlled = [a for a in nodes if not nodes[a]['virtual']]
    moves = {}
    for a in controlled:
        moves[a] = {}
        for phase in range(1,5):
            result = set()
            for idx in nodes[a]['trafficLight']['lightphases'][phase]['availableRoadLinks']:
                link = nodes[a]['roadLinks'][idx]
                if link['type']!='turn_right':
                    result.update((f"{link['startRoad']}_{l['startLaneIndex']}",link['endRoad']) for l in link['laneLinks'])
            moves[a][phase] = tuple(sorted(result))
    records = {r:array('i') for r in roads}
    physical = {r:set() for r in roads}
    ent, dep = dict.fromkeys(roads,0),dict.fromkeys(roads,0)
    boundary = iter(rows(case/'boundary_events.csv.gz'))
    pending = next(boundary,None)
    boundary_events = count_rows = 0
    for row in rows(case/'counters.csv.gz'):
        t,r = int(row['time_s']),row['road']
        assert len(records[r])//8 == t
        if pending and (int(pending['time_s']),pending['road'])==(t,r):
            added,removed = set(json.loads(pending['entered_ids'])),set(json.loads(pending['departed_ids']))
            assert not added & physical[r] and removed <= physical[r]
            physical[r].difference_update(removed); physical[r].update(added)
            ent[r] += len(added); dep[r] += len(removed)
            boundary_events += 1
            pending = next(boundary,None)
        n,e,d = (int(row[k]) for k in ('vehicles','entered_cumulative','departed_cumulative'))
        assert n==len(physical[r])==e-d and (e,d)==(ent[r],dep[r])
        q = json.loads(row['detector_queue'])
        assert len(q)==3
        records[r].extend((n,e,d,*q,int(row['entrance_stopped']),t))
        count_rows += 1
    assert pending is None
    def at(r,t):
        return records[r][t*8:t*8+8]
    decision_rows = list(rows(case/'decisions.csv.gz'))
    views = [json.loads(r['input_json']) for r in decision_rows]
    used = {item['message']['sequence'] for view in views for item in view['outgoing'] if item['message']}
    selected = {}
    arrivals = {r:[] for r in roads}
    message_rows = 0
    previous_sequence = 0
    for row in rows(case/'messages.csv.gz'):
        r = row['road']
        seq,ts,sent,arr,d,phase,elapsed = (int(row[k]) for k in ('sequence','sampled_at','sent_at','arrived_at','departed','phase','phase_elapsed'))
        assert seq>previous_sequence
        previous_sequence = seq
        count = at(r,ts)
        assert ts==sent and summary['delay_min'] <= arr-sent <= summary['delay_max']
        assert d==count[2] and json.loads(row['detector_queues'])==list(count[3:6])
        arrivals[r].append((arr,ts,seq))
        if seq in used:
            selected[seq] = Message(r,seq,ts,sent,arr,d,phase,elapsed,tuple(json.loads(row['detector_queues'])))
        message_rows += 1
    latest = {}
    for r,items in arrivals.items():
        items.sort()
        prefix, best = [],(-1,-1)
        for arrival,ts,seq in items:
            best = max(best,(ts,seq))
            prefix.append((arrival,*best))
        latest[r] = prefix
    checked,disagreements = 0,0
    for row,raw in zip(decision_rows,views):
        serialized = json.dumps(raw,sort_keys=True,separators=(',',':'))
        assert hashlib.sha256(serialized.encode()).hexdigest()==row['input_sha256']
        t,a = raw['time'],raw['intersection']
        items = []
        for value in raw['outgoing']:
            value = dict(value)
            r = value['road']
            assert roads[r]['startIntersection']==a
            assert value['entered_now']==at(r,t)[1]
            assert value['entrance_stopped']==bool(at(r,t)[6])
            message = value['message']
            pos = bisect_right(latest[r],(t,10**18,10**18))-1
            expected = latest[r][pos][2] if pos>=0 else None
            assert (message['sequence'] if message else None)==expected
            if message:
                obj = selected[message['sequence']]
                assert json.loads(json.dumps(asdict(obj)))==message
                assert value['entered_at_sample']==at(r,obj.sampled_at)[1]
                value['message'] = obj
            items.append(Outgoing(**value))
        for lane,q,red in raw['queues']:
            r,lane_idx = lane.rsplit('_',1)
            assert roads[r]['endIntersection']==a
            assert q==at(r,t)[3+int(lane_idx)]
        view = View(t,a,raw['phase'],raw['phase_elapsed'],tuple(tuple(q) for q in raw['queues']),tuple(items))
        action,scores = choose(view,moves[a],summary['method'])
        assert action==int(row['action'])
        assert scores=={int(k):v for k,v in json.loads(row['scores']).items()}
        refs = tuple(replace(item,entered_at_sample=at(item.road,t)[1],
                     message=Message(item.road,0,t,t,t,at(item.road,t)[2],0,0,())) for item in items)
        reference,reference_scores = choose(replace(view,outgoing=refs),moves[a],'cache')
        assert reference==int(row['reference_action'])
        assert math.isclose(reference_scores[reference]-reference_scores[action],float(row['reference_score_loss']),abs_tol=1e-10)
        if t>=config['warmup_seconds']:
            checked += 1; disagreements += action!=reference
        for item in items:
            if not item.external_sink and summary['name']=='cache_D0':
                assert estimated_count(item,'cache')==at(item.road,t)[0]
            if not item.external_sink and summary['method']=='ledger':
                assert estimated_count(item,'ledger')>=at(item.road,t)[0]
    assert checked==summary['decision_count_after_warmup']
    assert disagreements==summary['same_state_reference_action_disagreements']
    traces = list(rows(case/'network.csv.gz'))
    after = [r for r in traces if int(r['time_s'])>config['warmup_seconds']]
    assert len(traces)==config['simulation_seconds']
    assert math.isclose(sum(int(r['road_stopped']) for r in after)/len(after),summary['mean_road_stopped_after_warmup'],abs_tol=1e-10)
    assert sum(int(r['entrance_stopped_roads']) for r in after)==summary['entrance_stopped_road_seconds']
    assert sum(int(r['blocked_green_candidate_lanes']) for r in after)==summary['blocked_green_candidate_lane_seconds']
    last = traces[-1]
    assert int(last['completed'])+int(last['active'])+int(last['entry_buffer'])==summary['planned_vehicles']
    assert int(last['completed'])==summary['completed_vehicles']
    return {'status':'VERIFIED','case':case.name,'counter_rows':count_rows,'boundary_events':boundary_events,
            'message_rows':message_rows,'policy_inputs_recomputed':len(views),'no_cityflow_used':True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--completed-only',action='store_true',help='Audit completed cases while parent is still running')
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run/'config.json').read_text())
    data = json.loads((run/'data_manifest.json').read_text())
    net = json.loads((ROOT/'data/derived'/data['data_key']/'roadnet.json').read_text())
    code = json.loads((run/'code_sha256.json').read_text())
    assert all(sha(run/'code'/p)==h for p,h in code.items())
    for key in ('source_roadnet','source_flow'):
        assert sha(ROOT/config[key])==data[key+'_sha256']
    results = []
    for case in sorted((run/'cases').iterdir()):
        if (case/'summary.json').exists():
            evidence = {p.name:sha(p) for p in case.glob('*.csv.gz')}
            evidence['summary.json'] = sha(case/'summary.json')
            dependencies = {'verifier_sha256':sha(Path(__file__)),'core_sha256':sha(ROOT/'src/delayed_tsc/core.py'),
                            'config_sha256':sha(run/'config.json'),'data_manifest_sha256':sha(run/'data_manifest.json')}
            saved = case/'independent_verification.json'
            cached = json.loads(saved.read_text()) if saved.exists() else {}
            if cached.get('evidence_sha256')==evidence and cached.get('dependencies')==dependencies:
                result = cached['result']
            else:
                result = verify_case(case,config,net)
                save_json(saved,{'result':result,'evidence_sha256':evidence,'dependencies':dependencies})
            results.append(result)
            print('VERIFIED',case.name,flush=True)
    manifest = json.loads((run/'manifest.json').read_text())
    if not args.completed_only:
        assert manifest['status']!='RUNNING','Parent still running; use --completed-only'
        assert len(results)==manifest['cases_passed']
    complete = manifest['status']=='COMPLETED' and len(results)==manifest.get('cases_passed')==manifest.get('cases_planned')
    status = {'status':'VERIFIED' if complete else 'VERIFIED_COMPLETED_SUBSET',
              'cases':results,'source_inputs_unchanged':True,'saved_code_hashes_match':True,
              'claim':'Recorded inputs/counters/actions verified; not real-world validity or proof of method superiority.'}
    save_json(run/'verification.json',status)
    print(json.dumps({'status':status['status'],'verified_cases':len(results)}),flush=True)


if __name__=='__main__':
    main()
