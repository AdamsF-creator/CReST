"""Reconstruct counters and policy inputs from saved data, without CityFlow."""
from array import array
from bisect import bisect_right, insort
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
from delayed_tsc.realworld import sha, save_json
from delayed_tsc.policies_v2 import choose_policy, connected_queue_to_entrance


def rows(path):
    with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
        yield from csv.DictReader(f)


class ReceivedPredecessors:
    """Offline reference from all arrival records, independent of controller pruning."""
    def __init__(self, arrivals):
        self.arrivals = sorted(arrivals)
        self.cursor = 0
        self.received = []
        self.last_time = -1

    def query(self, time, cutoff):
        assert time >= self.last_time
        self.last_time = time
        while self.cursor < len(self.arrivals) and self.arrivals[self.cursor][0] <= time:
            arrival, sampled, sequence = self.arrivals[self.cursor]
            insort(self.received, (sampled, sequence))
            self.cursor += 1
        index = bisect_right(self.received, (cutoff, 10**18)) - 1
        return self.received[index][1] if index >= 0 else None


def verify_case(case, config, net):
    summary = json.loads((case/'summary.json').read_text())
    roads = {r['id']:r for r in net['roads']}
    nodes = {n['id']:n for n in net['intersections']}
    controlled = [a for a in nodes if not nodes[a]['virtual']]
    moves,receivers = {},{}
    for a in controlled:
        moves[a] = {}
        for phase in range(1,5):
            result = set()
            for idx in nodes[a]['trafficLight']['lightphases'][phase]['availableRoadLinks']:
                link = nodes[a]['roadLinks'][idx]
                if link['type']!='turn_right':
                    result.update((f"{link['startRoad']}_{l['startLaneIndex']}",link['endRoad']) for l in link['laneLinks'])
                    for l in link['laneLinks']:
                        lane = f"{link['startRoad']}_{l['startLaneIndex']}"
                        receivers.setdefault((a,lane,link['endRoad']),set()).add(f"{link['endRoad']}_{l['endLaneIndex']}")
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
    receiving_records={(int(r['time_s']),r['intersection']):json.loads(r['audit_json'])
                       for r in rows(case/'receiving_audit.csv.gz')} if (case/'receiving_audit.csv.gz').exists() else {}
    views = [json.loads(r['input_json']) for r in decision_rows]
    horizon = config['simulation_seconds']
    decisions_by_time = {}
    for row in decision_rows:
        decisions_by_time.setdefault(int(row['time_s']),{})[row['intersection']] = row
    signal = {a:{'green':1,'native':1,'since':0,'native_since':0,'pending':None,'due':None} for a in controlled}
    phases = {a:array('i') for a in controlled}
    for t in range(horizon):
        for a,s in signal.items():
            if s['due']==t:
                s.update(green=s['pending'],native=s['pending'],since=t,native_since=t,pending=None,due=None)
            phases[a].extend((s['native'],t-s['native_since'],s['green'],t-s['since']))
            row = decisions_by_time.get(t,{}).get(a)
            if row:
                assert s['green']==int(row['phase_before'])
                chosen = int(row['action'])
                if chosen!=s['green']:
                    assert s['due'] is None
                    s.update(native=0,native_since=t,pending=chosen,due=t+config['transition_seconds'])
            phases[a].append(s['native'])
    lengths = {}
    spatial = {r:array('i') for r in roads}
    entrance_records = {r:array('i') for r in roads}
    for r,road in roads.items():
        lengths[r] = sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(road['points'],road['points'][1:]))-nodes[road['startIntersection']]['width']-nodes[road['endIntersection']]['width']
    spatial_tail = array('i',[0])*horizon
    spatial_block = array('i',[0])*horizon
    detector_rows = 0
    for row in rows(case/'detector_audit.csv.gz'):
        t,r = int(row['time_s']),row['road']
        positions = json.loads(row['lane_stopped_positions'])
        entrance_records[r].extend(sum(p<=config['outgoing_detector_m'] for p in ps) for ps in positions)
        assert len(positions)==3 and len(spatial[r])//6==t
        queue = [sum(lengths[r]-p<=config['incoming_detector_m'] for p in ps) for ps in positions]
        assert queue==list(at(r,t)[3:6])
        assert int(any(p<=config['outgoing_detector_m'] for ps in positions for p in ps))==at(r,t)[6]
        flags = [connected_queue_to_entrance(ps,lengths[r],config['outgoing_detector_m'],config['stopline_zone_m'],config['connected_queue_max_gap_m']) for ps in positions]
        assert flags==json.loads(row['continuous_spillback_flags'])
        near_line = [sum(lengths[r]-p<=config['stopline_zone_m'] for p in ps) for ps in positions]
        spatial[r].extend((*near_line,*map(int,flags)))
        if not nodes[roads[r]['startIntersection']]['virtual'] and not nodes[roads[r]['endIntersection']]['virtual']:
            spatial_tail[t] += sum(flags)
        detector_rows += 1
    red_values = {lane:array('i') for a in moves for movement in moves[a].values() for lane,_ in movement}
    for t in range(horizon):
        for a in controlled:
            pre_phase,pre_elapsed,_,_,executed_phase = phases[a][t*5:t*5+5]
            green_lanes = {lane for lane,_ in moves[a].get(pre_phase,())}
            local_lanes = {lane for movement in moves[a].values() for lane,_ in movement}
            for lane in local_lanes:
                road,index = lane.rsplit('_',1)
                q = at(road,t)[3+int(index)]
                previous_red = red_values[lane][-1] if t else 0
                red_values[lane].append(previous_red+1 if q and lane not in green_lanes else 0)
            if executed_phase and pre_elapsed>=5:
                for lane,dest in moves[a][executed_phase]:
                    road,index = lane.rsplit('_',1)
                    if spatial[road][t*6+int(index)]:
                        all_full = True
                        for end_lane in receivers[(a,lane,dest)]:
                            end_road,end_index = end_lane.rsplit('_',1)
                            all_full &= bool(spatial[end_road][t*6+3+int(end_index)])
                        spatial_block[t] += int(all_full)
    used = {item[field]['sequence'] for view in views for item in view['outgoing']
            for field in ('message','previous_message') if item.get(field)}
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
        sender = roads[r]['endIntersection']
        assert (phase,elapsed)==tuple(phases[sender][ts*5:ts*5+2]), 'Message native phase clock mismatch'
        arrivals[r].append((arr,ts,seq))
        if seq in used:
            selected[seq] = Message(r,seq,ts,sent,arr,d,phase,elapsed,tuple(json.loads(row['detector_queues'])))
        message_rows += 1
    latest = {}
    predecessors = {r:ReceivedPredecessors(items) for r,items in arrivals.items()}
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
        assert (raw['phase'],raw['phase_elapsed'])==tuple(phases[a][t*5+2:t*5+4])
        items = []
        for value in raw['outgoing']:
            value = dict(value)
            r = value['road']
            assert roads[r]['startIntersection']==a
            assert value['entered_now']==at(r,t)[1]
            assert value['entrance_stopped']==bool(at(r,t)[6])
            if summary['controller'].startswith('entry_'):
                assert value['entrance_lane_queues']==list(entrance_records[r][t*3:t*3+3])
                expected_history=[[k,list(entrance_records[r][k*3:k*3+3])] for k in (t-20,t-10) if k>=0]
                assert value['entrance_history']==expected_history
            message = value['message']
            pos = bisect_right(latest[r],(t,10**18,10**18))-1
            expected = latest[r][pos][2] if pos>=0 else None
            assert (message['sequence'] if message else None)==expected
            if message:
                obj = selected[message['sequence']]
                assert json.loads(json.dumps(asdict(obj)))==message
                assert value['entered_at_sample']==at(r,obj.sampled_at)[1]
                value['message'] = obj
            previous = value.get('previous_message')
            expected_previous = None
            if summary['method'] in ('crest_linear','crest_gru') and message:
                expected_previous = predecessors[r].query(t,message['sampled_at']-10)
            assert (previous['sequence'] if previous else None)==expected_previous
            if previous:
                prior_obj = selected[previous['sequence']]
                assert json.loads(json.dumps(asdict(prior_obj)))==previous
                value['previous_message'] = prior_obj
            items.append(Outgoing(**value))
        for lane,q,red in raw['queues']:
            r,lane_idx = lane.rsplit('_',1)
            assert roads[r]['endIntersection']==a
            assert q==at(r,t)[3+int(lane_idx)]
            assert red==red_values[lane][t]
        background=tuple(tuple(x) for x in raw.get('background',()))
        for lane,road,q in background:
            origin,idx=lane.rsplit('_',1)
            assert roads[origin]['endIntersection']==a and roads[road]['startIntersection']==a
            assert q==at(origin,t)[3+int(idx)]
            node=next(n for n in net['intersections'] if n['id']==a)
            assert any(link['type']=='turn_right' and link['startRoad']==origin and link['endRoad']==road
                       and any(ll['startLaneIndex']==int(idx) for ll in link['laneLinks']) for link in node['roadLinks'])
        running_q = tuple(tuple(x) for x in raw.get('running_queues', ()))
        view = View(t,a,raw['phase'],raw['phase_elapsed'],tuple(tuple(q) for q in raw['queues']),tuple(items),background,running_q)
        if summary['controller'].startswith(('receive_','entry_')):
            if summary['controller'].startswith('entry_'):
                from delayed_tsc.entry_receiving import choose_entry
                action,scores,audit=choose_entry(view,moves[a],summary['method'],summary['controller'])
            else:
                from delayed_tsc.receiving import choose_receiving
                action,scores,audit=choose_receiving(view,moves[a],summary['method'],summary['controller'])
            assert json.loads(json.dumps(audit))==receiving_records[t,a]
        else:
            action,scores = choose_policy(view,moves[a],summary['method'],summary['controller'])
        assert action==int(row['action'])
        assert scores=={int(k):v for k,v in json.loads(row['scores']).items()}
        def timely_message(item):
            sender=roads[item.road]['endIntersection']
            phase,elapsed=phases[sender][t*5:t*5+2] if sender in phases else (0,0)
            earlier=decisions_by_time.get(t,{}).get(sender)
            if sender<a and earlier and int(earlier['action'])!=int(earlier['phase_before']):
                phase,elapsed=0,0
            return Message(item.road,0,t,t,t,at(item.road,t)[2],phase,elapsed,tuple(at(item.road,t)[3:6]))
        refs = tuple(replace(item,entered_at_sample=at(item.road,t)[1],message=timely_message(item)) for item in items)
        reference,reference_scores = choose_policy(replace(view,outgoing=refs),moves[a],'cache',summary['controller'])
        assert reference==int(row['reference_action'])
        assert math.isclose(reference_scores[reference]-reference_scores[action],float(row['reference_score_loss']),abs_tol=1e-10)
        if t>=config['warmup_seconds']:
            checked += 1; disagreements += action!=reference
        for item in items:
            if not item.external_sink and summary['method']=='cache' and summary['delay_min']==summary['delay_max']==0:
                assert estimated_count(item,'cache')==at(item.road,t)[0]
            if not item.external_sink and summary['method']=='ledger':
                assert estimated_count(item,'ledger')>=at(item.road,t)[0]
            if not item.external_sink and summary['method'] in ('crest_linear','crest_gru'):
                predicted = estimated_count(item,summary['method'],t)
                assert 0<=predicted<=estimated_count(item,'ledger')
                if summary['delay_min']==summary['delay_max']==0:
                    assert predicted==at(item.road,t)[0]
    assert checked==summary['decision_count_after_warmup']
    assert disagreements==summary['same_state_reference_action_disagreements']
    traces = list(rows(case/'network.csv.gz'))
    after = [r for r in traces if int(r['time_s'])>config['warmup_seconds']]
    assert len(traces)==config['simulation_seconds']
    assert math.isclose(sum(int(r['road_stopped']) for r in after)/len(after),summary['mean_road_stopped_after_warmup'],abs_tol=1e-10)
    assert sum(int(r['entrance_stopped_roads']) for r in after)==summary['entrance_stopped_road_seconds']
    assert sum(int(r['blocked_green_candidate_lanes']) for r in after)==summary['blocked_green_candidate_lane_seconds']
    for t,row in enumerate(traces):
        assert int(row['continuous_spillback_lanes'])==spatial_tail[t]
        assert int(row['continuous_spillback_blocked_green_lanes'])==spatial_block[t]
    assert sum(spatial_tail[config['warmup_seconds']:])==summary['continuous_spillback_lane_seconds']
    assert sum(spatial_block[config['warmup_seconds']:])==summary['continuous_spillback_blocked_green_lane_seconds']
    last = traces[-1]
    assert int(last['completed'])+int(last['active'])+int(last['entry_buffer'])==summary['planned_vehicles']
    assert int(last['completed'])==summary['completed_vehicles']
    return {'status':'VERIFIED','case':case.name,'counter_rows':count_rows,'boundary_events':boundary_events,
            'message_rows':message_rows,'policy_inputs_recomputed':len(views),'detector_audit_rows':detector_rows,
            'native_phase_clocks_verified':True,'red_clocks_verified':True,'spatial_metrics_verified':True,'no_cityflow_used':True}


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
                            'policies_v2_sha256':sha(ROOT/'src/delayed_tsc/policies_v2.py'),
                            'config_sha256':sha(run/'config.json'),'data_manifest_sha256':sha(run/'data_manifest.json')}
            if any(c['method'].startswith('crest_') for c in config['conditions']):
                dependencies['crest_sha256']=sha(ROOT/'src/delayed_tsc/crest.py')
            if any(c['controller'].startswith('receive_') for c in config['conditions']):
                import os
                dependencies['receiving_sha256']=sha(ROOT/'src/delayed_tsc/receiving.py')
                for variable in ('CREST_GRU_MODEL','CREST_FUTURE_MODEL'):
                    folder=Path(os.environ[variable])
                    dependencies[variable]={name:sha(folder/name) for name in ('model.json','weights.npz')}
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
    negative = []
    for seed in config['seeds']:
        first = run/'cases'/('original_seed'+str(seed)+'_FT_D0')
        second = run/'cases'/('original_seed'+str(seed)+'_FT_D30')
        if (first/'summary.json').exists() and (second/'summary.json').exists():
            first_actions = [(r['time_s'],r['intersection'],r['action']) for r in rows(first/'decisions.csv.gz')]
            second_actions = [(r['time_s'],r['intersection'],r['action']) for r in rows(second/'decisions.csv.gz')]
            with gzip.open(first/'network.csv.gz','rb') as f:
                trace1 = f.read()
            with gzip.open(second/'network.csv.gz','rb') as f:
                trace2 = f.read()
            same = first_actions==second_actions and trace1==trace2
            negative.append({'seed':seed,'identical_actions_and_physical_trace':same})
    assert all(r['identical_actions_and_physical_trace'] for r in negative),'Fixed-time negative control failed; delay must not alter physical simulation by itself'
    status = {'status':'VERIFIED' if complete else 'VERIFIED_COMPLETED_SUBSET',
              'cases':results,'source_inputs_unchanged':True,'saved_code_hashes_match':True,
              'fixed_time_negative_controls':negative,
              'claim':'Recorded inputs/counters/actions verified; not real-world validity or proof of method superiority.'}
    save_json(run/'verification.json',status)
    print(json.dumps({'status':status['status'],'verified_cases':len(results)}),flush=True)


if __name__=='__main__':
    main()
