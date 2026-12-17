"""Paired 35-second snapshot branches; truthful oracle is evaluation-only."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]


def csvrows(path):
    with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
        yield from csv.DictReader(f)


class Captured(Exception):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--scenarios',nargs='+',default=['original'])
    parser.add_argument('--name',default='snapshot_branches_v1')
    parser.add_argument('--not-before',type=int,default=600)
    parser.add_argument('--condition',default='MP_D30')
    parser.add_argument('--event-time',type=int)
    parser.add_argument('--intersection')
    parser.add_argument('--destination',type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    # Replay the exact saved simulation/controller code, not whatever is edited later.
    sys.path.insert(0,str(run/'code/src'))
    from delayed_tsc.realworld import simulate, save_json, physical_vehicles
    import cityflow
    native = cityflow.Engine
    if (args.event_time is None) != (args.intersection is None):
        parser.error('event-time and intersection are required together')
    destination = args.destination or run/'diagnostics'/args.name
    destination.mkdir(parents=True,exist_ok=False)
    (destination/'diagnose_events_executed.py').write_bytes(Path(__file__).read_bytes())
    save_json(destination/'implementation.json',{'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'selection':{'not_before':args.not_before,'event_time':args.event_time,'intersection':args.intersection,
                     'seed':11,'condition':args.condition},
        'scope':'offline evaluation-only counterfactual; no new controller result'})
    all_results = []
    for scenario in args.scenarios:
        key = scenario+'_seed11_'+args.condition
        case = run/'cases'/key
        if not (case/'event_examples.json').is_file():
            raise FileNotFoundError(f'Missing completed case: {case}')
        first = next((r for r in csvrows(case/'decisions.csv.gz') if int(r['time_s'])>=args.not_before
                      and r['action']!=r['reference_action'] and (args.event_time is None or
                      (int(r['time_s'])==args.event_time and r['intersection']==args.intersection))),None)
        if first is None:
            all_results.append({'scenario':scenario,'status':'NO_DISAGREEMENT'})
            continue
        event = {'time_s':int(first['time_s']),'intersection':first['intersection'],'action':int(first['action']),
                 'reference_action':int(first['reference_action']),'input':json.loads(first['input_json'])}
        event['true_outgoing_counts'] = {r['road']:int(r['true_count']) for r in csvrows(case/'state_errors.csv.gz')
            if int(r['time_s'])==event['time_s'] and r['observer']==event['intersection']}
        t,target = event['time_s'],event['intersection']
        out = destination/scenario
        out.mkdir()
        save_json(out/'selected_event.json',event)
        spec = json.loads((run/'specs'/(key+'.json')).read_text())
        snapshot_file = out/'decision_before.json'
        holder = []
        class Intercept:
            def __init__(self,*a,**kw):
                self.engine = native(*a,**kw)
                holder.append(self.engine)
            def __getattr__(self,key):
                return getattr(self.engine,key)
            def get_current_time(self):
                now = self.engine.get_current_time()
                if int(now)==t:
                    self.engine.snapshot().dump(str(snapshot_file))
                    raise Captured()
                return now
        cityflow.Engine = Intercept
        try:
            simulate(Path(spec['data']),spec['config'],out/'replay_prefix',scenario,spec['seed'],spec['condition'])
            raise RuntimeError('Requested snapshot was not captured')
        except Captured:
            pass
        finally:
            cityflow.Engine = native
        snapshot = json.loads(snapshot_file.read_text())
        initial_completed = snapshot['finishedVehicleCnt']
        engine_config = out/'replay_prefix/cityflow_config.json'
        net = json.loads((Path(spec['data'])/'roadnet.json').read_text())
        nodes = {n['id']:n for n in net['intersections']}
        roads = {r['id']:r for r in net['roads']}
        lane_names = {r:tuple(f'{r}_{i}' for i in range(len(road['lanes']))) for r,road in roads.items()}
        lengths = {}
        import math
        for r,road in roads.items():
            lengths[r] = sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(road['points'],road['points'][1:]))-nodes[road['startIntersection']]['width']-nodes[road['endIntersection']]['width']
        decisions = [r for r in csvrows(case/'decisions.csv.gz') if int(r['time_s'])==t]
        actions = {r['intersection']:int(r['action']) for r in decisions}
        controlled = {node_id for node_id,node in nodes.items() if not node['virtual']}
        assert set(actions)==controlled and len(actions)==spec['config']['expected_intersections']
        expected = [r for r in csvrows(case/'network.csv.gz') if t<int(r['time_s'])<=t+spec['config']['decision_seconds']]
        def measure(engine):
            speed = engine.get_vehicle_speed()
            position = engine.get_vehicle_distance()
            raw = engine.get_lane_vehicles()
            vehicle_sets = {r:{v for lane in ls for v in physical_vehicles(raw.get(lane,()),speed)} for r,ls in lane_names.items()}
            stopped = sum(speed[v]<0.1 for ids in vehicle_sets.values() for v in ids)
            local_queued = sum(speed[v]<0.1 and lengths[r]-position[v]<=spec['config']['incoming_detector_m']
                for r,ids in vehicle_sets.items() if roads[r]['endIntersection']==target for v in ids)
            return vehicle_sets,stopped,local_queued
        def branch(arm, change):
            engine = native(str(engine_config),thread_num=1)
            engine.load_from_file(str(snapshot_file))
            assert int(engine.get_current_time())==t
            choices = dict(actions)
            if change:
                choices[target] = event['reference_action']
            switched = []
            for a,action in choices.items():
                before = snapshot['trafficLights'][a]['curPhaseIndex']
                if action!=before:
                    engine.set_tl_phase(a,0)
                    switched.append(a)
            previous_all = set(engine.get_vehicles(include_waiting=True))
            completed = initial_completed
            trace = []
            local_seconds = network_seconds = departures = 0
            for offset in range(spec['config']['decision_seconds']):
                if offset==spec['config']['transition_seconds']:
                    for a in switched:
                        engine.set_tl_phase(a,choices[a])
                before,stopped,local_q = measure(engine)
                network_seconds += stopped
                local_seconds += local_q
                engine.next_step()
                after,_,_ = measure(engine)
                departures += sum(len(before[r]-after[r]) for r in roads if roads[r]['endIntersection']==target)
                active = set(engine.get_vehicles(include_waiting=False))
                all_ids = set(engine.get_vehicles(include_waiting=True))
                completed += len(previous_all-all_ids)
                previous_all = all_ids
                trace.append({'time_s':t+offset+1,'road_stopped':stopped,'active':len(active),
                              'entry_buffer':len(all_ids-active),'completed':completed})
            if not change:
                for actual,reference in zip(trace,expected):
                    assert all(actual[k]==int(reference[k]) for k in actual), ('Factual branch mismatch',actual,reference)
                assert len(trace)==len(expected)
            result = {'arm':arm,'target_phase':choices[target],'network_stopped_vehicle_seconds':network_seconds,
                'target_detector_queued_vehicle_seconds':local_seconds,'target_incoming_road_departures_including_right_turn':departures,
                'completed_at_end':completed,'entry_buffer_at_end':trace[-1]['entry_buffer'],'trace':trace}
            save_json(out/(arm+'.json'),result)
            return result
        factual = branch('factual',False)
        repeated = branch('factual_repeat',False)
        assert factual['trace']==repeated['trace']
        counterfactual = branch('timely_reference_action',True)
        keys = ('network_stopped_vehicle_seconds','target_detector_queued_vehicle_seconds',
                'target_incoming_road_departures_including_right_turn','completed_at_end','entry_buffer_at_end')
        result = {'scenario':scenario,'status':'VERIFIED_BRANCH','time_s':t,'intersection':target,
            'factual_action':event['action'],'reference_action':event['reference_action'],
            'factual_reproduces_original_per_second':True,'factual_repeat_exact':True,
            'counterfactual_minus_factual':{k:counterfactual[k]-factual[k] for k in keys},
            'note':'The timely-reference action is not an optimal action; differences are case-level only.'}
        save_json(out/'comparison.json',result)
        all_results.append(result)
        print(json.dumps(result),flush=True)
    save_json(destination/'summary.json',all_results)


if __name__=='__main__':
    main()
