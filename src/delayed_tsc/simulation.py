"""CityFlow adapter: engine truth remains here; policies accept immutable Views only."""
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
import random
import statistics
import time as walltime

from .core import Channel, Message, Outgoing, View, choose, estimated_count


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    index = (len(values)-1)*p
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high]-values[low])*(index-low)


def physical_vehicles(vehicle_ids, speeds):
    """CityFlow lane changing inserts shadow objects; these are not extra cars."""
    result = []
    for vehicle in vehicle_ids:
        if vehicle in speeds:
            result.append(vehicle)
        else:
            assert vehicle.endswith('_shadow') and vehicle[:-7] in speeds, ('Unknown vehicle object',vehicle)
    return result


def prepare_data(root, config):
    source_net = (root/config['source_roadnet']).resolve()
    source_flow = (root/config['source_flow']).resolve()
    roadnet = json.loads(source_net.read_text())
    raw_flows = json.loads(source_flow.read_text())
    nodes = {n['id']:n for n in roadnet['intersections']}
    roads = {r['id']:r for r in roadnet['roads']}
    legal = {(link['startRoad'],link['endRoad']) for node in nodes.values() for link in node['roadLinks']}
    assert sum(not n['virtual'] for n in nodes.values()) == 16
    excluded = []
    flows = []
    for source_index,f in enumerate(raw_flows):
        assert f['startTime'] == f['endTime']
        assert nodes[roads[f['route'][0]]['startIntersection']]['virtual']
        assert nodes[roads[f['route'][-1]]['endIntersection']]['virtual']
        bad = [pair for pair in zip(f['route'], f['route'][1:]) if pair not in legal]
        if bad:
            excluded.append({'source_index':source_index,'startTime':f['startTime'],'route':f['route'],'illegal_transitions':bad})
        else:
            flows.append(f)
    data_key = sha(source_net)[:12]+'_'+sha(source_flow)[:12]+'_'+str(config['demand_seed'])+'_legal_v1'
    target = root/'data/derived'/data_key
    target.mkdir(parents=True, exist_ok=True)
    raw_net = target/'roadnet.json'
    if not raw_net.exists():
        raw_net.write_bytes(source_net.read_bytes())
    assert sha(raw_net) == sha(source_net)
    raw_copy = target/'original_raw_NOT_FOR_SIMULATION.json'
    if not raw_copy.exists():
        raw_copy.write_bytes(source_flow.read_bytes())
    assert sha(raw_copy) == sha(source_flow)
    rng = random.Random(config['demand_seed'])
    low = [f for f in flows if rng.random() < 0.5]
    pulse = list(flows)
    for f in flows:
        if 1200 <= f['startTime'] < 1800:
            extra = dict(f, startTime=f['startTime']+1, endTime=f['endTime']+1)
            pulse.append(extra)
    datasets = {'original':flows, 'low':low, 'pulse':pulse}
    counts = {}
    for name, demand in datasets.items():
        file = target/(name+'.json')
        expected = json.dumps(demand, separators=(',',':')).encode()
        if file.exists():
            assert file.read_bytes() == expected, 'Derived dataset conflict; do not overwrite'
        else:
            file.write_bytes(expected)
        counts[name] = {'records':len(demand), 'sha256':sha(file)}
    manifest = {'source_roadnet':str(source_net),'source_flow':str(source_flow),
                'source_roadnet_sha256':sha(source_net),'source_flow_sha256':sha(source_flow),
                'copied_roadnet_sha256':sha(raw_net),'datasets':counts,
                'roadnet_controlled_intersections':16,'directed_roads':len(roads),
                'roadnet_unchanged':True,'retained_routes_legal':True,
                'raw_source_flow_records':len(raw_flows),'excluded_invalid_routes':excluded,
                'raw_source_copy_sha256':sha(raw_copy),
                'low_rule':'Bernoulli retention p=0.5 with fixed demand_seed',
                'pulse_rule':'Duplicate departures in [1200,1800) with +1s; original demand retained',
                'data_key':data_key}
    save_json(target/'manifest.json',manifest)
    return target, manifest


def simulate(data, config, output, scenario, seed, condition):
    import cityflow
    started = walltime.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    net = json.loads((data/'roadnet.json').read_text())
    flows = json.loads((data/(scenario+'.json')).read_text())
    nodes = {n['id']:n for n in net['intersections']}
    roads = {r['id']:r for r in net['roads']}
    agents = sorted(n for n in nodes if not nodes[n]['virtual'])
    lanes = {r:tuple(f'{r}_{i}' for i in range(len(road['lanes']))) for r,road in roads.items()}
    lengths, capacities = {}, {}
    for r,road in roads.items():
        length = sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(road['points'],road['points'][1:]))
        lengths[r] = length-nodes[road['startIntersection']]['width']-nodes[road['endIntersection']]['width']
        capacities[r] = max(1, math.floor(lengths[r]/7.5)*len(road['lanes']))
    incoming = {a:tuple(r for r in roads if roads[r]['endIntersection']==a) for a in agents}
    outgoing = {a:tuple(r for r in roads if roads[r]['startIntersection']==a) for a in agents}
    internal = tuple(r for r in roads if not nodes[roads[r]['startIntersection']]['virtual'] and
                     not nodes[roads[r]['endIntersection']]['virtual'])
    sinks = {r for r in roads if nodes[roads[r]['endIntersection']]['virtual']}
    movements, controlled = {}, set()
    for a in agents:
        movements[a] = {}
        for phase in range(1,5):
            links = nodes[a]['trafficLight']['lightphases'][phase]['availableRoadLinks']
            movement = set()
            for idx in links:
                link = nodes[a]['roadLinks'][idx]
                if link['type']=='turn_right':
                    continue
                for lane_link in link['laneLinks']:
                    lane = f"{link['startRoad']}_{lane_link['startLaneIndex']}"
                    movement.add((lane,link['endRoad']))
                    controlled.add(lane)
            movements[a][phase] = tuple(sorted(movement))
    ec = {'interval':1.0,'seed':seed,'dir':str(data.resolve())+'/', 'roadnetFile':'roadnet.json',
          'flowFile':scenario+'.json','rlTrafficLight':True,'laneChange':config['lane_change'],
          'saveReplay':False,'roadnetLogFile':str(output/'roadnet_log.json'),'replayLogFile':str(output/'replay.txt')}
    save_json(output/'cityflow_config.json',ec)
    engine = cityflow.Engine(str((output/'cityflow_config.json').resolve()),thread_num=1)
    signals = {a:{'green':1,'native':1,'since':0,'pending':None,'due':None} for a in agents}
    for a in agents:
        engine.set_tl_phase(a,1)
    channel = Channel(condition['delay_min'],condition['delay_max'],seed+100003)
    entered, departed = dict.fromkeys(roads,0), dict.fromkeys(roads,0)
    previous = {r:set() for r in roads}
    entry_history = {r:[] for r in roads}
    red = dict.fromkeys(controlled,0)
    seen, previous_all = set(), set()
    actual_entry, completed = {}, {}
    vehicle_stopped = defaultdict(int)
    totals = defaultdict(float)
    state_rows = decision_rows = mismatches = 0
    examples = []
    sampling = config['message_period_seconds']
    fields_counter = ['time_s','road','vehicles','entered_cumulative','departed_cumulative','detector_queue','entrance_stopped']
    fields_msg = ['road','sequence','sampled_at','sent_at','arrived_at','departed','phase','phase_elapsed','detector_queues']
    fields_dec = ['time_s','intersection','phase_before','action','reference_action','reference_score_loss','scores','input_sha256','input_json']
    fields_state = ['time_s','observer','road','sampled_at','sent_at','arrived_at','age_s','capacity','true_count','estimated_count','space_overestimate','space_underestimate']
    fields_network = ['time_s','road_stopped','active','entry_buffer','completed','entrance_stopped_roads','blocked_green_candidate_lanes','max_demanded_red_s']
    with ExitStack() as stack:
        def writer(name, fields):
            stream = stack.enter_context(gzip.open(output/(name+'.csv.gz'),'wt',encoding='utf-8',newline='',compresslevel=1))
            obj = csv.DictWriter(stream,fieldnames=fields)
            obj.writeheader()
            return obj
        counters = writer('counters',fields_counter)
        boundaries = writer('boundary_events',['time_s','road','entered_ids','departed_ids'])
        messages = writer('messages',fields_msg)
        decisions = writer('decisions',fields_dec)
        states = writer('state_errors',fields_state)
        network = writer('network',fields_network)
        for t in range(config['simulation_seconds']):
            if walltime.monotonic()-started > config['case_timeout_seconds']:
                raise TimeoutError('Per-case hard timeout exceeded')
            assert int(engine.get_current_time()) == t
            for a,s in signals.items():
                if s['due'] == t:
                    s.update(green=s['pending'],native=s['pending'],since=t,pending=None,due=None)
                    engine.set_tl_phase(a,s['native'])
            lane_ids = engine.get_lane_vehicles()
            speed = engine.get_vehicle_speed()
            position = engine.get_vehicle_distance()
            lane_queue, line_queue, near_entrance = {}, {}, {}
            road_ids = {}
            for r in roads:
                ids = set()
                entrance = False
                detector_q = []
                for lane in lanes[r]:
                    vehicles = physical_vehicles(lane_ids.get(lane,()),speed)
                    totals['shadow_lane_records_excluded'] += len(lane_ids.get(lane,()))-len(vehicles)
                    ids.update(vehicles)
                    q = line = 0
                    for v in vehicles:
                        stopped = speed[v] < config['stopped_speed_mps']
                        remaining = lengths[r]-position[v]
                        if stopped:
                            if remaining <= config['incoming_detector_m']:
                                q += 1
                            if remaining <= config['stopline_zone_m']:
                                line += 1
                            if position[v] <= config['outgoing_detector_m']:
                                entrance = True
                    lane_queue[lane], line_queue[lane] = q,line
                    detector_q.append(q)
                road_ids[r] = ids
                added, removed = ids-previous[r], previous[r]-ids
                if added or removed:
                    boundaries.writerow({'time_s':t,'road':r,'entered_ids':json.dumps(sorted(added)),
                                         'departed_ids':json.dumps(sorted(removed))})
                entered[r] += len(added)
                departed[r] += len(removed)
                assert entered[r]-departed[r] == len(ids), 'Road conservation failure'
                entry_history[r].append(entered[r])
                near_entrance[r] = entrance
                counters.writerow(dict(zip(fields_counter,[t,r,len(ids),entered[r],departed[r],json.dumps(detector_q),int(entrance)])))
            for a in agents:
                active_movements = movements[a].get(signals[a]['native'],())
                green_lanes = {lane for lane,_ in active_movements}
                for r in incoming[a]:
                    for lane in lanes[r]:
                        if lane in red:
                            red[lane] = red[lane]+1 if lane_queue[lane] and lane not in green_lanes else 0
            if t%sampling == 0:
                for r in internal:
                    b = roads[r]['endIntersection']
                    msg = channel.send(r,t,departed[r],signals[b]['native'],t-signals[b]['since'],
                                       tuple(lane_queue[lane] for lane in lanes[r]))
                    messages.writerow({**asdict(msg),'detector_queues':json.dumps(msg.detector_queues)})
            channel.deliver(t)
            if t%config['decision_seconds'] == 0:
                for a in agents:
                    s = signals[a]
                    items = []
                    for r in outgoing[a]:
                        msg = channel.cache.get(r)
                        historical = entry_history[r][msg.sampled_at] if msg else None
                        items.append(Outgoing(r,capacities[r],entered[r],historical,msg,near_entrance[r],r in sinks))
                    view = View(t,a,s['green'],t-s['since'],
                                tuple((lane,lane_queue[lane],red[lane]) for r in incoming[a] for lane in lanes[r] if lane in controlled),
                                tuple(items))
                    action,scores = choose(view,movements[a],condition['method'])
                    reference_items = tuple(replace(item, entered_at_sample=entered[item.road],
                        message=Message(item.road,0,t,t,t,departed[item.road],0,0,())) for item in items)
                    reference_action,reference_scores = choose(replace(view,outgoing=reference_items),movements[a],'cache')
                    # Fairness overrides may intentionally choose below maximal throughput-proxy score.
                    reference_relative_loss = reference_scores[reference_action]-reference_scores[action]
                    serialized = json.dumps(asdict(view),sort_keys=True,separators=(',',':'))
                    decisions.writerow(dict(zip(fields_dec,[t,a,s['green'],action,reference_action,reference_relative_loss,
                        json.dumps(scores,sort_keys=True),hashlib.sha256(serialized.encode()).hexdigest(),serialized])))
                    if t >= config['warmup_seconds']:
                        decision_rows += 1
                        mismatches += action != reference_action
                        totals['reference_score_loss'] += reference_relative_loss
                    for item in items:
                        if item.external_sink:
                            continue
                        estimate = estimated_count(item,condition['method'])
                        true = len(road_ids[item.road])
                        if condition['name']=='cache_D0':
                            assert estimate == true, 'D0 count reconstruction differs from truth'
                        if condition['method']=='ledger':
                            assert estimate >= true, 'Conservative ledger underestimated vehicle count'
                        true_space = max(0,item.capacity-true)
                        estimated_space = max(0,item.capacity-estimate)
                        m = item.message
                        assert m is None or (m.sampled_at <= m.sent_at <= m.arrived_at <= t)
                        state = [t,a,item.road,m.sampled_at if m else '',m.sent_at if m else '',m.arrived_at if m else '',
                                 t-m.sampled_at if m else '',item.capacity,true,estimate,
                                 max(0,estimated_space-true_space),max(0,true_space-estimated_space)]
                        states.writerow(dict(zip(fields_state,state)))
                        if t >= config['warmup_seconds']:
                            state_rows += 1
                            totals['absolute_count_error'] += abs(estimate-true)
                            totals['space_overestimate'] += state[-2]
                            totals['space_underestimate'] += state[-1]
                            totals['state_ages'] += t-m.sampled_at if m else 0
                            totals['state_ages_count'] += int(m is not None)
                    if action != reference_action and t >= config['warmup_seconds'] and len(examples)<6:
                        examples.append({'time_s':t,'intersection':a,'action':action,'reference_action':reference_action,
                            'reference_scores':reference_scores,'scores':scores,'input':asdict(view),
                            'true_outgoing_counts':{item.road:len(road_ids[item.road]) for item in items}})
                    if action != s['green']:
                        assert s['due'] is None
                        s.update(pending=action,due=t+config['transition_seconds'],native=0)
                        engine.set_tl_phase(a,0)
            road_stopped = sum(speed[v] < config['stopped_speed_mps'] for ids in road_ids.values() for v in ids)
            tail = sum(near_entrance[r] for r in internal)
            blocked = 0
            for a in agents:
                s = signals[a]
                if s['native'] and t-s['since'] >= 5:
                    blocked += sum(bool(line_queue[lane]) and near_entrance[r] for lane,r in movements[a][s['native']])
            if t >= config['warmup_seconds']:
                totals['road_stopped'] += road_stopped
                totals['entrance_stopped_road_seconds'] += tail
                totals['blocked_green_candidate_lane_seconds'] += blocked
                totals['max_demanded_red_s'] = max(totals['max_demanded_red_s'], max(red.values(),default=0))
                for v,val in speed.items():
                    if val < config['stopped_speed_mps']:
                        vehicle_stopped[v] += 1
            previous = road_ids
            engine.next_step()
            active = set(engine.get_vehicles(include_waiting=False))
            all_ids = set(engine.get_vehicles(include_waiting=True))
            for v in active:
                actual_entry.setdefault(v,t+1)
            for v in previous_all-all_ids:
                completed[v] = t+1
            seen.update(all_ids)
            previous_all = all_ids
            network.writerow(dict(zip(fields_network,[t+1,road_stopped,len(active),len(all_ids-active),len(completed),tail,blocked,max(red.values(),default=0)])))
    elapsed = walltime.monotonic()-started
    planned = sum(f['startTime'] < config['simulation_seconds'] for f in flows)
    assert len(completed)+len(previous_all) == planned == len(seen), (len(completed),len(previous_all),planned,len(seen))
    # The snapshot is used for final audit, not controller input.
    engine.snapshot().dump(str((output/'final_snapshot.json').resolve()))
    snap = json.loads((output/'final_snapshot.json').read_text())
    assert snap['finishedVehicleCnt'] == len(completed)
    completed_tt = [t-actual_entry[v] for v,t in completed.items()]
    stops = [vehicle_stopped[v] for v in seen]
    evaluated = config['simulation_seconds']-config['warmup_seconds']
    result = {'status':'PASSED','scenario':scenario,'seed':seed,**condition,
        'simulation_seconds':config['simulation_seconds'],'warmup_seconds':config['warmup_seconds'],
        'planned_vehicles':planned,'completed_vehicles':len(completed),
        'completed_after_warmup':sum(t>config['warmup_seconds'] for t in completed.values()),
        'active_at_end':len(active),'entry_buffer_at_end':len(previous_all-active),
        'completed_mean_network_travel_s':statistics.mean(completed_tt) if completed_tt else None,
        'all_observed_vehicle_stopped_p95_s':percentile(stops,0.95),
        'all_observed_vehicle_stopped_p99_s':percentile(stops,0.99),
        'mean_road_stopped_after_warmup':totals['road_stopped']/evaluated,
        'decision_count_after_warmup':decision_rows,'same_state_reference_action_disagreements':mismatches,
        'same_state_reference_action_disagreement_rate':mismatches/decision_rows if decision_rows else 0,
        'mean_reference_score_loss':totals['reference_score_loss']/decision_rows if decision_rows else 0,
        'mean_absolute_road_count_error':totals['absolute_count_error']/state_rows if state_rows else 0,
        'mean_nominal_space_overestimate':totals['space_overestimate']/state_rows if state_rows else 0,
        'mean_nominal_space_underestimate':totals['space_underestimate']/state_rows if state_rows else 0,
        'mean_message_age_at_decision_s':totals['state_ages']/totals['state_ages_count'] if totals['state_ages_count'] else None,
        'entrance_stopped_road_seconds':totals['entrance_stopped_road_seconds'],
        'blocked_green_candidate_lane_seconds':totals['blocked_green_candidate_lane_seconds'],
        'max_demanded_red_s':totals['max_demanded_red_s'],
        'wall_time_s':elapsed,'vehicle_conservation_passed':True,'counter_samples':len(roads)*config['simulation_seconds'],
        'messages_sent':channel.sequence,'messages_delivered':channel.delivered,'old_messages_rejected':channel.rejected,
        'shadow_lane_records_excluded':int(totals['shadow_lane_records_excluded']),
        'observation_scope':'stopline 100m detector, outgoing entrance 20m; own cumulative entries; delayed neighbor cumulative exits',
        'scope_limit':'Exploratory heuristic probe; space/blocking are proxies; no claim of novel method efficacy or real deployment.'}
    save_json(output/'summary.json',result)
    save_json(output/'event_examples.json',examples)
    save_json(output/'vehicle_outcomes.json',{'observed':len(seen),'completed':len(completed),
        'all_observed_stopped_seconds':stops,'completed_network_travel_seconds':completed_tt})
    return result
