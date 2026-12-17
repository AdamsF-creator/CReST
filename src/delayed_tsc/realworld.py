"""Experiment002 adapter, versioned separately from sealed experiment001."""
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from collections import defaultdict, deque
from bisect import bisect_right, insort
import csv
import gzip
import hashlib
import json
import math
import random
import statistics
import time as walltime

from .core import Channel, Message, Outgoing, View, choose, estimated_count, trim_message_history
from .policies_v2 import choose_policy, connected_queue_to_entrance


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
    flows = json.loads(source_flow.read_text())
    nodes = {n['id']:n for n in roadnet['intersections']}
    roads = {r['id']:r for r in roadnet['roads']}
    legal = {(link['startRoad'],link['endRoad']) for node in nodes.values() for link in node['roadLinks']}
    assert sum(not n['virtual'] for n in nodes.values()) == config['expected_intersections']
    for f in flows:
        assert f['startTime'] == f['endTime']
        assert nodes[roads[f['route'][0]]['startIntersection']]['virtual']
        assert f['route'][-1] in roads
        assert all(pair in legal for pair in zip(f['route'], f['route'][1:])), 'Invalid source route; stop before modifying data'
    data_key = config['dataset'].lower()+'_'+sha(source_net)[:12]+'_'+sha(source_flow)[:12]+'_exact_v2'
    target = root/'data/derived'/data_key
    target.mkdir(parents=True, exist_ok=True)
    raw_net = target/'roadnet.json'
    if not raw_net.exists():
        raw_net.write_bytes(source_net.read_bytes())
    assert sha(raw_net) == sha(source_net)
    demand_file = target/'original.json'
    if demand_file.exists():
        assert demand_file.read_bytes()==source_flow.read_bytes()
    else:
        demand_file.write_bytes(source_flow.read_bytes())
    manifest = {'source_roadnet':str(source_net),'source_flow':str(source_flow),
                'source_roadnet_sha256':sha(source_net),'source_flow_sha256':sha(source_flow),
                'copied_roadnet_sha256':sha(raw_net),'datasets':{'original':{'records':len(flows),'sha256':sha(demand_file)}},
                'dataset':config['dataset'],'roadnet_controlled_intersections':config['expected_intersections'],'directed_roads':len(roads),
                'roadnet_unchanged':True,'retained_routes_legal':True,
                'raw_source_flow_records':len(flows),'excluded_invalid_routes':[],
                'internal_destination_records':sum(not nodes[roads[f['route'][-1]]['endIntersection']]['virtual'] for f in flows),
                'flow_unchanged':sha(demand_file)==sha(source_flow),
                'data_description':'Author-provided processed real-background simulation demand; not raw vehicle trajectory or real network-delay measurements',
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
    movements, controlled, receiver_lanes = {}, set(), {}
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
                    receiver_lanes.setdefault((a,lane,link['endRoad']),set()).add(f"{link['endRoad']}_{lane_link['endLaneIndex']}")
            movements[a][phase] = tuple(sorted(movement))
    ec = {'interval':1.0,'seed':seed,'dir':str(data.resolve())+'/', 'roadnetFile':'roadnet.json',
          'flowFile':scenario+'.json','rlTrafficLight':True,'laneChange':config['lane_change'],
          'saveReplay':False,'roadnetLogFile':str(output/'roadnet_log.json'),'replayLogFile':str(output/'replay.txt')}
    save_json(output/'cityflow_config.json',ec)
    engine = cityflow.Engine(str((output/'cityflow_config.json').resolve()),thread_num=1)
    signals = {a:{'green':1,'native':1,'since':0,'native_since':0,'pending':None,'due':None} for a in agents}
    for a in agents:
        engine.set_tl_phase(a,1)
    channel = Channel(condition['delay_min'],condition['delay_max'],seed+100003)
    received_history = defaultdict(list)
    entered, departed = dict.fromkeys(roads,0), dict.fromkeys(roads,0)
    previous = {r:set() for r in roads}
    entry_history = {r:[] for r in roads}
    entrance_history = {r:deque(maxlen=21) for r in roads}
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
    fields_network = ['time_s','road_stopped','active','entry_buffer','completed','entrance_stopped_roads','blocked_green_candidate_lanes','max_demanded_red_s',
                      'continuous_spillback_lanes','continuous_spillback_blocked_green_lanes']
    with ExitStack() as stack:
        def writer(name, fields):
            stream = stack.enter_context(gzip.open(output/(name+'.csv.gz'),'wt',encoding='utf-8',newline='',compresslevel=1))
            obj = csv.DictWriter(stream,fieldnames=fields)
            obj.writeheader()
            return obj
        counters = writer('counters',fields_counter)
        receiving_audit = writer('receiving_audit',['time_s','intersection','action','audit_json']) if condition['controller'].startswith(('receive_','entry_')) else None
        detector_audit = writer('detector_audit',['time_s','road','lane_stopped_positions','continuous_spillback_flags'])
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
                    s.update(green=s['pending'],native=s['pending'],since=t,native_since=t,pending=None,due=None)
                    engine.set_tl_phase(a,s['native'])
            lane_ids = engine.get_lane_vehicles()
            speed = engine.get_vehicle_speed()
            position = engine.get_vehicle_distance()
            lane_queue, line_queue, near_entrance, lane_spillback = {}, {}, {}, {}
            lane_running = {}
            road_ids = {}
            for r in roads:
                ids = set()
                entrance = False
                detector_q = []
                stopped_by_lane = []
                for lane in lanes[r]:
                    vehicles = physical_vehicles(lane_ids.get(lane,()),speed)
                    totals['shadow_lane_records_excluded'] += len(lane_ids.get(lane,()))-len(vehicles)
                    ids.update(vehicles)
                    q = line = run_q = 0
                    stopped_positions = []
                    for v in vehicles:
                        stopped = speed[v] < config['stopped_speed_mps']
                        remaining = lengths[r]-position[v]
                        if stopped:
                            stopped_positions.append(position[v])
                            if remaining <= config['incoming_detector_m']:
                                q += 1
                            if remaining <= config['stopline_zone_m']:
                                line += 1
                            if position[v] <= config['outgoing_detector_m']:
                                entrance = True
                        elif remaining <= config['incoming_detector_m']:
                            run_q += 1
                    lane_queue[lane], line_queue[lane], lane_running[lane] = q,line,run_q
                    detector_q.append(q)
                    stopped_by_lane.append(sorted(stopped_positions))
                    lane_spillback[lane] = connected_queue_to_entrance(stopped_positions,lengths[r],
                        config['outgoing_detector_m'],config['stopline_zone_m'],config['connected_queue_max_gap_m'])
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
                entrance_history[r].append((t,tuple(sum(p<=config['outgoing_detector_m'] for p in ps) for ps in stopped_by_lane)))
                counters.writerow(dict(zip(fields_counter,[t,r,len(ids),entered[r],departed[r],json.dumps(detector_q),int(entrance)])))
                detector_audit.writerow({'time_s':t,'road':r,'lane_stopped_positions':json.dumps(stopped_by_lane),
                    'continuous_spillback_flags':json.dumps([lane_spillback[lane] for lane in lanes[r]])})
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
                    msg = channel.send(r,t,departed[r],signals[b]['native'],t-signals[b]['native_since'],
                                       tuple(lane_queue[lane] for lane in lanes[r]))
                    messages.writerow({**asdict(msg),'detector_queues':json.dumps(msg.detector_queues)})
            arrivals = channel.deliver(t)
            if condition['method'] in ('crest_linear','crest_gru'):
                for message, accepted in arrivals:
                    insort(received_history[message.road], (message.sampled_at,message.sequence,message))
                    trim_message_history(received_history[message.road],channel.cache[message.road].sampled_at)
            if t%config['decision_seconds'] == 0:
                for a in agents:
                    s = signals[a]
                    items = []
                    for r in outgoing[a]:
                        msg = channel.cache.get(r)
                        historical = entry_history[r][msg.sampled_at] if msg else None
                        prior = None
                        if condition['method'] in ('crest_linear','crest_gru') and msg:
                            history = received_history[r]
                            pos = bisect_right(history,(msg.sampled_at-10,10**18))-1
                            if pos>=0:
                                prior = history[pos][2]
                        item=Outgoing(r,capacities[r],entered[r],historical,msg,near_entrance[r],r in sinks,prior)
                        if condition['controller'].startswith('entry_'):
                            local=dict(entrance_history[r])
                            item=replace(item,entrance_lane_queues=local[t],
                                entrance_history=tuple((k,local[k]) for k in (t-20,t-10) if k in local))
                        items.append(item)
                    background=()
                    if receiving_audit is not None:
                        right_links=[link for link in nodes[a]['roadLinks'] if link['type']=='turn_right']
                        background=tuple(sorted({(f"{link['startRoad']}_{ll['startLaneIndex']}",link['endRoad'],
                                                   lane_queue[f"{link['startRoad']}_{ll['startLaneIndex']}"])
                                                  for link in right_links for ll in link['laneLinks']}))
                        assert not {lane for lane,road,q in background} & controlled
                    needs_running = (
                        condition['controller'] in ('advanced_mp', 'crest_adv_mp', 'crest_adv_mp_s2')
                        or condition['controller'].startswith('entry_road_b2_v2_')
                    )
                    running_q = (
                        tuple((lane, lane_running[lane]) for r in incoming[a] for lane in lanes[r] if lane in controlled)
                        if needs_running
                        else ()
                    )
                    view = View(t,a,s['green'],t-s['since'],
                                tuple((lane,lane_queue[lane],red[lane]) for r in incoming[a] for lane in lanes[r] if lane in controlled),
                                tuple(items),background,running_q)
                    if receiving_audit is not None:
                        if condition['controller'].startswith('entry_'):
                            from .entry_receiving import choose_entry
                            action,scores,audit=choose_entry(view,movements[a],condition['method'],condition['controller'])
                        else:
                            from .receiving import choose_receiving
                            action,scores,audit=choose_receiving(view,movements[a],condition['method'],condition['controller'])
                        receiving_audit.writerow(dict(time_s=t,intersection=a,action=action,audit_json=json.dumps(audit,sort_keys=True)))
                    else:
                        action,scores = choose_policy(view,movements[a],condition['method'],condition['controller'])
                    def timely_message(item):
                        sender=roads[item.road]['endIntersection']
                        phase=signals[sender]['native'] if sender in signals else 0
                        elapsed=t-signals[sender]['native_since'] if sender in signals else 0
                        return Message(item.road,0,t,t,t,departed[item.road],phase,elapsed,tuple(lane_queue[lane] for lane in lanes[item.road]))
                    reference_items = tuple(replace(item, entered_at_sample=entered[item.road],
                        message=timely_message(item)) for item in items)
                    reference_action,reference_scores = choose_policy(replace(view,outgoing=reference_items),movements[a],'cache',condition['controller'])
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
                        estimate = estimated_count(item,condition['method'],t)
                        true = len(road_ids[item.road])
                        if condition['method']=='cache' and condition['delay_min']==condition['delay_max']==0:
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
                        s.update(pending=action,due=t+config['transition_seconds'],native=0,native_since=t)
                        engine.set_tl_phase(a,0)
            road_stopped = sum(speed[v] < config['stopped_speed_mps'] for ids in road_ids.values() for v in ids)
            tail = sum(near_entrance[r] for r in internal)
            blocked = 0
            spatial_blocked = 0
            for a in agents:
                s = signals[a]
                if s['native'] and t-s['since'] >= 5:
                    blocked += sum(bool(line_queue[lane]) and near_entrance[r] for lane,r in movements[a][s['native']])
                    spatial_blocked += sum(bool(line_queue[lane]) and all(lane_spillback[x] for x in receiver_lanes[(a,lane,r)])
                        for lane,r in movements[a][s['native']])
            spatial_tail = sum(lane_spillback[lane] for r in internal for lane in lanes[r])
            if t >= config['warmup_seconds']:
                totals['road_stopped'] += road_stopped
                totals['entrance_stopped_road_seconds'] += tail
                totals['blocked_green_candidate_lane_seconds'] += blocked
                totals['continuous_spillback_lane_seconds'] += spatial_tail
                totals['continuous_spillback_blocked_green_lane_seconds'] += spatial_blocked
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
            network.writerow(dict(zip(fields_network,[t+1,road_stopped,len(active),len(all_ids-active),len(completed),tail,blocked,max(red.values(),default=0),spatial_tail,spatial_blocked])))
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
        'dataset':config['dataset'],'controlled_intersections':len(agents),'schema_version':2,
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
        'continuous_spillback_lane_seconds':totals['continuous_spillback_lane_seconds'],
        'continuous_spillback_blocked_green_lane_seconds':totals['continuous_spillback_blocked_green_lane_seconds'],
        'max_demanded_red_s':totals['max_demanded_red_s'],
        'wall_time_s':elapsed,'vehicle_conservation_passed':True,'counter_samples':len(roads)*config['simulation_seconds'],
        'messages_sent':channel.sequence,'messages_delivered':channel.delivered,'old_messages_rejected':channel.rejected,
        'shadow_lane_records_excluded':int(totals['shadow_lane_records_excluded']),
        'observation_scope':'stopline 100m detector, outgoing entrance 20m; own cumulative entries; delayed neighbor cumulative exits',
        'scope_limit':'Real-background demand in simulation; detector-limited baseline adaptations, not a trained new method or real deployment.'}
    save_json(output/'summary.json',result)
    save_json(output/'event_examples.json',examples)
    save_json(output/'vehicle_outcomes.json',{'observed':len(seen),'completed':len(completed),
        'all_observed_stopped_seconds':stops,'completed_network_travel_seconds':completed_tt})
    return result
