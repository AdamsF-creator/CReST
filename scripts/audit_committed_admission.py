"""Post-freeze description of vehicles already on a connector to a known lane."""
import csv
import json
import argparse
from collections import Counter,defaultdict
from measure_lane_admission import RUN,OLD,PRE,records


def main(names):
    import cityflow
    for name in names:
        folder=RUN/"measurement"/name
        case=PRE/"training_cases"/name if name.startswith("learn_") else OLD/"evaluation/cases/original_seed11_future_D10"
        audit_one(cityflow,name,folder,case)


def audit_one(cityflow,name,folder,case):
    cfg=folder/"cityflow_config.json"
    from pathlib import Path
    net=json.loads((Path(json.loads(cfg.read_bytes())["dir"])/"roadnet.json").read_bytes())
    active_nodes={node["id"] for node in net["intersections"] if not node["virtual"]}
    internal={r["id"] for r in net["roads"] if r["startIntersection"] in active_nodes and r["endIntersection"] in active_nodes}
    schedule=defaultdict(list)
    for row in records(case/"decisions.csv.gz"):
        if row["phase_before"]!=row["action"]:
            t=int(row["time_s"])
            schedule[t].append((row["intersection"],0))
            schedule[t+5].append((row["intersection"],int(row["action"])))
    engine=cityflow.Engine(str(cfg),thread_num=1)
    for a in sorted(active_nodes):
        engine.set_tl_phase(a,1)
    events=iter(records(case/"boundary_events.csv.gz"))
    event=next(events,None)
    network=iter(records(case/"network.csv.gz"))
    window_count,exposures,arrivals=Counter(),Counter(),Counter()
    edge_windows,edge_exposures,edge_arrivals=Counter(),Counter(),Counter()
    cohort={}
    for t in range(3600):
        for a,p in schedule[t]:
            engine.set_tl_phase(a,p)
        lanes=engine.get_lane_vehicles()
        while event and int(event["time_s"])==t:
            road=event["road"]
            for v in json.loads(event["entered_ids"]):
                if v in cohort:
                    target,key=cohort.pop(v)
                    assert road==target.rsplit("_",1)[0] and v in lanes[target],(v,target,road)
                    arrivals[key]+=1
                    edge_arrivals[target,key[1]]+=1
            event=next(events,None)
        if t%5==0 and 600<=t<=3595:
            cohort={}
            if t<3595:
                on_connectors=set(engine.get_vehicles(False))
                for ids in lanes.values():
                    on_connectors.difference_update(ids)
                speed,position=engine.get_vehicle_speed(),engine.get_vehicle_distance()
                lane_keys={}
                for v in on_connectors:
                    drivable=engine.get_vehicle_info(v)["drivable"]
                    assert "_TO_" in drivable,drivable
                    target=drivable.split("_TO_")[1]
                    road,index=target.rsplit("_",1)
                    if road not in internal:
                        continue
                    if target not in lane_keys:
                        stopped=any(w in speed and speed[w]<.1 and position[w]<=20 for w in lanes[target])
                        lane_keys[target]=(int(index),int(stopped))
                    key=lane_keys[target]
                    cohort[v]=(target,key)
                    exposures[key]+=1
                    edge_exposures[target,key[1]]+=1
                for target,key in lane_keys.items():
                    edge_windows[target,key[1]]+=1
                window_count.update(lane_keys.values())
        engine.next_step()
        r=next(network)
        if t%5==4:
            assert len(engine.get_vehicles(False))==int(r["active"])
    assert event is None
    with (RUN/f"committed_vehicle_audit_{name}.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["lane_index","initially_stopped","exposed_lane_windows","vehicle_window_exposures","entered_within_5s"])
        for k in sorted(window_count):
            assert arrivals[k]<=exposures[k]
            writer.writerow([*k,window_count[k],exposures[k],arrivals[k]])
    with (RUN/f"committed_vehicle_by_road_{name}.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["target_lane","initially_stopped","lane_windows","vehicle_window_exposures","entered_within_5s"])
        for k in sorted(set(edge_windows)|set(edge_exposures)|set(edge_arrivals)):
            writer.writerow([k[0],k[1],edge_windows[k],edge_exposures[k],edge_arrivals[k]])
    (folder/"committed_vehicle_summary.json").write_text(json.dumps({
        "episode":name,"exposed":{str(k):v for k,v in exposures.items()},
        "entered":{str(k):v for k,v in arrivals.items()},
        "windows":{str(k):v for k,v in window_count.items()}},indent=2))
    print(name,"confirmed connector exposure and entries",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--episodes",nargs="*",default=["original_high_D10"])
    args=parser.parse_args()
    main(args.episodes)
