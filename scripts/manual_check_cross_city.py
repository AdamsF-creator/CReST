"""Read-only audit of the worked Hangzhou decision. Optionally rerun one case in a temporary directory."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

RUN = Path(__file__).resolve().parents[1]/'results/experiment_003/cross_city_v1'
CITY = RUN/'Hangzhou'
CASE = CITY/'cases/original_seed11_MP_D10'
NODE, TIME = 'intersection_4_3', 665


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with gzip.open(path, 'rt', encoding='utf8', newline='') as f:
        yield from csv.DictReader(f)


def check_event():
    decisions = list(rows(CASE/'decisions.csv.gz'))
    selected, = (r for r in decisions if r['intersection']==NODE and int(r['time_s'])==TIME)
    view = json.loads(selected['input_json'])
    net = read(CITY/'data/roadnet.json')
    node = next(n for n in net['intersections'] if n['id']==NODE)
    counts = {r['road']:json.loads(r['detector_queue']) for r in rows(CASE/'counters.csv.gz')
              if int(r['time_s'])==TIME}
    newest = {}
    for packet in rows(CASE/'messages.csv.gz'):
        if int(packet['arrived_at'])<=TIME:
            key = (int(packet['sampled_at']),int(packet['sequence']))
            road = packet['road']
            if road not in newest or key>newest[road][0]:
                newest[road] = key,packet
    old,now = {},{}
    for out in view['outgoing']:
        road = out['road']
        if out['external_sink']:
            old[road] = now[road] = 0
            continue
        key,pkt = newest[road]
        assert key==(655,out['message']['sequence'])
        assert int(pkt['sent_at'])==655 and int(pkt['arrived_at'])==TIME
        old[road] = sum(json.loads(pkt['detector_queues']))
        now[road] = sum(counts[road])
        print(road,'seq',pkt['sequence'],'queue at sample / now',old[road],now[road])
    scores = []
    for downstream in (old,now):
        values = {}
        for phase in range(1,5):
            moves = set()
            for idx in node['trafficLight']['lightphases'][phase]['availableRoadLinks']:
                link = node['roadLinks'][idx]
                if link['type']!='turn_right':
                    for lane in link['laneLinks']:
                        moves.add((link['startRoad'],lane['startLaneIndex'],link['endRoad']))
            values[phase] = sum(counts[r][i]-downstream[d] for r,i,d in moves)
        scores.append(values)
    actions = [max(v,key=lambda p:(v[p],p==view['phase'],-p)) for v in scores]
    assert scores[0]=={int(k):v for k,v in json.loads(selected['scores']).items()}
    assert actions==[int(selected['action']),int(selected['reference_action'])]==[3,1]
    evaluated = [r for r in decisions if int(r['time_s'])>=600]
    changes = sum(r['action']!=r['reference_action'] for r in evaluated)
    assert (changes,len(evaluated))==(99,1360)
    diag = RUN/'diagnostics/Hangzhou/D10_growing_near/original'
    queued = [read(diag/(arm+'.json'))['target_detector_queued_vehicle_seconds']
              for arm in ('factual','timely_reference_action')]
    assert queued==[176,250]
    print('scores (old / timely)',scores,'phases',actions)
    print('decisions differing / evaluated',changes,len(evaluated),'queued vehicle-seconds',queued)


def trace_digest(path):
    digest = hashlib.sha256()
    with gzip.open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def rerun():
    import cityflow
    assert hashlib.sha256(Path(cityflow.__file__).read_bytes()).hexdigest()==read(RUN/'provenance.json')['cityflow_sha256']
    spec = read(CITY/'specs/original_seed11_MP_D10.json')
    with tempfile.TemporaryDirectory(prefix='traffic_manual_') as tmp:
        output = Path(tmp)/'case'
        spec.update(output=str(output),data=str(CITY/'data'))
        target = Path(tmp)/'spec.json'
        target.write_text(json.dumps(spec),encoding='utf8')
        subprocess.run([sys.executable,'-B',str(RUN/'code/scripts/run_realworld_case.py'),
                        '--spec',str(target)],check=True,stdout=subprocess.DEVNULL)
        for name in ('network','decisions','messages'):
            file = name+'.csv.gz'
            expected,actual = (trace_digest(p/file) for p in (CASE,output))
            print(name,'archived',expected,'rerun',actual)
            assert expected==actual,name


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerun',action='store_true')
    args = parser.parse_args()
    check_event()
    if args.rerun:
        rerun()
