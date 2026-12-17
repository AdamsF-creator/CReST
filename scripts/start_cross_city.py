"""Run and resume the three additional demand scenarios against the frozen Jinan protocol."""
import concurrent.futures
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'results/experiment_003/cross_city_v1'
JINAN = ROOT/'results/experiment_002/20261209T112908139730Z_pilot_9154b3'
SETS = {
    'Hangzhou': ('Hangzhou/4_4', 'anon_4_4_hangzhou_real.json', 16, 2983),
    'NY_double': ('NewYork/28_7', 'anon_28_7_newyork_real_double.json', 196, 10661),
    'NY_triple': ('NewYork/28_7', 'anon_28_7_newyork_real_triple.json', 196, 15841),
}


def read(p):
    return json.loads(p.read_bytes())


def record(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(label):
    folder,filename,n,expected = SETS[label]
    src = ROOT.parent/'CoLLMLight/data'/folder
    roadnet = next(src.glob('roadnet*.json'))
    net = read(roadnet)
    edges = {r['id']:r for r in net['roads']}
    nodes = {a['id']:a for a in net['intersections']}
    assert n == sum(not a['virtual'] for a in nodes.values())
    assert all(len(r['lanes']) == 3 for r in edges.values())
    legal = {(m['startRoad'],m['endRoad']) for a in nodes.values() for m in a['roadLinks']}
    raw = src/filename
    flows = read(raw)
    kept,excluded = [],[]
    for index,flow in enumerate(flows):
        route = flow['route']
        t = flow['startTime']
        assert flow['endTime']==t and nodes[edges[route[0]]['startIntersection']]['virtual']
        invalid = [list(pair) for pair in zip(route,route[1:]) if pair not in legal]
        if 0 <= t < 3600 and not invalid:
            kept.append(flow)
        else:
            excluded.append(dict(index=index,time=t,route=route,invalid_turns=invalid,
                                 outside_hour=not 0<=t<3600))
    assert len(kept)==expected
    data = RUN/label/'data'
    data.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(roadnet,data/'roadnet.json')
    if excluded:
        record(data/'original.json',kept)
    else:
        shutil.copyfile(raw,data/'original.json')
    manifest = dict(original_roadnet=str(roadnet),original_demand=str(raw),
                    roadnet_sha256=digest(roadnet),flow_sha256=digest(raw),
                    derived_flow_sha256=digest(data/'original.json'),source_records=len(flows),
                    included=len(kept),excluded=excluded)
    assert digest(data/'roadnet.json')==manifest['roadnet_sha256']
    target = RUN/label/'data_manifest.json'
    if target.exists():
        assert read(target)==manifest
    else:
        record(target,manifest)
    config = read(JINAN/'config.json')
    config.update(dataset=label,experiment='003_cross_city',expected_intersections=n,
                  source_roadnet=str(roadnet),source_flow=str(raw),case_timeout_seconds=3600)
    record(RUN/label/'config.json',config)
    return config


def execute(job):
    label,config,seed,condition,smoke = job
    area = RUN/label
    if smoke:
        area = area/'smoke'
        config = dict(config,simulation_seconds=140,warmup_seconds=35)
    key = 'original_seed'+str(seed)+'_'+condition['name']
    output = area/'cases'/key
    spec = area/'specs'/(key+'.json')
    payload = dict(config=config,data=str(RUN/label/'data'),output=str(output),
                   scenario='original',seed=seed,condition=condition)
    if spec.exists():
        assert read(spec)==payload
    if (output/'summary.json').exists():
        assert read(output/'summary.json')['status']=='PASSED'
        return
    if output.exists():
        output.rename(output.with_name(key+'_interrupted_'+datetime.now().strftime('%Y%m%d%H%M%S%f')))
    record(spec,payload)
    logfile = area/'logs'/(key+'.log')
    logfile.parent.mkdir(parents=True,exist_ok=True)
    with logfile.open('a') as log:
        subprocess.run([sys.executable,'-B',str(RUN/'code/scripts/run_realworld_case.py'),'--spec',str(spec)],
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3700)


def jobs_for(configs,smoke):
    seeds = [11] if smoke else [11,42,1024]
    return [(label,cfg,seed,condition,smoke) for seed in seeds
            for i in range(len(next(iter(configs.values()))['conditions']))
            for label,cfg in configs.items() for condition in [cfg['conditions'][i]]
            if not smoke or condition['name'] in ('MP_D10','FT_D0','FT_D30')]


def progress(stage,**fields):
    record(RUN/'progress.json',dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**fields))


def run_jobs(jobs,stage):
    progress(stage,completed=0,total=len(jobs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(execute,j):j for j in jobs}
        for i,f in enumerate(concurrent.futures.as_completed(futures),1):
            f.result()
            label,_,seed,c,_ = futures[f]
            progress(stage,completed=i,total=len(jobs),last=[label,seed,c['name']])
            print(stage,i,len(jobs),label,seed,c['name'],flush=True)


def audit(configs,smoke):
    sys.path.insert(0,str(RUN/'code/scripts'))
    from verify_realworld import verify_case,rows
    jobs = jobs_for(configs,smoke)
    stage = 'SMOKE_AUDIT' if smoke else 'FULL_AUDIT'
    for label,cfg in configs.items():
        net = read(RUN/label/'data/roadnet.json')
        home = RUN/label
        if smoke:
            home = home/'smoke'
            cfg = dict(cfg,simulation_seconds=140,warmup_seconds=35)
        results = []
        for _,_,seed,c,_ in (j for j in jobs if j[0]==label):
            case = home/'cases'/('original_seed'+str(seed)+'_'+c['name'])
            target = case/'verified.json'
            if not target.is_file():
                progress(stage,scenario=label,case=case.name)
                record(target,verify_case(case,cfg,net))
            results.append(read(case/'summary.json'))
        for seed in sorted({r['seed'] for r in results}):
            base = home/'cases'/('original_seed'+str(seed)+'_FT_D0')
            delay = base.with_name('original_seed'+str(seed)+'_FT_D30')
            with gzip.open(base/'network.csv.gz') as a,gzip.open(delay/'network.csv.gz') as b:
                assert a.read()==b.read()
            def actions(p):
                return [(r['time_s'],r['intersection'],r['action']) for r in rows(p/'decisions.csv.gz')]
            assert actions(base)==actions(delay)
        with (home/'summary.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        record(home/'verification.json',dict(status='VERIFIED',cases=len(results),fixed_time_control=True))


def main():
    import cityflow
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        paths = ['scripts/start_cross_city.py','scripts/compare_cross_city.py','scripts/verify_realworld.py',
                 'scripts/run_realworld_case.py','scripts/diagnose_realworld.py','docs/experiment_003_protocol.md']
        physics = ['src/delayed_tsc/'+s for s in ('__init__.py','core.py','policies_v2.py','realworld.py')]
        hashes = {p:digest(ROOT/p) for p in paths+physics}
        assert all(hashes[p]==digest(JINAN/'code'/p) for p in physics)
        assert digest(Path(cityflow.__file__))==read(JINAN/'environment.json')['cityflow_sha256']
        runner = 'scripts/start_cross_city.py'
        frozen_runner = RUN/'code'/runner
        restarting = frozen_runner.exists() and digest(frozen_runner)!=hashes[runner]
        if restarting:
            assert digest(frozen_runner)==read(RUN/'provenance.json')['code'][runner]
        for p in hashes:
            target = RUN/'code'/p
            if restarting and p==runner:
                target = RUN/'resume_code'/hashes[p]/p
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                assert digest(target)==hashes[p],p
            else:
                shutil.copyfile(ROOT/p,target)
        provenance = RUN/'resume_code'/hashes[runner]/'provenance.json' if restarting else RUN/'provenance.json'
        record(provenance,dict(code=hashes,cityflow_sha256=digest(Path(cityflow.__file__)),python=sys.version,jinan=str(JINAN)))
        configs = {label:prepare(label) for label in SETS}
        for label in SETS:
            link = RUN/label/'code'
            if not link.exists():
                # Snapshot replay looks up its imports under the scenario directory.
                shutil.copytree(RUN/'code/src',link/'src')
        for smoke in [True,False]:
            run_jobs(jobs_for(configs,smoke),'SMOKE' if smoke else 'BASELINES')
            audit(configs,smoke)
        progress('MECHANISM_REPLAY')
        subprocess.run([sys.executable,'-B',str(RUN/'code/scripts/compare_cross_city.py'),str(RUN),str(JINAN)],check=True)
        progress('COMPLETE',new_cases_verified=153,scenarios=4)


if __name__=='__main__':
    try:
        main()
    except BlockingIOError:
        raise SystemExit('A worker already holds this experiment lock')
    except Exception:
        import traceback
        progress('FAILED',traceback=traceback.format_exc())
        raise
