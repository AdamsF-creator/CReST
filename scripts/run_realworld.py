"""Run experiment002 on unchanged author-provided real-background data."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from delayed_tsc.realworld import prepare_data, sha, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=ROOT/'configs/jinan_v2.json')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke:
        config.update(simulation_seconds=140,warmup_seconds=35,seeds=[42],scenarios=['original'])
        config['conditions'] = [c for c in config['conditions'] if c['name'] in ('probe_D0','probe_D10','ledger_D10','MP_D0','MP_D10','FT_D0','FT_D30')]
    assert config['simulation_seconds']>config['warmup_seconds']>=0
    assert config['decision_seconds']==config['green_seconds']+config['transition_seconds']
    import cityflow
    started = time.monotonic()
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+('_smoke_' if args.smoke else '_pilot_')+uuid.uuid4().hex[:6]
    run = ROOT/'results/experiment_002'/run_id
    run.mkdir(parents=True,exist_ok=False)
    (ROOT/'results/experiment_002/latest_run.txt').write_text(str(run),encoding='utf-8')
    (run/'specs').mkdir()
    (run/'logs').mkdir()
    save_json(run/'config.json',config)
    tracked = [p for folder in ('src','scripts','tests','configs','docs') for p in (ROOT/folder).rglob('*')
               if p.is_file() and '__pycache__' not in p.parts]+[ROOT/'README.md']
    code_hashes = {}
    for p in tracked:
        dest = run/'code'/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
        code_hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    save_json(run/'code_sha256.json',code_hashes)
    env = {'python':sys.executable,'python_version':sys.version,'cityflow_module':cityflow.__file__,
           'cityflow_sha256':sha(cityflow.__file__),'pid':os.getpid(),
           'packages':{k:v.version for k in ('numpy','pandas','matplotlib') if (v:=next(iter(importlib.metadata.distributions(name=k)),None))},
           'engine_provenance_reference':'../../reproduction/CoLLMLight/environments/phase3-tf28/setup.json'}
    provenance = ROOT.parent/'reproduction/CoLLMLight/environments/phase3-tf28/setup.json'
    if provenance.exists():
        source_env = json.loads(provenance.read_text())
        assert env['cityflow_sha256']==source_env['core_versions']['cityflow_module_sha256']
        env['cityflow_engine'] = source_env['cityflow_engine']
    save_json(run/'environment.json',env)
    unit = subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],capture_output=True,text=True,timeout=60)
    (run/'unit_tests.log').write_text(unit.stdout+unit.stderr,encoding='utf-8')
    if unit.returncode:
        raise RuntimeError('Unit tests failed; see '+str(run/'unit_tests.log'))
    data, provenance_data = prepare_data(ROOT,config)
    save_json(run/'data_manifest.json',provenance_data)
    plan = [(s,seed,c) for s in config['scenarios'] for seed in config['seeds'] for c in config['conditions']]
    manifest = {'status':'RUNNING','run_id':run_id,'smoke_only':args.smoke,
                'started_at_utc':datetime.now(timezone.utc).isoformat(),'cases_planned':len(plan),
                'source_hashes':{str(ROOT/config[k]):sha(ROOT/config[k]) for k in ('source_roadnet','source_flow')}}
    save_json(run/'manifest.json',manifest)
    summaries, failures = [], []
    with (run/'console.log').open('w',encoding='utf-8',buffering=1) as console:
        def log(line):
            print(line,flush=True)
            console.write(line+'\n')
        log('RUN_DIRECTORY '+str(run))
        for idx,(scenario,seed,condition) in enumerate(plan,1):
            if time.monotonic()-started>config['total_timeout_seconds']:
                failures.append({'status':'TOTAL_TIMEOUT','unstarted_cases':len(plan)-idx+1})
                break
            key = scenario+'_seed'+str(seed)+'_'+condition['name']
            output = run/'cases'/key
            spec = {'config':config,'data':str(data),'output':str(output),'scenario':scenario,'seed':seed,'condition':condition}
            specfile = run/'specs'/(key+'.json')
            save_json(specfile,spec)
            save_json(run/'progress.json',{'status':'RUNNING','completed':idx-1,'planned':len(plan),'current':key,'pid':os.getpid()})
            log(f'START {idx}/{len(plan)} {key}')
            try:
                with (run/'logs'/(key+'.log')).open('w',encoding='utf-8') as logfile:
                    proc = subprocess.run([sys.executable,str(ROOT/'scripts/run_realworld_case.py'),'--spec',str(specfile)],
                        stdout=logfile,stderr=subprocess.STDOUT,timeout=config['case_timeout_seconds']+15)
                if proc.returncode:
                    failures.append({'case':key,'exit_code':proc.returncode})
                    log('FAILED '+key+' exit='+str(proc.returncode))
                else:
                    result = json.loads((output/'summary.json').read_text())
                    summaries.append(result)
                    log('DONE '+key+' '+json.dumps({k:result[k] for k in ('completed_vehicles','mean_road_stopped_after_warmup',
                        'same_state_reference_action_disagreement_rate','wall_time_s')}))
            except subprocess.TimeoutExpired:
                failures.append({'case':key,'status':'HARD_TIMEOUT'})
                log('HARD_TIMEOUT '+key)
            save_json(run/'progress.json',{'status':'RUNNING','completed':idx,'passed':len(summaries),
                'failed':len(failures),'planned':len(plan),'elapsed_s':time.monotonic()-started})
    if summaries:
        with (run/'summary.csv').open('w',encoding='utf-8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(summaries[0]))
            writer.writeheader(); writer.writerows(summaries)
    assert all(sha(Path(p))==h for p,h in manifest['source_hashes'].items())
    manifest.update(status='COMPLETED' if not failures else 'INCOMPLETE',cases_passed=len(summaries),failures=failures,
                    ended_at_utc=datetime.now(timezone.utc).isoformat(),elapsed_s=time.monotonic()-started,
                    original_inputs_unchanged=True)
    save_json(run/'manifest.json',manifest)
    save_json(run/'progress.json',{**manifest,'directory':str(run)})
    print('FINISHED '+json.dumps(manifest),flush=True)
    return 0 if not failures else 1


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception:
        error = traceback.format_exc()
        pointer = ROOT/'results/experiment_002/latest_run.txt'
        if pointer.exists():
            failed = Path(pointer.read_text())
            save_json(failed/'bootstrap_failure.json',{'status':'FAILED_PRECHECK','traceback':error})
            (failed/'failure.log').write_text(error,encoding='utf-8')
        raise
