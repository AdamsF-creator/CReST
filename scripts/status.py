"""Portable progress view; record status is not a claim of process liveness."""
from datetime import datetime, timezone
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
print('Recent experiment records (records alone do not prove process liveness):')
for directory in sorted((ROOT/'results').glob('experiment_*/*')):
    if directory.is_dir() and (directory/'progress.json').exists():
        state = json.loads((directory/'progress.json').read_text())
        count = state.get('completed',state.get('cases_passed',state.get('new_cases_verified','-')))
        total = state.get('total',state.get('planned',state.get('cases_planned','-')))
        print(directory.name, state.get('stage',state.get('status')),f'{count}/{total}')
available = list((ROOT/'results').glob('experiment_*/*/progress.json'))
if not available:
    raise SystemExit('No run yet.')
run = max(available,key=lambda p:p.stat().st_mtime).parent
progress = json.loads((run/'progress.json').read_text())
age = datetime.now(timezone.utc).timestamp()-(run/'progress.json').stat().st_mtime
print('Run:',run.name)
print('Recorded status:',progress.get('stage',progress.get('status')))
if 'stage' in progress:
    for city in ('Hangzhou','NY_double','NY_triple'):
        cases = run/city/'cases'
        print(city, 'completed',len(list(cases.glob('original_seed*/summary.json'))),'/ 51')
    print('Progress file:',run/'progress.json')
    raise SystemExit(0)
print('Progress:',progress.get('completed',progress.get('cases_passed',0)),'/',progress.get('planned',progress.get('cases_planned','?')))
print('Current:',progress.get('current','-'))
print('Progress file age:',round(age,1),'seconds; a stale record alone does not prove a live process.')
print('Log:',run/'console.log')
