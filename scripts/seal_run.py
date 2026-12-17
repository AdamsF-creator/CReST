"""Write once, then verify a completed run's artifact hashes."""
from pathlib import Path
import argparse
import hashlib
import json

parser = argparse.ArgumentParser()
parser.add_argument('--run',type=Path,required=True)
parser.add_argument('--write',action='store_true')
args = parser.parse_args()
run = args.run.resolve()
target = run/'artifact_hashes.json'
digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if args.write:
    assert not target.exists(),'Seal exists; do not overwrite history'
    assert json.loads((run/'manifest.json').read_text())['status']=='COMPLETED'
    assert json.loads((run/'verification.json').read_text())['status']=='VERIFIED'
    files = {p.relative_to(run).as_posix():digest(p) for p in sorted(run.rglob('*')) if p.is_file() and p!=target}
    target.write_text(json.dumps({'status':'SEALED','files':files},ensure_ascii=False,indent=2),encoding='utf-8')
sealed = json.loads(target.read_text())
assert all((run/p).is_file() and digest(run/p)==h for p,h in sealed['files'].items())
print(json.dumps({'status':'HASHES_VERIFIED','run':run.name,'files':len(sealed['files'])}))
