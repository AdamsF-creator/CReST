"""Verify one NY case against frozen code and model dependencies."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import json
import sys
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--spec",type=Path,required=True)
args=parser.parse_args()
spec=json.loads(args.spec.read_bytes())
run=args.spec.parents[1]
case=Path(spec["output"])
sys.path.insert(0,str(run/"code/scripts"))
import verify_realworld as verifier

sha=verifier.sha
hashes=json.loads((run/"code_sha256.json").read_bytes())
assert all(sha(run/"code"/p)==h for p,h in hashes.items())
evidence={p.name:sha(p) for p in case.glob("*.csv.gz")}
evidence["summary.json"]=sha(case/"summary.json")
dependencies={p:sha(run/"code"/p) for p in
              ("scripts/verify_realworld.py","src/delayed_tsc/core.py","src/delayed_tsc/crest.py",
               "src/delayed_tsc/receiving.py","src/delayed_tsc/policies_v2.py")}
dependencies["config"]=sha(run/"config.json")
for variable in ("CREST_GRU_MODEL","CREST_FUTURE_MODEL"):
    dependencies[variable]={p:sha(Path(os.environ[variable])/p) for p in ("model.json","weights.npz")}
saved=case/"independent_verification.json"
old=json.loads(saved.read_bytes()) if saved.exists() else {}
if old.get("evidence_sha256")==evidence and old.get("dependencies")==dependencies:
    print("CACHED",case.name)
else:
    net=json.loads((Path(spec["data"])/"roadnet.json").read_bytes())
    result=verifier.verify_case(case,spec["config"],net)
    temporary=saved.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(result=result,evidence_sha256=evidence,dependencies=dependencies),indent=2))
    temporary.replace(saved)
    print("VERIFIED",case.name)
