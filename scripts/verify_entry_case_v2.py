"""Reconstruct all records with the archived auxiliary-reference order amendment."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import fcntl
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--spec",type=Path,required=True)
args=parser.parse_args()
spec=json.loads(args.spec.read_bytes())
run,case=args.spec.parents[1],Path(spec["output"])
root=Path(__file__).resolve().parents[1]
revision_root=root/"results/experiment_009/entry_ny_v1"
revision=json.loads((revision_root/"verification_revision.json").read_bytes())
path=revision_root/"verification_v2/verify_realworld.py"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(path)==revision["revised_source_sha256"]
sys.path.insert(0,str(run/"code/src"))
loader=importlib.util.spec_from_file_location("entry_verifier_reference_order_v2",path)
verifier=importlib.util.module_from_spec(loader)
loader.loader.exec_module(verifier)
lock=(case/"independent_verification.lock").open("w")
fcntl.flock(lock,fcntl.LOCK_EX)
hashes=json.loads((run/"code_sha256.json").read_bytes())
assert all(sha(run/"code"/p)==h for p,h in hashes.items())
evidence={p.name:sha(p) for p in case.glob("*.csv.gz")}
evidence["summary.json"]=sha(case/"summary.json")
dependencies={p:sha(run/"code"/p) for p in ("src/delayed_tsc/core.py","src/delayed_tsc/crest.py",
    "src/delayed_tsc/receiving.py","src/delayed_tsc/entry_receiving.py","src/delayed_tsc/policies_v2.py")}
dependencies["amended_verifier"]=sha(path)
dependencies["original_verifier"]=sha(run/"code/scripts/verify_realworld.py")
dependencies["config"]=sha(run/"config.json")
dependencies["context"]=sha(os.environ["ENTRY_CONTEXT"])
for variable in ("CREST_GRU_MODEL","CREST_FUTURE_MODEL","ENTRY_LOCAL_MODEL","ENTRY_FULL_MODEL"):
    dependencies[variable]={p:sha(Path(os.environ[variable])/p) for p in ("model.json","weights.npz")}
saved=case/"independent_verification.json"
old=json.loads(saved.read_bytes()) if saved.exists() else {}
if old.get("evidence_sha256")==evidence and old.get("dependencies")==dependencies:
    print("CACHED V2",case.name)
else:
    net=json.loads((Path(spec["data"])/"roadnet.json").read_bytes())
    result=verifier.verify_case(case,spec["config"],net)
    temp=saved.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(result=result,evidence_sha256=evidence,dependencies=dependencies,
        verification_revision=revision["revision"]),indent=2))
    temp.replace(saved)
    print("VERIFIED V2",case.name)
