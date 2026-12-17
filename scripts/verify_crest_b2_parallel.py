"""Parallel offline verification of fixed records using the original verifier."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import verify_realworld as verifier

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/experiment_007/b2_jinan_v1/evaluation"
os.environ["CREST_GRU_MODEL"]=str(ROOT/"results/experiment_006/b1_jinan_v1/model")
os.environ["CREST_FUTURE_MODEL"]=str(RUN.parent/"model")


def verify(case):
    config=json.loads((RUN/"config.json").read_bytes())
    manifest=json.loads((RUN/"data_manifest.json").read_bytes())
    net=json.loads((ROOT/"data/derived"/manifest["data_key"]/"roadnet.json").read_bytes())
    sha=verifier.sha
    evidence={p.name:sha(p) for p in case.glob("*.csv.gz")}
    evidence["summary.json"]=sha(case/"summary.json")
    dependencies=dict(verifier_sha256=sha(Path(verifier.__file__)),core_sha256=sha(ROOT/"src/delayed_tsc/core.py"),
        policies_v2_sha256=sha(ROOT/"src/delayed_tsc/policies_v2.py"),config_sha256=sha(RUN/"config.json"),
        data_manifest_sha256=sha(RUN/"data_manifest.json"),crest_sha256=sha(ROOT/"src/delayed_tsc/crest.py"),
        receiving_sha256=sha(ROOT/"src/delayed_tsc/receiving.py"))
    for variable in ("CREST_GRU_MODEL","CREST_FUTURE_MODEL"):
        dependencies[variable]={name:sha(Path(os.environ[variable])/name) for name in ("model.json","weights.npz")}
    saved=case/"independent_verification.json"
    try:
        cache=json.loads(saved.read_bytes()) if saved.exists() else {}
    except json.JSONDecodeError:
        cache={}
    if cache.get("evidence_sha256")==evidence and cache.get("dependencies")==dependencies:
        return case.name
    result=verifier.verify_case(case,config,net)
    payload=dict(result=result,evidence_sha256=evidence,dependencies=dependencies)
    temporary=case/f"verification_{os.getpid()}.tmp"
    temporary.write_text(json.dumps(payload,indent=2))
    temporary.replace(saved)
    return case.name


if __name__=="__main__":
    hashes=json.loads((RUN/"code_sha256.json").read_bytes())
    assert all(verifier.sha(RUN/"code"/p)==h for p,h in hashes.items())
    cases=sorted((RUN/"cases").iterdir(),reverse=True)
    assert len(cases)==45 and all((p/"summary.json").exists() for p in cases)
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(verify,p) for p in cases]
        for i,future in enumerate(as_completed(futures),1):
            print(i,"/45",future.result(),flush=True)
