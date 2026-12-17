"""Independent simulator-free verifier for Experiment 020 (CReST v2 & CReST-Advanced-MP)."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import fcntl
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_bytes())
    # args.spec = <exp_root>/<stage>/<group>/specs/<case>.json
    exp_root = args.spec.resolve().parents[3]
    case = Path(spec["output"])

    hashes = json.loads((exp_root / "code_sha256.json").read_bytes())
    assert all(sha(exp_root / "code" / p) == h for p, h in hashes.items())
    sys.path.insert(0, str(exp_root / "code/src"))

    os.environ.pop("ENTRY_CONTEXT", None)
    if spec.get("crest_gru_model"):
        os.environ["CREST_GRU_MODEL"] = spec["crest_gru_model"]
    if spec.get("crest_future_model"):
        os.environ["CREST_FUTURE_MODEL"] = spec["crest_future_model"]

    verifier_path = exp_root / "code/scripts/verify_realworld.py"
    loader = importlib.util.spec_from_file_location("exp020_verifier", verifier_path)
    verifier = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(verifier)

    lock = (case / "independent_verification.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)

    evidence = {p.name: sha(p) for p in sorted(case.glob("*.csv.gz"))}
    evidence["summary.json"] = sha(case / "summary.json")
    dependencies = {
        p: sha(exp_root / "code" / p)
        for p in (
            "src/delayed_tsc/core.py",
            "src/delayed_tsc/crest.py",
            "src/delayed_tsc/receiving.py",
            "src/delayed_tsc/entry_receiving.py",
            "src/delayed_tsc/road_entry_receiving.py",
            "src/delayed_tsc/policies_v2.py",
            "scripts/verify_realworld.py",
        )
    }
    dependencies["roadnet"] = sha(Path(spec["data"]) / "roadnet.json")
    for k in ("crest_gru_model", "crest_future_model"):
        if spec.get(k):
            p = Path(spec[k])
            dependencies[k] = {f: sha(p / f) for f in ("model.json", "weights.npz")}

    saved = case / "independent_verification.json"
    old = json.loads(saved.read_bytes()) if saved.exists() else {}
    if old.get("evidence_sha256") == evidence and old.get("dependencies") == dependencies:
        print("CACHED 020", case.name)
        return

    net = json.loads((Path(spec["data"]) / "roadnet.json").read_bytes())
    result = verifier.verify_case(case, spec["config"], net)
    temp = saved.with_suffix(".tmp")
    temp.write_text(
        json.dumps(dict(result=result, evidence_sha256=evidence, dependencies=dependencies), indent=2),
        encoding="utf-8",
    )
    temp.replace(saved)
    print("VERIFIED 020", case.name)


if __name__ == "__main__":
    main()
