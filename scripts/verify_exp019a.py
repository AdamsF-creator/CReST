"""Independent simulator-free verifier for Experiment 019A (Efficient-MP & Advanced-MP)."""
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
    # args.spec = <root>/results/experiment_019/adv_mp_v1/<stage>/<city>/specs/<case>.json
    stage_dir = args.spec.resolve().parents[2]
    exp_root = stage_dir.parent
    case = Path(spec["output"])

    hashes = json.loads((exp_root / "code_sha256.json").read_bytes())
    assert all(sha(exp_root / "code" / p) == h for p, h in hashes.items())
    sys.path.insert(0, str(exp_root / "code/src"))

    verifier_path = exp_root / "code/scripts/verify_realworld.py"
    loader = importlib.util.spec_from_file_location("exp019a_verifier", verifier_path)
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
            "src/delayed_tsc/policies_v2.py",
            "scripts/verify_realworld.py",
        )
    }
    dependencies["roadnet"] = sha(Path(spec["data"]) / "roadnet.json")

    saved = case / "independent_verification.json"
    old = json.loads(saved.read_bytes()) if saved.exists() else {}
    if old.get("evidence_sha256") == evidence and old.get("dependencies") == dependencies:
        print("CACHED 019A", case.name)
        return

    net = json.loads((Path(spec["data"]) / "roadnet.json").read_bytes())
    result = verifier.verify_case(case, spec["config"], net)
    temp = saved.with_suffix(".tmp")
    temp.write_text(
        json.dumps(dict(result=result, evidence_sha256=evidence, dependencies=dependencies), indent=2),
        encoding="utf-8",
    )
    temp.replace(saved)
    print("VERIFIED 019A", case.name)


if __name__ == "__main__":
    main()
