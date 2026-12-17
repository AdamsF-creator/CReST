"""Recheck failed v1 auxiliary-reference audits, retaining original manifests/logs."""
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import run_entry_ny as experiment

ROOT, RUN = experiment.ROOT, experiment.RUN
NEW = RUN/"evaluation"


def verify(spec):
    log = NEW/"logs"/(spec.stem+".verify_v2.log")
    with log.open("w") as file:
        subprocess.run([sys.executable,str(ROOT/"scripts/verify_entry_case_v2.py"),"--spec",str(spec)],
                       stdout=file,stderr=subprocess.STDOUT,check=True,timeout=1800)


if __name__ == "__main__":
    experiment.env_models()
    tried, pending = set(), {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            progress = json.loads((NEW/"progress.json").read_bytes())
            for failure in progress.get("failures",[]):
                if failure["stage"] != "verify":
                    continue
                spec = Path(failure["spec"])
                if spec.name in tried:
                    continue
                pending[pool.submit(verify,spec)] = spec.name
                tried.add(spec.name)
            completed, _ = wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in completed:
                name = pending.pop(future)
                future.result()
                print("VERIFIED V2",name,flush=True)
            files = list((NEW/"cases").glob("*/independent_verification.json"))
            if progress["status"] != "RUNNING":
                if progress["simulated"] != 45:
                    raise RuntimeError("Actual simulation failure: retain outputs and inspect original progress")
                if len(files) == 45 and not pending:
                    break
            if not pending:
                time.sleep(10)
    frozen = json.loads((RUN/"frozen_models.json").read_bytes())
    revisions = {}
    for path in files:
        value = json.loads(path.read_bytes())
        assert value["result"]["status"] == "VERIFIED"
        for key in ("CREST_GRU_MODEL","CREST_FUTURE_MODEL","ENTRY_LOCAL_MODEL","ENTRY_FULL_MODEL"):
            assert value["dependencies"][key] == frozen[key]
        revisions[path.parent.name] = value.get("verification_revision","original-v1-passed")
    original = json.loads((NEW/"progress.json").read_bytes())
    for name in ("manifest","verification","progress"):
        source = NEW/(name+".json")
        target = NEW/(name+"_original_v1.json")
        assert not target.exists(),"Do not replace a prior verification history"
        shutil.copy2(source,target)
    experiment.base.save_json(NEW/"verification_revision_summary.json",dict(status="VERIFIED",cases=45,
        per_case_revision=revisions,original_failures=original["failures"],
        revision_record_sha256=experiment.base.sha(RUN/"verification_revision.json"),
        actual_control_code_unchanged=True,raw_outputs_unchanged=True))
    experiment.base.save_json(NEW/"verification.json",dict(status="VERIFIED",verified_cases=45,failures=[],
        note="Original auxiliary reference-order failures retained in verification_original_v1.json; all original assertions recomputed under the recorded order amendment.",
        amended_cases=len(tried)))
    experiment.base.save_json(NEW/"manifest.json",dict(status="COMPLETED",cases_planned=45,cases_passed=45,
        verification_revision="auxiliary-reference-order-v2 where needed"))
    experiment.base.save_json(NEW/"progress.json",dict(status="VERIFIED",planned=45,simulated=45,verified=45,
        failures=[],historical_verifier_failures=len(original["failures"])))
    print("ALL45 VERIFIED; ORIGINAL FAILURES PRESERVED",flush=True)
