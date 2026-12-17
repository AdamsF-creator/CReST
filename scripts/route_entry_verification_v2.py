"""Temporarily route future audit jobs to v2; frozen control snapshots stay intact."""
import hashlib
import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/experiment_009/entry_ny_v1"
target=ROOT/"scripts/verify_entry_case.py"
original=(RUN/"code/scripts/verify_entry_case.py").read_bytes()
dispatcher=b'''"""Experiment009 audit-only routing amendment; original archived and restored."""\nfrom pathlib import Path\nimport runpy\nrunpy.run_path(str(Path(__file__).with_name("verify_entry_case_v2.py")),run_name="__main__")\n'''
sha=lambda b:hashlib.sha256(b).hexdigest()

if __name__=="__main__":
    assert target.read_bytes()==original,"Refuse to replace unexpected user edits"
    archive=RUN/"verification_v2/original_verify_entry_case.py"
    if archive.exists():
        assert archive.read_bytes()==original
    else:
        archive.write_bytes(original)
    record=dict(status="ACTIVE",scope="Verification executor only; no simulator, policy, model or raw-log changes",
        original_sha256=sha(original),dispatcher_sha256=sha(dispatcher),
        started=datetime.now(timezone(timedelta(hours=8))).isoformat())
    path=RUN/"verification_routing.json"
    path.write_text(json.dumps(record,indent=2),encoding="utf-8")
    temporary=target.with_suffix(".route.tmp")
    temporary.write_bytes(dispatcher)
    os.replace(temporary,target)
    print("V2 AUDIT ROUTING ACTIVE; FROZEN CONTROL SNAPSHOT UNCHANGED",flush=True)
    while True:
        progress=json.loads((RUN/"evaluation/progress.json").read_bytes())
        if progress["status"]!="RUNNING":
            break
        try:
            command=Path(f"/proc/{progress['pid']}/cmdline").read_bytes()
        except OSError:
            break
        if b"run_entry_ny.py" not in command:
            break
        time.sleep(10)
    assert target.read_bytes()==dispatcher,"User edit detected: do not overwrite"
    temporary.write_bytes(original)
    os.replace(temporary,target)
    record.update(status="RESTORED",restored_sha256=sha(target.read_bytes()),
        ended=datetime.now(timezone(timedelta(hours=8))).isoformat())
    path.write_text(json.dumps(record,indent=2),encoding="utf-8")
    print("ORIGINAL VERIFICATION EXECUTOR RESTORED",flush=True)
