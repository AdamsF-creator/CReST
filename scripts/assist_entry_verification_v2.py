"""Use two freed simulation slots for unchanged, locked v2 audit work."""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import run_entry_ny as experiment

ROOT,RUN=experiment.ROOT,experiment.RUN
NEW=RUN/"evaluation"


def verify(spec):
    log=NEW/"logs"/(spec.stem+".verify_v2_assist.log")
    with log.open("w") as file:
        subprocess.run([sys.executable,str(ROOT/"scripts/verify_entry_case_v2.py"),"--spec",str(spec)],
                       stdout=file,stderr=subprocess.STDOUT,check=True,timeout=1800)


if __name__=="__main__":
    experiment.env_models()
    assert len(list((NEW/"cases").glob("*/summary.json")))==45
    tried,pending=set(),{}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            files=list((NEW/"cases").glob("*/independent_verification.json"))
            if len(files)==45 and not pending:
                break
            active=set()
            for path in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    parts=path.read_bytes().decode().split("\0")
                except (OSError,UnicodeDecodeError):
                    continue
                if any(p.endswith(("verify_entry_case.py","verify_entry_case_v2.py")) for p in parts):
                    active.update(Path(p).stem for p in parts if p.endswith(".json"))
            candidates=sorted((NEW/"cases").glob("*/summary.json"),key=lambda p:p.stat().st_mtime,reverse=True)
            for path in candidates:
                name=path.parent.name
                if len(pending)>=2:
                    break
                if name in tried or name in active or (path.parent/"independent_verification.json").exists():
                    continue
                pending[pool.submit(verify,NEW/"specs"/(name+".json"))]=name
                tried.add(name)
            completed,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in completed:
                name=pending.pop(future)
                future.result()
                print("ASSIST VERIFIED V2",name,flush=True)
            if not pending:
                time.sleep(10)
    print("ALL45 INDEPENDENT AUDITS READY",flush=True)
