"""Use spare CPU capacity for the unchanged independent NY verification."""
import json
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import run_ny_receiving as runner

if __name__ == "__main__":
    runner.env_models()
    evaluation = runner.RUN / "evaluation"
    tried, pending = set(), {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        while True:
            cases = list((evaluation / "cases").glob("*/summary.json"))
            verified = list((evaluation / "cases").glob("*/independent_verification.json"))
            if len(verified) == 45 and not pending:
                break
            active = set()
            for path in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    parts = path.read_bytes().decode().split("\0")
                except (OSError, UnicodeDecodeError):
                    continue
                if any(p.endswith("verify_ny_receiving_case.py") for p in parts):
                    active.update(Path(p).stem for p in parts if p.endswith(".json"))
            for path in sorted(cases, key=lambda p: p.stat().st_mtime, reverse=True):
                name = path.parent.name
                if len(pending) >= 5:
                    break
                if name in tried or name in active or (path.parent / "independent_verification.json").exists():
                    continue
                spec = evaluation / "specs" / (name + ".json")
                pending[pool.submit(runner.verify_case, spec)] = name
                tried.add(name)
            completed, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in completed:
                name = pending.pop(future)
                future.result()
                print("ASSIST VERIFIED", name, flush=True)
            if not pending:
                time.sleep(10)
    print("ALL 45 INDEPENDENT FILES READY", flush=True)
