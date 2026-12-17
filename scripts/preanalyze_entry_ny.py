"""Overlap closed-file entrance analysis with the remaining simulations."""
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from report_entry_ny import NEW, case_analysis

if __name__ == "__main__":
    submitted, pending = set(), {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        while len(submitted) < 45 or pending:
            for path in (NEW/"cases").glob("*/summary.json"):
                if path.parent.name in submitted:
                    continue
                row = json.loads(path.read_bytes())
                row.update(seed=str(row["seed"]),kind=row["controller"],condition=re.search(r"(R0_10|D0|D5|D10|D30)$",row["name"])[0])
                pending[pool.submit(case_analysis,row)] = path.parent.name
                submitted.add(path.parent.name)
            completed, _ = wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in completed:
                name = pending.pop(future)
                result = future.result()
                print("ANALYZED",name,result["actions"],flush=True)
            if not pending:
                time.sleep(10)
