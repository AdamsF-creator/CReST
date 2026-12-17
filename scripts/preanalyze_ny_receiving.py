"""Analyze closed output files while other NY simulations are still running."""
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from report_ny_receiving import NEW, case_analysis

if __name__ == "__main__":
    submitted = set()
    pending = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        while len(submitted) < 45 or pending:
            for path in (NEW / "cases").glob("*/summary.json"):
                if path.parent.name in submitted:
                    continue
                row = json.loads(path.read_bytes())
                row["seed"] = str(row["seed"])
                row["condition"] = re.search(r"(R0_10|D0|D5|D10|D30)$", row["name"])[0]
                pending[pool.submit(case_analysis, row)] = path.parent.name
                submitted.add(path.parent.name)
            completed, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in completed:
                name = pending.pop(future)
                result = future.result()
                print("ANALYSIS", name, result["binding"], result.get("forecast"), flush=True)
            if not pending:
                time.sleep(10)
