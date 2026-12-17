"""Compute message schedule comparisons while the final NY cases run."""
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from report_ny_receiving import NEW, clock_hash

if __name__ == "__main__":
    submitted, pending = set(), {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while len(submitted) < 9 or pending:
            for path in (NEW / "cases").glob("*_R0_10/summary.json"):
                case = path.parent
                if case.name not in submitted:
                    pending[pool.submit(clock_hash, case)] = case.name
                    submitted.add(case.name)
            completed, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in completed:
                name = pending.pop(future)
                print("CLOCK READY", name, future.result(), flush=True)
            if not pending:
                time.sleep(10)
