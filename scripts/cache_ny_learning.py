"""Prepare independent learning episodes concurrently before window extraction."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from learn_ny_receiving import cache_episode

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs={pool.submit(cache_episode,i):i for i in range(8)}
        for future in as_completed(jobs):
            future.result()
            print("READY",jobs[future],flush=True)
