"""Frozen relative service rates, plus observed 5 s counts for each road/lane."""
import csv
import json
import hashlib
import numpy as np
from measure_lane_admission import RUN, OLD, PRE


def stats(hist):
    n = int(hist.sum())
    total = int(hist @ np.arange(len(hist)))
    return n, total, total/n if n else None


def load(name):
    root = RUN / "measurement" / name
    result = json.loads((root / "verification.json").read_bytes())
    manifest = json.loads((PRE / "learning_manifest.json").read_bytes())
    expected = manifest["demand_sha256"][name] if name.startswith("learn_") else manifest["original_demand_sha256"]
    assert result["demand_sha256"] == expected
    with np.load(root/"windows.npz") as data:
        return data["lanes"],data["hist"].astype(np.int64)


def main():
    splits = {"train":[f"learn_{i}" for i in range(6)],"validation":["learn_6","learn_7"],
              "original_high":["original_high_D10"]}
    tables = {}
    for split,names in splits.items():
        lanes,hist = load(names[0])
        for name in names[1:]:
            ids,data = load(name)
            assert np.array_equal(lanes,ids)
            hist += data
        tables[split] = hist.reshape((-1,3,2,4,16)).sum(axis=0)
        with (RUN / f"observed_per_lane_{split}.csv").open("w",newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["lane","initially_stopped","opportunity","windows","entered","mean_per_5s","windows_with_entry"]+
                            [f"windows_with_{k}_entries" for k in range(16)])
            for index,lane in enumerate(lanes):
                for state in range(2):
                    for opportunity in range(4):
                        dist = hist[index,state,opportunity]
                        writer.writerow([lane,state,opportunity,*stats(dist),dist[1:].sum(),*dist])
    train = tables["train"][:,: ,3,:]
    pooled = train.sum(axis=0)
    ratios = []
    for lane in range(3):
        rates = []
        for state in range(2):
            n,entered,_ = stats(train[lane,state])
            rates.append((entered+100*stats(pooled[state])[2])/(n+100))
        ratios.append(min(1.,max(0.,rates[1]/rates[0])))
    summary = []
    for split,table in tables.items():
        for lane in range(3):
            for state in range(2):
                for opportunity in range(4):
                    hist = table[lane,state,opportunity]
                    n,total,mean = stats(hist)
                    old = 2.5*(.1 if state else 1.)
                    new = 2.5*(ratios[lane] if state else 1.)
                    vals = np.arange(len(hist))
                    summary.append(dict(split=split,lane_index=lane,initially_stopped=state,opportunity=opportunity,
                        windows=n,actual_entered=total,mean_per_5s=mean,p_any=float(hist[1:].sum()/n) if n else None,
                        p90=int(np.searchsorted(np.cumsum(hist),.9*n)) if n else None,
                        old_estimate_per_5s=old,new_estimate_per_5s=new,
                        old_squared_error_sum=float(hist @ (vals-old)**2),new_squared_error_sum=float(hist @ (vals-new)**2)))
    with (RUN/"admission_statistics.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=summary[0]); writer.writeheader(); writer.writerows(summary)
    ctx = json.loads((OLD/"context.json").read_bytes())
    ctx["blocked_rate_ratios"] = ratios
    target = RUN/"context.json"
    if target.exists():
        assert json.loads(target.read_bytes())==ctx
    else:
        target.write_text(json.dumps(ctx,separators=(",",":")),encoding="utf8")
    print("Blocked rate fractions",ratios,"frozen context SHA256",hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
