"""Fit lane-specific blocked-entry multipliers from only six training episodes."""
import csv
import json
from pathlib import Path
from measure_lane_admission import RUN,OLD


def collect(name):
    path=RUN/f"committed_vehicle_audit_{name}.csv"
    totals={(lane,blocked):[0,0] for lane in range(3) for blocked in range(2)}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            lane,blocked=int(row["lane_index"]),int(row["initially_stopped"])
            totals[lane,blocked][0]+=int(row["vehicle_window_exposures"])
            totals[lane,blocked][1]+=int(row["entered_within_5s"])
    return totals


def rate(counts,lane,blocked,prior):
    exposure,entered=counts[lane,blocked]
    pooled_e,pooled_n=prior[blocked]
    return (entered+100*pooled_n/pooled_e)/(exposure+100) if pooled_e else entered/max(1,exposure)


def main():
    names=[f"learn_{i}" for i in range(8)]
    values={name:collect(name) for name in names}
    train={key:[sum(values[name][key][i] for name in names[:6]) for i in range(2)]
           for key in values[names[0]]}
    validation={key:[sum(values[name][key][i] for name in names[6:]) for i in range(2)]
                for key in values[names[0]]}
    prior={blocked:[sum(train[lane,blocked][i] for lane in range(3)) for i in range(2)] for blocked in (0,1)}
    rates=[]
    rows=[]
    for lane in range(3):
        clear=rate(train,lane,0,prior); blocked=rate(train,lane,1,prior)
        ratio=min(1.,blocked/clear) if clear else 0.
        rates.append(ratio)
        for split,data,split_prior in (("train",train,prior),("validation",validation,
                 {b:[sum(values[name][lane,b][i] for lane in range(3) for name in names[6:]) for i in range(2)] for b in (0,1)})):
            c=rate(data,lane,0,split_prior); b=rate(data,lane,1,split_prior)
            rows.append(dict(split=split,lane=lane,clear_exposures=data[lane,0][0],clear_entries=data[lane,0][1],
                blocked_exposures=data[lane,1][0],blocked_entries=data[lane,1][1],
                clear_rate=c,blocked_rate=b,ratio=min(1.,b/c) if c else 0.))
    target=RUN/"context.json"
    context=json.loads((OLD/"context.json").read_bytes())
    context["blocked_rate_ratios"]=rates
    context["rate_source"]="fraction of connector vehicle-window exposures entering target lane within 5s, fit on training episodes learn_0..learn_5"
    target.write_text(json.dumps(context,indent=2))
    with (RUN/"committed_rate_fit.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({"blocked_rate_ratios":rates,"train_validation":rows},indent=2))


if __name__=="__main__":
    main()
