"""One-factor-at-a-time lane-rate ablation on the exact archived 009 observations."""
import importlib.util
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
import report_entry_ny as previous
from measure_lane_admission import RUN,OLD


def main():
    previous.env()
    spec=importlib.util.spec_from_file_location("delayed_tsc.admission_ablation",
        RUN/"code/src/delayed_tsc/entry_receiving.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _,_,moves=previous.topology()
    context=json.loads((RUN/"context.json").read_bytes())
    case=OLD/"evaluation/cases/original_seed11_future_D10"
    methods={"baseline":[.1]*3,**{f"lane_{i}":[context["blocked_rate_ratios"][j] if j==i else .1 for j in range(3)] for i in range(3)},
             "all_fitted":context["blocked_rate_ratios"]}
    result={}
    with tempfile.TemporaryDirectory() as temp:
        for label,ratios in methods.items():
            counts=Counter()
            cfg=Path(temp)/(label+".json")
            cfg.write_text(json.dumps(dict(context,blocked_rate_ratios=ratios)))
            os.environ["ENTRY_CONTEXT"]=str(cfg)
            for row in previous.rows(case/"decisions.csv.gz"):
                if int(row["time_s"])<600:
                    continue
                view=previous.view_from(json.loads(row["input_json"]))
                action,_,_=module.choose_entry(view,moves[view.intersection],"crest_gru","entry_calibrated")
                counts[f"action_{action}"]+=1
                counts[f"phase_{row['action']}_to_{action}"]+=row["action"]!=str(action)
            result[label]=dict(ratios=ratios,total_decisions=sum(counts[f"action_{i}"] for i in range(1,5)),
                action_counts={k:v for k,v in counts.items() if k.startswith("action_")},
                changes={k:v for k,v in counts.items() if k.startswith("phase_")})
    (RUN/"lane_ablation.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
