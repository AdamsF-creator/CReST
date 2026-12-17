"""Locate which entry-rate changes drive phase switches on the same archived states."""
import importlib.util
import json
import os
import tempfile
from collections import Counter,defaultdict
from pathlib import Path
import report_entry_ny as previous
from measure_lane_admission import RUN,OLD


def load_frozen_controller():
    previous.env()
    path=RUN/"code/src/delayed_tsc/entry_receiving.py"
    spec=importlib.util.spec_from_file_location("delayed_tsc.admission_diagnostic",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _,_,moves=previous.topology()
    return module,moves


def main():
    module,moves=load_frozen_controller()
    fitted=json.loads((RUN/"context.json").read_bytes())
    baseline=dict(fitted,blocked_rate_ratios=[.1]*3)
    case=OLD/"evaluation/cases/original_seed11_future_D10"
    out=Counter()
    phase_deltas=defaultdict(float)
    affected=Counter()
    comparisons=[]
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/"baseline.json"
        path.write_text(json.dumps(baseline))
        for row in previous.rows(case/"decisions.csv.gz"):
            t=int(row["time_s"])
            if t<600:
                continue
            view=previous.view_from(json.loads(row["input_json"]))
            os.environ["ENTRY_CONTEXT"]=str(path)
            a,s0,audit0=module.choose_entry(view,moves[view.intersection],"crest_gru","entry_calibrated")
            os.environ["ENTRY_CONTEXT"]=str(RUN/"context.json")
            b,s1,audit1=module.choose_entry(view,moves[view.intersection],"crest_gru","entry_calibrated")
            assert a==int(row["action"])
            out["decisions"]+=1
            out["switches"]+=a!=b
            for phase in s0:
                phase_deltas[phase]+=s1[phase]-s0[phase]
            if a!=b:
                out[f"switch_{a}_to_{b}"]+=1
                ranked=[]
                for road in audit0["risk_anchors"]:
                    v0=audit0["risk_anchors"][road]
                    v1=audit1["risk_anchors"][road]
                    local=max(abs(x-y) for xrow,yrow in zip(v0,v1) for x,y in zip(xrow,yrow))
                    if local>1e-8:
                        ranked.append((local,road))
                ranked.sort(reverse=True)
                for _,road in ranked[:5]:
                    affected[road]+=1
                comparisons.append(dict(time=t,intersection=view.intersection,old=a,new=b,score_old=s0,score_new=s1,
                    top_affected_roads=[r for _,r in ranked[:5]]))
    report=dict(status="COMPLETED",fixed_scenario=case.name,total_decisions=out["decisions"],changed_actions=out["switches"],
        action_transitions={k:v for k,v in out.items() if k.startswith("switch_")},
        frequently_affected_downstream_roads=affected.most_common(20),
        mean_phase_score_change={str(k):v/out["decisions"] for k,v in phase_deltas.items()},
        changed_state_examples=comparisons[:100])
    (RUN/"action_diagnostic.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="changed_state_examples"},indent=2))


if __name__=="__main__":
    main()
