"""Check that changing only the three discount factors changes real phase choices."""
import importlib.util
import json
import os
import tempfile
from pathlib import Path
import report_entry_ny as previous
from measure_lane_admission import RUN


def main():
    previous.env()
    path=RUN/"code/src/delayed_tsc/entry_receiving.py"
    spec=importlib.util.spec_from_file_location("delayed_tsc.admission_snapshot",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _,sample,moves=previous.topology()
    fitted=RUN/"context.json"
    ctx=json.loads(fitted.read_bytes())
    ctx["blocked_rate_ratios"]=[.1]*3
    cases=previous.NEW/"cases/original_seed11_future_D10"
    matched=changed=0
    max_error=0.
    with tempfile.TemporaryDirectory() as tmp:
        original=Path(tmp)/"old_rates.json"
        original.write_text(json.dumps(ctx))
        for row in previous.rows(cases/"decisions.csv.gz"):
            node=row["intersection"]
            if int(row["time_s"])<600 or node not in sample:
                continue
            view=previous.view_from(json.loads(row["input_json"]))
            os.environ["ENTRY_CONTEXT"]=str(original)
            action,scores,_=module.choose_entry(view,moves[node],"crest_gru","entry_calibrated")
            assert action==int(row["action"])
            stored=json.loads(row["scores"])
            max_error=max(max_error,max(abs(v-stored[str(k)]) for k,v in scores.items()))
            os.environ["ENTRY_CONTEXT"]=str(fitted)
            revised,_,_=module.choose_entry(view,moves[node],"crest_gru","entry_calibrated")
            changed+=action!=revised
            matched+=1
    assert matched==2720 and max_error<1e-8
    result=dict(case=cases.name,matched_original_actions=matched,max_original_phase_score_error=max_error,
                changed_actions_at_fitted_rates=changed,roads_source="32 deterministic sampled intersections, all post-warm-up decisions")
    (RUN/"same_input_check.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
