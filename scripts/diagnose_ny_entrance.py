"""Same-input diagnostic of the common, fixed entrance-warning rate limit."""
import json
from dataclasses import replace
from report_ny_receiving import RUN, NEW, rows, netinfo, Message, Outgoing, View, select, rollout

if __name__ == "__main__":
    case = NEW / "cases/original_seed11_future_D10"
    audits = {(int(r["time_s"]), r["intersection"]): json.loads(r["audit_json"])
              for r in rows(case / "receiving_audit.csv.gz") if int(r["time_s"]) >= 600}
    moves = netinfo()[0]
    total = warnings = binding = changed = 0
    for decision in rows(case / "decisions.csv.gz"):
        t = int(decision["time_s"])
        if t < 600:
            continue
        raw = json.loads(decision["input_json"])
        audit = audits[t, raw["intersection"]]
        outgoing = []
        for item in raw["outgoing"]:
            item = dict(item)
            for field in ("message", "previous_message"):
                if item[field]:
                    item[field] = Message(**item[field])
            outgoing.append(Outgoing(**item))
        view = View(t, raw["intersection"], raw["phase"], raw["phase_elapsed"],
                    tuple(tuple(q) for q in raw["queues"]), tuple(outgoing),
                    tuple(tuple(b) for b in raw["background"]))
        total += 1
        warnings += any(item.entrance_stopped for item in outgoing)
        unblocked = replace(view, outgoing=tuple(replace(item, entrance_stopped=False) for item in outgoing))
        counts = audit["estimated_counts"]
        scores = {p: rollout(unblocked, links, counts, {r: [0.] * 35 for r in counts}, p, unlimited=True)["score"]
                  for p, links in moves[view.intersection].items()}
        binding += any(scores[p] > audit["nominal_scores"][str(p)] + 1e-7 for p in scores)
        original = {int(p): score for p, score in audit["nominal_scores"].items()}
        changed += select(view, moves[view.intersection], scores) != select(view, moves[view.intersection], original)
    result = dict(scope="Exploratory same-input diagnostic, future_D10 seed11; no alternate closed-loop traffic outcome",
        decisions=total, any_entrance_warning=warnings, common_entrance_rate_limit_changes_any_score=binding,
        common_entrance_rate_limit_changes_selected_action=changed)
    (RUN / "entrance_rate_diagnostic.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
