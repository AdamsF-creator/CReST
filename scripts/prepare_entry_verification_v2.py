"""Narrow, archived repair of auxiliary reference-phase reconstruction only."""
import hashlib
import itertools
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]/"results/experiment_009/entry_ny_v1"


def reference_phase(sender, observer, before, actions):
    if sender < observer and actions[sender] != before[sender]:
        return 0
    return before[sender]


def check_order_rule():
    agents = ("a","b","c")
    before = dict(a=1,b=2,c=3)
    for choices in itertools.product(range(1,5),repeat=3):
        actions = dict(zip(agents,choices))
        native = dict(before)
        for observer in agents:
            for sender in agents:
                assert reference_phase(sender,observer,before,actions) == native[sender]
            if actions[observer] != before[observer]:
                native[observer] = 0


if __name__ == "__main__":
    check_order_rule()
    source = RUN/"code/scripts/verify_realworld.py"
    text = source.read_text(encoding="utf-8")
    needle = "            phase,elapsed=phases[sender][t*5:t*5+2] if sender in phases else (0,0)\n"
    replacement = needle + (
        "            # The adapter's auxiliary reference is evaluated inside the sorted-agent loop.\n"
        "            # Earlier senders may already have switched to native transition phase zero.\n"
        "            earlier=decisions_by_time.get(t,{}).get(sender)\n"
        "            if sender<a and earlier and int(earlier['action'])!=int(earlier['phase_before']):\n"
        "                phase,elapsed=0,0\n")
    assert text.count(needle) == 1
    corrected = text.replace(needle,replacement)
    folder = RUN/"verification_v2"
    folder.mkdir(exist_ok=True)
    target = folder/"verify_realworld.py"
    if target.exists():
        assert target.read_text(encoding="utf-8") == corrected
    else:
        target.write_text(corrected,encoding="utf-8")
    sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    record = dict(revision="auxiliary-reference-order-v2",date="2026-12-11",original_source_sha256=sha(source),
        revised_source_sha256=sha(target), changed_check="Reconstruct the recorded auxiliary reference at its actual point in the sequential agent update loop",
        policy_changed=False, simulation_rerun=False, assertions_removed=False,
        policy_inputs_and_actual_actions_still_recomputed=True,
        test="All 64 joint action assignments of three ordered agents, all sender/observer pairs, matched a direct sequential update simulation",
        interpretation="Recorded reference_action is not a synchronous D0 oracle; do not use inherited reference disagreements to quantify communication-delay loss. Primary traffic outcomes and same-input replay do not use this field.")
    (RUN/"verification_revision.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps(record),flush=True)
