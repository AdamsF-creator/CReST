"""Experiment 013: age-gated fusion of local and neighbor forecasts."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import fcntl, json, shutil, subprocess, sys
from pathlib import Path

import run_road_lane_admission as exp012
import run_ny_receiving as base
from measure_lane_admission import ROOT

RUN = ROOT / "results/experiment_013/ny_age_blend_v1"
E012 = ROOT / "results/experiment_012/ny_road_lane_admission_v1"
configure_base = base.configure


def env_models():
    exp012.env_models()
    os.environ["ENTRY_CONTEXT"] = str(RUN / "context.json")


def configure(smoke):
    cfg = configure_base(smoke)
    cfg["experiment"] = "013_NY_age_gated_neighbor_local_fusion"
    cases = [("D10", 10, 10)] if smoke else [
        ("D0", 0, 0), ("D5", 5, 5), ("D10", 10, 10),
        ("D30", 30, 30), ("R0_10", 0, 10)]
    cfg["conditions"] = [
        dict(name=f"ageblend_{name}", controller="entry_age_blend",
             method="crest_gru", delay_min=lo, delay_max=hi)
        for name, lo, hi in cases]
    return cfg


def seal():
    dest = RUN / "code"
    if not dest.exists():
        shutil.copytree(E012 / "code", dest, ignore=shutil.ignore_patterns("__pycache__"))
        path = dest / "src/delayed_tsc/entry_receiving.py"
        code = path.read_text(encoding="utf-8")
        needle = "def risk_curves(view, controller, calibration):\n"
        assert code.count(needle) == 1
        helper = (
            "def age_blend_components(view, calibration):\n"
            "    \"\"\"Blend frozen local-only and neighbor risks by message age.\"\"\"\n"
            "    neighbor = risk_curves(view, \"entry_future\", calibration)\n"
            "    local = risk_curves(view, \"entry_local\", calibration)\n"
            "    half_life = float(calibration[\"age_blend_half_life_s\"])\n"
            "    blended, weights, ages = {}, {}, {}\n"
            "    for item in view.outgoing:\n"
            "        age = None if item.message is None else max(0, view.time - item.message.sampled_at)\n"
            "        weight = 0.0 if age is None else 2.0 ** (-age / half_life)\n"
            "        ages[item.road], weights[item.road] = age, weight\n"
            "        blended[item.road] = weight * neighbor[item.road] + (1.0-weight) * local[item.road]\n"
            "    return blended, neighbor, local, ages, weights\n\n\n")
        code = code.replace(needle, helper + needle, 1)
        code = code.replace(
            needle,
            needle + "    if controller == \"entry_age_blend\":\n"
            "        return age_blend_components(view, calibration)[0]\n",
            1)
        code = code.replace(
            '"entry_calibrated", "entry_road_lane")',
            '"entry_calibrated", "entry_road_lane", "entry_age_blend")', 1)
        code = code.replace(
            'if controller in ("entry_calibrated", "entry_road_lane"):',
            'if controller in ("entry_calibrated", "entry_road_lane", "entry_age_blend"):', 1)
        old = "    risks = risk_curves(view, controller, calibration)\n    effective = risks.copy()"
        new = (
            "    component_audit = {}\n"
            "    if controller == \"entry_age_blend\":\n"
            "        risks, neighbor_risks, local_risks, message_ages, neighbor_weights = age_blend_components(view, calibration)\n"
            "        component_audit = dict(\n"
            "            risk_anchors_neighbor={road: values[[4, 9, 19, 34]].tolist() for road, values in neighbor_risks.items()},\n"
            "            risk_anchors_local={road: values[[4, 9, 19, 34]].tolist() for road, values in local_risks.items()},\n"
            "            message_ages_s=message_ages, neighbor_weights=neighbor_weights)\n"
            "    else:\n"
            "        risks = risk_curves(view, controller, calibration)\n"
            "    effective = risks.copy()")
        assert code.count(old) == 1
        code = code.replace(old, new, 1)
        old = "        expected_unblocked_seconds={road: np.sum(1 - values, axis=0).tolist() for road, values in risks.items()})"
        new = (
            "        expected_unblocked_seconds={road: np.sum(1 - values, axis=0).tolist() for road, values in risks.items()},\n"
            "        **component_audit)")
        assert code.count(old) == 1
        code = code.replace(old, new, 1)
        assert "age_blend_half_life_s" in code and "entry_age_blend" in code
        path.write_text(code, encoding="utf-8")
        shutil.copy2(Path(__file__), dest / "scripts/run_age_blend.py")
        shutil.copy2(ROOT / "docs/experiment_013_protocol.md", dest / "protocol.md")
        base.save_json(RUN / "code_sha256.json", {
            p.relative_to(dest).as_posix(): base.sha(p)
            for p in dest.rglob("*") if p.is_file()})
    hashes = json.loads((RUN / "code_sha256.json").read_bytes())
    assert all(base.sha(dest / key) == value for key, value in hashes.items())
    import cityflow
    frozen = dict(status="SEALED", experiment="013_NY_age_gated_neighbor_local_fusion",
        code_sha256=base.sha(RUN / "code_sha256.json"), context_sha256=base.sha(RUN / "context.json"),
        source_experiment_012_frozen_sha256=base.sha(E012 / "frozen.json"),
        source_experiment_012_context_sha256=base.sha(E012 / "context.json"),
        source_models_sha256=base.sha(E012 / "evaluation/model_provenance.json"),
        cityflow_sha256=base.sha(Path(cityflow.__file__)),
        blend_formula="w=2**(-message_age_s/10); p=w*p_neighbor+(1-w)*p_local; no message=>w=0",
        half_life_seconds=10, parameter_tuned_on_formal_runs=False)
    target = RUN / "frozen.json"
    if target.exists():
        assert json.loads(target.read_bytes()) == frozen
    else:
        base.save_json(target, frozen)


def verify(spec):
    with (spec.parents[1] / "logs" / (spec.stem + ".verify.log")).open("w") as f:
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/verify_entry_case_v2.py"),
                        "--spec", str(spec)], stdout=f, stderr=subprocess.STDOUT,
                       check=True, timeout=3600)


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not (RUN / "context.json").exists():
        context = json.loads((E012 / "context.json").read_bytes())
        context["age_blend_half_life_s"] = 10.0
        base.save_json(RUN / "context.json", context)
    env_models()
    seal()
    base.RUN = RUN
    base.infra.RUN = RUN
    base.env_models = env_models
    base.configure = configure
    base.verify_case = verify
    for smoke in (True, False):
        destination = RUN / ("smoke" if smoke else "evaluation")
        if destination.joinpath("verification.json").exists() and \
           json.loads(destination.joinpath("verification.json").read_bytes())["status"] == "VERIFIED":
            continue
        base.run(smoke, 15, 3)

