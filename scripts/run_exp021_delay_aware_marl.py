"""Experiment 021 runner: Delay-Aware Retrained MARL (PyTorch GPU training + frozen delayed evaluation).

Models (100 rounds x 3 seeds: 11, 42, 1024):
  1. DA_AdvCoLight_Syn : Standard Advanced-CoLight GAT retrained under mixed delays on Syn-Train.
  2. DelayLight_Syn    : 2024 DelayLight-style (age + H=4 GRU history + age-aware GAT) trained on Syn-Train.
  3. DelayLight_NY     : Identical DelayLight trained in-domain on NY_triple learn_0..5 (zero test leakage).

All training rounds and frozen evaluations are 100% resumable and SHA-256 verified.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delayed_tsc.delay_aware_marl import (
    CompactReplayBuffer,
    DELAY_REGIMES,
    build_marl_network,
    run_episode,
)
from delayed_tsc.realworld import save_json, sha

RUN = ROOT / "results/experiment_021/delay_aware_marl_v1"
E008_TRAIN = ROOT / "results/experiment_008/ny_receiving_v2/training_demands"
E014_MULTI = ROOT / "results/experiment_014/ny_road_b2_entry_v1/multidemand_inputs"
E018_DATA = ROOT / "results/experiment_018/cross_city_crest_v1/data"
NY_TRIPLE_DATA = ROOT / "data/derived/ny_triple_f5ba78b1d8db_ae3ceef6e8f3_exact_v2"

VARIANTS = {
    "DA_AdvCoLight_Syn": {"arch": "da_adv_colight", "train_domain": "syn"},
    "DelayLight_Syn": {"arch": "delaylight", "train_domain": "syn"},
    "DelayLight_NY": {"arch": "delaylight", "train_domain": "ny"},
}
SEEDS = (11, 42, 1024)
DELAY_LIST = ("D0", "D5", "D10", "D30", "R0_10")
HELDOUT_DELAYS = ("D0", "D10", "D30", "R0_10")
ALL_CITIES = ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double", "NY_triple")


def data_dir_for_city(city: str) -> Tuple[Path, str]:
    if city in ("Jinan", "Hangzhou", "Synthetic_4x4", "NY_double"):
        return E018_DATA / city, "original.json"
    if city == "NY_triple":
        return NY_TRIPLE_DATA, "original.json"
    if city in ("test_0", "test_1", "test_2"):
        return E014_MULTI / city, "original.json"
    raise ValueError(f"Unknown city/group: {city}")


def ny_train_source(idx: int):
    """Strictly NY training demands learn_0..5 ONLY (zero leakage to val/test/original)."""
    assert 0 <= idx <= 5, f"Forbidden NY training index: {idx}"
    d = E008_TRAIN / f"learn_{idx}"
    assert (d / "roadnet.json").exists() and (d / "original.json").exists(), f"Missing {d}"
    return d, "original.json"


def seal_code() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    code_dir = RUN / "code"
    hash_path = RUN / "code_sha256.json"
    if hash_path.exists():
        hashes = json.loads(hash_path.read_bytes())
        assert all(sha(code_dir / p) == h for p, h in hashes.items()), "Sealed code snapshot corrupted"
        return
    hashes = {}
    for folder in ("src", "scripts", "tests", "docs"):
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(ROOT)
            dst = code_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
            hashes[rel.as_posix()] = sha(path)
    save_json(hash_path, hashes)


def set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_single_model(
    variant: str,
    seed: int,
    num_rounds: int = 100,
    seconds: int = 3600,
    warmup: int = 600,
    out_root: Path = None,
    use_gpu: bool = True,
) -> dict:
    """Train one 100-round delay-aware MARL model with full round-level resumability."""
    import torch
    import torch.nn as nn

    spec = VARIANTS[variant]
    arch = spec["arch"]
    domain = spec["train_domain"]
    out_dir = (out_root or (RUN / "models")) / f"{variant}_seed{seed}"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / f"round_{num_rounds - 1}.pt"
    manifest_path = out_dir / "train_manifest.json"

    if final_ckpt.exists() and manifest_path.exists():
        m = json.loads(manifest_path.read_bytes())
        if m.get("status") == "COMPLETED" and m.get("final_checkpoint_sha256") == sha(final_ckpt):
            print(f"[021:TRAIN] CACHED {variant}_seed{seed} (sha={m['final_checkpoint_sha256'][:10]})", flush=True)
            return m

    device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
    torch.set_num_threads(2)
    set_all_seeds(seed)

    online = build_marl_network(arch, device=device)
    target = build_marl_network(arch, device=device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss()

    history_len = 4 if arch == "delaylight" else 1
    feat_dim = 44 if arch == "delaylight" else 32
    buf_cap = 100000 if domain == "ny" else 80000
    buf = CompactReplayBuffer(buf_cap, history_len, feat_dim)
    np_rng = np.random.default_rng(seed + 777)
    sched_rng = random.Random(seed + 555)

    # Check if resumable partial state exists
    state_ckpt = ckpt_dir / "latest_train_state.pt"
    rounds_log = []
    start_round = 0
    if state_ckpt.exists() and manifest_path.exists():
        prev_m = json.loads(manifest_path.read_bytes())
        saved = torch.load(state_ckpt, map_location=device)
        online.load_state_dict(saved["online"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        start_round = int(saved["next_round"])
        rounds_log = prev_m.get("rounds", [])[:start_round]
        print(f"[021:TRAIN] RESUMING {variant}_seed{seed} from round {start_round}/{num_rounds}", flush=True)

    # Deterministic balanced schedule of delay regimes across rounds
    delay_schedule = []
    for r in range(num_rounds):
        if r % 5 == 0:
            block = list(DELAY_LIST)
            sched_rng.shuffle(block)
            delay_schedule.extend(block)
    delay_schedule = delay_schedule[:num_rounds]

    t_start = time.monotonic()
    gamma = 0.8
    batch_size = 512 if domain == "ny" else 256
    grad_steps_per_round = 40
    target_update_every = 5

    for r in range(start_round, num_rounds):
        r_t0 = time.monotonic()
        dname = delay_schedule[r]
        dmin, dmax = DELAY_REGIMES[dname]
        # Epsilon decays smoothly from 0.80 -> 0.05 across training rounds
        eps = max(0.05, 0.80 * (0.95 ** r))

        if domain == "syn":
            d_dir, flow_file = data_dir_for_city("Synthetic_4x4")
            train_tag = "Synthetic_4x4"
        else:
            ny_idx = r % 6  # strictly learn_0..5 only
            d_dir, flow_file = ny_train_source(ny_idx)
            train_tag = f"NY_learn_{ny_idx}"

        ep_seed = seed * 1000 + r
        ep_summary, transitions = run_episode(
            data_dir=d_dir,
            flow_filename=flow_file,
            model=online,
            arch=arch,
            delay_min=dmin,
            delay_max=dmax,
            seed=ep_seed,
            seconds=seconds,
            warmup=warmup,
            epsilon=eps,
            device=device,
            collect_transitions=True,
        )
        for ego_s, age_s, act, rew, ego_ns, age_ns, done_flag in transitions:
            buf.add_batch(ego_s, age_s, act, rew, ego_ns, age_ns, done_flag)

        # Double DQN GPU optimization steps
        online.train()
        losses = []
        if buf.size >= batch_size:
            for _ in range(grad_steps_per_round):
                bs, ba_s, bact, brew, bns, ba_ns, bdone = buf.sample(batch_size, np_rng)
                t_s = torch.from_numpy(bs).to(device)
                t_as = torch.from_numpy(ba_s).to(device)
                t_act = torch.from_numpy(bact).to(device)
                t_rew = torch.from_numpy(brew).to(device)
                t_ns = torch.from_numpy(bns).to(device)
                t_ans = torch.from_numpy(ba_ns).to(device)
                t_done = torch.from_numpy(bdone).to(device)

                q_pred = online(t_s, t_as).gather(1, t_act.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_actions = online(t_ns, t_ans).argmax(dim=1, keepdim=True)
                    q_next = target(t_ns, t_ans).gather(1, next_actions).squeeze(1)
                    q_tgt = t_rew + gamma * (1.0 - t_done) * q_next

                loss = loss_fn(q_pred, q_tgt)
                assert torch.isfinite(loss), f"Non-finite loss at round {r}"
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
                optimizer.step()
                losses.append(float(loss.item()))

        if (r + 1) % target_update_every == 0:
            target.load_state_dict(online.state_dict())

        row = {
            "round": r,
            "train_source": train_tag,
            "delay": dname,
            "epsilon": round(eps, 4),
            "completed_vehicles": ep_summary["completed_vehicles"],
            "continuous_spillback_lane_seconds": ep_summary["continuous_spillback_lane_seconds"],
            "p95_s": ep_summary["all_observed_vehicle_stopped_p95_s"],
            "mean_loss": round(float(np.mean(losses)) if losses else 0.0, 5),
            "buffer_size": int(buf.size),
            "round_wall_s": round(time.monotonic() - r_t0, 2),
        }
        rounds_log.append(row)

        if (r + 1) % 10 == 0 or r == num_rounds - 1:
            # Save resumable training state + milestone weights
            torch.save(
                {
                    "online": online.state_dict(),
                    "target": target.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "next_round": r + 1,
                    "arch": arch,
                    "variant": variant,
                    "seed": seed,
                },
                state_ckpt,
            )
            torch.save({"arch": arch, "variant": variant, "seed": seed, "round": r, "state_dict": online.state_dict()}, ckpt_dir / f"round_{r}.pt")
            save_json(
                manifest_path,
                {
                    "status": "RUNNING" if r < num_rounds - 1 else "COMPLETED",
                    "variant": variant,
                    "arch": arch,
                    "train_domain": domain,
                    "seed": seed,
                    "device": device,
                    "num_rounds": num_rounds,
                    "seconds": seconds,
                    "rounds_done": r + 1,
                    "rounds": rounds_log,
                },
            )
            print(
                f"[021:TRAIN] {variant}_seed{seed} round {r+1}/{num_rounds} ({dname}/{train_tag}) "
                f"comp={row['completed_vehicles']} loss={row['mean_loss']:.4f} "
                f"({row['round_wall_s']}s, elapsed={time.monotonic()-t_start:.0f}s)",
                flush=True,
            )

    # Save immutable final frozen checkpoint
    torch.save(
        {"arch": arch, "variant": variant, "seed": seed, "round": num_rounds - 1, "state_dict": online.state_dict()},
        final_ckpt,
    )
    final_sha = sha(final_ckpt)
    manifest = {
        "status": "COMPLETED",
        "variant": variant,
        "arch": arch,
        "train_domain": domain,
        "seed": seed,
        "device": device,
        "num_rounds": num_rounds,
        "seconds": seconds,
        "total_wall_s": round(time.monotonic() - t_start, 2),
        "final_checkpoint": str(final_ckpt),
        "final_checkpoint_sha256": final_sha,
        "rounds": rounds_log,
    }
    save_json(manifest_path, manifest)
    print(f"[021:TRAIN] DONE {variant}_seed{seed} in {manifest['total_wall_s']}s sha={final_sha[:12]}", flush=True)
    return manifest


def eval_single_case(job: dict) -> dict:
    """Evaluate one frozen checkpoint under causal delay with pre/post SHA-256 & conservation checks."""
    import torch

    out_dir = Path(job["output"])
    ver_path = out_dir / "verified.json"
    sum_path = out_dir / "summary.json"
    ckpt = Path(job["checkpoint"])
    ckpt_sha_before = sha(ckpt)

    if ver_path.exists() and sum_path.exists():
        v = json.loads(ver_path.read_bytes())
        if v.get("status") == "VERIFIED" and v.get("checkpoint_sha256") == ckpt_sha_before:
            return json.loads(sum_path.read_bytes())

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    payload = torch.load(ckpt, map_location="cpu")
    arch = payload["arch"]
    model = build_marl_network(arch, device="cpu")
    model.load_state_dict(payload["state_dict"])
    model.eval()

    before_bytes = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    d_dir, flow_file = data_dir_for_city(job["group"])
    summary, _ = run_episode(
        data_dir=d_dir,
        flow_filename=flow_file,
        model=model,
        arch=arch,
        delay_min=int(job["delay_min"]),
        delay_max=int(job["delay_max"]),
        seed=int(job["eval_seed"]),
        seconds=int(job["seconds"]),
        warmup=int(job["warmup"]),
        epsilon=0.0,
        device="cpu",
        work_dir=out_dir / "tmp_env",
        collect_transitions=False,
    )
    shutil.rmtree(out_dir / "tmp_env", ignore_errors=True)
    after_bytes = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    ckpt_sha_after = sha(ckpt)

    assert ckpt_sha_before == ckpt_sha_after, "Checkpoint file modified during evaluation"
    assert before_bytes == after_bytes, "Model weights changed during frozen evaluation"
    assert summary["conservation_exact"] is True
    age = summary["mean_message_age_at_decision_s"]
    assert int(job["delay_min"]) - 1e-6 <= age <= int(job["delay_max"]) + 1e-6 or int(job["seconds"]) < 600, (
        f"Unexpected message age {age} for [{job['delay_min']}, {job['delay_max']}]"
    )

    summary.update(
        {
            "variant": job["variant"],
            "group": job["group"],
            "delay": job["delay"],
            "train_seed": int(job["train_seed"]),
            "eval_seed": int(job["eval_seed"]),
            "checkpoint_sha256": ckpt_sha_after,
            "weights_frozen_verified": True,
        }
    )
    save_json(sum_path, summary)
    save_json(
        ver_path,
        {
            "status": "VERIFIED",
            "checkpoint_sha256": ckpt_sha_after,
            "weights_sha256": after_bytes,
            "conservation_exact": True,
            "mean_message_age_at_decision_s": age,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return summary


def run_eval_stage(stage_name: str, jobs: list, workers: int) -> None:
    stage_dir = RUN / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Starting 021:{stage_name}: {len(jobs)} frozen evals (workers={workers}) ===", flush=True)
    t0 = time.monotonic()
    results = []
    failures = []

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(eval_single_case, j): j for j in jobs}
        done_cnt = 0
        for fut in as_completed(futs):
            j = futs[fut]
            done_cnt += 1
            try:
                res = fut.result()
                results.append(res)
                if done_cnt % 10 == 0 or done_cnt == len(jobs):
                    print(
                        f"[021:{stage_name}] {done_cnt}/{len(jobs)} {j['variant']}_s{j['train_seed']} "
                        f"{j['group']}/{j['delay']} comp={res['completed_vehicles']} "
                        f"age={res['mean_message_age_at_decision_s']} ({time.monotonic()-t0:.0f}s)",
                        flush=True,
                    )
            except Exception as exc:
                failures.append({"job": j, "error": repr(exc)})
                print(f"[021:{stage_name}] FAIL {j['variant']} {j['group']}/{j['delay']}: {exc}", flush=True)

    results.sort(key=lambda r: (r["group"], r["variant"], r["delay"], r["train_seed"]))
    fields = [
        "group",
        "variant",
        "arch",
        "delay",
        "train_seed",
        "eval_seed",
        "completed_vehicles",
        "continuous_spillback_lane_seconds",
        "all_observed_vehicle_stopped_p95_s",
        "completed_mean_network_travel_s",
        "mean_message_age_at_decision_s",
        "total_switches",
        "wall_seconds",
        "checkpoint_sha256",
    ]
    with (stage_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    save_json(
        stage_dir / "verification.json",
        {
            "status": "VERIFIED" if not failures and len(results) == len(jobs) else "FAILED",
            "stage": stage_name,
            "total": len(jobs),
            "verified": len(results),
            "failures": failures,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    assert not failures, f"Stage {stage_name} had {len(failures)} failures"
    print(f"=== Completed 021:{stage_name}: {len(results)}/{len(jobs)} VERIFIED ({time.monotonic()-t0:.0f}s) ===", flush=True)


def run_smoke() -> None:
    smoke_root = RUN / "smoke"
    smoke_models = smoke_root / "models"
    print("=== Experiment 021 SMOKE: 2-round GPU train + frozen D0/D10 eval ===", flush=True)
    eval_jobs = []
    for variant in ("DA_AdvCoLight_Syn", "DelayLight_Syn", "DelayLight_NY"):
        m = train_single_model(
            variant=variant,
            seed=11,
            num_rounds=2,
            seconds=210,
            warmup=70,
            out_root=smoke_models,
            use_gpu=True,
        )
        ckpt = m["final_checkpoint"]
        for city in ("Jinan", "NY_triple"):
            for dname in ("D0", "D10"):
                dmin, dmax = DELAY_REGIMES[dname]
                eval_jobs.append(
                    {
                        "variant": variant,
                        "group": city,
                        "delay": dname,
                        "delay_min": dmin,
                        "delay_max": dmax,
                        "train_seed": 11,
                        "eval_seed": 11,
                        "seconds": 210,
                        "warmup": 70,
                        "checkpoint": ckpt,
                        "output": str(smoke_root / "evals" / f"{variant}_{city}_{dname}"),
                    }
                )
    run_eval_stage("smoke", eval_jobs, workers=4)


def run_train_stage(variants: tuple, workers: int) -> None:
    tasks = [(v, s) for v in variants for s in SEEDS]
    print(f"=== Starting 021 training for {len(tasks)} models (workers={workers}) ===", flush=True)
    if workers <= 1:
        for v, s in tasks:
            train_single_model(v, s, num_rounds=100, seconds=3600, warmup=600, use_gpu=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            futs = {
                pool.submit(train_single_model, v, s, 100, 3600, 600, None, True): (v, s)
                for v, s in tasks
            }
            for fut in as_completed(futs):
                v, s = futs[fut]
                fut.result()


def build_eval_jobs(stage_name: str, groups: tuple, delays: tuple, variants: tuple) -> list:
    jobs = []
    for v in variants:
        for s in SEEDS:
            ckpt = RUN / "models" / f"{v}_seed{s}" / "round_99.pt"
            assert ckpt.exists(), f"Missing trained checkpoint: {ckpt}"
            for g in groups:
                for dname in delays:
                    dmin, dmax = DELAY_REGIMES[dname]
                    jobs.append(
                        {
                            "variant": v,
                            "group": g,
                            "delay": dname,
                            "delay_min": dmin,
                            "delay_max": dmax,
                            "train_seed": s,
                            "eval_seed": s,
                            "seconds": 3600,
                            "warmup": 600,
                            "checkpoint": str(ckpt),
                            "output": str(RUN / stage_name / g / f"{v}_seed{s}_{dname}"),
                        }
                    )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("smoke", "train_syn", "train_ny", "eval_cross_city", "eval_heldout", "all"),
        required=True,
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()))
    args = parser.parse_args()

    seal_code()
    variants = tuple(args.variants)
    if args.stage == "smoke":
        run_smoke()
    elif args.stage == "train_syn":
        syn_v = tuple(v for v in variants if VARIANTS[v]["train_domain"] == "syn")
        run_train_stage(syn_v, workers=args.workers)
    elif args.stage == "train_ny":
        ny_v = tuple(v for v in variants if VARIANTS[v]["train_domain"] == "ny")
        run_train_stage(ny_v, workers=args.workers)
    elif args.stage == "eval_cross_city":
        jobs = build_eval_jobs("cross_city", ALL_CITIES, DELAY_LIST, variants)
        run_eval_stage("cross_city", jobs, workers=args.eval_workers)
    elif args.stage == "eval_heldout":
        jobs = build_eval_jobs("heldout", ("test_0", "test_1", "test_2"), HELDOUT_DELAYS, variants)
        run_eval_stage("heldout", jobs, workers=args.eval_workers)
    elif args.stage == "all":
        run_smoke()
        run_train_stage(("DA_AdvCoLight_Syn", "DelayLight_Syn"), workers=args.workers)
        run_train_stage(("DelayLight_NY",), workers=args.workers)
        run_eval_stage("cross_city", build_eval_jobs("cross_city", ALL_CITIES, DELAY_LIST, variants), workers=args.eval_workers)
        run_eval_stage("heldout", build_eval_jobs("heldout", ("test_0", "test_1", "test_2"), HELDOUT_DELAYS, variants), workers=args.eval_workers)


if __name__ == "__main__":
    main()
