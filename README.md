# CReST: Conservation-Based Receiving-Capacity Estimation for Delayed Multi-Intersection Traffic Signal Control

Official code, frozen NumPy estimators, verification unit tests, and summary experimental data for the paper:

> **CReST: Conservation-Based Receiving-Capacity Estimation for Delayed Multi-Intersection Traffic Signal Control**

## Overview

Most multi-intersection traffic signal control studies assume zero-delay state exchange between neighboring intersections. In practice, communication networks introduce 5–30 s delays or out-of-order message arrivals, while intersections rely on short local detectors.

**CReST** bridges this delayed information gap without reinforcement learning:
1. **Vehicle Conservation Anchoring:** Anchors downstream link counts on exact zero-delay local entries minus delayed neighbor exits ($A_r(t) - D_r(s)$).
2. **Lightweight Phase-Aware GRU (`CREST_GRU`, 1,937 params):** Predicts only unobserved vehicle exits during the message delay window $\Delta = t - s$, bounded physically in $[0, A_r(t) - D_r(s)]$. Trained once on New York, frozen weights transfer zero-shot across unseen road networks (300–800 m links), cutting link-count MAE by **41%–70%** (0.099–0.406 vehicles; 0.288 under 30 s delay).
3. **Dual-Track Zero-RL Control:**
   - **Track A (`v2_platoon_b15`):** Independent 35 s supply–demand rollout with `CREST_FUTURE` (1,985 params), 100 m approaching vehicles, 20 m blocked-entrance guard ($0.1\times$), and 120 s fairness priority.
   - **Track B (`crest_adv_mp_s2`):** Plug-in upgrade to `Advanced-MP` replacing delayed downstream queues with normalized CReST occupancy $26.67\,\hat{N}_r(t)/K_r$ and a 20 m blocked-entrance hold guard.

## Key Verified Results

- **Counterfactual Delay Harm Diagnosis (`NY` / `Jinan` / `Hangzhou`):** Across 105,840 `MP` decisions and 696 paired replays at 10 s delay, outdated reports during downstream queue clearing cause a **69.71%** harmful disagreement rate vs. **14.86%** during queue growth.
- **Uncongested Cities (`Jinan` / `Hangzhou`, 5-delay mean):** Both CReST tracks preserve **0.0 lane$\cdot$s** spillback with lowest P95 waiting for Track A (**236.6 s** and **202.6 s**).
- **Congested Manhattan (`NY_double` / `NY_triple`, 5-delay mean):** Track B achieves **4,415.9 trips/h** on `NY_double` (+21.9% over `MP`, +253.8 over `Advanced-MP`, +224.6 over Manhattan-retrained `DelayLight`) and **4,021.9 trips/h** on `NY_triple` (+35.0% over `MP`, +348.7 over `Advanced-MP`, **4,148 trips/h** at 30 s delay) with **0.0** seed standard deviation.
- **New York Blind Test Split (`D0/D5/D10/D30` mean):** Track B reaches **4,122.6 trips/h** (+20.3% over local-only `B2`, +173.2 over `Advanced-MP`) and the lowest P95 tail waiting (**2,355.2 s**) with zero seed variance.

## Repository Structure

```text
CReST/
├── configs/                 # Experiment configuration JSON files
├── data/derived/            # Roadnet topology fixture used by unit tests
├── models/                  # Frozen NumPy GRU weights (1,937 & 1,985 params) + locked_winners.json
│   ├── crest_gru/           # Delay-window exit estimator (weights.npz + spec)
│   └── crest_future/        # 35s future departure rollout estimator (weights.npz + spec)
├── results/                 # Verified summary CSVs backing Tables I–IV and Figures 2–3
├── scripts/                 # Experiment runners, causal verifiers, and paper figure generator
├── src/delayed_tsc/         # Core CReST estimator, causal delay channel, controllers, and MARL baselines
├── tests/                   # 65 unit tests covering conservation, causality, and adapters
├── LICENSE
├── README.md
└── requirements.txt
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(No GPU or PyTorch is required to run unit tests, inspect frozen NumPy inference, or regenerate all paper figures. Full simulator reruns require [CityFlow](https://cityflow-project.github.io/).)*

### 2. Run All 65 Verification Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Regenerate Paper Figures (Fig. 1–3)
```bash
python -B scripts/generate_paper_figures.py
```
Generated vector PDF and PNG figures will be saved to `figures/`.

## Citation

If you find this code or benchmark useful, please cite:

```bibtex
@misc{crest2026code,
  title  = {{CReST}: Conservation-Based Receiving-Capacity Estimation for Delayed Multi-Intersection Traffic Signal Control},
  author = {AdamsF-creator},
  year   = {2026},
  url    = {https://github.com/AdamsF-creator/CReST}
}
```
