# MINDLOOM EPT-RC v0.4 — Policy-Space Accessibility Simulator

Reference implementation and staged crash-test for the EPT-RC v0.4 model
(Endogenous Protective Theory — Recovery Core, policy-space accessibility layer).
This code reproduces every simulation result reported in the paper.

## What this is

A **staged** crash-test. Each stage is a self-contained script whose constants are
**pre-registered in its header before the run** and derived from model invariants — never
tuned to make a gate pass. Stages that build on earlier machinery import it by filename.
Failures are frozen **as-is, with diagnosis**; they are part of the map, not defects to hide.

Run everything and verify code integrity:

```bash
pip install -r requirements.txt
cd mindloom_ept_rc_simulator
python run_all.py            # verify frozen SHA-256, then run all stages
python run_all.py --verify   # verify code integrity only, no run
```

`run_all.py` first checks the SHA-256 of every stage against the frozen manifest (so a
reviewer can confirm the shipped code is unmodified), then runs each stage in order and
writes `results/run_all_summary.json`.

## Stages and verdicts

| Stage | Script | Verdict | What it establishes |
|------|--------|---------|---------------------|
| 1  | `horizon_sanity_v04.py`   | **PASS**  | Horizon geometry sign fix (§8), verified WITHOUT M. The one v0.3b failure (G06) is corrected here. |
| 2  | `stage2_representability.py` | **FAIL (structural)** | Additive `−γG + ln M` lets an unbounded horizon dominate bounded representability. Proven two-sided; motivates the gated form. |
| 2b | `stage2b_gated.py`        | **PASS**  | Gated form `−γ(G_base + gate·G_horizon) + ln M`, gate = `A_safe^agent` (§4). Regulation alone cannot open the horizon (N19). |
| 3  | `stage3_full.py`          | **PASS**  | Full 9-policy set + staged opening. Finding: the MICRO_REQUEST bridge is **representability-locked** — opens only via a self-model (Q(self)) update, not regulation or belief. |
| 4  | `stage4_developmental.py` | **PASS**  | Four rearing environments produce distinct M-maps (not just action frequencies). |
| 5b | `stage5b_families.py`     | **FAIL (boundary)** | The adult 5-manipulation battery does NOT separate EPT-RC from interoceptive-deficit (Lin 2025's 9th family). A predicted theoretical hole materializing. |
| 5c | `stage5c_hysteresis.py`   | **PASS**  | Recovery-trajectory **hysteresis** separates the two families where the adult battery cannot. Mechanistic control = disconfirming-evidence sweep: loop area falls monotonically (+0.79 → −1.02) and crosses zero, proving the loop is the forward-only-evidence asymmetry of a safe env, not a hardcoded ratchet. (The earlier instant-revert control was rejected — it manufactured a floor artifact; see Methods.) |
| 6  | `stage6_battery.py`       | **FAIL (pre-registered conjunction; 2/3 subgates pass)** | The gate is N-FAM ∧ N-OP ∧ N-OOD. N-FAM PASS **only with the hysteresis feature** (0.65→0.85); N-OOD PASS (0.99); **N-OP operator recovery FAIL** (0.49) — the failing subgate. Reported as a boundary + clinical prediction (§18), not a clean pass. |
| 6b | `stage6b_operator.py`     | **FAIL (boundary)** | Operator recovery collapses (0.49 population): the accessibility gate compresses 4/5 interventions into one scalar. v0.3b operator-identifiability is not inherited — reported as boundary AND clinical prediction. |
| 7  | `stage7_regression.py`    | **PASS (subset)** | Regression of the v0.4-implemented behaviors: the v0.3b G06 failure is fixed; regulation/anti-saturation/emergence preserved. 12 behavioral gates marked pending (see below). |
| port | `port_v03b_reimpl.py`   | **STRUCTURAL** | Clean-room 108-state POMDP reimplementation (§1). Structural invariants converge (G00 normalization, G08 missingness, G04 conflict-gate). G14 (symmetric-precision target-specificity) is **spec-underdetermined and reclassified behavioral-pending** — it diverges (0.012 vs frozen ~0) and is NOT claimed as a converged structural gate. |

Two FAILs (Stage 2, Stage 5b) and two boundaries (Stage 6b operator, Stage 5b family aliasing)
are load-bearing findings, not defects — see the paper's Discussion.

## Pre-registered constants (frozen, derived from spec invariants)

```
β = 2.0                    (§22.8 range [1.5, 3.0])
κ_M = 5.468                (= −ln(0.05) / max D_JS, from the §17 floor — NOT chosen to pass)
γ = 4.0                    (inherited)
λ_leak = 0.05, ε_floor = 0.05   (§3 noisyAND floors)
metric: Compat = −D_JS     (P1: Jensen–Shannon, bounded → finite M floor)
policy coords: spec §22.3 table verbatim (P5 default, no per-policy calibration)
seed = 20260721
```

## On the original v0.3b simulator (important, honest scope)

The **frozen v0.3b Model base** (108-state POMDP, gates G00–G18) is this project's *first
probe* (source S1). Its original simulator source was produced in an earlier environment and
is **not distributed here** — only its frozen outputs (`frozen_v03b_reference/gate_results.csv`,
`provenance.json`), which the paper cites. This repository is the **v0.4 unified core** (the
paper's model), not the v0.3b simulator.

`port_v03b_reimpl.py` is a **clean-room reimplementation** of the v0.3b state space from the
spec — it reproduces the pure structural invariants (G00, G08, G04) exactly. G14 was initially
treated as structural but is reclassified **behavioral-pending** (its exact metric is not fixed
by the spec; it diverges and is reported, not forced). The 12 behavioral gates (G07, G10, G11,
G12, …) are NOT reproduced: their frozen values depend on
constants the spec fixes only qualitatively, and reproducing them by tuning to the CSV would be
the exact malpractice this project refuses. They remain **pending the original v0.3b source**.

## Layout

```
mindloom_ept_rc_simulator/
├── run_all.py                    # orchestrator: SHA-verify + run all stages
├── simulator/                    # frozen stage scripts (do not edit — SHAs are checked)
│   ├── horizon_sanity_v04.py
│   ├── stage2_representability.py … stage7_regression.py
│   └── port_v03b_reimpl.py
├── frozen_v03b_reference/        # v0.3b Model base outputs the paper cites (S1 first probe)
│   ├── gate_results.csv
│   └── provenance.json
└── results/                      # written by run_all.py
```

## Citation

See the accompanying paper. Model specification: `MINDLOOM_EPT_RC_v0_3b_Model_Specification`
(frozen spec, gates N0–N23).
