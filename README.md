# MINDLOOM EPT-RC v0.4.1 — Policy-Space Accessibility Simulator

Reference implementation and staged crash-test for the EPT-RC v0.4 model
(Endogenous Protective Theory — Recovery Core, policy-space accessibility layer).
This code reproduces every simulation result reported in the paper
*"When defense cannot be told apart, and when it can: a computable model of protective
avoidance and its recovery hysteresis."*

## The model in one paragraph

EPT-RC formalizes **psychological defense** (of the attachment/closeness kind) as a
*computable, endogenously chosen decision* rather than a redescriptive label. An agent in a
factored 108-state POMDP protects a costly-to-revise **self-node** by keeping the seeking
policies out of its **accessible policy space**. Accessibility is the model's contribution:
each policy π carries a representability weight **M(π)**, derived from the agent's self-model
`Q(self)` via `Compat(π, Q(self)) = − D_JS[ selfimplied(π) ‖ Q(self) ]` (Jensen–Shannon, bounded,
so M has a finite floor and never hard-zeros). The horizon term of expected free energy is
**gated** by an assembled-safety scalar `A_safe = noisyAND(Â_safe, D_self, R_SEEK, T_answer)`,
so distance only "opens" a seeking policy once the route is assembled — otherwise the agent
stays myopic and defense collapses the horizon (Bowlby's defensive exclusion, made mechanical).
A staged **MICRO_REQUEST → ASK → SEEK** opening bridges the gap, but is *representability-locked*:
it opens only when self-evidence updates `Q(self)`, not by regulation or belief alone.

## The central finding

The model's novelty claim is tested by **discriminability**, not internal consistency. Its
nearest theoretical neighbor — Lin (2025), *"Attachment: a predictive coding approach"*
(arXiv:2505.05476) — derives the same avoidant pattern from an **interoceptive deficit**, a
mechanism-twin. We show, honestly:

- **Negative result (Stage 5b):** a single-step adult intervention battery **cannot** separate
  EPT-RC from interoceptive deficit — both give sign vector `[c_rep +, c_reg 0, c_world 0,
  c_src 0, c_micro +]` and near-identical magnitudes. This aliasing is *predicted* by Lin's
  common-habituation root.
- **Positive result (Stage 5c v2):** the two are separated **in time, not in the moment**, by a
  **recovery hysteresis loop**. `stage5c_v2_hysteresis.py` implements genuine hysteresis dynamics
  — `Q(self)` moves under process-outcome evidence *and* relaxes toward a context baseline
  (`+ dt·ρ·(baseline − q)`), with evidence uptake faster than relaxation (η_pos=0.6 ≫ ρ=0.15).
  EPT-RC forms a loop (area +0.53); an interoceptive deficit has no protected self-node, so its
  loop area is 0.00. The **decisive control (C7)** distinguishes hysteresis from a mere ratchet,
  because a *learning* interoceptive model also accumulates — a loop alone does not separate them.
  C7 **isolates relaxation**: it re-runs the down-leg with confirming evidence switched off and
  asks whether `Q(self)` *returns* toward baseline. Measured per agent (relaxation is
  within-subject) through K=20 Bernoulli observations. A ratchet stays frozen (signal ≈ 0); our
  model's `Q(self)` relaxes, dropping P(SEEK) below the frozen reference (**signal −0.042,
  z ≈ −21**). The threshold is **derived from the ratchet null**, not hand-picked: 1.5× the worst
  |signal| the null (ρ=0) produces over 50 seeds = **0.006**; the signal clears it ~7× and stays
  clear across K ∈ {5,10,20,40}. All ten controls C1–C10 pass (step-invariance, no-memory, ρ→∞,
  disconfirming sweep, context re-entry, …).

  > An earlier v2 C7 compared the down-leg to a fixed-`Q` reference *with evidence still on*; that
  > was ill-posed — a ratchet keeps accumulating too and scored *higher* than hysteresis. It was
  > replaced by the relaxation-isolating, derived-threshold control described here.

  > **Note:** `stage5c_hysteresis.py` (v1) is **superseded**. Two audits showed its loop was a
  > *ratchet* (down-leg = fixed-`Q` reference, Δ=0), which does not separate EPT-RC from a
  > learning interoceptive model. v2 rewrote the dynamics; v1 is retained for provenance only.

So the refined thesis — *defense is distinguishable over time, not at a moment* — is stronger
than the original because it survived its own attempted refutation.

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
| 5c | `stage5c_v2_hysteresis.py` | **PASS**  | Recovery-trajectory **hysteresis** (relaxation dynamics) separates the two families. EPT loop +0.53, INTERO 0.00. Decisive control **C7** (relaxation-isolating, threshold derived from ratchet null): signal −0.042 vs derived threshold 0.006 (z≈−21, hysteresis not ratchet); C6 spread 0.125; all C1–C10 pass. Supersedes v1 `stage5c_hysteresis.py` (ratchet — retained for provenance, still SHA-checked). |
| 6  | `stage6_battery.py`       | **FAIL (pre-registered conjunction; 2/3 subgates pass)** | The gate is N-FAM ∧ N-OP ∧ N-OOD. N-FAM PASS **only with the hysteresis feature** (0.65→0.85); N-OOD PASS (0.99); **N-OP operator recovery FAIL** (0.588 single-agent here; the load-bearing population run in `stage6b_operator.py` is worse, 0.472 after the v0.4.1 Q-normalization fix) — the failing subgate. Reported as a boundary + clinical prediction (§18), not a clean pass. |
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

## Pre-registered constants (frozen before any run, derived from invariants)

Every constant is fixed in a stage-script header before the run and traces to a model
invariant — none was tuned to move a gate across threshold.

| Constant | Value | Origin |
|----------|-------|--------|
| β (self-state softmax) | 2.0 | §22.8, range [1.5, 3.0] |
| κ_M (representability readout) | 5.468 | `= −ln(0.05) / max D_JS`, so worst policy reaches the §17 floor |
| γ (policy precision) | 4.0 | inherited from v0.3b |
| λ_leak, ε_floor (noisyAND) | 0.05, 0.05 | §3, keep A_safe off hard 0/1 |
| Compat metric | −D_JS | fix P1 — D_KL diverges (M(SEEK)→0) under a concentrated self-model; D_JS is bounded |
| self-state prototypes | independent (0,0) / dependent (1,1) / burdensome (0.9,−1) | §22.3 |
| seed | 20260721 | all stochastic stages |

A **honesty layer** is shipped, not just described. Stage 5c went through two rounds of this:
first a mis-specified control (instant `Q(self)` revert) was caught manufacturing a floor
artifact; then a deeper audit showed the *loop itself* was a ratchet (accumulation without
relaxation), which cannot separate EPT-RC from a learning interoceptive model. `stage5c_v2`
rewrote the dynamics with an explicit relaxation term and a C7 ratchet-discriminating control;
v1 is superseded but retained. Older text below refers to the earlier disconfirming-
evidence sweep; gates N20/N21 that were derived from observed trajectories are labeled
*post-hoc / exploratory*, not pre-registered. See the paper's Methods and `PROVENANCE.json`.

## v0.4.1 — engineering & honesty release (no theory change)

v0.4.1 responds to an independent audit that (correctly) classified the package as a
*"reduced-form computational proof of concept with informative negative gates."* It repairs
engineering and honesty, **without changing any frozen scientific constant or verdict**:

- **Fail-closed orchestrator.** `run_all.py` aborts (exit 2) on any frozen-SHA mismatch, parses
  each stage's own verdict, compares it to the pre-registered expectation, and exits non-zero
  (exit 1) if any stage diverges or errors. Per-stage logs land in `results/logs/`.
- **No import side-effects.** Every stage's experiment is under a `__main__` guard, so importing a
  stage (as later stages do) yields its functions with zero stdout and zero file writes.
- **Probability hygiene.** Simplex projection is applied **before** any `M`/`D_JS` (Stage 6/6b —
  previously `c_rep` fed sums up to 1.265 into `D_JS`; the only numeric effect is Stage 6b
  population BA 0.487→**0.472**, still a FAIL). Stage 4's A2 gate is now **individual-level**
  (was min-of-means) with a floor-preserving projection.
- **Honest floors and scope.** The M "floor" is documented as a **prototype** floor: κ_M is
  calibrated on the worst prototype, and ~3% of individual readouts dip to ≈0.037 (never near 0).
  Stage 2b's N5 gate is scoped to **H ≤ 6** and now prints the far-horizon erosion explicitly.
- **Environment pinned.** `pyproject.toml` + `requirements.txt` pin Python 3.11 / NumPy 2.4.6;
  verdicts are stable across nearby versions (a population summary may drift at the 3rd decimal).
- **Tests.** `tests/test_v041.py` (run `pytest -q`) guards normalization, floors, no-world-truth,
  enumeration multiplicity, determinism, schema, and the SHA manifest.
- **Boundaries named, not patched.** `docs/KNOWN_BOUNDARIES.md` states, in the model's own terms,
  what the reduced form does **not** establish (B1–B9) and what a v0.5 redesign must add. Read it
  before citing any recovery accuracy as an identifiability result.

## Layout

```
mindloom_ept_rc_simulator/
├── run_all.py                    # fail-closed orchestrator: SHA-verify + run all stages
├── pyproject.toml                # pinned env (py3.11 / numpy 2.4.6) + metadata
├── requirements.txt
├── LICENSE                       # MIT (full text)
├── docs/
│   └── KNOWN_BOUNDARIES.md       # what the reduced form does NOT establish (B1–B9)
├── tests/
│   └── test_v041.py              # property tests (pytest -q)
├── simulator/                    # frozen stage scripts (do not edit — SHAs are checked)
│   ├── horizon_sanity_v04.py
│   ├── stage2_representability.py … stage7_regression.py
│   └── port_v03b_reimpl.py
├── frozen_v03b_reference/        # v0.3b Model base outputs the paper cites (S1 first probe)
│   ├── gate_results.csv
│   └── provenance.json
└── results/                      # written by run_all.py (+ results/logs/ per-stage output)
```

## Citation

See the accompanying paper. Model specification: `MINDLOOM_EPT_RC_v0_3b_Model_Specification`
(frozen spec, gates N0–N23).
