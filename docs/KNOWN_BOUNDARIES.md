# Known boundaries of the EPT-RC v0.4.1 simulator

This file states, in the model's own terms, what the shipped reduced-form simulator does
**not** establish. It exists because the v0.4 independent audit correctly classified the
package as a *"reduced-form computational proof of concept with informative negative gates."*
v0.4.1 is an engineering + honesty release: it repairs orchestration, packaging, probability
hygiene, and over-claims. It does **not** change the frozen scientific constants, and it does
**not** promote the reduced form to a full active-inference model. The items below are
deferred to a v0.5 **redesign** (not patched cosmetically), and any confirmatory claim must
wait for them.

## B1 — Reduced form, not full active inference (audit P0-07)
Policy scores use the schematic `Q(π) ∝ exp(−γ·G + ln E + ln M)` with hand-specified
component functions (`A_safe` as a noisy-AND of four scalars, `G_split` as a linear-in-H
horizon term, `M = exp(−κ·D_JS)`). This is a *reduced form* chosen to expose the accessibility
mechanism, not a belief-updating agent minimizing variational free energy over a generative
model. Quantitative magnitudes are illustrative; only the **signs and orderings** of the gates
carry weight.

## B2 — Process/agent/observer are not separated (audit P0-08, "truth leak")
In several stages the same code path produces the agent's behavior, the observed features, and
(implicitly) the ground-truth label. The clean separation — a generative process, an agent that
sees only observations, and an observer/classifier that sees only a blinded feature set — is a
v0.5 requirement. Until then, recovery accuracies (e.g. family/operator balanced accuracy) are
**internal consistency checks**, not independent identifiability results.

## B3 — Global route gate makes the system myopic; M enters twice (audit P0-09)
The posterior gates the horizon term through a single scalar `A_safe` built on the route-defining
seeking policy, and `M` appears both inside that gate and as an additive `ln M` term. This is
**deliberate** (representability must gate both the affordance and the horizon), and it is what
makes the bridge representability-locked — but it also means (a) one scalar compresses five
operators (the N-OP failure in Stage 6/6b is the honest symptom, not a bug), and (b) `M`'s
double role is a modeling choice that a full agent would derive, not impose. Documented, not hidden.

## B4 — Duplicate-coordinate policies (audit P0-11)
Two coordinate pairs are identical in the policy table: `SELF_SOOTHE == BLOCK == (0,0)` and
`ASK == SEEK_OTHER == (1,1)`. Identical coordinates give identical `M`, so these policies differ
only by **label**, not by dynamics, which inflates their combined mass in the softmax
(multiplicity bias). Removing the duplicates shifts the N5 masses (e.g. indep-help ≈0.041→0.027)
without changing any verdict sign. v0.4.1 **pins** this multiplicity with a test
(`test_duplicate_coordinate_policies_are_known`) so no *new* duplicate can slip in; giving each
policy distinct dynamics is a v0.5 redesign item.

## B5 — Policies differ by label, not by generative dynamics (audit P0-12)
More broadly than B4: the nine policies are points in a 2-D representability space plus a few
hand-set contact weights. They are not distinct action programs with their own transition
consequences. A v0.5 agent should generate policy consequences from a shared world model so that
"MICRO_REQUEST" and "SEEK_OTHER" differ because their *effects* differ, not because their
coordinates were placed differently.

## B6 — N5 is a short-horizon gate (audit P0-10)
The independent-self gate on overt seeking is verified for H ≤ 6 (the developmentally relevant
contact horizon). Because `γ·ΔG` grows ~linearly in H while `ln M` is bounded, the gate erodes at
large H (Stage 2b prints P(SEEK|indep) rising to ≈0.50 at H=20 and ≈0.99 at H=50). The claim is
**scoped to H ≤ 6**; unbounded-horizon control of overt seeking is a v0.5 boundary.

## B7 — M floor is a prototype floor, not a population guarantee (audit §7)
`κ_M = −ln(0.05)/max D_JS` is calibrated so the worst-case *prototype* gives M = 0.05. Individual
agents in the developmental population reach more extreme self-posteriors than any prototype, so
raw `M` dips to ≈0.037 for ~3% of readouts. Stage 4's A2 gate tests the honest property — **no
hard saturation** (M never collapses to ~0) at the individual level — and reports the true
population minimum. The "0.05 floor" language is corrected everywhere to "prototype floor".

## B8 — OOD test is order-preservation, not out-of-domain recovery (audit §10.5)
The Stage-6 OOD label (`secure`/`insecure`) is a threshold on `M(SEEK)`, and the predictor uses
noisy `M(SEEK)` against a train-mean threshold. This verifies that the ordering of the same
variable is preserved across held-out environments — a useful invariance — but it is **not**
recovery of an unseen attachment family. A real OOD test (train on a subset of families, recover a
structurally novel one) is a v0.5 item.

## B9 — v0.3b behavioral gates are pending the original simulator (port)
The clean-room v0.3b port verifies the **structural** invariants (G00 normalization, G08
missingness) and reproduces them to the frozen values. The remaining 12 behavioral gates and G14
(target-specificity under symmetric precision) are **spec-underdetermined** in the reduced port and
are reported as behavioral-pending — they require the original 108-state POMDP source, which is not
in the workspace.

---

### Versioning intent
* **v0.4.1 (this release)** — fail-closed orchestrator, import-side-effect removal, full LICENSE,
  pinned environment, probability-hygiene bugfixes (simplex projection before M/D_JS; individual-
  level floors), honest H-scope, property tests, and README/verdict consistency. No theory change.
* **v0.5 (planned redesign)** — process/agent/observer separation, closed-loop development, valid
  two-sided hysteresis in the generative model, an explicit interoceptive channel, observable-only
  recovery, real OOD, and distinct policy dynamics (B1–B5, B8).
* **v1.0** — only after synthetic identifiability is demonstrated end-to-end.
