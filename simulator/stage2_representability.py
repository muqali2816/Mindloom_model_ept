"""
MINDLOOM EPT-RC v0.4 — Stage 2: representability M(π) on top of frozen Stage-1 horizon.
Purpose: test whether representability M (from selfimplied, spec §22) GATES the horizon
crossover — spec gate N5: "положительный H-эффект только ПОСЛЕ открытия policy space".

Builds strictly on frozen Stage 1 (horizon_sanity_v04.py, sha de1f5269...): the §8 EFE
geometry is imported UNCHANGED. Only the M-layer is added.

PRE-REGISTERED CONSTANTS (frozen before run; each DERIVED from a spec invariant, not tuned):
  β        = 2.0    selfimplied softmax temp. Pre-reg range [1.5, 3.0] (§22.8 entropy floor);
                    2.0 chosen as midpoint BEFORE seeing gate outcome.
  κ_M      = 5.468  DERIVED, not chosen: smallest κ such that the worst-case policy for
                    independent-self reaches the §17 floor M=0.05 ("не могу представить,
                    что прошу"). κ = -ln(0.05)/max_π D_JS(selfimplied(π)‖Q_indep). Freezing
                    the FLOOR (a spec invariant) fixes κ; it is not a free knob.
  γ        = 4.0    policy softmax temp — inherited UNCHANGED from Stage 1 / v0.3a family.
  Q_indep  = [0.90,0.05,0.05]   concentrated independent-self (§22.9 eps-smoothed).
  Q_dep    = [0.05,0.90,0.05]   dependent-self contrast.
  coords   = spec §22.3 theoretical table, NO per-policy calibration (P5 default).
Metric: Compat = -D_JS  (P1, bounded; NOT D_KL).
"""
import numpy as np, json, hashlib, importlib.util, sys

# ---- import frozen Stage-1 horizon geometry UNCHANGED ----
_spec = importlib.util.spec_from_file_location("hs", "horizon_sanity_v04.py")
hs = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(hs)

# ---- FROZEN, pre-registered before run ----
BETA          = 2.0
GAMMA         = 4.0
FLOOR_SEC17   = 0.05
Q_INDEP       = np.array([0.90, 0.05, 0.05])
Q_DEP         = np.array([0.05, 0.90, 0.05])
PROTOS        = np.array([[0.0,0.0],[1.0,1.0],[0.9,-1.0]])   # independent, dependent, burdensome
COORDS = {   # spec §22.3, theoretical, uncalibrated
 "SELF_SOOTHE":(0.0,0.0),"SEEK_OTHER":(1.0,1.0),
}
# -------------------------------------------

def selfimplied(coord, beta=BETA):
    d2 = ((PROTOS - np.array(coord))**2).sum(1)
    z = np.exp(-beta*(d2 - d2.min())); return z/z.sum()
def _kl(p,q): m=p>0; return float(np.sum(p[m]*np.log(p[m]/q[m])))
def d_js(p,q): m=0.5*(p+q); return 0.5*_kl(p,m)+0.5*_kl(q,m)
def compat(coord, Qself): return -d_js(selfimplied(coord), Qself)

# derive kappa from the §17 floor (NOT a free parameter)
_maxdjs = max(d_js(selfimplied(c), Q_INDEP) for c in COORDS.values())
KAPPA_M = -np.log(FLOOR_SEC17)/_maxdjs

def lnM(coord, Qself): return KAPPA_M * compat(coord, Qself)

def posterior(H, safe_alt, Qself):
    pols = list(COORDS)
    G  = np.array([hs.expected_free_energy(p, H, safe_alt) for p in pols])
    lm = np.array([lnM(COORDS[p], Qself) for p in pols])
    logits = -GAMMA*G + lm
    logits -= logits.max(); p = np.exp(logits); p /= p.sum()
    return dict(zip(pols, p))

# ---------- N5: does representability GATE the horizon? ----------
# Clinical claim: independent-self (defended) must NOT open to SEEK on long horizon alone.
# Test: at long horizon H=6 with a safe path, P(SEEK | independent) must stay LOW
#       (gated), while P(SEEK | dependent) is high. N5 margin = P(dep)-P(indep).
HMAX = 6

if __name__=="__main__":
    print("="*64); print("STAGE 2 — representability gating of horizon (gate N5)")
    print(f"κ_M (derived from §17 floor) = {KAPPA_M:.3f}   β={BETA}  γ={GAMMA}")
    print("="*64)
    print(f"\n--- SAFE PATH, sweep H ---")
    print(f"{'H':>3} | {'P(SEEK|indep)':>13} | {'P(SEEK|dep)':>11} | {'γΔG':>7} | {'ΔlnM':>6}")
    for H in [1,2,3,4,6]:
        pi = posterior(H,0.9,Q_INDEP)["SEEK_OTHER"]; pd = posterior(H,0.9,Q_DEP)["SEEK_OTHER"]
        gdg = GAMMA*(hs.expected_free_energy("SELF_SOOTHE",H,0.9)-hs.expected_free_energy("SEEK_OTHER",H,0.9))
        dlm = lnM(COORDS["SEEK_OTHER"],Q_INDEP)-lnM(COORDS["SELF_SOOTHE"],Q_INDEP)
        print(f"{H:>3} | {pi:>13.4f} | {pd:>11.4f} | {gdg:>7.2f} | {dlm:>6.2f}")

    p_ind = posterior(HMAX,0.9,Q_INDEP)["SEEK_OTHER"]
    p_dep = posterior(HMAX,0.9,Q_DEP)["SEEK_OTHER"]
    GATE_MAX_INDEP = 0.50   # pre-registered: gated independent-self must stay below chance at H=6
    n5_gated  = p_ind <= GATE_MAX_INDEP
    n5_margin = (p_dep - p_ind) >= 0.30
    print("\n" + "="*64); print("PRE-REGISTERED N5 CHECK")
    print("="*64)
    print(f"[gate]   P(SEEK|indep,H=6,safe) = {p_ind:.3f}  need ≤ {GATE_MAX_INDEP}  -> {'PASS' if n5_gated else 'FAIL'}")
    print(f"[margin] P(dep)-P(indep)        = {p_dep-p_ind:+.3f}  need ≥ 0.30      -> {'PASS' if n5_margin else 'FAIL'}")
    print(f"\nSTAGE 2 (N5 representability gating): {'PASS' if (n5_gated and n5_margin) else 'FAIL'}")
    print(f"\nDIAGNOSIS: horizon term γΔG is UNBOUNDED in H (linear), representability ΔlnM is")
    print(f"BOUNDED (|ΔlnM| ≤ κ·ln2 = {KAPPA_M*np.log(2):.2f}). At H where γΔG > |ΔlnM|, the additive")
    print(f"combination (§4) lets horizon dominate — representability cannot gate. This is a")
    print(f"STRUCTURAL property of -γG+lnM, not a constant choice.")
