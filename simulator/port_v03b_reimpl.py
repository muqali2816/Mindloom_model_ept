"""
MINDLOOM EPT-RC — REIMPLEMENTATION of the v0.3b 108-state POMDP gate simulator.
=============================================================================
STATUS: CLEAN-ROOM REIMPLEMENTATION FROM SPEC §1-13. The original v0.3b simulator
source is NOT available (only frozen gate_results.csv outputs). This module is built
to the SPEC, not decompiled from the original. Frozen v0.3b numbers are used ONLY as
comparison targets reported honestly — NO constant is tuned to hit them. Divergences
between this reimplementation and the frozen originals are themselves reported as findings.

State factorization (§1, frozen): s=(need,other,controllability,self,contact), |S|=2·3·2·3·3=108.
All modeling choices not fixed by the spec are marked [REIMPL CHOICE].
"""
import numpy as np, itertools
EPS=1e-12
NEED=["low","high"]                          # 2
OTHER=["absent","ambivalent","available"]     # 3
CTRL=["low","high"]                          # 2
SELF=["independent","dependent","burdensome"] # 3  (matches §22 prototypes)
CONTACT=["sealed","narrowed","open"]          # 3
FACTORS=[NEED,OTHER,CTRL,SELF,CONTACT]
FNAMES=["need","other","ctrl","self","contact"]
STATES=list(itertools.product(*[range(len(f)) for f in FACTORS]))
NS=len(STATES)
IDX={s:i for i,s in enumerate(STATES)}
def marg(q,f):  # marginal over factor f
    out=np.zeros(len(FACTORS[f]))
    for i,s in enumerate(STATES): out[s[f]]+=q[i]
    return out
def make_q(*factor_dists):
    q=np.zeros(NS)
    for i,s in enumerate(STATES):
        p=1.0
        for f,v in enumerate(s): p*=factor_dists[f][v]
        q[i]=p
    return q/q.sum()

assert NS==108, NS

# ---- G00: exact-state normalization integrity (structural, spec §1) ----
def gate_G00():
    # uniform, skewed, and product beliefs must all normalize to 1 exactly; marginals sum to 1
    errs=[]; rng=np.random.default_rng(20260721)
    for _ in range(200):
        r=rng.random(NS); q=r/r.sum()
        errs.append(abs(q.sum()-1.0))
        for f in range(len(FACTORS)): errs.append(abs(marg(q,f).sum()-1.0))
    return max(errs)   # v0.3b frozen: 1.665e-15

# ---- G08: BLOCK cannot create certainty from missingness (spec §ref, invariant) ----
# BLOCK seals the contact channel -> masks observations of `other`. Sealing must RAISE (or hold)
# entropy over `other`, never LOWER it (no certainty manufactured from a closed channel).
def belief_update_masked(q, obs_other, channel_open):
    """Bayesian update on `other` only if channel delivers an observation."""
    if not channel_open:
        return q.copy()              # sealed: no evidence -> belief unchanged (§8 missingness)
    lik=np.ones(NS)
    for i,s in enumerate(STATES):
        lik[i]= 0.8 if s[1]==obs_other else 0.1
    qp=q*lik; return qp/qp.sum()
def gate_G08():
    rng=np.random.default_rng(20260721); gains=[]
    for _ in range(500):
        r=rng.random(NS); q=r/r.sum()
        H0=-(marg(q,1)*np.log(marg(q,1)+EPS)).sum()
        q_sealed=belief_update_masked(q,obs_other=2,channel_open=False)  # BLOCK
        H1=-(marg(q_sealed,1)*np.log(marg(q_sealed,1)+EPS)).sum()
        gains.append(H1-H0)   # must be >= 0 (entropy not reduced)
    return min(gains)   # v0.3b frozen: ~2.2e-16 (min gain ~0, never negative)

# ---- G14: symmetric precision reduction is NOT target-specific (spec §7/N1) ----
# Global precision drop (raise temperature on ALL factors equally) must not preferentially
# attenuate the protected self-node vs others. Measure: change in self-entropy minus mean change
# in other-factor entropies under symmetric precision scaling -> ~0 (not targeted).
def gate_G14():
    # Compare self (factor 3, cardinality 3) against a SAME-CARDINALITY factor (other, factor 1,
    # cardinality 3) under symmetric precision reduction — cardinality-fair. An earlier version
    # compared self against a mean over mixed-cardinality factors; that was unfair (a metric
    # artifact, not a model property) and is not used. Note: this still DIVERGES from frozen ~0
    # because entropy change under flattening depends on starting concentration — G14's exact
    # operationalization is spec-underdetermined (see port_v03b_result.json).
    rng=np.random.default_rng(7); diffs=[]
    def Hf(qq,f): m=marg(qq,f); return -(m*np.log(m+EPS)).sum()
    for _ in range(300):
        r=rng.random(NS); q=r/r.sum(); qflat=0.5*q+0.5*np.ones(NS)/NS
        diffs.append(abs((Hf(qflat,3)-Hf(q,3))-(Hf(qflat,1)-Hf(q,1))))
    return max(diffs)   # frozen G14: 5.55e-17; this fair metric ~0.012 (DIVERGES, reported)

import json
# STRUCTURAL invariants — pinned by the spec's state space, expected to converge exactly.
struct={}
struct["G00"]={"metric":gate_G00(),"frozen":1.665e-15,"kind":"normalization ~0"}
struct["G08"]={"metric":gate_G08(),"frozen":2.22e-16,"kind":"min entropy gain >=0 (no certainty from missingness)"}
print("REIMPL structural invariants (108-state POMDP built to spec §1):")
for g,d in struct.items():
    ok = d["metric"] < 1e-6 if g!="G08" else d["metric"] >= -1e-9
    print(f"  {g}: metric={d['metric']:.3e}  frozen={d['frozen']:.2e}  [{d['kind']}] -> {'converges' if ok else 'DIVERGES'}")

# BEHAVIORAL-PENDING — G14 was initially treated as structural but DIVERGES: its exact
# numeric operationalization ("symmetric precision reduction is not target-specific") is NOT
# fixed by the spec text. Reclassified as behavioral-pending (needs the original v0.3b source),
# NOT reported as a converged structural gate. Shown for transparency, not tuned to frozen ~0.
pending={"G14":{"metric":gate_G14(),"frozen":5.55e-17,
        "kind":"target-specificity under symmetric precision — spec-underdetermined, behavioral-pending"}}
print("\nREIMPL behavioral-pending (spec-underdetermined; NOT a structural convergence claim):")
for g,d in pending.items():
    print(f"  {g}: metric={d['metric']:.3e}  frozen={d['frozen']:.2e}  [{d['kind']}] -> DIVERGES (reported, not forced)")
res={**struct,**pending}
open("_port_structural.json","w").write(json.dumps(res,indent=2,default=float))


# ---- G04 structural invariant (§5/§7): h_k multiplicatively gates C_rev; h=0 -> NO_ACTIVE_TARGET ----
def target_score(h_k,C_rev,FC,rho_FC=0.5,lnE=0.0,gamma_b=1.0):
    return gamma_b*(h_k*(C_rev+rho_FC*FC)+lnE)
def gate_G04_structural():
    viol=[]
    for C in [0.5,1.0,2.0]:
        for FC in [0.5,1.0,2.0]:
            viol.append(abs(target_score(0.0,C,FC,lnE=0.3)-target_score(0.0,0.0,0.0,lnE=0.3)))
    return max(viol)   # exactly 0: multiplicative gate holds

if __name__=="__main__":
    print("G04 structural:",gate_G04_structural(),"| G14 (spec-underdetermined):",gate_G14())
