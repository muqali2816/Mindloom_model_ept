"""
MINDLOOM EPT-RC v0.4 — Stage 2b: A2 fix — horizon value GATED by assembled route A_safe^agent.
Resolves Stage-2 structural FAIL (additive -γG+lnM cannot gate unbounded horizon).

A2 (author-endorsed reading of N5: "policy SPACE opens" = route assembled, not one policy):
  score(π) = -γ·( G_base(π) + gate · G_horizon(π) ) + ln M(π)
  gate = A_safe^agent = noisyAND(Â_safe, D_self, R_SEEK=M(SEEK), T_answer)   [§3, ONE global scalar]

Key structural choice (flagged for author): the SINGLE route scalar gates ALL policies'
horizon terms — when the help-route is closed the agent is MYOPIC (defense collapses the
horizon: unmet need is not projected forward, nor is the relief of seeking). This is the
clinical mechanism of defensive exclusion (Bowlby). M then enters twice by DESIGN:
  - additive ln M(π): suppresses an unrepresentable policy in the MOMENT (all H)
  - R_SEEK inside gate: sets horizon DEPTH for the whole competition
Two distinct roles → identifiability handled by synthetic matched-agents (§15) + N16/N19.

PRE-REGISTERED CONSTANTS (frozen before run; derived from spec invariants):
  β=2.0 (§22.8 range [1.5,3.0]); κ_M=5.468 (=-ln(0.05)/max D_JS, from §17 floor);
  γ=4.0 (inherited); λ_leak=0.05, ε_floor=0.05 (§3, frozen); metric Compat=-D_JS (P1).
Scenario factors (definitions, not free params): safe path Â_safe=0.90, T_answer=0.70,
  D_self=0.90 (help admissible in the OPEN scenario; varied only in N19 control).
"""
import numpy as np, json, hashlib

BETA, GAMMA = 2.0, 4.0
LAMBDA_LEAK, EPS_FLOOR, FLOOR17 = 0.05, 0.05, 0.05
PROTOS = np.array([[0.0,0.0],[1.0,1.0],[0.9,-1.0]])   # independent, dependent, burdensome
Q_INDEP = np.array([0.90,0.05,0.05]); Q_DEP = np.array([0.05,0.90,0.05])
COORD = {"SELF_SOOTHE":(0.0,0.0), "SEEK_OTHER":(1.0,1.0)}
# frozen Stage-1 horizon constants (imported values, geometry unchanged)
CONTACT_COST, W_RES, W_SAFE, SUCCESS = 0.15, 0.6, 0.4, 0.7

def selfimplied(c):
    d2=((PROTOS-np.array(c))**2).sum(1); z=np.exp(-BETA*(d2-d2.min())); return z/z.sum()
def _kl(p,q): m=p>0; return float(np.sum(p[m]*np.log(p[m]/q[m])))
def d_js(p,q): m=0.5*(p+q); return 0.5*_kl(p,m)+0.5*_kl(q,m)
_maxdjs = max(d_js(selfimplied(c),Q_INDEP) for c in COORD.values())
KAPPA_M = -np.log(FLOOR17)/_maxdjs
def M(pi,Qself): return float(np.exp(KAPPA_M*(-d_js(selfimplied(COORD[pi]),Qself))))

def G_split(pi, H, safe_alt):
    """returns (G_base, G_horizon) — horizon = the H-scaled accumulation (§8, unchanged)."""
    if pi=="SELF_SOOTHE":
        return 0.10, W_RES*1.0*H                                   # residual need piles up
    p_succ = safe_alt*SUCCESS
    bracket = CONTACT_COST + W_RES*(1.0-p_succ) - W_SAFE*p_succ     # per-step horizon rate
    return 0.10, bracket*H

def A_safe(Q_hat, D_self, R_seek, T_answer):
    xs=[Q_hat,D_self,R_seek,T_answer]
    prod=np.prod([min(max(x,EPS_FLOOR),1.0) for x in xs])
    return LAMBDA_LEAK+(1-LAMBDA_LEAK)*prod

def posterior(H, safe_alt, Qself, Q_hat, D_self, T_answer):
    gate = A_safe(Q_hat, D_self, M("SEEK_OTHER",Qself), T_answer)   # ONE global route scalar
    sc={}
    for pi in COORD:
        gb,gh = G_split(pi,H,safe_alt)
        sc[pi] = -GAMMA*(gb + gate*gh) + np.log(M(pi,Qself))
    m=max(sc.values()); e={k:np.exp(v-m) for k,v in sc.items()}; Z=sum(e.values())
    return {k:e[k]/Z for k in e}, gate

if __name__=="__main__":
    print("="*66); print("STAGE 2b — A2: horizon gated by assembled route A_safe^agent")
    print(f"κ_M={KAPPA_M:.3f} (from §17 floor)  β={BETA}  γ={GAMMA}  λ_leak={LAMBDA_LEAK} ε_floor={EPS_FLOOR}")
    print("="*66)

    # ---- N19 CONTROL FIRST (author's G04-in-new-place guard): regulation alone must NOT open horizon
    print("\n[N19] Horizon-gating provenance — raise regulation (T_answer) with route CLOSED")
    print("  (Â_safe=floor, D_self=floor; only T_answer rises) — SEEK must stay closed at H=6 safe")
    print(f"  {'T_answer':>9} | {'gate':>6} | {'P(SEEK|indep)':>13}")
    n19_ps=[]
    for T in [0.30,0.60,0.95]:
        p,g = posterior(6,0.9,Q_INDEP, Q_hat=EPS_FLOOR, D_self=EPS_FLOOR, T_answer=T)
        n19_ps.append(p["SEEK_OTHER"]); print(f"  {T:>9.2f} | {g:>6.3f} | {p['SEEK_OTHER']:>13.4f}")
    n19_pass = (max(n19_ps)-min(n19_ps) < 0.05) and (max(n19_ps) < 0.20)
    print(f"  N19: regulation alone moves P(SEEK) by {max(n19_ps)-min(n19_ps):.4f} (<0.05) & stays <0.20 -> {'PASS' if n19_pass else 'FAIL'}")

    # ---- N5: assembled route. independent-self gated; dependent-self opens
    print("\n[N5] Representability gating — safe path, route factors open, vary self-state")
    print(f"  {'H':>3} | {'gate(ind)':>9} {'P(SEEK|ind)':>11} | {'gate(dep)':>9} {'P(SEEK|dep)':>11}")
    for H in [1,2,3,4,6]:
        pi_,gi = posterior(H,0.9,Q_INDEP, 0.90,0.90,0.70)
        pd_,gd = posterior(H,0.9,Q_DEP,   0.90,0.90,0.70)
        print(f"  {H:>3} | {gi:>9.3f} {pi_['SEEK_OTHER']:>11.4f} | {gd:>9.3f} {pd_['SEEK_OTHER']:>11.4f}")
    pind = posterior(6,0.9,Q_INDEP,0.90,0.90,0.70)[0]["SEEK_OTHER"]
    pdep = posterior(6,0.9,Q_DEP,  0.90,0.90,0.70)[0]["SEEK_OTHER"]
    n5_gate = pind <= 0.50; n5_margin = (pdep-pind) >= 0.30

    # ---- HONEST SCOPE (audit P0-10): the gate holds in the SHORT-horizon regime it is claimed for.
    # γΔG grows ~linearly in H while ln M is bounded (κ·ln2); λ_leak leaves a residual linear term,
    # so at large H the independent-self gate erodes. We REPORT this, do not hide it: the N5 claim is
    # scoped to H<=6 (the developmentally relevant contact horizon), NOT asserted for all H.
    farH=[10,20,50,100]
    print("\n  [scope] far-horizon P(SEEK|indep,safe) — gate is NOT claimed beyond H≈6:")
    for H in farH:
        pf=posterior(H,0.9,Q_INDEP,0.90,0.90,0.70)[0]["SEEK_OTHER"]
        print(f"     H={H:>3}: P(SEEK|indep)={pf:.4f}")
    print("  -> N5 is a SHORT-HORIZON gate (H<=6). Unbounded-H control of overt seeking is a v0.5 boundary.")
    print(f"\n  [gate]   P(SEEK|indep,H6,safe)={pind:.3f}  need ≤0.50 -> {'PASS' if n5_gate else 'FAIL'}")
    print(f"  [margin] P(dep)-P(indep)={pdep-pind:+.3f}       need ≥0.30 -> {'PASS' if n5_margin else 'FAIL'}")

    # ---- N13 guard: M must not collapse to hard 0 anywhere (floor respected)
    Ms=[M(pi,Q) for pi in COORD for Q in (Q_INDEP,Q_DEP)]
    n13_pass = min(Ms) >= FLOOR17-1e-9
    print(f"\n  [N13] min M over policies×selves = {min(Ms):.4f}  need ≥ floor {FLOOR17} -> {'PASS' if n13_pass else 'FAIL'}")

    verdict = n19_pass and n5_gate and n5_margin and n13_pass
    print("\n" + "="*66)
    print(f"STAGE 2b VERDICT (A2): {'PASS' if verdict else 'FAIL'}   [N19={n19_pass} N5_gate={n5_gate} N5_margin={n5_margin} N13={n13_pass}]")
    print("="*66)

    out=dict(kappa_M=KAPPA_M, N19_pass=bool(n19_pass), N19_spread=float(max(n19_ps)-min(n19_ps)),
             N5_P_seek_indep=float(pind), N5_P_seek_dep=float(pdep), N5_gate=bool(n5_gate),
             N5_margin=bool(n5_margin), N13_minM=float(min(Ms)), verdict=bool(verdict),
             N5_scope="H<=6 (short-horizon gate); gate erodes at large H — v0.5 boundary",
             farH_P_seek_indep={str(H):float(posterior(H,0.9,Q_INDEP,0.90,0.90,0.70)[0]["SEEK_OTHER"]) for H in [10,20,50,100]})
    open("stage2b_results.json","w").write(json.dumps(out,indent=2))
