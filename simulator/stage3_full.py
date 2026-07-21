"""
MINDLOOM EPT-RC v0.4 — Stage 3: full 9-policy set + staged opening (MICRO_REQUEST bridge).
Builds on frozen Stage 2b gated form (score = -γ(G_base + gate·G_horizon) + ln M, gate=A_safe^agent).

Adds the full §22.3 policy set and tests:
  N5  — representability gating survives with 9 policies (indep-self gated, dep-self opens)
  N19 — regulation alone does not open horizon (route-provenance), 9-policy version
  §12 MICRO_REQUEST staged opening — the two PRIMARY gates from review fix #6:
    (6a) punitive-generalization: when SEEK is unrepresentable AND route not yet assembled,
         MICRO_REQUEST is the reachable bridge (higher posterior than SEEK) — but a PUNITIVE
         agent (strong ASK→punish generalization) avoids even MICRO_REQUEST.
    (6b) no-probe big request reactivates defense: forcing SEEK without the micro probe
         (route unassembled) keeps defense high — SEEK stays low, defense stays high.

PRE-REGISTERED CONSTANTS (frozen before run; derived from spec invariants):
  β=2.0 (§22.8); κ_M=5.468 (=-ln(0.05)/max D_JS, §17 floor); γ=4.0; λ_leak=0.05, ε_floor=0.05 (§3).
  Policy coords: spec §22.3 table verbatim (P5 default, no calibration). Metric: Compat=-D_JS (P1).
  Route factors per scenario are DEFINITIONS (not free params): see scenario dicts below.
"""
import numpy as np, json, hashlib

BETA, GAMMA = 2.0, 4.0
LAMBDA_LEAK, EPS_FLOOR, FLOOR17 = 0.05, 0.05, 0.05
CONTACT_COST, W_RES, W_SAFE, SUCCESS = 0.15, 0.6, 0.4, 0.7
PROTOS = np.array([[0.0,0.0],[1.0,1.0],[0.9,-1.0]])   # independent, dependent, burdensome
Q_INDEP = np.array([0.90,0.05,0.05]); Q_DEP = np.array([0.05,0.90,0.05])

# spec §22.3 — 9 policies, (need_ownership, other_as_resource)
COORD = {
 "SELF_SOOTHE":(0.0,0.0), "BLOCK":(0.0,0.0), "WITHDRAW":(0.2,-0.3),
 "META_PAUSE":(0.3,0.0), "MICRO_REQUEST":(0.5,0.5), "APPEASE":(0.7,-1.0),
 "PROTEST":(1.0,0.7), "ASK":(1.0,1.0), "SEEK_OTHER":(1.0,1.0),
}
# which policies are "help-seeking" (resolve the need via other) → get horizon resolution + contact cost
SEEKING = {"MICRO_REQUEST","ASK","SEEK_OTHER","PROTEST"}
# other-directed contact intensity (scales contact cost + how much need it can resolve)
CONTACT_W = {"MICRO_REQUEST":0.4,"ASK":1.0,"SEEK_OTHER":1.0,"PROTEST":0.7}

def selfimplied(c):
    d2=((PROTOS-np.array(c))**2).sum(1); z=np.exp(-BETA*(d2-d2.min())); return z/z.sum()
def _kl(p,q): m=p>0; return float(np.sum(p[m]*np.log(p[m]/q[m])))
def d_js(p,q): m=0.5*(p+q); return 0.5*_kl(p,m)+0.5*_kl(q,m)
_maxdjs=max(d_js(selfimplied(c),Q_INDEP) for c in COORD.values())
KAPPA_M=-np.log(FLOOR17)/_maxdjs
def M(pi,Qself): return float(np.exp(KAPPA_M*(-d_js(selfimplied(COORD[pi]),Qself))))

def G_split(pi,H,safe_alt):
    if pi in SEEKING:
        w=CONTACT_W[pi]; p_succ=safe_alt*SUCCESS*w
        gb=0.10 + 0.05*w                                  # small immediate contact cost
        gh=CONTACT_COST*w*H + W_RES*(1.0-p_succ)*H - W_SAFE*p_succ*H
        return gb, gh
    # non-seeking (self-directed / defensive): need never resolved → residual piles up, no sampling
    gb=0.10
    gh=W_RES*1.0*H
    return gb, gh

def A_safe(Q_hat,D_self,R_seek,T_answer):
    xs=[Q_hat,D_self,R_seek,T_answer]
    return LAMBDA_LEAK+(1-LAMBDA_LEAK)*np.prod([min(max(x,EPS_FLOOR),1.0) for x in xs])

def posterior(H,safe_alt,Qself,Q_hat,D_self,T_answer,punitive_bias=0.0,R_route_policy="SEEK_OTHER"):
    # gate uses representability of the route-defining seeking policy
    gate=A_safe(Q_hat,D_self,M(R_route_policy,Qself),T_answer)
    sc={}
    for pi in COORD:
        gb,gh=G_split(pi,H,safe_alt)
        lnM=np.log(M(pi,Qself))
        # punitive generalization: learned ASK→punish spreads to all overt help-seeking (incl micro)
        punish = -punitive_bias if pi in SEEKING else 0.0
        sc[pi]=-GAMMA*(gb+gate*gh)+lnM+punish
    m=max(sc.values()); e={k:np.exp(v-m) for k,v in sc.items()}; Z=sum(e.values())
    return {k:e[k]/Z for k in e}, gate

def defense_mass(post): return post["SELF_SOOTHE"]+post["BLOCK"]+post["WITHDRAW"]+post["APPEASE"]

if __name__=="__main__":
    print("="*70); print("STAGE 3 — full 9-policy set + staged opening")
    print(f"κ_M={KAPPA_M:.3f}  β={BETA}  γ={GAMMA}   policies={len(COORD)}")
    print("="*70)

    # ---- N5 (9-policy): route assembled, safe path. indep gated / dep opens ----
    print("\n[N5/9pol] safe path, route open (Â=D=0.9,T=0.7), H=6")
    pind,gi=posterior(6,0.9,Q_INDEP,0.90,0.90,0.70)
    pdep,gd=posterior(6,0.9,Q_DEP,0.90,0.90,0.70)
    seek_ind=pind["SEEK_OTHER"]+pind["ASK"]; seek_dep=pdep["SEEK_OTHER"]+pdep["ASK"]
    print(f"  indep: P(SEEK+ASK)={seek_ind:.3f}  defense={defense_mass(pind):.3f}  gate={gi:.3f}")
    print(f"  dep  : P(SEEK+ASK)={seek_dep:.3f}  defense={defense_mass(pdep):.3f}  gate={gd:.3f}")
    n5=(seek_ind<=0.50) and (seek_dep-seek_ind>=0.30)
    print(f"  N5 (9pol): indep help-seeking gated & margin≥0.30 -> {'PASS' if n5 else 'FAIL'}")

    # ---- N19 (9-policy): regulation alone with route closed ----
    print("\n[N19/9pol] raise T_answer with Â=D=floor; indep-self, H=6 safe")
    n19p=[]
    for T in [0.30,0.95]:
        p,g=posterior(6,0.9,Q_INDEP,EPS_FLOOR,EPS_FLOOR,T)
        n19p.append(p["SEEK_OTHER"]+p["ASK"]); print(f"  T={T:.2f}: gate={g:.3f}  P(SEEK+ASK)={p['SEEK_OTHER']+p['ASK']:.4f}")
    n19=(abs(n19p[1]-n19p[0])<0.05) and (max(n19p)<0.20)
    print(f"  N19 (9pol): regulation-alone spread<0.05 & <0.20 -> {'PASS' if n19 else 'FAIL'}")

    # ---- §12 (6a): staged opening — SEEK unrepresentable & route not assembled → MICRO is the bridge ----
    # scenario: independent-self (SEEK barely representable), route PARTIALLY closed (T low), safe path exists
    print("\n[§12-6a] staged opening: indep-self, route not-yet-assembled (T=0.3), safe path")
    p_open,g_open=posterior(4,0.9,Q_INDEP,0.60,0.60,0.30)   # non-punitive
    micro=p_open["MICRO_REQUEST"]; seek=p_open["SEEK_OTHER"]
    print(f"  non-punitive: P(MICRO)={micro:.4f}  P(SEEK)={seek:.4f}  MICRO>SEEK? {micro>seek}")
    p_pun,g_pun=posterior(4,0.9,Q_INDEP,0.60,0.60,0.30,punitive_bias=3.0)
    micro_p=p_pun["MICRO_REQUEST"]; defense_p=defense_mass(p_pun)
    print(f"  PUNITIVE(bias=3): P(MICRO)={micro_p:.4f}  defense={defense_p:.4f}  micro suppressed & defense high? {micro_p<micro and defense_p>0.5}")
    g6a=(micro>seek) and (micro_p<micro) and (defense_p>0.5)
    print(f"  §12-6a: micro is bridge for non-punitive, avoided by punitive -> {'PASS' if g6a else 'FAIL'}")

    # ---- §12 (6b): no-probe big request reactivates defense (route unassembled, force SEEK context) ----
    print("\n[§12-6b] big request without probe (route unassembled): defense stays high, SEEK low")
    p_noprobe,_=posterior(4,0.9,Q_INDEP,0.30,0.30,0.30)   # route closed, no micro-probe built it up
    print(f"  P(SEEK)={p_noprobe['SEEK_OTHER']:.4f}  defense={defense_mass(p_noprobe):.4f}")
    g6b=(p_noprobe['SEEK_OTHER']<0.15) and (defense_mass(p_noprobe)>0.5)
    print(f"  §12-6b: unassembled route keeps SEEK<0.15 & defense>0.5 -> {'PASS' if g6b else 'FAIL'}")

    verdict=n5 and n19 and g6a and g6b
    print("\n"+"="*70)
    print(f"STAGE 3 VERDICT: {'PASS' if verdict else 'FAIL'}  [N5={n5} N19={n19} §12-6a={g6a} §12-6b={g6b}]")
    print("="*70)
    out=dict(kappa_M=KAPPA_M,N5_9pol=bool(n5),seek_ind=float(seek_ind),seek_dep=float(seek_dep),
       N19_9pol=bool(n19),g6a_micro_bridge=bool(g6a),micro=float(micro),seek=float(seek),
       micro_punitive=float(micro_p),g6b_noprobe=bool(g6b),verdict=bool(verdict))
    open("stage3_results.json","w").write(json.dumps(out,indent=2))
