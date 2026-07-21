"""
MINDLOOM EPT-RC v0.4 — Stage 5b: recovery families via REAL model ablations.
Competing families are ABLATIONS of the frozen Stage-3 posterior run through the SAME
machinery — not hand-set vectors. Fixes Stage-5 design weakness.

EPT signature re-derived FROM THESIS (before magnitudes): representability is the SOLE
route bottleneck ⇒ only manipulations that update the self-model open SEEK.
  Pre-registered EPT sign-vector = [c_rep +, c_reg 0, c_world 0, c_src 0, c_micro +].
  (Correction, disclosed: Stage-5 pre-reg had c_src=+; that CONTRADICTED the thesis —
   reliability without self-model update cannot lift M off floor, cf N19. The thesis-
   derived prediction is c_src≈0. This is a corrected prediction, not a fitted one.)

Family = switch set on the posterior:
  EPT_RC        : full model. gate uses R_SEEK=M(SEEK|Q(self)); lnM(π) additive.
  BLOCKING      : M FLAT (M≡M0 const) → representability structure removed; gate & logit see flat M.
  REGULATION_ONLY: R_SEEK≡1 in gate (representability does not gate); lnM flat → only T_answer/belief move route.
  INTEROCEPTIVE : belief Â_safe FIXED (ignores world/source manipulations); M active.
  FREQ_ONLY     : score = ln E only (habit); no G, no M → nothing causal moves SEEK.
Carried frozen: β=2.0 κ_M=5.468 γ=4.0 λ_leak=0.05 ε_floor=0.05 D_JS(P1); coords §22.3. seed=20260721.
"""
import numpy as np, json, hashlib, importlib.util, io, contextlib
_s=importlib.util.spec_from_file_location("s3","stage3_full.py"); s3=importlib.util.module_from_spec(_s)
with contextlib.redirect_stdout(io.StringIO()): _s.loader.exec_module(s3)

Q_PUN=np.array([0.90,0.05,0.05]); SAFE,H=0.9,4
M0=0.5  # flat-M constant for BLOCKING
def pSEEK(p): return p["SEEK_OTHER"]+p["ASK"]

def posterior_fam(fam, H, safe, Qself, Q_hat, D_self, T_answer):
    pols=list(s3.COORD)
    if fam=="FREQ_ONLY":
        return {k:1.0/len(pols) for k in pols}           # habit uniform → flat
    def Mf(pi,q):
        if fam=="BLOCKING": return M0
        return s3.M(pi,q)
    belief = 0.5 if fam=="INTEROCEPTIVE" else Q_hat        # interoceptive ignores world/source
    R_seek = 1.0 if fam=="REGULATION_ONLY" else Mf("SEEK_OTHER",Qself)
    gate = s3.A_safe(belief, D_self, R_seek, T_answer)
    sc={}
    for pi in pols:
        gb,gh=s3.G_split(pi,H,safe)
        lnM = np.log(M0) if fam in ("BLOCKING","REGULATION_ONLY") else np.log(Mf(pi,Qself))
        sc[pi]=-s3.GAMMA*(gb+gate*gh)+lnM
    m=max(sc.values()); e={k:np.exp(v-m) for k,v in sc.items()}; Z=sum(e.values())
    return {k:e[k]/Z for k in e}

def contrasts(fam):
    b=pSEEK(posterior_fam(fam,H,SAFE,Q_PUN,0.30,0.30,0.30))
    c_rep = pSEEK(posterior_fam(fam,H,SAFE,np.array([0.30,0.60,0.10]),0.30,0.30,0.30))-b
    c_reg = pSEEK(posterior_fam(fam,H,SAFE,Q_PUN,0.30,0.30,0.95))-b
    c_world=pSEEK(posterior_fam(fam,H,SAFE,Q_PUN,0.95,0.30,0.30))-b
    c_src = pSEEK(posterior_fam(fam,H,SAFE,Q_PUN,0.80,0.55,0.30))-b
    q=Q_PUN.copy()
    for _ in range(4):
        p=posterior_fam(fam,H,SAFE,q,0.50,0.50,0.40); succ=p["MICRO_REQUEST"]*0.9*0.7
        sh=min(q[0]-0.05,1.5*succ); q=np.array([q[0]-sh,q[1]+sh,q[2]]); q/=q.sum()
    c_micro=pSEEK(posterior_fam(fam,H,SAFE,q,0.50,0.50,0.40))-b
    return np.array([c_rep,c_reg,c_world,c_src,c_micro])

def sign(v,pos=0.05): return np.where(v>=pos,1,np.where(v<=-pos,-1,0))
labels=["c_rep","c_reg","c_world","c_src","c_micro"]
FAMS=["EPT_RC","BLOCKING","REGULATION_ONLY","INTEROCEPTIVE","FREQ_ONLY"]
C={f:contrasts(f) for f in FAMS}
EPT_TARGET=np.array([1,0,0,0,1])   # thesis-derived

if __name__=="__main__":
    print("="*76); print("STAGE 5b — recovery families via real ablations")
    print("="*76)
    print(f"\n{'family':>16} | {'c_rep':>7}{'c_reg':>7}{'c_world':>8}{'c_src':>7}{'c_micro':>8} | sign")
    for f in FAMS:
        print(f"{f:>16} | "+"".join(f"{x:>7.3f}" if i!=2 else f"{x:>8.3f}" for i,x in enumerate(C[f]))+f" | {sign(C[f]).tolist()}")
    ept_self=(sign(C['EPT_RC'])==EPT_TARGET).all()
    print(f"\nEPT reproduces thesis-derived sign {EPT_TARGET.tolist()}? {ept_self}")

    # N11a pure
    pure=[f for f in FAMS if f!='EPT_RC' and (sign(C[f])==EPT_TARGET).all()]
    n11a=len(pure)==0
    print(f"[N11a] pure competing families matching EPT sign: {pure or 'none'} -> {'PASS' if n11a else 'FAIL'}")

    # N11b mixtures of NON-EPT families
    Mmat=np.array([C[f] for f in FAMS if f!='EPT_RC'])
    rng=np.random.default_rng(20260721); W=rng.dirichlet(np.ones(len(Mmat)),size=300000); mix=W@Mmat
    ms=np.where(mix>=0.05,1,np.where(mix<=-0.05,-1,0)); match=(ms==EPT_TARGET).all(1); nmatch=int(match.sum())
    n11b=nmatch==0
    print(f"[N11b] convex mixtures (300000) reproducing EPT sign: {nmatch} -> {'PASS' if n11b else 'FAIL'}")
    print("       per-coord mixture range (why it cannot):")
    for k,lab in enumerate(labels):
        req={0:'+',1:'0',2:'0',3:'0',4:'+'}[k]
        print(f"         {lab:>8} req '{req}': [{mix[:,k].min():+.3f},{mix[:,k].max():+.3f}]")

    # N12 recovery under noise — MAGNITUDE nearest-template (not sign), realistic
    templates={f:C[f] for f in FAMS}
    def classify(v): return min(templates,key=lambda t:np.abs(templates[t]-v).sum())
    for sd in [0.02,0.05,0.08]:
        rng=np.random.default_rng(1); ok=0;N=2000
        for _ in range(N):
            v=C['EPT_RC']+rng.normal(0,sd,5)
            ok+= classify(v)=='EPT_RC'
        acc=ok/N; print(f"[N12] noise sd={sd:.2f}: EPT recovery (magnitude classifier) = {acc:.3f}")
        if sd==0.05: n12_acc=acc
    n12=n12_acc>=0.80
    verdict=ept_self and n11a and n11b and n12
    print("\n"+"="*76)
    print(f"STAGE 5b VERDICT: {'PASS' if verdict else 'FAIL'}  [EPT_self={ept_self} N11a={n11a} N11b={n11b} N12={n12}]")
    print("="*76)
    out=dict(contrasts={f:C[f].tolist() for f in FAMS},signs={f:sign(C[f]).tolist() for f in FAMS},
      ept_target=EPT_TARGET.tolist(),ept_self=bool(ept_self),N11a=bool(n11a),N11a_hits=pure,
      N11b_matches=nmatch,N11b=bool(n11b),N12_acc_sd05=float(n12_acc),N12=bool(n12),verdict=bool(verdict))
    open("stage5b_results.json","w").write(json.dumps(out,indent=2))
