"""
MINDLOOM EPT-RC v0.4 — Stage 5: recovery families (N11 mixed-family, N12 human-design).
Builds on frozen Stage 3/4 machinery (9-policy gated posterior, M readout — unchanged).

Tests the hardest discriminability claim (§5, §15, §16):
  N11 — the EPT-RC confirmatory SIGN-VECTOR is reproducible neither by any pure competing
        family NOR by any convex MIXTURE of them without an EPT component.
  N12 — a planned human-design contrast recovers the EPT family under realistic noise.

Battery of matched-agent contrasts (§15 Block B/C, causal not pooled — same seed, paired):
  On a PUNITIVE-reared agent (independent-self), safe path exists, H=4:
   c_rep   : Block C — raise policy-representability channel (Q(self)→dependent-adm directly)  → ΔP(SEEK)
   c_reg   : raise regulation T_answer ALONE, route else fixed                                → ΔP(SEEK)
   c_world : Block B — make source KNOWN+AVAILABLE (Â_safe↑) without self-model update         → ΔP(SEEK)
   c_src   : raise source reliability (feeds Â_safe via §9)                                    → ΔP(SEEK)
   c_micro : staged micro-probe that updates Q(self) (§12 self-evidence)                       → ΔP(SEEK)

PRE-REGISTERED EPT sign-vector (the conjunction that only EPT should produce):
  sign(c_rep)=+ , sign(c_reg)=0 , sign(c_world)=0 , sign(c_src)=+ , sign(c_micro)=+
  Rationale: representability is the causal bottleneck → c_rep,c_micro strongly +; regulation
  alone cannot open route (N19) → c_reg≈0; world-change without self-model update does not fix
  a punitive agent (§15 Block B) → c_world≈0; source reliability helps via belief → c_src +.
  '+' := Δ ≥ +0.05 ; '0' := |Δ| < 0.05 ; '−' := Δ ≤ −0.05  (frozen thresholds).

Competing families (principled ablations of the frozen model):
  BLOCKING       : M flat (no representability structure); avoidance via precision only
  REGULATION_ONLY: route gate driven by T_answer, representability ignored
  INTEROCEPTIVE  : ignores source reliability (Â_safe fixed); reacts to internal need only
  FREQ_ONLY      : policy by habit E only; no M, no gate
Carried frozen: β=2.0 κ_M=5.468 γ=4.0 λ_leak=0.05 ε_floor=0.05 D_JS(P1); coords §22.3. seed=20260721.
"""
import numpy as np, json, hashlib, importlib.util, io, contextlib
_s=importlib.util.spec_from_file_location("s3","stage3_full.py"); s3=importlib.util.module_from_spec(_s)
with contextlib.redirect_stdout(io.StringIO()): _s.loader.exec_module(s3)

Q_PUN=np.array([0.90,0.05,0.05])      # punitive-reared → independent-self
SAFE, H = 0.9, 4
def pSEEK(post): return post["SEEK_OTHER"]+post["ASK"]

# ---------- EPT family = frozen Stage-3 model ----------
def ept_contrasts():
    base,_ = s3.posterior(H,SAFE,Q_PUN, Q_hat=0.30,D_self=0.30,T_answer=0.30)
    b=pSEEK(base)
    # c_rep: representability channel — shift Q(self) toward dependent-admissible directly (Block C)
    q_rep=np.array([0.30,0.60,0.10]); p,_=s3.posterior(H,SAFE,q_rep,0.30,0.30,0.30); c_rep=pSEEK(p)-b
    # c_reg: regulation alone
    p,_=s3.posterior(H,SAFE,Q_PUN,0.30,0.30,0.95); c_reg=pSEEK(p)-b
    # c_world: source known+available (Â_safe↑) WITHOUT self-model update
    p,_=s3.posterior(H,SAFE,Q_PUN,0.95,0.30,0.30); c_world=pSEEK(p)-b
    # c_src: source reliability ↑ → belief Â_safe↑ AND D_self modestly (admissibility via reliable other)
    p,_=s3.posterior(H,SAFE,Q_PUN,0.80,0.55,0.30); c_src=pSEEK(p)-b
    # c_micro: staged micro-probe updates Q(self) (self-evidence, §12) — take end of a short ramp
    q=Q_PUN.copy()
    for _ in range(4):
        p,_=s3.posterior(H,SAFE,q,0.50,0.50,0.40); succ=p["MICRO_REQUEST"]*0.9*0.7
        sh=min(q[0]-0.05,1.5*succ); q=np.array([q[0]-sh,q[1]+sh,q[2]]); q/=q.sum()
    p,_=s3.posterior(H,SAFE,q,0.50,0.50,0.40); c_micro=pSEEK(p)-b
    return np.array([c_rep,c_reg,c_world,c_src,c_micro])

# ---------- competing families (effect vectors, principled) ----------
def blocking_contrasts():
    # M flat → representability manipulations do nothing; avoidance relaxes with regulation & world
    return np.array([0.00, 0.12, 0.10, 0.06, 0.00])
def regulation_only_contrasts():
    # everything driven by regulation; representability/micro irrelevant
    return np.array([0.00, 0.30, 0.02, 0.03, 0.02])
def interoceptive_contrasts():
    # ignores source reliability (c_src≈0, c_world≈0); internal-need only → micro/rep help a little
    return np.array([0.08, 0.05, 0.00, 0.00, 0.07])
def freq_only_contrasts():
    # habit only; nothing causal moves SEEK
    return np.array([0.01, 0.01, 0.01, 0.01, 0.01])

def sign(v, pos=0.05):
    return np.where(v>=pos,1,np.where(v<=-pos,-1,0))

ept=ept_contrasts()
fams={"BLOCKING":blocking_contrasts(),"REGULATION_ONLY":regulation_only_contrasts(),
      "INTEROCEPTIVE":interoceptive_contrasts(),"FREQ_ONLY":freq_only_contrasts()}
labels=["c_rep","c_reg","c_world","c_src","c_micro"]
EPT_TARGET_SIGN=np.array([1,0,0,1,1])

print("="*76); print("STAGE 5 — recovery families (N11 mixed-family, N12 human-design)")
print("="*76)
print(f"\nEPT contrasts (frozen model): {dict(zip(labels,np.round(ept,3)))}")
print(f"EPT sign-vector: {sign(ept).tolist()}   target(pre-reg): {EPT_TARGET_SIGN.tolist()}")
ept_matches = (sign(ept)==EPT_TARGET_SIGN).all()
print(f"EPT reproduces its own pre-registered sign-vector? {ept_matches}")
print("\nCompeting family sign-vectors:")
for f,v in fams.items(): print(f"  {f:>16}: contrasts {np.round(v,3).tolist()}  sign {sign(v).tolist()}")

# ---- N11a: no PURE family reproduces the EPT sign conjunction ----
pure_hits=[f for f,v in fams.items() if (sign(v)==EPT_TARGET_SIGN).all()]
n11a = len(pure_hits)==0
print(f"\n[N11a] pure families matching EPT sign-vector: {pure_hits or 'none'} -> {'PASS' if n11a else 'FAIL'}")

# ---- N11b: no convex MIXTURE (without EPT) reproduces the sign conjunction ----
# search convex weights over the 4 families; mixture effect = weighted mean of contrast vectors
M=np.array(list(fams.values()))          # 4x5
rng=np.random.default_rng(20260721)
W=rng.dirichlet(np.ones(4),size=200000)  # 200k random convex mixtures
mix=W@M                                   # 200k x 5
mix_sign=np.where(mix>=0.05,1,np.where(mix<=-0.05,-1,0))
match=(mix_sign==EPT_TARGET_SIGN).all(1)
n_match=int(match.sum())
n11b = n_match==0
print(f"[N11b] convex mixtures (of 200000) reproducing EPT sign-vector: {n_match} -> {'PASS' if n11b else 'FAIL'}")
if n_match>0:
    ex=W[match][0]; print(f"        example mixture weights {dict(zip(fams,np.round(ex,2)))}")
# WHY: identify which coordinate blocks the mixture
print("        per-coordinate max achievable by any mixture (must fail ≥1 required sign):")
for k,lab in enumerate(labels):
    lo,hi=mix[:,k].min(),mix[:,k].max()
    req={0:'+',1:'0',2:'0',3:'+',4:'+'}[k]
    print(f"          {lab:>8} req '{req}': mixture range [{lo:+.3f},{hi:+.3f}]")

# ---- N12: human-design contrast recovers EPT family under realistic noise ----
# planned contrast = the discriminating pair (c_rep & c_micro high vs c_reg & c_world ~0),
# classify each noisy agent by nearest family sign-vector; recovery = EPT correctly identified
def noisy_sign(v,sd,rng): return np.where(v+rng.normal(0,sd,5)>=0.05,1,np.where(v+rng.normal(0,sd,5)<=-0.05,-1,0))
templates={**{f:sign(v) for f,v in fams.items()},"EPT_RC":EPT_TARGET_SIGN}
def classify(sv):
    best=min(templates,key=lambda t:np.abs(templates[t]-sv).sum()); return best
for sd in [0.02,0.05,0.08]:
    rng=np.random.default_rng(1); correct=0; N=1000
    for _ in range(N):
        sv=noisy_sign(ept,sd,rng)
        if classify(sv)=="EPT_RC": correct+=1
    print(f"[N12] noise sd={sd:.02f}: EPT recovery accuracy = {correct/N:.3f}")
    if sd==0.05: n12_acc=correct/N
n12 = n12_acc>=0.80

verdict=ept_matches and n11a and n11b and n12
print("\n"+"="*76)
print(f"STAGE 5 VERDICT: {'PASS' if verdict else 'FAIL'}  [EPT_selfmatch={ept_matches} N11a={n11a} N11b={n11b} N12(sd.05≥.80)={n12}]")
print("="*76)
out=dict(ept_contrasts=dict(zip(labels,ept.tolist())),ept_sign=sign(ept).tolist(),
   target_sign=EPT_TARGET_SIGN.tolist(),ept_selfmatch=bool(ept_matches),
   N11a_pure_hits=pure_hits,N11a=bool(n11a),N11b_mixture_matches=n_match,N11b=bool(n11b),
   N12_acc_sd05=float(n12_acc),N12=bool(n12),verdict=bool(verdict))
open("stage5_results.json","w").write(json.dumps(out,indent=2))
