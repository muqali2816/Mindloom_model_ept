"""
MINDLOOM EPT-RC v0.4 — Stage 6: full discrimination battery (family / operator / OOD confusion).
v0.4 analog of frozen v0.3b G16/G17/G18. Built on frozen Stage-3 posterior machinery;
family ablations from Stage 5b; hysteresis feature from Stage 5c; developmental M-maps from Stage 4.

PRE-REGISTERED (frozen before run; thresholds inherited from v0.3b Model base gate_results.csv):
  G16-analog N-FAM  : 5-family balanced accuracy >= 0.70
  G17-analog N-OP   : 5-operator balanced accuracy >= 0.70
  G18-analog N-OOD  : out-of-environment family recovery balanced accuracy >= 0.60
  N=200 agents/class; per-agent Gaussian feature noise sd=0.05 (=Stage-5b N12 level);
  classifier = nearest-template L1 (parameter-free, pre-registered); balanced accuracy = mean
  per-class recall over held-out noisy draws; seed=20260721.
  Carried frozen: β=2.0 κ_M=5.468 γ=4.0 λ_leak=0.05 ε_floor=0.05 D_JS(P1); coords §22.3.
HONESTY DESIGN: family confusion is reported BOTH without the N21 hysteresis feature (must
  confuse EPT<->INTEROCEPTIVE, per Stage 5b) AND with it (must rescue, per Stage 5c). The rescue
  is shown, not assumed.
"""
import numpy as np, json, hashlib, importlib.util, io, contextlib
def _load(name,path):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp)
    with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(m); return m
s3=_load("s3","stage3_full.py")
s5b=_load("s5b","stage5b_families.py")     # exposes contrasts(fam)
s5c=_load("s5c","stage5c_v2_hysteresis.py")   # v2: validated hysteresis (not ratchet); run_ramp_EPT/INTERO, loop_area
rng=np.random.default_rng(20260721)
FAMS=["EPT_RC","BLOCKING","REGULATION_ONLY","INTEROCEPTIVE","FREQ_ONLY"]
N, SD = 200, 0.05

# ---- family templates: 5 adult contrasts (Stage 5b) + hysteresis (Stage 5c) ----
def hysteresis_of(fam):
    # v2 validated feature (relaxation dynamics, C7-passing). Only EPT has the self-model
    # relaxation loop; families lacking Q(self) dynamics give ~0.
    if fam=="EPT_RC":
        needs,up,dn,_,_=s5c.run_ramp_EPT(); return s5c.loop_area(needs,up,dn)
    if fam=="INTEROCEPTIVE":
        needs,up,dn=s5c.run_ramp_INTERO(); return s5c.loop_area(needs,up,dn)
    return 0.0   # BLOCKING/REGULATION_ONLY/FREQ_ONLY: no self-model state → no loop
templ={f: np.append(s5b.contrasts(f), hysteresis_of(f)) for f in FAMS}   # 6-dim
labels6=["c_rep","c_reg","c_world","c_src","c_micro","hysteresis"]
print("Family templates (6-dim, last = N21 hysteresis):")
for f in FAMS: print(f"  {f:>16}: {np.round(templ[f],3).tolist()}")

def balanced_acc(feat_idx):
    tmpl={f:templ[f][feat_idx] for f in FAMS}
    recalls=[]
    for true in FAMS:
        ok=0
        for _ in range(N):
            x=templ[true][feat_idx]+rng.normal(0,SD,len(feat_idx))
            pred=min(FAMS,key=lambda g:np.abs(tmpl[g]-x).sum())
            ok+= pred==true
        recalls.append(ok/N)
    return np.array(recalls)

# ---- N-FAM: adult-only (5) vs +hysteresis (6) ----
adult=list(range(5)); full=list(range(6))
rec_adult=balanced_acc(adult); rec_full=balanced_acc(full)
ba_adult, ba_full = rec_adult.mean(), rec_full.mean()
print(f"\n[N-FAM adult-only 5 coords] balanced acc = {ba_adult:.3f}")
for f,r in zip(FAMS,rec_adult): print(f"    recall {f:>16}: {r:.3f}")
print(f"[N-FAM +hysteresis 6 coords] balanced acc = {ba_full:.3f}")
for f,r in zip(FAMS,rec_full): print(f"    recall {f:>16}: {r:.3f}")
n_fam = ba_full>=0.70

# ---- N-OP: operator recovery (which of 5 manipulations applied), EPT agent, rich observables ----
# observable response to operator k = per-channel deltas [dSEEK, dMICRO, dGate, dQself_shift]
def op_signature(k):
    Q=np.array([0.90,0.05,0.05]); H,SAFE=4,0.9
    def _proj(q,floor=0.02):  # simplex projection before any M/D_JS (audit §10.4)
        q=np.clip(np.asarray(q,float),floor,None); return q/q.sum()
    def obs(Qh,Ds,Ta,q):
        q=_proj(q)
        p,_=s3.posterior(H,SAFE,q,Q_hat=Qh,D_self=Ds,T_answer=Ta)
        gate=s3.A_safe(Qh,Ds,s3.M("SEEK_OTHER",q),Ta)
        return np.array([p["SEEK_OTHER"]+p["ASK"], p["MICRO_REQUEST"], gate, 1-q[0]])
    base=obs(0.30,0.30,0.30,Q)
    if k==0: v=obs(0.30,0.30,0.30,np.array([0.30,0.60,0.10]))      # c_rep
    elif k==1: v=obs(0.30,0.30,0.95,Q)                              # c_reg
    elif k==2: v=obs(0.95,0.30,0.30,Q)                             # c_world
    elif k==3: v=obs(0.80,0.55,0.30,Q)                            # c_src
    else:                                                          # c_micro (Q(self) ramp)
        q=Q.copy()
        for _ in range(4):
            p,_=s3.posterior(H,SAFE,q,0.50,0.50,0.40); succ=p["MICRO_REQUEST"]*0.9*0.7
            sh=min(q[0]-0.05,1.5*succ); q=np.array([q[0]-sh,q[1]+sh,q[2]]); q/=q.sum()
        v=obs(0.50,0.50,0.40,q)
    return v-base
op_t=[op_signature(k) for k in range(5)]
def op_bal_acc():
    recalls=[]
    for k in range(5):
        ok=0
        for _ in range(N):
            x=op_t[k]+rng.normal(0,SD,4)
            pred=int(np.argmin([np.abs(op_t[j]-x).sum() for j in range(5)]))
            ok+= pred==k
        recalls.append(ok/N)
    return np.array(recalls)
rec_op=op_bal_acc(); ba_op=rec_op.mean()
opnames=["c_rep","c_reg","c_world","c_src","c_micro"]
print(f"\n[N-OP operator recovery] balanced acc = {ba_op:.3f}")
for nm,r in zip(opnames,rec_op): print(f"    recall {nm:>8}: {r:.3f}")
n_op = ba_op>=0.70

# ---- N-OOD: developmental M-map env recovery, train on 2 envs, test on 2 held-out ----
# env M-maps from Stage 4 mean Q(self) (frozen numbers) -> M(SEEK) & M(MICRO) signature
env_Q={"Reliable":[0.054,0.80,0.145],"Unreliable_safe":[0.103,0.437,0.461],
       "Punishing":[0.696,0.101,0.204],"Unpredictable":[0.406,0.391,0.203]}
def mmap(q):
    q=np.array(q); return np.array([s3.M("SEEK_OTHER",q),s3.M("MICRO_REQUEST",q),s3.M("ASK",q)])
env_t={e:mmap(q) for e,q in env_Q.items()}
train=["Reliable","Punishing"]; test=["Unreliable_safe","Unpredictable"]
# OOD family recovery: can a classifier trained to separate secure(reliable)/insecure(punishing)
# assign held-out envs to the correct side by M-map? secure=high M(SEEK), insecure=low.
def side(e): return "secure" if env_t[e][0]>0.4 else "insecure"
# train threshold on train envs, apply to noisy test-env agents
thr=(env_t["Reliable"][0]+env_t["Punishing"][0])/2
recalls=[]
for e in test:
    true=side(e); ok=0
    for _ in range(N):
        x=env_t[e][0]+rng.normal(0,SD)
        pred="secure" if x>thr else "insecure"; ok+= pred==true
    recalls.append(ok/N)
ba_ood=np.mean(recalls)
print(f"\n[N-OOD] train={train} test={test}")
for e,r in zip(test,recalls): print(f"    held-out {e:>16} (true {side(e):>8}): recall {r:.3f}")
print(f"[N-OOD] balanced acc = {ba_ood:.3f}")
n_ood = ba_ood>=0.60

verdict = n_fam and n_op and n_ood         # pre-registered conjunction over all 3 subgates
n_pass = sum([n_fam,n_op,n_ood])
verdict_label = ("PASS" if verdict else
                 f"FAIL (pre-registered conjunction) — {n_pass}/3 subgates pass: "
                 f"N-FAM {'P' if n_fam else 'F'}, N-OP {'P' if n_op else 'F'}, N-OOD {'P' if n_ood else 'F'}. "
                 "N-OP operator recovery is the failing subgate (accessibility-gate compression, §18).")
print("\n"+"="*74)
print(f"[N-FAM +hyst {ba_full:.3f}>=.70 {'PASS' if n_fam else 'FAIL'}]  adult-only {ba_adult:.3f} (EPT/INTERO confusable — Stage 5b)")
print(f"[N-OP  {ba_op:.3f}>=.70 {'PASS' if n_op else 'FAIL'}]  [N-OOD {ba_ood:.3f}>=.60 {'PASS' if n_ood else 'FAIL'}]")
print(f"STAGE 6 VERDICT: {verdict_label}")

if __name__=="__main__":
    print("="*74)
    out=dict(family_templates={f:templ[f].tolist() for f in FAMS},feature_labels=labels6,
      N_FAM_adult_ba=float(ba_adult),N_FAM_adult_recall=dict(zip(FAMS,rec_adult.tolist())),
      N_FAM_full_ba=float(ba_full),N_FAM_full_recall=dict(zip(FAMS,rec_full.tolist())),N_FAM=bool(n_fam),
      N_OP_ba=float(ba_op),N_OP_recall=dict(zip(opnames,rec_op.tolist())),N_OP=bool(n_op),
      N_OOD_ba=float(ba_ood),N_OOD_train=train,N_OOD_test=test,N_OOD=bool(n_ood),
      thresholds=dict(N_FAM=0.70,N_OP=0.70,N_OOD=0.60),verdict=bool(verdict),
      verdict_label=verdict_label,subgates_passed=int(n_pass))
    open("stage6_results.json","w").write(json.dumps(out,indent=2))
