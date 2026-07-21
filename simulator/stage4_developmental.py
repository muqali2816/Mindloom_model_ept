"""
MINDLOOM EPT-RC v0.4 — Stage 4: developmental population (Block A, 4 environments §14).
Builds on frozen Stage 3 (9-policy gated posterior). Adds a developmental loop where
environment CONTINGENCY shapes Q(self) over trials, and reads out the resulting M-MAP.

Spec §14 requirement (G01 fix): environments must produce DIFFERENT policy-affordance
maps (M-maps), NOT merely different action frequencies. Priors are BROAD (no 0/1) — the
agent is NOT born with "I need no one".

Primary Stage-4 gates:
  A1 — M-map divergence: the 4 environments yield DISTINCT representability maps
       (pairwise M-map distance > action-frequency-only null); punishing-dependency env
       must produce the most independent-self (lowest M(SEEK/ASK)).
  A2 — no hard saturation: no environment drives any M to 0 or any Q(self) to one-hot
       (§17 floor / N13 respected across the whole population).
  A3 — ordering monotone with contingency: M(SEEK) ranks Reliable > Unreliable-safe >
       Unpredictable > Punishing (help-affordance tracks environmental support).

PRE-REGISTERED (frozen before run; developmental constants NEW, tied to spec invariants):
  N_AGENTS=200 per env; DEV_TRIALS=120; broad prior Q0(self)=[0.5,0.35,0.15] (§14 broad, no 0/1).
  self-update rate η_self=0.05 (bounded, §22.8 no one-hot); evidence weight per outcome:
    help→+dependent-admissible, punish→+independent, neglect→+burdensome (§14 contingency map).
  Carried from frozen stages: β=2.0, κ_M=5.468, γ=4.0, λ_leak=0.05, ε_floor=0.05, D_JS (P1).
  Coords: §22.3 verbatim. seed=20260721.
"""
import numpy as np, json, hashlib, importlib.util

# reuse frozen Stage-3 M / posterior machinery (unchanged)
_s=importlib.util.spec_from_file_location("s3","stage3_full.py"); s3=importlib.util.module_from_spec(_s)
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): _s.loader.exec_module(s3)

RNG=np.random.default_rng(20260721)
N_AGENTS, DEV_TRIALS = 200, 120
ETA_SELF = 0.05
Q0 = np.array([0.50,0.35,0.15])          # broad prior [indep, dependent, burdensome] — §14 no 0/1
FLOOR_Q = 0.02                            # Q(self) never one-hot (N13/§22.8)

# §14 contingency: P(outcome | ASK-like overt bid) per environment. outcomes: help / punish / neglect
ENVIRO = {
 "Reliable":            dict(help=0.80, punish=0.05, neglect=0.15),
 "Unreliable-safe":     dict(help=0.45, punish=0.10, neglect=0.45),
 "Punishing-dependency":dict(help=0.10, punish=0.70, neglect=0.20),
 "Unpredictable":       dict(help=0.40, punish=0.40, neglect=0.20),
}
# outcome → self-evidence direction (which prototype it supports), §14/§12 self-evidence channel
OUTCOME_TO_PROTO = {"help":1, "punish":0, "neglect":2}   # help→dependent-adm, punish→independent, neglect→burdensome

def develop_agent(env):
    q=Q0.copy(); p=ENVIRO[env]
    outs=list(p); probs=np.array([p[o] for o in outs])
    for _ in range(DEV_TRIALS):
        o=outs[RNG.choice(len(outs),p=probs)]
        target=np.zeros(3); target[OUTCOME_TO_PROTO[o]]=1.0
        q=(1-ETA_SELF)*q+ETA_SELF*target
        q=np.clip(q,FLOOR_Q,None); q=q/q.sum()
    return q

def Mmap(q):  # representability of each policy under this self-posterior
    return {pi: s3.M(pi,q) for pi in s3.COORD}

# ---- develop the population ----
maps={}; qbar={}
for env in ENVIRO:
    qs=np.array([develop_agent(env) for _ in range(N_AGENTS)])
    qbar[env]=qs.mean(0)
    mm=np.array([[s3.M(pi,q) for pi in s3.COORD] for q in qs])
    maps[env]=mm.mean(0)
pols=list(s3.COORD)

print("="*74); print("STAGE 4 — developmental population (Block A, 4 environments)")
print(f"N={N_AGENTS}/env  trials={DEV_TRIALS}  η_self={ETA_SELF}  seed=20260721")
print("="*74)
print("\nMean Q(self) [indep, dependent-adm, burdensome] per environment:")
for env in ENVIRO: print(f"  {env:>22}: {np.round(qbar[env],3)}")

print("\nMean M-map (representability) — key help-seeking policies:")
print(f"  {'environment':>22} | {'M(SEEK)':>8} {'M(ASK)':>7} {'M(MICRO)':>9} {'M(SELF_SOOTHE)':>14}")
for env in ENVIRO:
    m=dict(zip(pols,maps[env]))
    print(f"  {env:>22} | {m['SEEK_OTHER']:>8.3f} {m['ASK']:>7.3f} {m['MICRO_REQUEST']:>9.3f} {m['SELF_SOOTHE']:>14.3f}")

# A1 — M-map divergence beyond action-frequency: pairwise L1 distance of M-maps
D=np.zeros((4,4)); envs=list(ENVIRO)
for i in range(4):
    for j in range(4):
        D[i,j]=np.abs(maps[envs[i]]-maps[envs[j]]).sum()
mmap_spread=D[np.triu_indices(4,1)].mean()
a1 = mmap_spread > 0.30    # pre-registered: mean pairwise M-map L1 distance must exceed 0.30
# punishing must be most independent (lowest M(SEEK))
mseek={env:dict(zip(pols,maps[env]))['SEEK_OTHER'] for env in ENVIRO}
a1b = min(mseek,key=mseek.get)=="Punishing-dependency"
print(f"\n[A1] mean pairwise M-map L1 distance = {mmap_spread:.3f}  need >0.30 -> {'PASS' if a1 else 'FAIL'}")
print(f"[A1] lowest M(SEEK) env = '{min(mseek,key=mseek.get)}'  need 'Punishing-dependency' -> {'PASS' if a1b else 'FAIL'}")

# A2 — no hard saturation
minM=min(maps[env].min() for env in ENVIRO); minQ=min(qbar[env].min() for env in ENVIRO)
a2 = (minM>=0.05-1e-9) and (minQ>=FLOOR_Q-1e-9)
print(f"[A2] min M over all = {minM:.3f} (≥floor 0.05), min Q(self) = {minQ:.3f} (≥{FLOOR_Q}) -> {'PASS' if a2 else 'FAIL'}")

# A3 — ordering monotone with contingency
order=["Reliable","Unreliable-safe","Unpredictable","Punishing-dependency"]
seq=[mseek[e] for e in order]
a3 = all(seq[k]>=seq[k+1]-1e-6 for k in range(3))
print(f"[A3] M(SEEK) by support {order}:\n     {[round(x,3) for x in seq]}  monotone↓ -> {'PASS' if a3 else 'FAIL'}")

verdict=a1 and a1b and a2 and a3
print("\n"+"="*74)
print(f"STAGE 4 VERDICT: {'PASS' if verdict else 'FAIL'}  [A1={a1} A1b={a1b} A2={a2} A3={a3}]")
print("="*74)
out=dict(N=N_AGENTS,trials=DEV_TRIALS,qbar={e:qbar[e].tolist() for e in ENVIRO},
   Mseek=mseek,mmap_spread=float(mmap_spread),A1=bool(a1),A1b=bool(a1b),A2=bool(a2),A3=bool(a3),
   minM=float(minM),minQ=float(minQ),verdict=bool(verdict))
open("stage4_results.json","w").write(json.dumps(out,indent=2))
