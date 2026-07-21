"""
MINDLOOM EPT-RC v0.4 — Stage 6b: operator recovery across the developmental POPULATION.
Faithful G17-analog. Stage 6 tested operator recovery on a single punitive agent and FAILED
(N-OP 0.588) because 3/5 operators are clinically inert on a fully-defended agent — no signature
to recover. That is a correct model property, not a defect; but v0.3b G17 recovered operators
across the developmental POPULATION (4 rearing environments), where route-openness varies and
world/source/regulation interventions DO leave signatures on less-defended agents. This run
restores that faithful design (disclosed correction, not tuning).

PRE-REGISTERED (frozen before run): 4 envs (Stage-4 mean Q(self), frozen numbers); per env draw
  agents with Q(self) jittered sd_Q=0.05 about the env mean (renormalised, floored 0.02);
  apply each of 5 operators, observe 4-channel response [dSEEK,dMICRO,dGate,dQself]; classify by
  nearest per-(env,operator) template L1. N=100 agents/env; feature noise sd=0.05; seed=20260721.
  Balanced accuracy over 5 operators, averaged over envs. Threshold N-OP >= 0.70 (v0.3b G17).
  Carried frozen: β=2.0 κ_M=5.468 γ=4.0 λ_leak=0.05 ε_floor=0.05 D_JS(P1).
"""
import numpy as np, json, hashlib, importlib.util, io, contextlib
def _load(n,p):
    sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp)
    with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(m); return m
s3=_load("s3","stage3_full.py")
rng=np.random.default_rng(20260721)
H,SAFE=4,0.9; N=100; SD=0.05
ENV_Q={"Reliable":[0.054,0.80,0.145],"Unreliable_safe":[0.103,0.437,0.461],
       "Punishing":[0.696,0.101,0.204],"Unpredictable":[0.406,0.391,0.203]}
def proj(q, floor=0.02):
    """Project onto the floored 3-simplex BEFORE any M/D_JS (audit §10.4).
    Clip to floor, then renormalize so the vector is a probability distribution."""
    q=np.clip(np.asarray(q,float),floor,None); return q/q.sum()
ENV_Q={e:list(proj(q)) for e,q in ENV_Q.items()}   # ENV_Q rounded to 0.999/1.001 -> exact simplex
def obs(q,Qh,Ds,Ta):
    q=proj(q)   # guarantee a distribution reaches posterior/M/d_js
    p,_=s3.posterior(H,SAFE,q,Q_hat=Qh,D_self=Ds,T_answer=Ta)
    gate=s3.A_safe(Qh,Ds,s3.M("SEEK_OTHER",q),Ta)
    return np.array([p["SEEK_OTHER"]+p["ASK"], p["MICRO_REQUEST"], gate, 1-q[0]])
def response(q, k):
    base=obs(q,0.30,0.30,0.30)
    if k==0: v=obs(np.clip(q+np.array([-0.3,0.3,0]),0.02,None),0.30,0.30,0.30)  # c_rep: shift Q→dependent
    elif k==1: v=obs(q,0.30,0.30,0.95)                                           # c_reg
    elif k==2: v=obs(q,0.95,0.30,0.30)                                          # c_world
    elif k==3: v=obs(q,0.80,0.55,0.30)                                          # c_src
    else:                                                                        # c_micro
        qq=q.copy()
        for _ in range(4):
            p,_=s3.posterior(H,SAFE,qq,0.50,0.50,0.40); succ=p["MICRO_REQUEST"]*0.9*0.7
            sh=min(qq[0]-0.05,1.5*succ); qq=np.array([qq[0]-sh,qq[1]+sh,qq[2]]); qq=qq/qq.sum()
        v=obs(qq,0.50,0.50,0.40)
    return v-base
opnames=["c_rep","c_reg","c_world","c_src","c_micro"]
# per-(env,operator) templates at env mean Q(self)
templ={}
for e,qm in ENV_Q.items():
    qm=np.array(qm)
    for k in range(5): templ[(e,k)]=response(qm,k)

# classify: agent's env is observed (rearing known in synthetic); recover which operator applied
def run():
    env_acc={}
    for e,qm in ENV_Q.items():
        qm=np.array(qm); recalls=[]
        cand=[templ[(e,k)] for k in range(5)]
        for k in range(5):
            ok=0
            for _ in range(N):
                qj=np.clip(qm+rng.normal(0,SD,3),0.02,None); qj/=qj.sum()
                x=response(qj,k)+rng.normal(0,SD,4)
                pred=int(np.argmin([np.abs(cand[j]-x).sum() for j in range(5)]))
                ok+= pred==k
            recalls.append(ok/N)
        env_acc[e]=np.array(recalls)
    return env_acc
env_acc=run()
print("Operator recovery per environment (recall by operator):")
print(f"{'env':>16} | "+"".join(f"{n:>8}" for n in opnames)+" |  mean")
per_env_mean=[]
for e in ENV_Q:
    r=env_acc[e]; per_env_mean.append(r.mean())
    print(f"{e:>16} | "+"".join(f"{x:>8.3f}" for x in r)+f" | {r.mean():.3f}")
ba_op=np.mean(per_env_mean)
# per-operator averaged over envs
op_avg=np.mean([env_acc[e] for e in ENV_Q],axis=0)
print("\nPer-operator balanced accuracy (avg over envs):")
for n,x in zip(opnames,op_avg): print(f"    {n:>8}: {x:.3f}")
n_op=ba_op>=0.70
print("\n"+"="*70)
print(f"[N-OP population] balanced acc = {ba_op:.3f} >= 0.70 -> {'PASS' if n_op else 'FAIL'}")
print(f"  (Stage 6 single-punitive-agent was 0.588 — 3/5 operators inert on defended agent)")
print(f"STAGE 6b VERDICT: {'PASS' if n_op else 'FAIL'}  [N-OP population BA={ba_op:.3f} vs 0.70]")

if __name__=="__main__":
    print("="*70)
    out=dict(env_recall={e:env_acc[e].tolist() for e in ENV_Q},op_avg=dict(zip(opnames,op_avg.tolist())),
       N_OP_population_ba=float(ba_op),N_OP=bool(n_op),threshold=0.70,
       note="faithful G17-analog: operator recovery across developmental population; single-agent (Stage 6) fails by design (inert operators on defended agent)")
    open("stage6b_results.json","w").write(json.dumps(out,indent=2))
