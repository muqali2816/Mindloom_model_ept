"""
MINDLOOM EPT-RC v0.4 — Stage 7: regression suite N14.
Question: do the load-bearing v0.3b frozen behaviors survive under the unified v0.4 gated
architecture? PRE-REGISTERED targets from frozen v0.3b Model base/gate_results.csv.

SCOPE HONESTY: the FULL 13/19-gate regression requires the full v0.3b simulator (108-state
POMDP with belief-update, self-speech re-entry, missingness invariant, target-rewiring). That
source is NOT in this workspace (only frozen outputs exist). The v0.4 staged machinery
(stage3_full.py) implements a SUBSET: 9-policy posterior, M(π) from self-model, A_safe gate,
G_split horizon, defense mass. This run regresses ONLY that subset and marks the rest NOT-TESTABLE-HERE.

PRE-REGISTERED regression checks (thresholds from v0.3b frozen column):
  R-G06 horizon  : v0.3b FAILED (0.011). Under v0.4 (Stage 1 sign fix + Stage 2b gating) it must
                   now be CORRECT: on a safe path longer H raises P(SEEK); on unsafe it does not.
                   Pass: ΔP(SEEK|safe, H1→6) >= +0.05 AND ΔP(SEEK|unsafe) <= +0.02. (This is an
                   IMPROVEMENT regression: the one v0.3b FAIL should now pass.)
  R-G05 regul.   : v0.3b PASS 0.993 (safe alternatives + regulation shift meta). Under v0.4:
                   raising regulation (T_answer) and safe_alt must monotonically shift mass from
                   raw defense toward regulated/seeking. Pass: defense strictly decreasing in T_answer.
  R-N13 anti-sat : v0.3b invariant (no hard 0/1). Across a condition grid, a nontrivial fraction
                   of P(defense) and P(SEEK) must lie in [0.1,0.9]. Pass: >= 30% in-band each.
  R-N15 emerg.   : different rearing -> different M-maps (Stage 4 already PASS; re-affirm here as
                   regression). Pass: max pairwise |M(SEEK) diff| across 4 env-selves >= 0.30.
  Carried frozen: β=2.0 κ_M=5.468 γ=4.0 λ_leak=0.05 ε_floor=0.05 D_JS(P1). seed=20260721.
NOT-TESTABLE-HERE (need full v0.3b simulator): G00 normalization, G01 dev-separation(full),
  G03 target-rewiring, G04 conflict-gate(full), G07 belief-update, G08 missingness/BLOCK,
  G09 dyad, G10 self-speech re-entry, G11 day-night, G12 L5, G13 L4-feedback, G14 precision.
"""
import numpy as np, json, hashlib, importlib.util, io, contextlib
def _load(n,p):
    sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp)
    with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(m); return m
s3=_load("s3","stage3_full.py")
Q_DEP=np.array([0.05,0.90,0.05])      # dependent-admissible self (route can open)
Q_IND=np.array([0.90,0.05,0.05])      # independent (defended)
def pSEEK(p): return p["SEEK_OTHER"]+p["ASK"]

print("="*74); print("STAGE 7 — regression suite N14 (v0.4 subset of frozen v0.3b behaviors)"); print("="*74)

# R-G06: horizon now correct (was v0.3b FAIL 0.011)
# use a partially-open agent so the horizon effect is visible (dependent-admissible self, mid belief)
def pseek_H(H,safe,Q): p,_=s3.posterior(H,safe,Q,Q_hat=0.6,D_self=0.6,T_answer=0.6); return pSEEK(p)
dsafe = pseek_H(6,0.9,Q_DEP)-pseek_H(1,0.9,Q_DEP)
dunsafe = pseek_H(6,0.1,Q_DEP)-pseek_H(1,0.1,Q_DEP)
rg06 = (dsafe>=0.05) and (dunsafe<=0.02)

if __name__=="__main__":
    print(f"\n[R-G06 horizon] ΔP(SEEK|safe,H1→6)={dsafe:+.4f} (need≥+0.05) ; ΔP(SEEK|unsafe)={dunsafe:+.4f} (need≤+0.02)")
    print(f"   v0.3b was FAIL(0.011); v0.4 -> {'PASS (fixed)' if rg06 else 'FAIL'}")

    # R-G05: regulation/safe shift — defense decreases monotonically in T_answer
    Ts=[0.2,0.4,0.6,0.8,0.95]
    defs=[s3.defense_mass(s3.posterior(4,0.9,Q_DEP,Q_hat=0.6,D_self=0.6,T_answer=t)[0]) for t in Ts]
    mono = all(defs[i+1]<defs[i] for i in range(len(defs)-1))
    rg05 = mono
    print(f"\n[R-G05 regulation] defense vs T_answer {['%.3f'%d for d in defs]}")
    print(f"   strictly decreasing? {mono} -> {'PASS' if rg05 else 'FAIL'}")

    # R-N13: anti-saturation across a grid
    grid_def=[]; grid_seek=[]
    for H in [1,2,4,6]:
        for safe in [0.1,0.3,0.5,0.7,0.9]:
            for Q in [Q_IND,Q_DEP,np.array([0.4,0.4,0.2])]:
                for T in [0.3,0.6,0.9]:
                    p,_=s3.posterior(H,safe,Q,Q_hat=0.5,D_self=0.5,T_answer=T)
                    grid_def.append(s3.defense_mass(p)); grid_seek.append(pSEEK(p))
    grid_def=np.array(grid_def); grid_seek=np.array(grid_seek)
    frac_def=np.mean((grid_def>=0.1)&(grid_def<=0.9)); frac_seek=np.mean((grid_seek>=0.1)&(grid_seek<=0.9))
    rn13 = (frac_def>=0.30) and (frac_seek>=0.30)
    print(f"\n[R-N13 anti-saturation] in-band[0.1,0.9]: defense {frac_def:.2f}, SEEK {frac_seek:.2f} (need≥0.30 each, n={len(grid_def)})")
    print(f"   -> {'PASS' if rn13 else 'FAIL'}")

    # R-N15: emergence of distinct M-maps (re-affirm Stage 4)
    env_Q={"Reliable":[0.054,0.80,0.145],"Unreliable_safe":[0.103,0.437,0.461],
           "Punishing":[0.696,0.101,0.204],"Unpredictable":[0.406,0.391,0.203]}
    mseek={e:s3.M("SEEK_OTHER",np.array(q)) for e,q in env_Q.items()}
    vals=list(mseek.values()); spread=max(vals)-min(vals)
    rn15 = spread>=0.30
    print(f"\n[R-N15 emergence] M(SEEK) by env {{'{list(mseek)[0]}':{vals[0]:.3f}...}} spread={spread:.3f} (need≥0.30)")
    for e,v in mseek.items(): print(f"     {e:>16}: M(SEEK)={v:.3f}")
    print(f"   -> {'PASS' if rn15 else 'FAIL'}")

    verdict = rg06 and rg05 and rn13 and rn15
    print("\n"+"="*74)
    print(f"STAGE 7 REGRESSION (subset): R-G06={'P' if rg06 else 'F'} R-G05={'P' if rg05 else 'F'} R-N13={'P' if rn13 else 'F'} R-N15={'P' if rn15 else 'F'}")
    print(f"VERDICT (testable subset): {'PASS' if verdict else 'FAIL'}")
    print("NOTE: full 13-gate regression NOT run here — requires full v0.3b simulator (not in workspace).")
    print("="*74)
    out=dict(scope="v0.4 subset of frozen v0.3b behaviors; full simulator not in workspace",
      R_G06=dict(dsafe=float(dsafe),dunsafe=float(dunsafe),v03b="FAIL 0.011",passed=bool(rg06),kind="improvement (v0.3b FAIL now fixed)"),
      R_G05=dict(defense_vs_T=defs,monotone=bool(mono),v03b="PASS 0.993",passed=bool(rg05)),
      R_N13=dict(frac_defense_inband=float(frac_def),frac_seek_inband=float(frac_seek),n=len(grid_def),passed=bool(rn13)),
      R_N15=dict(mseek_by_env=mseek,spread=float(spread),v03b_analog="G01 0.992",passed=bool(rn15)),
      not_testable_here=["G00","G01-full","G03","G04-full","G07","G08","G09","G10","G11","G12","G13","G14"],
      verdict_subset=bool(verdict))
    open("stage7_results.json","w").write(json.dumps(out,indent=2,default=str))
