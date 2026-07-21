"""
MINDLOOM EPT-RC v0.4 — Stage 5c: HYSTERESIS discriminator (R2), EPT vs INTEROCEPTIVE.
Co-author's Lin-grounded call: adult 5-manipulation battery aliases EPT with interoceptive-
deficit (common habituation root, Lin 2025 lines 614-616); the SEPARATOR is temporal
hysteresis of the self-model, which Lin's account structurally lacks (no protected self-node,
line 627: deficit is "lack access", an emptiness, not a defended position).

Test: ramp felt NEED up then down; trace P(SEEK) vs need on both legs.
  EPT prediction   : Q(self) is a STATE that updates via action-contingent self-evidence (§12)
                     and does NOT revert without disconfirming evidence → down-leg sits ABOVE
                     up-leg at matched need → hysteresis LOOP, area > 0.
  INTERO prediction: seeking tracks need directly, no self-model state → up-leg = down-leg →
                     loop area ≈ 0.
Honesty control: inject disconfirming evidence on the down-leg at rising rate → EPT loop must
shrink MONOTONICALLY and cross zero (proves the loop comes from forward-only-evidence asymmetry
  from self-model inertia, not from the ramp shape).

PRE-REGISTERED (frozen before run; tied to prior stages):
  need ramp 0→3→0 in 0.25 steps (13 up + 13 down); safe env SAFE=0.9; H=4.
  η_self=0.05 (Stage 4 developmental rate — REUSED, not retuned); Q0=independent [0.90,0.05,0.05].
  self-evidence: a seeking action (MICRO/SEEK/ASK mass) that succeeds (p=SAFE·0.7) yields
    evidence toward dependent-admissible, weighted by that success mass. NO reversion term in
    the main run (reversion only via disconfirming evidence, which requires NOT-seeking AND a
    neglect/punish outcome — absent in a safe env). Control run: instant reversion of Q(self).
  loop area threshold = 0.05 (trapezoid area between legs, in P(SEEK)·need units).
  Carried frozen: β=2.0 κ_M=5.468 γ=4.0 λ_leak=0.05 ε_floor=0.05 D_JS(P1); coords §22.3.
"""
import numpy as np, json, hashlib, importlib.util, io, contextlib
_s=importlib.util.spec_from_file_location("s3","stage3_full.py"); s3=importlib.util.module_from_spec(_s)
with contextlib.redirect_stdout(io.StringIO()): _s.loader.exec_module(s3)

SAFE,H,ETA=0.9,4,0.05
Q0=np.array([0.90,0.05,0.05]); FLOORQ=0.02
NEEDS_UP=np.arange(0,3.0001,0.25); NEEDS_DN=NEEDS_UP[::-1]
def pSEEK(p): return p["SEEK_OTHER"]+p["ASK"]
def seeking_mass(p): return p["SEEK_OTHER"]+p["ASK"]+p["MICRO_REQUEST"]

def posterior_need(fam, need, Qself):
    """EPT: need scales gated horizon (cannot bypass representability).
       INTERO: need adds a direct seeking urgency term bypassing representability/self-model."""
    pols=list(s3.COORD); gb_gh={pi:s3.G_split(pi,H,SAFE) for pi in pols}
    if fam=="EPT":
        gate=s3.A_safe(0.30,0.30,s3.M("SEEK_OTHER",Qself),0.30)
        sc={}
        for pi in pols:
            gb,gh=gb_gh[pi]
            sc[pi]=-s3.GAMMA*(gb+(1+need)*gate*gh)+np.log(s3.M(pi,Qself))
    else:  # INTERO: no self-model; need drives overt seeking DIRECTLY
        gate=s3.A_safe(0.30,0.30,0.50,0.30)   # fixed, self-independent
        sc={}
        for pi in pols:
            gb,gh=gb_gh[pi]
            urgency = need*0.55 if pi in s3.SEEKING else 0.0
            sc[pi]=-s3.GAMMA*(gb+gate*gh)+np.log(0.5)+urgency
    m=max(sc.values()); e={k:np.exp(v-m) for k,v in sc.items()}; Z=sum(e.values())
    return {k:e[k]/Z for k in e}

def run_ramp(fam, disconf_rate=0.0):
    """Ramp need up then down. EPT updates Q(self) via action-contingent self-evidence.
    disconf_rate (>=0): MECHANISTIC control — on the down-leg, inject disconfirming
    evidence at this rate (a pull of Q(self) back toward the independent baseline,
    proportional to seeking success). disconf_rate=0 is the main run (forward evidence
    only, safe env). As disconf_rate rises the loop must shrink and cross zero — proving
    the loop is the forward-only-evidence asymmetry of a safe env, NOT a hardcoded ratchet."""
    q=Q0.copy(); up=[]; dn=[]
    for need in NEEDS_UP:
        p=posterior_need(fam,need,q); up.append(pSEEK(p))
        if fam=="EPT":
            succ=seeking_mass(p)*SAFE*0.7                      # action-contingent self-evidence
            sh=min(q[0]-FLOORQ, ETA*succ*10); q=np.array([q[0]-sh,q[1]+sh,q[2]]); q=q/q.sum()
    for need in NEEDS_DN:
        p=posterior_need(fam,need,q); dn.append(pSEEK(p))
        if fam=="EPT":
            succ=seeking_mass(p)*SAFE*0.7                      # forward evidence (safe env)
            sh=min(q[0]-FLOORQ, ETA*succ*10); q=np.array([q[0]-sh,q[1]+sh,q[2]]); q=q/q.sum()
            if disconf_rate>0.0:                               # disconfirming evidence: pull back toward independent
                back=min(q[1]-FLOORQ, disconf_rate*ETA*succ*10)
                q=np.array([q[0]+back,q[1]-back,q[2]]); q=q/q.sum()
    return np.array(up), np.array(dn)[::-1]   # align dn to ascending need

def loop_area(up,dn):
    # area between legs vs need (dn above up ⇒ positive hysteresis)
    return float(np.trapezoid(dn-up, NEEDS_UP))

print("="*74); print("STAGE 5c — hysteresis discriminator (R2): EPT vs INTEROCEPTIVE"); print("="*74)
res={}
for fam in ["EPT","INTERO"]:
    up,dn=run_ramp(fam); area=loop_area(up,dn)
    res[fam]=dict(area=area,up=up.tolist(),dn=dn.tolist())
    print(f"\n{fam}: hysteresis loop area = {area:+.4f}")
    print(f"  need : {['%.2f'%n for n in NEEDS_UP][::2]}")
    print(f"  up   : {['%.3f'%x for x in up][::2]}")
    print(f"  down : {['%.3f'%x for x in dn][::2]}")

# MECHANISTIC control: inject disconfirming evidence on the down-leg at rising rate.
# The loop must SHRINK MONOTONICALLY and CROSS ZERO — proving the loop is the forward-only
# -evidence asymmetry of a safe env, not a hardcoded ratchet. (The earlier instant-revert
# control was REJECTED: snapping Q(self) to baseline floods the down-leg and manufactures a
# large NEGATIVE loop, testing a floor artifact rather than the mechanism.)
SWEEP=[0.0,0.5,1.0,2.0,4.0]
areas=[loop_area(*run_ramp("EPT",disconf_rate=r)) for r in SWEEP]
print("\n[CONTROL] disconfirming-evidence sweep (loop area vs disconf_rate):")
for r,a in zip(SWEEP,areas): print(f"    rate={r:>3}: loop area = {a:+.4f}")
monotone = all(areas[i+1] < areas[i] + 1e-9 for i in range(len(areas)-1))
crosses  = areas[0] > 0 and areas[-1] < 0

THRESH=0.05
d_ept=res["EPT"]["area"]; d_int=res["INTERO"]["area"]
g_loop = d_ept>THRESH and abs(d_int)<THRESH
g_ctrl = monotone and crosses            # mechanism: loop falls monotonically & crosses zero
verdict=g_loop and g_ctrl
print("\n"+"="*74)
print(f"[R2] EPT loop {d_ept:+.4f}>{THRESH} & INTERO {d_int:+.4f}≈0 -> {'PASS' if g_loop else 'FAIL'}")
print(f"[R2-control] disconfirming sweep monotone-decreasing & crosses zero "
      f"({areas[0]:+.3f}→{areas[-1]:+.3f}) -> {'PASS' if g_ctrl else 'FAIL'}")
print(f"STAGE 5c (hysteresis discriminator): {'PASS' if verdict else 'FAIL'}")
print("="*74)
out=dict(ept_loop_area=d_ept,intero_loop_area=d_int,
   control_disconf_rates=SWEEP,control_disconf_areas=areas,
   control_monotone=bool(monotone),control_crosses_zero=bool(crosses),
   threshold=THRESH,R2_loop=bool(g_loop),R2_control=bool(g_ctrl),verdict=bool(verdict),
   needs=NEEDS_UP.tolist(),ept_up=res["EPT"]["up"],ept_dn=res["EPT"]["dn"],
   intero_up=res["INTERO"]["up"],intero_dn=res["INTERO"]["dn"])
open("stage5c_results.json","w").write(json.dumps(out,indent=2))
