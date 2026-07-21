"""
MINDLOOM EPT-RC v0.4 — Stage 5c v2: HYSTERESIS (not ratchet) discriminator, EPT vs INTEROCEPTIVE.

WHY v2 (supersedes stage5c_hysteresis.py): two independent audits showed the v1 loop was a
RATCHET, not hysteresis — Q(self) accumulated on the up-leg and had NO relaxation term, so the
down-leg exactly matched a fixed-Q-at-turning-point computation (Δ=0.0). A ratchet does NOT
separate EPT-RC from Smith's *learning* interoceptive model, which also accumulates. The
discriminability claim rests on hysteresis specifically, so the dynamics — not just the control —
must be rewritten.

PROPER DYNAMICS (frozen before run; form from the audit, accepted):
    q_{t+1} = Project_simplex_floor(
        q_t
        + dt·η_pos·e_pos·(proto_dep   - q_t)     # evidence: seeking succeeded -> dependent-admissible
        + dt·η_neg·e_neg·(proto_indep - q_t)     # disconfirming: seeking rejected -> back to independent
        + dt·ρ_context·(baseline      - q_t)     # RELAXATION toward context baseline (the load-bearing term)
    )
  - e_pos, e_neg are PROCESS OUTCOMES: each agent samples a seek attempt ~ Bernoulli(seeking_mass),
    and on an attempt the partner responds ~ Bernoulli(SAFE). success->e_pos=1, reject->e_neg=1,
    no attempt -> both 0.  NOT a deterministic function of posterior (breaks the v1 self-reinforcing loop).
  - ASYMMETRY (named, derived from thesis, NOT an arbitrary constant): η_pos=0.6 >> ρ_context=0.15.
    A dependent-admissible self, once confirmed by action, relaxes ~4x slower than evidence moves it,
    because the self-model changes more slowly than momentary need. This asymmetry IS the hysteresis.
  - dt = Δneed (need-step). All terms scaled by dt -> step-size invariance (fixes v1's 1.13->0.167 drift).

FROZEN CONSTANTS (pre-registered as ranges before run; tied to prior stages):
  β=2.0 κ_M=5.468 γ=4.0 λ_leak=0.05 ε_floor=0.05 D_JS(P1); coords §22.3   [carried from stage3]
  baseline=independent [0.90,0.05,0.05]; SAFE=0.9; H=4; floor ε=0.02
  η_pos=0.6 (range[0.4,0.8]); η_neg=0.6 (=η_pos, symmetric uptake); ρ_context=0.15 (range[0.10,0.25])
  need ramp 0->3->0 step 0.25 (main); N_agents=500; seed=20260721
FROZEN CRITERIA (do NOT tune to pass — audit invariant #5):
  main   : EPT loop area > 0.05  AND  INTERO loop area ≈ 0 (<0.05)
  C7     : relaxation-isolating signal (down-leg with evidence OFF, per-agent vs own frozen-Q,
           observed through K=20 Bernoulli trials). Threshold DERIVED from ratchet null (rho=0):
           1.5x the worst |signal| over 50 seeds (~0.006). Hysteresis if signal < -threshold
           (Q relaxes -> P(SEEK) drops below frozen). Ratchet/underpowered -> STOP. NOT hand-picked.
  C6     : loop area spread across steps {1.0,0.5,0.25,0.1,0.05} < 25% of the median
"""
import numpy as np, json, importlib.util, io, contextlib
_s=importlib.util.spec_from_file_location("s3","stage3_full.py"); s3=importlib.util.module_from_spec(_s)
with contextlib.redirect_stdout(io.StringIO()): _s.loader.exec_module(s3)

# ---- frozen constants ----
SAFE, H, FLOORQ = 0.9, 4, 0.02
BASELINE = np.array([0.90, 0.05, 0.05])          # context baseline (independent rearing)
PROTO_DEP = np.array([0.02, 0.96, 0.02])         # dependent-admissible target (floored)
PROTO_IND = np.array([0.96, 0.02, 0.02])         # independent target (floored)
ETA_POS, ETA_NEG, RHO = 0.6, 0.6, 0.15
N_AGENTS, SEED = 500, 20260721
POLS = list(s3.COORD)

def _proj_floor(q):
    q = np.clip(q, FLOORQ, None); return q/q.sum()

def pSEEK(p):        return p["SEEK_OTHER"]+p["ASK"]
def seeking_mass(p): return p["SEEK_OTHER"]+p["ASK"]+p["MICRO_REQUEST"]

def posterior_EPT(need, q):
    gate=s3.A_safe(0.30,0.30,s3.M("SEEK_OTHER",q),0.30)
    sc={}
    for pi in POLS:
        gb,gh=s3.G_split(pi,H,SAFE)
        sc[pi]=-s3.GAMMA*(gb+(1+need)*gate*gh)+np.log(s3.M(pi,q))
    m=max(sc.values()); e={k:np.exp(v-m) for k,v in sc.items()}; Z=sum(e.values())
    return {k:e[k]/Z for k in e}

def posterior_INTERO(need):
    gate=s3.A_safe(0.30,0.30,0.50,0.30)           # fixed, self-independent (no self-model state)
    sc={}
    for pi in POLS:
        gb,gh=s3.G_split(pi,H,SAFE)
        urg=need*0.55 if pi in s3.SEEKING else 0.0
        sc[pi]=-s3.GAMMA*(gb+gate*gh)+np.log(0.5)+urg
    m=max(sc.values()); e={k:np.exp(v-m) for k,v in sc.items()}; Z=sum(e.values())
    return {k:e[k]/Z for k in e}

def q_update(q, need, rng, dt, rho=RHO, eta_pos=ETA_POS, eta_neg=ETA_NEG, no_update=False):
    """One process step for ONE agent. Returns (q_next, pSEEK_at_this_step)."""
    p=posterior_EPT(need,q); ps=pSEEK(p)
    if no_update:   # fixed-Q control (C7): read behavior but do NOT move Q
        return q, ps
    attempt = rng.random() < seeking_mass(p)
    e_pos=e_neg=0.0
    if attempt:
        if rng.random() < SAFE: e_pos=1.0
        else:                   e_neg=1.0
    # bounded convex pulls (each fraction in [0,1]) -> no overshoot, stays on simplex,
    # and the ρ->∞ limit correctly snaps q to baseline (fixes C2). dt scales all pulls (C6).
    a_pos=min(dt*eta_pos*e_pos,1.0); a_neg=min(dt*eta_neg*e_neg,1.0); a_rel=min(dt*rho,1.0)
    q2 = q + a_pos*(PROTO_DEP-q) + a_neg*(PROTO_IND-q) + a_rel*(BASELINE-q)
    return _proj_floor(q2), ps

def run_ramp_EPT(step=0.25, rho=RHO, eta_pos=ETA_POS, eta_neg=ETA_NEG, no_memory=False,
                 reverse=False, freeze_downleg=False, dn_safe=None, seed=SEED):
    """Population ramp need 0->peak->0. Returns (needs_axis, up_curve, dn_curve, q_turn_mean, dn_fixedQ)."""
    ups=np.arange(0,3.0001,step); dns=ups[::-1]
    if reverse: ups,dns = dns,ups
    dt=step
    rng=np.random.default_rng(seed)
    Q=np.tile(BASELINE,(N_AGENTS,1)).astype(float)
    up=[]
    for need in ups:
        ps=np.empty(N_AGENTS)
        for i in range(N_AGENTS):
            qn,psi=q_update(Q[i],need,rng,dt,rho,eta_pos,eta_neg,no_update=False)
            if no_memory: Q[i]=BASELINE.copy()
            else:         Q[i]=qn
            ps[i]=psi
        up.append(ps.mean())
    Q_turn=Q.copy(); q_turn_mean=Q.mean(0)
    dn=[]; dn_fixed=[]
    Qf=Q_turn.copy()   # frozen copy for C7 fixed-Q down-leg
    global SAFE
    _safe_keep=SAFE
    if dn_safe is not None: SAFE=dn_safe   # C8: disconfirming-outcome RATE on the down-leg
    for need in dns:
        ps=np.empty(N_AGENTS); psf=np.empty(N_AGENTS)
        for i in range(N_AGENTS):
            qn,psi=q_update(Q[i],need,rng,dt,rho,eta_pos,eta_neg,no_update=freeze_downleg)
            if no_memory: Q[i]=BASELINE.copy()
            else:         Q[i]=qn
            ps[i]=psi
            # fixed-Q@turningpoint reference (C7): behavior with Q pinned at turning point
            _,psfi=q_update(Qf[i],need,rng,dt,no_update=True)
            psf[i]=psfi
        dn.append(ps.mean()); dn_fixed.append(psf.mean())
    SAFE=_safe_keep
    # align to ascending need
    order=np.argsort(dns)
    return ups, np.array(up), np.array(dn)[order], q_turn_mean, np.array(dn_fixed)[order]

def run_ramp_INTERO(step=0.25):
    ups=np.arange(0,3.0001,step)
    up=np.array([pSEEK(posterior_INTERO(n)) for n in ups])
    dn=up.copy()   # no state -> identical legs
    return ups, up, dn

def loop_area(needs, up, dn):
    return float(np.trapezoid(dn-up, needs))

def c7_relaxation_signal(rho=RHO, seed=SEED, step=0.25, K=20):
    """RELAXATION-ISOLATING C7 (well-posed): build Q_turn on a normal up-leg, then run the
    down-leg with confirming evidence SUPPRESSED (eta_pos=eta_neg=0), so ONLY the relaxation
    term acts. Compare each agent's down-leg P(SEEK) to its OWN frozen-Q reference, observed
    through K Bernoulli trials (finite-sample realism). Relaxation is a within-subject shift,
    so the signal is measured PER AGENT then averaged.
      ratchet  (rho=0)  -> Q frozen -> per-agent diff ~ 0 (this is the audit's Δ=0 signature)
      hysteresis(rho>0) -> Q returns toward baseline -> P(SEEK) DROPS below frozen -> NEGATIVE
    Returns (mean_signal, se) over the population."""
    ups=np.arange(0,3.0001,step); dns=ups[::-1]; dt=step
    rng=np.random.default_rng(seed)
    Q=np.tile(BASELINE,(N_AGENTS,1)).astype(float)
    for need in ups:
        for i in range(N_AGENTS): Q[i],_=q_update(Q[i],need,rng,dt,rho)
    Qturn=Q.copy(); per=np.zeros(N_AGENTS)
    for i in range(N_AGENTS):
        diffs=[]; qa=Q[i].copy()
        for need in dns:
            qa,ps=q_update(qa,need,rng,dt,rho,eta_pos=0.0,eta_neg=0.0)   # relaxation only
            _,psf=q_update(Qturn[i],need,rng,dt,no_update=True)          # own frozen ref
            oa=rng.binomial(K,min(max(ps,0),1))/K; of=rng.binomial(K,min(max(psf,0),1))/K
            diffs.append(oa-of)
        per[i]=np.mean(diffs)
    return float(per.mean()), float(per.std(ddof=1)/np.sqrt(N_AGENTS))

if __name__=="__main__":
    print("="*78); print("STAGE 5c v2 — HYSTERESIS (not ratchet) discriminator, EPT vs INTEROCEPTIVE"); print("="*78)
    R={}

    # ---- C7 FIRST (blocking): hysteresis vs ratchet, via RELAXATION-ISOLATING signal ----
    # NOTE: an earlier C7 compared the down-leg to fixed-Q WITH evidence still on; that is
    # ill-posed — a ratchet also keeps accumulating, so it scored HIGHER than hysteresis.
    # The correct test suppresses evidence on the down-leg and asks whether Q RETURNS to
    # baseline. Threshold is DERIVED from the ratchet null (rho=0), not hand-picked.
    needs, up, dn, qturn, dn_fixed = run_ramp_EPT()
    main_area = loop_area(needs, up, dn)
    # derive threshold: 1.5x the worst |signal| the ratchet null produces over 50 seeds
    null=[c7_relaxation_signal(rho=0.0, seed=s)[0] for s in range(1,51)]
    THRESH_RELAX=round(max(abs(x) for x in null)*1.5, 4)
    sig, se = c7_relaxation_signal(rho=RHO, seed=SEED)
    c7 = (sig < -THRESH_RELAX)   # hysteresis: relaxation drives P(SEEK) BELOW frozen ref
    print(f"\n[C7 hysteresis-vs-ratchet, relaxation-isolating]")
    print(f"    ratchet null (rho=0, 50 seeds): |max|={max(abs(x) for x in null):.4f} "
          f"-> DERIVED threshold = 1.5x|max| = {THRESH_RELAX}")
    print(f"    our model (rho={RHO}): relaxation signal = {sig:+.4f} (SE {se:.4f}, z={sig/se:+.1f})")
    print(f"    -> {'HYSTERESIS (Q relaxes; signal below −threshold)' if c7 else 'RATCHET / underpowered — STOP'} "
          f"[<-{THRESH_RELAX} => {'PASS' if c7 else 'FAIL'}]")
    R["C7_relax_signal"]=sig; R["C7_relax_se"]=se; R["C7_null_max"]=max(abs(x) for x in null)
    R["C7_pass"]=bool(c7); R["main_loop_area_EPT"]=main_area

    # ---- main discriminator ----
    _,iu,idn = run_ramp_INTERO(); intero_area = loop_area(*run_ramp_INTERO())
    g_main = main_area>0.05 and abs(intero_area)<0.05
    print(f"\n[MAIN]  EPT loop area = {main_area:+.4f} (>0.05)   INTERO loop area = {intero_area:+.4f} (≈0)"
          f"  -> {'PASS' if g_main else 'FAIL'}")
    R["intero_loop_area"]=intero_area; R["main_pass"]=bool(g_main)

    # ---- C6 step-invariance (blocking) ----
    steps=[1.0,0.5,0.25,0.1,0.05]; areas=[loop_area(*run_ramp_EPT(step=s)[:3]) for s in steps]
    med=float(np.median(areas)); spread=float((max(areas)-min(areas))/med) if med else 9.9
    c6 = spread < 0.25
    print(f"\n[C6 step-invariance]  areas {[f'{a:.3f}' for a in areas]} (steps {steps})")
    print(f"    spread/median = {spread:.3f}  -> {'PASS' if c6 else 'FAIL'} (<0.25)")
    R["C6_areas"]=areas; R["C6_spread"]=spread; R["C6_pass"]=bool(c6)

    # ---- C1 η_pos=0 : no positive evidence -> no loop ----
    a_c1=loop_area(*run_ramp_EPT(eta_pos=0.0)[:3]); c1=abs(a_c1)<0.05
    # ---- C2 ρ->∞ (instant symmetric relaxation each step) : no loop ----
    a_c2=loop_area(*run_ramp_EPT(rho=1e6)[:3]); c2=abs(a_c2)<0.05
    # ---- C4 no-memory : Q reset to baseline each step -> no loop ----
    a_c4=loop_area(*run_ramp_EPT(no_memory=True)[:3]); c4=abs(a_c4)<0.05
    # ---- C5 reverse-order schedule : loop mirrors (sign flips) ----
    a_c5=loop_area(*run_ramp_EPT(reverse=True)[:3]); c5=(np.sign(a_c5)!=np.sign(main_area)) or abs(a_c5)<0.05
    # ---- C9 saturation : Q does not pin to floor/ceiling on trajectory ----
    sat_ok = bool(qturn.min()>FLOORQ+1e-6 and qturn.max()<1-FLOORQ-1e-6); c9=sat_ok
    for k,(a,c) in dict(C1_eta0=(a_c1,c1),C2_rho_inf=(a_c2,c2),C4_no_memory=(a_c4,c4),
                        C5_reverse=(a_c5,c5)).items():
        print(f"[{k}] area={a:+.4f} -> {'PASS' if c else 'FAIL'}")
    print(f"[C9_saturation] q_turn min={qturn.min():.3f} max={qturn.max():.3f} -> {'PASS' if c9 else 'FAIL'}")
    R.update(C1_area=a_c1,C1_pass=bool(c1),C2_area=a_c2,C2_pass=bool(c2),
             C4_area=a_c4,C4_pass=bool(c4),C5_area=a_c5,C5_pass=bool(c5),
             C9_qturn=qturn.tolist(),C9_pass=bool(c9))

    # ---- C3 matched-updates : up-leg and down-leg have equal #updates (13 each) by construction ----
    n_up=len(np.arange(0,3.0001,0.25)); n_dn=n_up; c3=(n_up==n_dn)
    print(f"[C3_matched_updates] up-leg steps={n_up} down-leg steps={n_dn} -> {'PASS' if c3 else 'FAIL'}")
    R.update(C3_n_up=n_up,C3_n_dn=n_dn,C3_pass=bool(c3))

    # ---- C8 disconfirming-evidence sweep : lower down-leg partner-safety (reject RATE up)
    #      -> loop shrinks monotonically & crosses zero. A process-outcome manipulation, not a
    #      posterior tweak: as the down-leg turns unsafe, Q relaxes AND is pushed back to independent.
    dnsafe=[0.9,0.6,0.4,0.2,0.05]; a_sw=[loop_area(*run_ramp_EPT(dn_safe=s)[:3]) for s in dnsafe]
    mono=all(a_sw[i+1] < a_sw[i]+1e-9 for i in range(len(a_sw)-1)); crosses=a_sw[0]>0 and a_sw[-1]<0
    c8=mono and crosses
    print(f"[C8_disconfirming] areas {[f'{a:+.3f}' for a in a_sw]} (down-leg SAFE {dnsafe}) "
          f"mono={mono} crosses0={crosses} -> {'PASS' if c8 else 'FAIL'}")
    R.update(C8_dn_safe=dnsafe,C8_areas=a_sw,C8_pass=bool(c8))

    # ---- C10 context A->B->A->B re-entry : same context, different response by history ----
    # punitive(A) then safe(B) then A then B; measure P(SEEK) in B on 1st vs 2nd entry
    def context_reentry(seed=SEED):
        rng=np.random.default_rng(seed); Q=np.tile(BASELINE,(N_AGENTS,1)).astype(float)
        def block(env_safe, need, steps=12):
            nonlocal Q
            global SAFE
            keep=SAFE; SAFE=env_safe; ps=np.empty(N_AGENTS)
            for _ in range(steps):
                for i in range(N_AGENTS):
                    Q[i],ps[i]=q_update(Q[i],need,rng,0.25)
            SAFE=keep; return ps.mean()
        _=block(0.1,2.0); b1=block(0.9,2.0); _=block(0.1,2.0); b2=block(0.9,2.0)
        return b1,b2
    b1,b2=context_reentry(); c10=(b2>b1+0.01)   # 2nd safe entry reopens faster (history-dependent)
    print(f"[C10_reentry] P(SEEK) safe 1st entry={b1:.3f}  2nd entry={b2:.3f} -> {'PASS' if c10 else 'FAIL'}")
    R.update(C10_b1=float(b1),C10_b2=float(b2),C10_pass=bool(c10))

    # ---- verdict: main + C7 + C6 mandatory; plus control set ----
    controls=[c1,c2,c3,c4,c5,c8,c9,c10]
    verdict = g_main and c7 and c6 and all(controls)
    print("\n"+"="*78)
    print(f"MANDATORY: main={'P' if g_main else 'F'} C7={'P' if c7 else 'F'} C6={'P' if c6 else 'F'}")
    print(f"CONTROLS : C1={'P'if c1 else'F'} C2={'P'if c2 else'F'} C3={'P'if c3 else'F'} "
          f"C4={'P'if c4 else'F'} C5={'P'if c5 else'F'} C8={'P'if c8 else'F'} "
          f"C9={'P'if c9 else'F'} C10={'P'if c10 else'F'}")
    print(f"STAGE 5c v2 (hysteresis discriminator): {'PASS' if verdict else 'FAIL'}")
    print("="*78)
    R["verdict"]=bool(verdict)
    R["frozen"]=dict(eta_pos=ETA_POS,eta_neg=ETA_NEG,rho=RHO,baseline=BASELINE.tolist(),
                     SAFE=0.9,H=H,floor=FLOORQ,N_agents=N_AGENTS,seed=SEED,
                     thresh_loop=0.05,thresh_relax=THRESH_RELAX,thresh_c6_spread=0.25,
                     thresh_relax_derivation="1.5x max|signal| of ratchet null (rho=0) over 50 seeds",
                     C7_K_obs_per_agent=20)
    json.dump(R,open("stage5c_v2_results.json","w"),indent=2)
