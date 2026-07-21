"""
MINDLOOM EPT-RC v0.4.1 — property tests (audit P0-06).

Covers the invariants the full audit asked for:
  * normalization      — every q reaching M/D_JS is a probability distribution
  * floors             — Q(self) respects its strict simplex floor; M never collapses to ~0
  * no-world-truth     — the agent score uses no privileged environment label
  * enumeration-invar. — duplicate-coordinate policies are DOCUMENTED (multiplicity is known)
  * seed-isolation     — deterministic stages reproduce bit-for-bit under the frozen seed
  * schema             — each stage writes the result keys downstream code depends on

Run:  pytest -q   (from the package root)
These are guards on structural properties, NOT re-derivations of the frozen verdicts.
"""
import importlib.util, io, contextlib, os, subprocess, sys
import numpy as np

HERE=os.path.dirname(os.path.abspath(__file__))
SIM=os.path.join(HERE,"..","simulator")

def _load(name):
    # Stages import predecessors by bare filename and are meant to run from simulator/
    # (the orchestrator uses cwd=SIM). Honor that convention here.
    p=os.path.join(SIM,name)
    spec=importlib.util.spec_from_file_location(name.replace(".py",""),p)
    m=importlib.util.module_from_spec(spec)
    cwd=os.getcwd(); os.chdir(SIM)
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # import must be side-effect free (P0-02)
            spec.loader.exec_module(m)
    finally:
        os.chdir(cwd)
    return m

s3=_load("stage3_full.py")

# ---------- normalization ----------
def test_selfimplied_is_distribution():
    for c in s3.COORD.values():
        p=s3.selfimplied(c)
        assert abs(p.sum()-1.0)<1e-12 and (p>=0).all()

def test_djs_symmetric_and_bounded():
    rng=np.random.default_rng(0)
    for _ in range(200):
        p=rng.dirichlet(np.ones(3)); q=rng.dirichlet(np.ones(3))
        d=s3.d_js(p,q)
        assert 0.0-1e-12 <= d <= np.log(2)+1e-9
        assert abs(d-s3.d_js(q,p))<1e-12

# ---------- floors ----------
def test_M_never_collapses_to_zero():
    # M can dip below the PROTOTYPE floor 0.05 for extreme individuals (documented),
    # but must never hard-saturate to ~0 on the reachable simplex.
    rng=np.random.default_rng(1); mn=1.0
    for _ in range(5000):
        q=rng.dirichlet(np.ones(3)); q=np.clip(q,0.02,None); q/=q.sum()
        mn=min(mn, min(s3.M(pi,q) for pi in s3.COORD))
    assert mn>0.02, f"M collapsed to {mn}"

def test_stage4_individual_floor():
    s4=_load("stage4_developmental.py")
    assert s4.minQ_ind>=0.02-1e-12, f"Q floor violated: {s4.minQ_ind}"
    assert s4.minM_ind>0.02,        f"M hard-saturated: {s4.minM_ind}"

# ---------- no world-truth in the agent score ----------
def test_posterior_has_no_environment_argument():
    import inspect
    args=set(inspect.signature(s3.posterior).parameters)
    for forbidden in ("env","environment","true_state","world","label","rearing"):
        assert forbidden not in args, f"posterior sees privileged {forbidden}"

# ---------- enumeration invariance (documented multiplicity) ----------
def test_duplicate_coordinate_policies_are_known():
    # SELF_SOOTHE==BLOCK==(0,0) and ASK==SEEK_OTHER==(1,1): identical coords -> identical M.
    # v0.4.1 DOCUMENTS this multiplicity (a v0.5 redesign item); the test pins that the
    # duplicates are exactly the known pair-set, so an accidental NEW duplicate fails CI.
    from collections import defaultdict
    groups=defaultdict(list)
    for name,c in s3.COORD.items(): groups[tuple(c)].append(name)
    dup={frozenset(v) for v in groups.values() if len(v)>1}
    known={frozenset({"SELF_SOOTHE","BLOCK"}), frozenset({"ASK","SEEK_OTHER"})}
    assert dup==known, f"unexpected coordinate duplication: {dup} != {known}"

# ---------- seed isolation / determinism ----------
def test_deterministic_stage_reproduces():
    a=_load("stage3_full.py"); b=_load("stage3_full.py")
    qi=np.array([0.9,0.05,0.05])
    pa=a.posterior(6,0.9,qi,0.9,0.9,0.7)[0]["SEEK_OTHER"]
    pb=b.posterior(6,0.9,qi,0.9,0.9,0.7)[0]["SEEK_OTHER"]
    assert pa==pb

# ---------- schema: stages expose the symbols importers use ----------
def test_stage3_exports_machinery():
    for a in ("posterior","M","A_safe","G_split","COORD","GAMMA","SEEKING"):
        assert hasattr(s3,a), f"stage3 missing {a}"

def test_verify_passes_on_shipped_tree():
    # the frozen SHA manifest must match the shipped code (fail-closed orchestrator, P0-01)
    r=subprocess.run([sys.executable,"run_all.py","--verify"],
                     cwd=os.path.join(HERE,".."),capture_output=True,text=True)
    assert r.returncode==0, f"verify failed: {r.stdout[-400:]}"
