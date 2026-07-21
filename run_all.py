#!/usr/bin/env python3
"""
MINDLOOM EPT-RC v0.4 — reproduce the full staged crash-test.
Runs every frozen stage in order, prints each verdict, and writes results/run_all_summary.json.

Usage:  python run_all.py            # run all stages
        python run_all.py --verify   # only verify frozen-code SHA-256 (no run)

Each stage is a self-contained, pre-registered script: constants are frozen in its header
BEFORE the run and derived from spec invariants, never tuned to pass. Stages that build on
earlier machinery import it by filename from THIS directory (run from simulator/).
"""
import subprocess, sys, json, hashlib, os, re
HERE=os.path.dirname(os.path.abspath(__file__))
SIM=os.path.join(HERE,"simulator")

STAGES=[
 ("1  horizon sign-fix (no M)",       "horizon_sanity_v04.py",   "PASS"),
 ("2  additive M (structural FAIL)",  "stage2_representability.py","FAIL"),
 ("2b gated form (A2)",               "stage2b_gated.py",        "PASS"),
 ("3  9-policy + staged opening",     "stage3_full.py",          "PASS"),
 ("4  developmental population",      "stage4_developmental.py", "PASS"),
 ("5b recovery families (boundary)",  "stage5b_families.py",     "FAIL"),
 ("5c hysteresis discriminator (v2)", "stage5c_v2_hysteresis.py","PASS"),
 ("6  family/OOD battery",            "stage6_battery.py",       "FAIL"),
 ("6b operator recovery",             "stage6b_operator.py",     "FAIL"),
 ("7  regression suite N14",          "stage7_regression.py",    "PASS"),
 ("port v0.3b structural gates",      "port_v03b_reimpl.py",     "STRUCT"),
]

# frozen SHA-256 of each stage (verify the shipped code is unmodified)
FROZEN_SHA={
 "horizon_sanity_v04.py": "27c2fadb2151f83ffb9dac4f77ac7f2b2047ee4fe957f6eeaf26576eae8915fe",
 "stage2_representability.py": "a48d13b6273b3b758ec2fd008cb423955517eccb3c10ba078ba513b15210a7e7",
 "stage2b_gated.py": "64a4076a39b95da95b59723d8e280df1db4ff3c0c495b2e08d62184a8cdcb669",
 "stage3_full.py": "510725f25e63e66300aed6291ce618c756c796c3c11bc76793484e2d0d4cde84",
 "stage4_developmental.py": "19de97aebc0c0f70f64eab3cde9662e6610b69bce0d88397f07261d7328369f8",
 "stage5_families.py": "b5a3bc9f4dc455dc4576871d9a2763515a12aa03fd1548bb79442e65afcd0e0d",
 "stage5b_families.py": "2f069c5b73afbf6e3b18e77146a77ed9f0a929efaf659ae0141332d78806f059",
 "stage5c_hysteresis.py": "8318f554e210b55a4fb65839cedb1eaa97e018d584f9660b43472574c4730b3a",
 "stage5c_v2_hysteresis.py": "7ef15b08e24c051fa0937ecef2251ac05b1f39770cf41e6980cd8be4d9c92fa8",
 "stage6_battery.py": "8e2d4ea6b2bf65854a16121d08356f461459326dfb9125b2c11d25fec81c6c31",
 "stage6b_operator.py": "dd415b8eaa709619aab17c59224c6dd5356cb88efcb95792602b876da465b751",
 "stage7_regression.py": "3273419639d979e5ca27382a9fbac812a7ab3f8e0c8083a4082c3e3e5a5d3af2",
 "port_v03b_reimpl.py": "e644b902acd997f3ff845bb8879963fc9efad4b794f7a4d852e5363312a09e42"
}

def verify():
    # Check EVERY file in the frozen manifest (not just the STAGES subset), fail-closed.
    ok=True
    for fn in sorted(FROZEN_SHA):
        p=os.path.join(SIM,fn)
        if not os.path.exists(p):
            ok=False; print(f"  MISSING  {fn}"); continue
        h=hashlib.sha256(open(p,"rb").read()).hexdigest()
        match = h==FROZEN_SHA[fn]
        ok &= match
        tag = "OK " if match else "MISMATCH"
        note = "" if fn in {s[1] for s in STAGES} else "  (superseded/retained — provenance)"
        print(f"  {tag} {fn}  {h[:16]}{note}")
    print("ALL FROZEN SHA VERIFIED" if ok else "!! SHA MISMATCH — code modified")
    return ok

def parse_verdict(stdout, expect):
    """Extract a stage's own terminal verdict. Returns 'PASS' | 'FAIL' | 'STRUCT' | 'UNKNOWN'.
    Looks only at the stage's summary line (STAGE.../VERDICT...), never intermediate control checks."""
    lines=stdout.strip().splitlines() if stdout.strip() else []
    if expect=="STRUCT":
        # Port script: the STRUCTURAL invariants (G00, G08) must each report 'converges'.
        # G14 is behavioral-pending — its 'DIVERGES' is expected and does NOT fail STRUCT.
        # Real check (not vacuous): require both structural invariants present AND converging,
        # and no structural-invariant line diverging. Otherwise -> UNKNOWN (fails the match).
        struct=[l for l in lines if any(g in l for g in ("G00","G08")) and "behavioral-pending" not in l.lower()]
        if not struct: return "UNKNOWN"
        if any("DIVERG" in l.upper() for l in struct): return "UNKNOWN"
        return "STRUCT" if all("converg" in l.lower() for l in struct) else "UNKNOWN"
    for l in reversed(lines):
        u=l.upper()
        if ("VERDICT" in u) or (u.strip().startswith("STAGE") and ("PASS" in u or "FAIL" in u)):
            # The verdict is the FIRST PASS/FAIL token after the 'VERDICT'/'STAGE' marker.
            # (Sub-gate tokens like "[N5=FAIL]" or trailing "2/3 subgates pass" come later.)
            pos_pass=u.find("PASS"); pos_fail=u.find("FAIL")
            if pos_pass<0 and pos_fail<0: continue
            if pos_fail<0: return "PASS"
            if pos_pass<0: return "FAIL"
            return "PASS" if pos_pass<pos_fail else "FAIL"
    return "UNKNOWN"

def run(allow_expected_fail=True):
    summary=[]; overall_ok=True
    os.makedirs(os.path.join(HERE,"results"),exist_ok=True)
    logdir=os.path.join(HERE,"results","logs"); os.makedirs(logdir,exist_ok=True)
    for label,fn,expect in STAGES:
        try:
            r=subprocess.run([sys.executable,fn],capture_output=True,text=True,cwd=SIM,timeout=1800)
        except subprocess.TimeoutExpired:
            print(f"[{label}]  expect={expect}  -> ERROR (timeout)"); overall_ok=False
            summary.append(dict(stage=label,script=fn,expected=expect,actual="ERROR",
                                match=False,exit=None,error="timeout")); print(); continue
        # persist logs
        base=fn.replace(".py","")
        open(os.path.join(logdir,base+".out"),"w").write(r.stdout)
        open(os.path.join(logdir,base+".err"),"w").write(r.stderr)
        if r.returncode!=0:
            actual="ERROR"; match=False; overall_ok=False
        else:
            actual=parse_verdict(r.stdout,expect)
            match=(actual==expect)
            if not match: overall_ok=False
        status_tag={"ERROR":"‼ EXECUTION ERROR"}.get(actual,
                    "✓ as expected" if match else "✗ UNEXPECTED verdict")
        print(f"[{label}]  expect={expect}  actual={actual}  {status_tag}")
        for l in (r.stdout.strip().splitlines()[-3:] if r.stdout.strip() else []): print("   "+l)
        if r.stderr.strip(): print("   [stderr]", r.stderr.strip().splitlines()[-1])
        summary.append(dict(stage=label,script=fn,expected=expect,actual=actual,
                            match=match,exit=r.returncode,
                            error=(r.stderr.strip().splitlines()[-1] if r.returncode!=0 and r.stderr.strip() else None)))
        print()
    manifest=dict(overall="PASS" if overall_ok else "FAIL",
                  note=("All stages produced their pre-registered expected verdict. "
                        "Expected scientific FAILs (Stage 2, 5b, 6, 6b) are model boundaries, "
                        "not execution failures — see README and docs/KNOWN_BOUNDARIES.md."),
                  stages=summary)
    json.dump(manifest,open(os.path.join(HERE,"results","run_all_summary.json"),"w"),indent=2,ensure_ascii=False)
    print("="*72)
    print(f"OVERALL: {'PASS — every stage matched its pre-registered expected verdict' if overall_ok else 'FAIL — a stage diverged from its expected verdict or errored'}")
    print("wrote results/run_all_summary.json  (+ per-stage logs in results/logs/)")
    return overall_ok

if __name__=="__main__":
    print("="*72); print("MINDLOOM EPT-RC v0.4.1 — staged crash-test reproduction"); print("="*72)
    if "--verify" in sys.argv:
        sys.exit(0 if verify() else 2)
    print("\n[1/2] verifying frozen code SHA-256 ...")
    if not verify():
        print("\n!! ABORTING: frozen-code SHA mismatch. Shipped code was modified.", file=sys.stderr)
        sys.exit(2)                       # fail-closed: do NOT run stages on a modified tree
    print("\n[2/2] running stages ...\n")
    ok=run()
    sys.exit(0 if ok else 1)              # non-zero when any stage diverges from expected/errors
