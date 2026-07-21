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
 "horizon_sanity_v04.py": "de1f5269cea72ea9185f87f6f1f5bf446ec79a92a88ab34aa5001ab79ede9caf",
 "stage2_representability.py": "2f6cc5906b91e888000f2acc9b519941561562655f453b220a4f555e1a325aa0",
 "stage2b_gated.py": "a4fe53fe4d1350517a997bebacbb87483a0ade8ac94ff4ff87dedf9632671fee",
 "stage3_full.py": "6451f4666a62bd3e81310f38be68c39204d92e253ab6ad1f5ec43d45079e0e12",
 "stage4_developmental.py": "275e56596ddb5cd60cee747fea5ac8f5698cbb6daf6e83a68983222bb7b058c5",
 "stage5_families.py": "b5a3bc9f4dc455dc4576871d9a2763515a12aa03fd1548bb79442e65afcd0e0d",
 "stage5b_families.py": "9cfb761bc51b6912fd664cdea9dba60617d438ac92cae802860b0b79b8d167f4",
 "stage5c_hysteresis.py": "8318f554e210b55a4fb65839cedb1eaa97e018d584f9660b43472574c4730b3a",
 "stage5c_v2_hysteresis.py": "7ef15b08e24c051fa0937ecef2251ac05b1f39770cf41e6980cd8be4d9c92fa8",
 "stage6_battery.py": "4aada79db38d2201c9ae321ea45a7d3b2d743cbc0f48addb7fd3cc03d3e4647b",
 "stage6b_operator.py": "69401840e29faf5c1840b5342452e3039278614b6da71c1fd4780f7a6590fef8",
 "stage7_regression.py": "1c962832a96690740d52ad80bb3ab2661fbd9c7d8ae8fd7c2c1f4f9f2bf38521",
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

def run():
    summary=[]
    for label,fn,expect in STAGES:
        r=subprocess.run([sys.executable,fn],capture_output=True,text=True,cwd=SIM)
        lines=r.stdout.strip().splitlines() if r.stdout.strip() else []
        tail=lines[-4:]
        # prefer the stage's own "VERDICT" line (not a control-check or intermediate PASS/FAIL)
        verd=next((l for l in reversed(lines) if "VERDICT" in l.upper() or "STAGE" in l.upper() and ("PASS" in l or "FAIL" in l or "converges" in l)), (tail[-1] if tail else ""))
        print(f"[{label}]  expect={expect}")
        for l in tail: print("   "+l)
        summary.append(dict(stage=label,script=fn,expected=expect,exit=r.returncode,
                            verdict_line=verd.strip()))
        print()
    os.makedirs(os.path.join(HERE,"results"),exist_ok=True)
    json.dump(summary,open(os.path.join(HERE,"results","run_all_summary.json"),"w"),indent=2,ensure_ascii=False)
    print("wrote results/run_all_summary.json")

if __name__=="__main__":
    print("="*72); print("MINDLOOM EPT-RC v0.4 — staged crash-test reproduction"); print("="*72)
    if "--verify" in sys.argv:
        sys.exit(0 if verify() else 1)
    print("\n[1/2] verifying frozen code SHA-256 ..."); verify()
    print("\n[2/2] running stages ...\n"); run()
