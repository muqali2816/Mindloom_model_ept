"""
MINDLOOM EPT-RC v0.4 — Stage 1: Horizon geometry sanity model (NO M, NO selfimplied)
Purpose: verify the SIGN fix in spec §8 in isolation, before representability is added.

Tests one thing: does H↑ raise P(SEEK_OTHER) when a real safe path exists (cross-over),
and NOT raise it (flat/negative) when the path is unsafe?

PRE-REGISTERED CONSTANTS (frozen by author before this run):
"""
import numpy as np

# ---- FROZEN, pre-registered before run ----
CONTACT_COST     = 0.15
W_RESIDUAL_NEED  = 0.6
W_SAFE_SAMPLING  = 0.4
HORIZON_RANGE    = [1, 2, 3, 4, 6]
SAFE_ALT_HIGH    = 0.9      # safe path exists
SAFE_ALT_LOW     = 0.1      # no real safe path (contrast condition)
SUCCESS_PROB     = 0.7
G06B_THRESHOLD   = 0.05
GAMMA            = 4.0      # policy softmax temperature (kept as in v0.3a family)
# -------------------------------------------

# Minimal policy set for the sanity check. We only need the competition between
# a self-directed regulation policy and an other-directed help-seeking policy.
POLICIES = ["SELF_SOOTHE", "SEEK_OTHER"]

def expected_free_energy(policy, H, safe_alt):
    """
    Spec §8 rewritten geometry:
      G_H = sum_tau [ Risk + Ambiguity - Epistemic + ActionCost ]
            + ResidualNeed_H  - SafeSamplingValue_H
    Lower G = more preferred (policy posterior ~ exp(-gamma*G)).

    Key sign properties we are testing:
      - ResidualNeed accumulates over H for policies that DON'T resolve the need.
        SELF_SOOTHE never resolves the need -> its residual-need grows with H.
        SEEK_OTHER resolves the need with prob = safe_alt * SUCCESS_PROB.
      - SafeSamplingValue accrues to SEEK_OTHER only, scaled by how safe the path is.
      - ActionCost (contact) applies to SEEK_OTHER each step, but must NOT dominate.
    """
    if policy == "SELF_SOOTHE":
        # regulates in the moment, never closes the need gap
        action_cost   = 0.0                      # no contact
        # need stays unmet every step -> accumulates linearly in H
        residual_need = W_RESIDUAL_NEED * 1.0 * H
        safe_sampling = 0.0                       # no new evidence gathered
        base = 0.10                               # small baseline discomfort
        return base + action_cost + residual_need - safe_sampling

    if policy == "SEEK_OTHER":
        p_success = safe_alt * SUCCESS_PROB
        # contact cost paid per step of the horizon
        action_cost   = CONTACT_COST * H
        # need is resolved with p_success; residual only on the failure mass,
        # and importantly the RESOLVED mass stops accumulating -> flattens with H
        residual_need = W_RESIDUAL_NEED * (1.0 - p_success) * H
        # safe sampling value accrues (pragmatic + epistemic), scaled by safety,
        # and grows with H because the successful path keeps paying off
        safe_sampling = W_SAFE_SAMPLING * p_success * H
        base = 0.10
        return base + action_cost + residual_need - safe_sampling

    raise ValueError(policy)

def policy_posterior(H, safe_alt):
    G = np.array([expected_free_energy(p, H, safe_alt) for p in POLICIES])
    logits = -GAMMA * G
    logits -= logits.max()
    p = np.exp(logits)
    p /= p.sum()
    return dict(zip(POLICIES, p))

def sweep(safe_alt, label):
    print(f"\n--- {label}  (safe_alt={safe_alt}) ---")
    print(f"{'H':>3} | {'P(SELF_SOOTHE)':>15} | {'P(SEEK_OTHER)':>14}")
    seeks = {}
    for H in HORIZON_RANGE:
        post = policy_posterior(H, safe_alt)
        seeks[H] = post["SEEK_OTHER"]
        print(f"{H:>3} | {post['SELF_SOOTHE']:>15.4f} | {post['SEEK_OTHER']:>14.4f}")
    delta = seeks[6] - seeks[1]
    print(f"  ΔP(SEEK_OTHER), H=1→6 : {delta:+.4f}")
    return delta

if __name__=="__main__":
    print("="*60)
    print("STAGE 1 — Horizon geometry sanity (no M)")
    print("Frozen constants:",
          dict(contact_cost=CONTACT_COST, w_residual_need=W_RESIDUAL_NEED,
               w_safe_sampling=W_SAFE_SAMPLING, safe_alt_high=SAFE_ALT_HIGH,
               success_prob=SUCCESS_PROB, gamma=GAMMA))
    print("="*60)

    d_safe   = sweep(SAFE_ALT_HIGH, "SAFE PATH EXISTS")
    d_unsafe = sweep(SAFE_ALT_LOW,  "NO SAFE PATH")

    print("\n" + "="*60)
    print("PRE-REGISTERED CHECKS")
    print("="*60)
    check_safe   = d_safe   >= G06B_THRESHOLD
    check_unsafe = d_unsafe <= 0.02          # unsafe must NOT open SEEK (allow tiny noise)
    print(f"[safe]   ΔSEEK = {d_safe:+.4f}  need ≥ {G06B_THRESHOLD}   -> {'PASS' if check_safe else 'FAIL'}")
    print(f"[unsafe] ΔSEEK = {d_unsafe:+.4f}  need ≤ 0.02          -> {'PASS' if check_unsafe else 'FAIL'}")
    print(f"\nSTAGE 1 (sign fix §8): {'PASS' if (check_safe and check_unsafe) else 'FAIL'}")
