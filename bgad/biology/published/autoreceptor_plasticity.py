"""Autoreceptor desensitization ODE — the 10th equation for the serotonin model.

This extends the Best et al. 2010 model with a slow variable representing
the sensitivity of 5-HT1B/1D autoreceptors. Under chronic elevated e5ht
(e.g., SSRI treatment), autoreceptors DESENSITIZE over 2-4 weeks, which:

1. Gradually allows more serotonin release despite autoreceptor presence
2. Explains the 2-6 week SSRI onset delay (clinical ground truth)
3. Creates a withdrawal vulnerability when SSRI is removed
4. May produce BISTABILITY — the key to depression as a trapped attractor

Published basis:
- Kreiss & Lucki 1995 (JPET): 5-HT1A autoreceptor desensitization
  after chronic SSRI, time constant ~14-21 days
- Blier & de Montigny 1994 (Trends Pharmacol Sci): autoreceptor
  desensitization as mechanism for delayed SSRI onset
- Le Poul et al. 2000 (Neuropsychopharmacology): 5-HT1B autoreceptor
  downregulation after chronic paroxetine

The ODE:
  d(alpha)/dt = -k_desat * max(0, e5ht - e5ht_ss) * alpha + k_resat * (1 - alpha)

  alpha = autoreceptor sensitivity (1.0 = fully sensitive, 0.15 = min desensitized)
  k_desat = 0.5 /(hr·μM) — desensitization rate (τ ≈ 3 weeks under SSRI)
  k_resat = 0.0015 /hr — resensitization rate (τ ≈ 4 weeks)
  e5ht = current extracellular serotonin
  e5ht_ss = solver-converged 9-ODE steady state (1.344 nM = 0.001344 μM)

When alpha is high (1.0): autoreceptors fully suppress synthesis/release (normal)
When alpha is low (0.2): autoreceptors barely function (after chronic SSRI)
  → serotonin output increases gradually → therapeutic effect emerges

This is OUR contribution — extending the published model with a published mechanism.
"""

import numpy as np
from scipy.integrate import solve_ivp

from bgad.biology.published.serotonin_best2010 import (
    Params as SeroParams,
    serotonin_ode as sero_ode_9,
    STEADY_STATE as SERO_SS,
    e5ht_to_normalized,
    V_TPH,
    release,
)


class AutoreceptorParams:
    """Parameters for autoreceptor plasticity."""
    # Desensitization rate: ~3 weeks to full desensitization under chronic SSRI
    # Calibration: at e5ht=4.67nM (0.004671μM), driving term = 0.003903μM
    # For τ ≈ 21 days: k_desat * 0.003903 ≈ 1/(21*24) → k_desat ≈ 0.5
    k_desat = 0.5  # /(hr·μM) — scaled for micromolar concentrations

    # Resensitization rate: ~4 weeks to recover after SSRI removal
    k_resat = 0.0015  # /hr — slow recovery (~4 weeks τ)

    # Reference e5ht (solver-converged 9-ODE steady state without drug)
    # Previously 0.000768 μM (published value at different firing rate).
    # Updated to actual equilibrium to prevent spurious desensitization drift.
    e5ht_ss = 0.001344  # μM (1.344 nM) — true 9-ODE equilibrium

    # Minimum alpha (autoreceptors never fully shut off)
    alpha_min = 0.15


def autoreceptor_ode(alpha: float, e5ht: float, p: AutoreceptorParams = AutoreceptorParams()) -> float:
    """The 10th ODE: autoreceptor sensitivity dynamics.

    d(alpha)/dt = -k_desat * max(0, e5ht - e5ht_ss) * alpha + k_resat * (1 - alpha)

    Desensitization: when e5ht is ABOVE steady state (SSRI), alpha decreases
    Resensitization: alpha pulls back toward 1.0 when e5ht normalizes
    """
    desat = p.k_desat * max(0, e5ht - p.e5ht_ss) * alpha
    resat = p.k_resat * (1.0 - alpha)
    dalpha = -desat + resat
    return dalpha


def serotonin_10ode(t: float, y: np.ndarray, sero_params: SeroParams = SeroParams(),
                     auto_params: AutoreceptorParams = AutoreceptorParams()) -> np.ndarray:
    """Extended 10-ODE serotonin model with autoreceptor plasticity.

    y[0:9] = original Best et al. state variables
    y[9] = alpha (autoreceptor sensitivity)

    The autoreceptor sensitivity modulates the autoreceptor function:
    Original: autoreceptor(e5ht) = 1.5 - e5ht²/(e5ht_ss² + e5ht²)
    Extended: autoreceptor(e5ht, alpha) = 1.5 - alpha * e5ht²/(e5ht_ss² + e5ht²)

    When alpha=1.0: identical to original model
    When alpha→0: autoreceptor feedback is abolished → more synthesis/release
    """
    sero_state = y[:9]
    alpha = max(auto_params.alpha_min, min(1.0, y[9]))
    e5ht = max(0, sero_state[6])

    # Modify serotonin params: scale autoreceptor effect by alpha
    # We do this by modifying the e5ht_ss reference point
    # When alpha=1.0: normal autoreceptor → normal suppression
    # When alpha=0.2: weak autoreceptor → much less suppression → more serotonin output
    modified_params = SeroParams()
    modified_params.__dict__.update(sero_params.__dict__)

    # Autoreceptor desensitization → increased firing rate
    # Biological mechanism: 5-HT1A autoreceptor desensitization on raphe
    # soma removes tonic inhibition → neurons fire more → more release
    # alpha=1.0: fire_rate=1.0 (normal, autoreceptors active)
    # alpha=0.3: fire_rate=1.7 (70% increase, autoreceptors desensitized)
    modified_params.fire_rate = 1.0 + 0.7 * (1.0 - alpha) / (1.0 - auto_params.alpha_min)

    # Also scale terminal autoreceptor (5-HT1B) effect on TPH
    # Desensitized autoreceptors → less TPH suppression → more synthesis
    modified_params.e5ht_ss = sero_params.e5ht_ss / max(alpha, auto_params.alpha_min)

    # Run original 9-ODE
    dy9 = sero_ode_9(t, sero_state, modified_params)

    # 10th ODE: autoreceptor plasticity
    dalpha = autoreceptor_ode(alpha, e5ht, auto_params)

    return np.concatenate([dy9, [dalpha]])


# Initial state: original 9 + alpha=1.0 (fully sensitive)
SERO_10_SS = np.concatenate([SERO_SS, [1.0]])


if __name__ == "__main__":
    import time as timer

    print("=" * 60)
    print("10-ODE Serotonin Model with Autoreceptor Plasticity")
    print("=" * 60)

    # EXPERIMENT 1: SSRI onset delay
    print("\nEXPERIMENT 1: SSRI onset (80% SERT blockade)")
    print("Clinical ground truth: 2-6 weeks to full effect\n")

    ssri_params = SeroParams()
    ssri_params.fluoxetine = 0.2  # 80% SERT blockade

    def ode_ssri(t, y):
        return serotonin_10ode(t, y, sero_params=ssri_params)

    sol = solve_ivp(ode_ssri, [0, 1000], SERO_10_SS,  # 1000 hours ≈ 42 days
                    method='Radau', rtol=1e-8, max_step=1.0)

    if sol.success:
        hours = sol.t
        e5ht = sol.y[6]
        alpha = sol.y[9]
        e5ht_norm = np.array([e5ht_to_normalized(v) for v in e5ht])

        # Find when e5ht reaches 90% of final value
        final_e5ht = e5ht[-1]
        baseline_e5ht = e5ht[0]
        target_90 = baseline_e5ht + 0.9 * (final_e5ht - baseline_e5ht)
        idx_90 = np.where(e5ht >= target_90)[0]
        time_to_90 = hours[idx_90[0]] / 24 if len(idx_90) > 0 else float('inf')

        print(f"  {'Day':>6} {'e5ht(nM)':>10} {'norm':>8} {'alpha':>8}")
        print("  " + "─" * 36)
        for target_day in [0, 1, 3, 7, 14, 21, 28, 35, 42]:
            target_hr = target_day * 24
            idx = np.argmin(np.abs(hours - target_hr))
            print(f"  {target_day:>6} {e5ht[idx]*1000:>10.3f} {e5ht_norm[idx]:>8.3f} {alpha[idx]:>8.3f}")

        print(f"\n  Time to 90% effect: {time_to_90:.1f} days")
        print(f"  Final alpha: {alpha[-1]:.3f} (1.0 = sensitive, 0.15 = desensitized)")
        if 14 <= time_to_90 <= 42:
            print(f"  ✓ MATCHES clinical 2-6 week onset delay!")
        else:
            print(f"  Time outside 14-42 day range — needs parameter tuning")

    # EXPERIMENT 2: SSRI withdrawal
    print(f"\n{'='*60}")
    print("EXPERIMENT 2: SSRI withdrawal after 60 days")
    print("Clinical: symptoms at 1-7 days, peak 3-5 days\n")

    # Phase 1: 60 days on SSRI
    sol1 = solve_ivp(ode_ssri, [0, 60*24], SERO_10_SS,
                     method='Radau', rtol=1e-8, max_step=1.0)

    if sol1.success:
        state_after_ssri = sol1.y[:, -1]
        print(f"  After 60 days SSRI: e5ht={sol1.y[6,-1]*1000:.3f} nM, alpha={sol1.y[9,-1]:.3f}")

        # Phase 2: abrupt withdrawal (60 more days)
        def ode_no_drug(t, y):
            return serotonin_10ode(t, y)  # Default params = no drug

        sol2 = solve_ivp(ode_no_drug, [0, 60*24], state_after_ssri,
                         method='Radau', rtol=1e-8, max_step=1.0)

        if sol2.success:
            hours2 = sol2.t
            e5ht2 = sol2.y[6]
            alpha2 = sol2.y[9]

            baseline_e5ht = SERO_SS[6]  # Original baseline
            min_e5ht = np.min(e5ht2)
            min_day = hours2[np.argmin(e5ht2)] / 24
            undershoot_pct = (baseline_e5ht - min_e5ht) / baseline_e5ht * 100

            print(f"\n  {'Day':>6} {'e5ht(nM)':>10} {'alpha':>8} {'vs baseline':>12}")
            print("  " + "─" * 40)
            for d in [0, 1, 3, 5, 7, 14, 21, 30, 60]:
                idx = np.argmin(np.abs(hours2 - d*24))
                pct = (e5ht2[idx] - baseline_e5ht) / baseline_e5ht * 100
                print(f"  {d:>6} {e5ht2[idx]*1000:>10.3f} {alpha2[idx]:>8.3f} {pct:>+11.1f}%")

            print(f"\n  Minimum e5ht: {min_e5ht*1000:.3f} nM at day {min_day:.1f}")
            print(f"  Undershoot: {undershoot_pct:.1f}% below baseline")
            if undershoot_pct > 5:
                print(f"  ✓ Significant undershoot — matches withdrawal syndrome!")
            else:
                print(f"  ~ Modest undershoot — partial match")
