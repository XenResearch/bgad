"""Dopamine terminal dynamics — Best, Nijhout, Reed (2009).

FAITHFUL reproduction of the 9-ODE model from:
  Best J, Nijhout HF, Reed M. "Homeostatic mechanisms in dopamine synthesis
  and release: a mathematical model." Theoretical Biology and Medical
  Modelling 6:21, 2009. DOI: 10.1186/1742-4682-6-21. PMC2755466.

All equations from Methods section and Table 1 of the paper.
All parameter values from Table 1.
Units: concentrations in μM, time in hours.

State variables (9):
  y[0] = bh2     — dihydrobiopterin
  y[1] = bh4     — tetrahydrobiopterin (TH cofactor)
  y[2] = tyr     — tyrosine in terminal
  y[3] = ldopa   — L-DOPA (intermediate)
  y[4] = cda     — cytosolic dopamine
  y[5] = vda     — vesicular dopamine
  y[6] = eda     — extracellular dopamine
  y[7] = hva     — homovanillic acid (catabolite)
  y[8] = tyrpool — tyrosine pool

NO simplifications. Every term matches the paper exactly.
"""

import numpy as np


class Params:
    """Published parameter values from Table 1 of Best et al. 2009."""

    # AADC (aromatic amino acid decarboxylase)
    AADC_Km = 130.0        # μM
    AADC_Vmax = 10000.0    # μM/hr

    # DAT (dopamine transporter / reuptake)
    DAT_Km = 0.2           # μM
    DAT_Vmax = 8000.0      # μM/hr

    # DRR (dihydropteridine reductase) — cofactor recycling
    DRR_K_bh2 = 100.0      # μM
    DRR_K_NADPH = 75.0     # μM
    DRR_Vmaxf = 200.0      # μM/hr (forward) — Note: different from serotonin model
    DRR_K_bh4 = 10.0       # μM
    DRR_K_NADP = 75.0      # μM
    DRR_Vmaxb = 80.0       # μM/hr (backward)

    # MAT (vesicular monoamine transporter)
    MAT_Km = 3.0           # μM — Note: higher than serotonin (0.198 μM)
    MAT_Vmax = 7082.0      # μM/hr
    MAT_k_out = 40.0       # /hr (vesicular leak)

    # TH (tyrosine hydroxylase) — rate-limiting enzyme
    TH_K_tyr = 46.0        # μM
    TH_K_bh4 = 60.0        # μM
    TH_Vmax = 125.0        # μM/hr
    TH_Ki_cda = 110.0      # μM (end-product inhibition by cytosolic DA)
    TH_Ki_sub = 160.0      # μM (substrate inhibition by tyrosine)

    # Tyrosine import
    Tyr_in_Km = 56.0       # μM
    Tyr_in_Vmax = 400.0    # μM/hr

    # Tyrosine equilibrium with pool
    Tyr_k1 = 6.0           # μM/hr
    Tyr_k_minus1 = 0.6     # μM/hr

    # COMT/MAO catabolism (cytosolic)
    k_cda = 10.0           # /hr (first-order cytosolic DA degradation)

    # MAO catabolism (extracellular)
    MAO_ext_Vmax = 1000.0  # μM/hr
    MAO_ext_Km = 95.0      # μM

    # Clearance
    k_hva = 1.0            # /hr (HVA clearance)
    k_tyrpool = 0.2        # /hr (tyrosine pool catabolism)
    k_rem = 400.0          # /hr (removal/diffusion from cleft)

    # Blood tyrosine
    b_tyr = 120.0          # μM

    # NADPH/NADP
    NADPH = 100.0          # μM
    NADP = 10.0            # μM

    # Steady-state extracellular DA (for autoreceptor reference)
    eda_ss = 0.000156      # μM (0.156 nM — from paper)

    # Firing rate
    fire_rate = 1.0

    # D2 autoreceptor parameters
    D2_inhibition_strength = 1.0  # Normalized


def michaelis_menten(S, Vmax, Km):
    return Vmax * S / (Km + S) if (Km + S) > 0 else 0.0


def two_substrate_mm(S1, S2, Vmax, K1, K2):
    denom = (K1 + S1) * (K2 + S2)
    return Vmax * S1 * S2 / denom if denom > 0 else 0.0


def V_TH(tyr, bh4, cda, eda, p=Params()):
    """TH rate with substrate inhibition, product inhibition, AND D2 autoreceptor.

    TH has 4 regulatory mechanisms (unique to dopamine):
    1. Michaelis-Menten kinetics
    2. End-product inhibition: cda competes with bh4
    3. Substrate inhibition by tyrosine
    4. D2 autoreceptor: high eda reduces TH activity
    """
    # Substrate inhibition
    tyr_term = p.TH_K_tyr + tyr + (tyr ** 2) / p.TH_Ki_sub

    # End-product inhibition: cda competes with bh4
    effective_K_bh4 = p.TH_K_bh4 * (1.0 + cda / p.TH_Ki_cda)
    bh4_term = effective_K_bh4 + bh4

    if tyr_term <= 0 or bh4_term <= 0:
        return 0.0

    base_rate = p.TH_Vmax * tyr * bh4 / (tyr_term * bh4_term)

    # D2 autoreceptor feedback
    eda_sq = eda ** 2
    ss_sq = p.eda_ss ** 2
    autoreceptor = 1.5 - eda_sq / (ss_sq + eda_sq) if (ss_sq + eda_sq) > 0 else 1.5

    return base_rate * autoreceptor


def V_DRR(bh2, bh4, p=Params()):
    forward = two_substrate_mm(bh2, p.NADPH, p.DRR_Vmaxf, p.DRR_K_bh2, p.DRR_K_NADPH)
    backward = two_substrate_mm(bh4, p.NADP, p.DRR_Vmaxb, p.DRR_K_bh4, p.DRR_K_NADP)
    return forward - backward


def V_DAT(eda, p=Params()):
    return michaelis_menten(eda, p.DAT_Vmax, p.DAT_Km)


def V_AADC(ldopa, p=Params()):
    return michaelis_menten(ldopa, p.AADC_Vmax, p.AADC_Km)


def V_MAT(cda, vda, p=Params()):
    return michaelis_menten(cda, p.MAT_Vmax, p.MAT_Km) - p.MAT_k_out * vda


def V_tyr_in(b_tyr, p=Params()):
    return michaelis_menten(b_tyr, p.Tyr_in_Vmax, p.Tyr_in_Km)


def V_catab_ext(eda, p=Params()):
    return michaelis_menten(eda, p.MAO_ext_Vmax, p.MAO_ext_Km)


def release(eda, p=Params()):
    eda_sq = eda ** 2
    ss_sq = p.eda_ss ** 2
    return 1.5 - eda_sq / (ss_sq + eda_sq) if (ss_sq + eda_sq) > 0 else 1.5


def dopamine_ode(t, y, p=Params()):
    """The complete 9-ODE dopamine terminal model.

    Args:
        t: time (hours)
        y: [bh2, bh4, tyr, ldopa, cda, vda, eda, hva, tyrpool]
        p: parameters

    Returns:
        dy/dt
    """
    bh2, bh4, tyr, ldopa, cda, vda, eda, hva, tyrpool = [max(0, v) for v in y]

    v_th = V_TH(tyr, bh4, cda, eda, p)
    v_drr = V_DRR(bh2, bh4, p)
    v_aadc = V_AADC(ldopa, p)
    v_mat = V_MAT(cda, vda, p)
    v_dat = V_DAT(eda, p)
    v_tyr_import = V_tyr_in(p.b_tyr, p)
    v_catab_e = V_catab_ext(eda, p)
    rel = release(eda, p) * p.fire_rate

    dy = np.zeros(9)

    dy[0] = v_th - v_drr                                           # bh2
    dy[1] = v_drr - v_th                                           # bh4
    dy[2] = v_tyr_import - v_th - p.Tyr_k1*tyr + p.Tyr_k_minus1*tyrpool  # tyr
    dy[3] = v_th - v_aadc                                          # ldopa
    dy[4] = v_aadc - v_mat + v_dat - p.k_cda * cda                # cda
    dy[5] = v_mat - rel * vda                                      # vda
    dy[6] = rel * vda - v_dat - v_catab_e - p.k_rem * eda         # eda
    dy[7] = p.k_cda * cda + v_catab_e - p.k_hva * hva             # hva
    dy[8] = p.Tyr_k1*tyr - p.Tyr_k_minus1*tyrpool - p.k_tyrpool*tyrpool  # tyrpool

    return dy


# Initial conditions (estimated, will converge to true steady state)
INITIAL_STATE = np.array([
    72.0,    # bh2
    28.0,    # bh4
    100.0,   # tyr
    1.0,     # ldopa
    2.65,    # cda
    81.0,    # vda
    0.000156,# eda (0.156 nM)
    10.0,    # hva
    200.0,   # tyrpool
])


def eda_to_normalized(eda_uM):
    """Convert extracellular DA to 0-1 behavioral scale."""
    reference = 0.000156
    ratio = eda_uM / reference if reference > 0 else 0
    return min(1.0, max(0.0, ratio / (1.0 + ratio)))


if __name__ == "__main__":
    from scipy.integrate import solve_ivp

    print("Best et al. 2009 — Dopamine Terminal Model")
    print("=" * 50)

    sol = solve_ivp(dopamine_ode, [0, 500], INITIAL_STATE, method='Radau',
                    rtol=1e-8, atol=1e-10, max_step=5.0)

    print(f"Solver: {'SUCCESS' if sol.success else 'FAILED'}")
    print(f"Steps: {len(sol.t)}")

    ss = sol.y[:, -1]
    names = ["bh2", "bh4", "tyr", "ldopa", "cda", "vda", "eda", "hva", "tyrpool"]
    print(f"\n{'Variable':<10} {'Steady-state':>12}")
    print("─" * 25)
    for i, n in enumerate(names):
        print(f"{n:<10} {ss[i]:>12.6f} μM")

    dy = dopamine_ode(0, ss)
    print(f"\nMax |dy/dt|: {np.max(np.abs(dy)):.2e}")
    print(f"eda: {ss[6]*1000:.4f} nM → normalized: {eda_to_normalized(ss[6]):.3f}")
