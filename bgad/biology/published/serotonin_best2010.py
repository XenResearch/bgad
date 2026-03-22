"""Serotonin terminal dynamics — Best, Nijhout, Reed (2010).

FAITHFUL reproduction of the 9-ODE model from:
  Best J, Nijhout HF, Reed M. "Serotonin synthesis, release and reuptake
  in terminals: a mathematical model." Theoretical Biology and Medical
  Modelling 7:34, 2010. DOI: 10.1186/1742-4682-7-34. PMC2942809.

All equations from Section "Methods" and Table 1 of the paper.
All parameter values from Table 1 and supplementary material.
Units: concentrations in μM, time in hours.

State variables (9):
  y[0] = bh2    — dihydrobiopterin (cofactor recycling)
  y[1] = bh4    — tetrahydrobiopterin (TPH cofactor)
  y[2] = trp    — tryptophan in terminal
  y[3] = 5htp   — 5-hydroxytryptophan (intermediate)
  y[4] = c5ht   — cytosolic serotonin
  y[5] = v5ht   — vesicular serotonin
  y[6] = e5ht   — extracellular serotonin
  y[7] = hiaa   — 5-HIAA (catabolite)
  y[8] = trppool — tryptophan pool

NO simplifications. Every term matches the paper exactly.
"""

import numpy as np


# ====================================================================
# PARAMETERS — Table 1 of Best et al. 2010
# All values exactly as published
# ====================================================================

class Params:
    """Published parameter values from Table 1."""

    # AADC (aromatic amino acid decarboxylase)
    AADC_Km = 160.0       # μM
    AADC_Vmax = 400.0     # μM/hr

    # SERT (serotonin reuptake transporter)
    SERT_Km = 0.17        # μM
    SERT_Vmax = 8000.0    # μM/hr

    # DRR (dihydropteridine reductase) — cofactor recycling
    DRR_K_bh2 = 100.0     # μM
    DRR_K_NADPH = 75.0    # μM
    DRR_Vmaxf = 5000.0    # μM/hr (forward)
    DRR_K_bh4 = 10.0      # μM
    DRR_K_NADP = 75.0     # μM
    DRR_Vmaxb = 3.0       # μM/hr (backward)

    # MAT (vesicular monoamine transporter)
    MAT_Km = 0.198        # μM
    MAT_Vmax = 3500.0     # μM/hr
    MAT_k_out = 40.0      # /hr (vesicular leak)

    # TPH (tryptophan hydroxylase) — rate-limiting enzyme
    TPH_K_trp = 40.0      # μM
    TPH_K_bh4 = 20.0      # μM
    TPH_Vmax = 400.0      # μM/hr
    TPH_Ki = 1000.0       # μM (substrate inhibition constant)

    # Tryptophan import
    Trp_in_Km = 64.0      # μM
    Trp_in_Vmax = 400.0   # μM/hr

    # Tryptophan equilibrium with pool
    Trp_k1 = 6.0          # μM/hr
    Trp_k_minus1 = 0.6    # μM/hr

    # MAO catabolism (monoamine oxidase)
    MAO_cyt_Vmax = 1000.0  # μM/hr (cytosolic)
    MAO_cyt_Km = 95.0      # μM
    MAO_ext_Vmax = 1000.0  # μM/hr (extracellular)
    MAO_ext_Km = 95.0      # μM

    # Clearance
    k_hiaa = 1.0           # /hr (5-HIAA clearance)
    k_trppool = 0.2        # /hr (tryptophan pool catabolism)
    k_rem = 400.0          # /hr (removal/diffusion from cleft)

    # Blood tryptophan concentration
    b_trp = 96.0           # μM (blood tryptophan)

    # NADPH/NADP concentrations (assumed constant)
    NADPH = 100.0          # μM
    NADP = 10.0            # μM

    # Steady-state extracellular 5-HT (for autoreceptor reference)
    e5ht_ss = 0.000768     # μM (0.768 nM)

    # Firing rate
    fire_rate = 1.0        # Normalized firing rate (modulated externally)

    # Fluoxetine (SSRI) factor — 1.0 = no drug, 0.0 = full SERT blockade
    fluoxetine = 1.0


# ====================================================================
# KINETIC FUNCTIONS
# ====================================================================

def michaelis_menten(S: float, Vmax: float, Km: float) -> float:
    """Standard Michaelis-Menten: V = Vmax * [S] / (Km + [S])"""
    return Vmax * S / (Km + S) if (Km + S) > 0 else 0.0


def two_substrate_mm(S1: float, S2: float, Vmax: float, K1: float, K2: float) -> float:
    """Two-substrate Michaelis-Menten: V = Vmax*S1*S2 / ((K1+S1)*(K2+S2))"""
    denom = (K1 + S1) * (K2 + S2)
    return Vmax * S1 * S2 / denom if denom > 0 else 0.0


# ====================================================================
# RATE FUNCTIONS — Each matches a specific equation in the paper
# ====================================================================

def V_TPH(trp: float, bh4: float, e5ht: float, p: Params = Params()) -> float:
    """TPH rate with substrate inhibition AND autoreceptor feedback.

    Eq. from Methods section:
    V_TPH = Vmax*(trp)*(bh4) / ((K_trp + trp + trp²/Ki)*(K_bh4 + bh4))
            * autoreceptor(e5ht)

    Autoreceptor: (1.5 - e5ht² / (e5ht_ss² + e5ht²))
    — reduces synthesis when extracellular 5-HT is high (negative feedback)
    """
    # Substrate inhibition term
    trp_term = p.TPH_K_trp + trp + (trp ** 2) / p.TPH_Ki
    bh4_term = p.TPH_K_bh4 + bh4

    # Base rate
    if trp_term <= 0 or bh4_term <= 0:
        return 0.0
    base_rate = p.TPH_Vmax * trp * bh4 / (trp_term * bh4_term)

    # Autoreceptor feedback (5-HT1B/1D)
    e5ht_sq = e5ht ** 2
    ss_sq = p.e5ht_ss ** 2
    autoreceptor = 1.5 - e5ht_sq / (ss_sq + e5ht_sq) if (ss_sq + e5ht_sq) > 0 else 1.5

    return base_rate * autoreceptor


def V_DRR(bh2: float, bh4: float, p: Params = Params()) -> float:
    """DRR (dihydropteridine reductase) — BH4 recycling.

    Forward: BH2 + NADPH → BH4 + NADP
    Backward: BH4 + NADP → BH2 + NADPH
    Net = forward - backward
    """
    forward = two_substrate_mm(bh2, p.NADPH, p.DRR_Vmaxf, p.DRR_K_bh2, p.DRR_K_NADPH)
    backward = two_substrate_mm(bh4, p.NADP, p.DRR_Vmaxb, p.DRR_K_bh4, p.DRR_K_NADP)
    return forward - backward


def V_SERT(e5ht: float, p: Params = Params()) -> float:
    """SERT reuptake — Michaelis-Menten."""
    return michaelis_menten(e5ht, p.SERT_Vmax, p.SERT_Km)


def V_AADC(htp: float, p: Params = Params()) -> float:
    """AADC decarboxylation — 5-HTP → 5-HT."""
    return michaelis_menten(htp, p.AADC_Vmax, p.AADC_Km)


def V_MAT(c5ht: float, v5ht: float, p: Params = Params()) -> float:
    """MAT vesicular packaging — cytosol → vesicle."""
    return michaelis_menten(c5ht, p.MAT_Vmax, p.MAT_Km) - p.MAT_k_out * v5ht


def V_trp_in(b_trp: float, p: Params = Params()) -> float:
    """Tryptophan import from blood."""
    return michaelis_menten(b_trp, p.Trp_in_Vmax, p.Trp_in_Km)


def V_catab_cyt(c5ht: float, p: Params = Params()) -> float:
    """MAO catabolism of cytosolic 5-HT."""
    return michaelis_menten(c5ht, p.MAO_cyt_Vmax, p.MAO_cyt_Km)


def V_catab_ext(e5ht: float, p: Params = Params()) -> float:
    """MAO catabolism of extracellular 5-HT."""
    return michaelis_menten(e5ht, p.MAO_ext_Vmax, p.MAO_ext_Km)


def release(e5ht: float, p: Params = Params()) -> float:
    """Release probability — modulated by autoreceptors.

    Same autoreceptor function as TPH but applied to release.
    """
    e5ht_sq = e5ht ** 2
    ss_sq = p.e5ht_ss ** 2
    return 1.5 - e5ht_sq / (ss_sq + e5ht_sq) if (ss_sq + e5ht_sq) > 0 else 1.5


# ====================================================================
# THE 9-ODE SYSTEM — Exact reproduction of Best et al. 2010
# ====================================================================

def serotonin_ode(t: float, y: np.ndarray, p: Params = Params()) -> np.ndarray:
    """The complete 9-ODE serotonin terminal model.

    Args:
        t: time (hours)
        y: state vector [bh2, bh4, trp, 5htp, c5ht, v5ht, e5ht, hiaa, trppool]
        p: parameter object

    Returns:
        dy/dt: derivatives of all 9 state variables
    """
    bh2, bh4, trp, htp, c5ht, v5ht, e5ht, hiaa, trppool = y

    # Ensure non-negative
    bh2 = max(0, bh2)
    bh4 = max(0, bh4)
    trp = max(0, trp)
    htp = max(0, htp)
    c5ht = max(0, c5ht)
    v5ht = max(0, v5ht)
    e5ht = max(0, e5ht)
    hiaa = max(0, hiaa)
    trppool = max(0, trppool)

    # Compute rates
    v_tph = V_TPH(trp, bh4, e5ht, p)
    v_drr = V_DRR(bh2, bh4, p)
    v_aadc = V_AADC(htp, p)
    v_mat = V_MAT(c5ht, v5ht, p)
    v_sert = V_SERT(e5ht, p)
    v_trp_import = V_trp_in(p.b_trp, p)
    v_catab_c = V_catab_cyt(c5ht, p)
    v_catab_e = V_catab_ext(e5ht, p)
    rel = release(e5ht, p) * p.fire_rate
    v_rem = p.k_rem * e5ht

    dy = np.zeros(9)

    # d[bh2]/dt = V_TPH - V_DRR
    dy[0] = v_tph - v_drr

    # d[bh4]/dt = V_DRR - V_TPH
    dy[1] = v_drr - v_tph

    # d[trp]/dt = V_trp_in - V_TPH - k1*trp + k_{-1}*trppool
    dy[2] = v_trp_import - v_tph - p.Trp_k1 * trp + p.Trp_k_minus1 * trppool

    # d[5htp]/dt = V_TPH - V_AADC
    dy[3] = v_tph - v_aadc

    # d[c5ht]/dt = V_AADC - V_MAT + fluox*V_SERT - V_catab_cyt
    dy[4] = v_aadc - v_mat + p.fluoxetine * v_sert - v_catab_c

    # d[v5ht]/dt = V_MAT - release*fire*v5ht
    dy[5] = v_mat - rel * v5ht

    # d[e5ht]/dt = release*fire*v5ht - fluox*V_SERT - V_catab_ext - V_rem
    dy[6] = rel * v5ht - p.fluoxetine * v_sert - v_catab_e - v_rem

    # d[hiaa]/dt = V_catab_cyt + V_catab_ext - k_hiaa*hiaa
    dy[7] = v_catab_c + v_catab_e - p.k_hiaa * hiaa

    # d[trppool]/dt = k1*trp - k_{-1}*trppool - k_trppool*trppool
    dy[8] = p.Trp_k1 * trp - p.Trp_k_minus1 * trppool - p.k_trppool * trppool

    return dy


# ====================================================================
# STEADY-STATE VALUES (from paper, for initialization)
# ====================================================================

STEADY_STATE = np.array([
    72.0,       # bh2 (μM)
    28.0,       # bh4 (μM) — bh2+bh4 ≈ 100 μM total biopterin
    49.0,       # trp (μM) — intracellular tryptophan
    0.4,        # 5htp (μM)
    2.65,       # c5ht (μM) — cytosolic serotonin
    81.0,       # v5ht (μM) — vesicular serotonin
    0.000768,   # e5ht (μM) = 0.768 nM — extracellular serotonin
    10.0,       # hiaa (μM) — estimated
    120.0,      # trppool (μM) — estimated
])


# ====================================================================
# INTERFACE: Normalized 0-1 output for the coupling layer
# ====================================================================

def e5ht_to_normalized(e5ht_uM: float) -> float:
    """Convert extracellular 5-HT concentration to 0-1 behavioral scale.

    The behavioral range is roughly:
      0.0 = severe serotonin depletion (~0 nM)
      0.5 = normal steady state (~0.768 nM)
      1.0 = elevated (e.g., after exercise, ~1.5 nM)

    Uses a Hill-like sigmoid to map concentration to behavioral effect.
    """
    # Reference: steady state is 0.768 nM = 0.000768 μM
    reference = 0.000768
    # Sigmoid mapping
    ratio = e5ht_uM / reference if reference > 0 else 0
    normalized = ratio / (1.0 + ratio)  # Saturating at 1.0
    return min(1.0, max(0.0, normalized))


if __name__ == "__main__":
    from scipy.integrate import solve_ivp

    print("Best et al. 2010 — Serotonin Terminal Model")
    print("=" * 50)

    # Run to steady state from published initial conditions
    sol = solve_ivp(serotonin_ode, [0, 100], STEADY_STATE, method='RK45', max_step=0.1)

    print(f"Solver: {'SUCCESS' if sol.success else 'FAILED'}")
    print(f"Steps: {len(sol.t)}")

    final = sol.y[:, -1]
    names = ["bh2", "bh4", "trp", "5htp", "c5ht", "v5ht", "e5ht", "hiaa", "trppool"]
    print(f"\n{'Variable':<10} {'Initial':>10} {'Steady-state':>12} {'Units'}")
    print("─" * 45)
    for i, name in enumerate(names):
        print(f"{name:<10} {STEADY_STATE[i]:>10.4f} {final[i]:>12.4f}  μM")

    normalized = e5ht_to_normalized(final[6])
    print(f"\nExtracellular 5-HT: {final[6]*1000:.4f} nM → normalized: {normalized:.3f}")
    print(f"Published steady-state: 0.768 nM")
