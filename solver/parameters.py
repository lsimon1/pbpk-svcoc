"""
Physicochemical and physiological parameter computation.

All equations verified against Data clothes NEW REV1b.nb and the paper:
  Simon & Biswas, J. Occup. Environ. Hyg. (2024).

Unit convention throughout: dm, hr, mg, L.
"""

import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────────
R_GAS = 0.0821    # atm·L / (mol·K)
T_REF = 298.15    # K  (25 °C)


# ── Step function (smooth, matches Mathematica stp[ti_, n_]) ──────────────────
def stp(t: float, n: float) -> float:
    """Smooth Heaviside: ≈0 for t<n, ≈1 for t>n."""
    eps = 1e-10
    diff = t - n - eps
    return 0.5 + abs(diff) / (2.0 * diff)


# ── Chemical parameters ───────────────────────────────────────────────────────
def compute_chemical_params(
    MW: float,
    logKow: float,
    Vp_Pa: float,
    Wsol_mgL: float,
    H_atm_m3_mol: float = None,
    pKa: float = 0.0,
    pH: float = 7.4,
    nc: int = 12,
    nh: int = 14,
    nn: int = 0,
    no: int = 4,
    nring: int = 1,
) -> dict:
    """
    Compute all derived transport and partition parameters from physicochemical
    inputs.  Defaults match DEP (diethyl phthalate) from the paper.

    Parameters
    ----------
    MW        : molecular weight (g/mol)
    logKow    : log10 octanol-water partition coefficient
    Vp_Pa     : vapor pressure (Pa)
    Wsol_mgL  : water solubility (mg/L)
    H_atm_m3_mol : Henry's constant (atm·m³/mol); estimated if None
    pKa       : acid dissociation constant (0 = neutral / not available)
    pH        : physiological pH for ionisation correction
    nc,nh,nn,no,nring : atomic counts for Fuller air diffusivity
    """
    Kow = 10.0 ** logKow

    # Guard against zero/negative physical inputs that produce inf/NaN downstream
    if Wsol_mgL <= 0:
        raise ValueError(f"Water solubility must be > 0 (got {Wsol_mgL} mg/L). "
                         "Check the Wsol widget or PubChem lookup.")
    if Vp_Pa <= 0:
        raise ValueError(f"Vapor pressure must be > 0 (got {Vp_Pa} Pa). "
                         "Check the Vp widget or PubChem lookup.")

    # ── Henry's constant ──────────────────────────────────────────────────────
    if H_atm_m3_mol is None:
        # Approximation from VP and water solubility
        # H [atm·m³/mol] = Vp[atm] × MW[g/mol] / (Wsol[g/m³])
        # Wsol [g/m³] = Wsol [mg/L] × 1e-3 g/mg × 1e3 L/m³ = Wsol [mg/L]
        Vp_atm = Vp_Pa / 101325.0
        Wsol_g_m3 = Wsol_mgL          # numerically equal in these units
        H = Vp_atm * MW / Wsol_g_m3
    else:
        H = H_atm_m3_mol

    # Water-air partition coefficient (dimensionless, volume/volume)
    Hcp = (1.0 / H) / 1000.0          # mol/(atm·L)
    Kwg = Hcp * R_GAS * T_REF         # dimensionless [-]
    # Clamp Kwg: condition number of boundary matrix scales as Kwg²,
    # so cap at 1e6 to keep cond < ~3e13 (safely within float64 range).
    Kwg = min(max(Kwg, 1e-8), 1e6)

    # ── Molecular radius for Mitragotri SSL diffusivity (Angstroms) ───────────
    # Matches Mathematica: rc = ((3/4π) × 0.9087 × MW)^(1/3)
    rc = ((3.0 / (4.0 * np.pi)) * 0.9087 * MW) ** (1.0 / 3.0)

    # ── Skin surface lipid diffusivity [dm²/hr] (Mitragotri 2003) ─────────────
    # Mathematica: Dsclip1 = 0.01 × 3600 × (2×10⁻⁵ × exp(-0.46 × rc²) + 3×10⁻⁹)
    Dssl = 0.01 * 3600.0 * (2e-5 * np.exp(-0.46 * rc ** 2) + 3e-9)

    # ── Viable epidermis diffusivity [dm²/hr] (Bunge et al. 1995) ────────────
    # Dve [m²/s] = 7.1e-10 / sqrt(MW); convert m²/s→dm²/hr: ×100 (m²→dm²) ×3600 (s→hr).
    # NOTE: the constant is m²/s, NOT cm²/s — do not "correct" ×100 to ×0.01.
    Dve = (7.1e-10 / np.sqrt(MW)) * 100.0 * 3600.0

    # ── Air diffusivity [dm²/hr] (Fuller-Schettler-Giddings) ─────────────────
    # Atomic diffusion volumes: C=16.5, H=1.98, N=5.69, O=5.48, ring=-20.2
    sumv = 16.5 * nc + 1.98 * nh + 5.69 * nn + 5.48 * no - 20.2 * nring
    # D0 in cm²/s; convert to dm²/hr: ×36 (matches Mathematica: D0×36)
    D0_cm2s = (
        1e-3 * T_REF ** 1.75 * np.sqrt((MW + 29.0) / (MW * 29.0))
        / (sumv ** (1.0 / 3.0) + 20.1 ** (1.0 / 3.0)) ** 2
    )
    Dair = D0_cm2s * 36.0    # dm²/hr (FSG formula)
    # Alternative formula from WebMathematica reference code (used for Dg in clothing model):
    # Dg = 360000 * 0.000157 / MW^0.65  [converts m²/s to dm²/hr]
    Dair_alt = 360000.0 * 0.000157 / MW ** 0.65   # dm²/hr

    # ── Stratum corneum / water partition coefficient (Wang et al. 2007) ──────
    Kscw = 0.04 * Kow ** 0.81 + 4.06 * Kow ** 0.27 + 0.359

    # SC / air partition coefficient
    Kscg = Kscw * Kwg

    # ── Skin surface lipid / water and air partition coefficients ─────────────
    Ksslw = 0.43 * Kow ** 0.81
    Ksslg = Ksslw * Kwg

    # ── SC / SSL partition coefficient ────────────────────────────────────────
    Kscssl = Kscw / Ksslw          # = Kscg / Ksslg

    # ── Stratum corneum permeability (Dancik et al. 2013) ─────────────────────
    logPscw = -2.8 + 0.66 * logKow - 0.0056 * MW
    # Dancik kp is in cm/hr; /10 converts cm/hr → dm/hr (NOT cm/s)
    Pscw = (10.0 ** logPscw) / 10.0    # dm/hr

    # SC diffusivity [dm²/hr]; h1 is the Dancik reference thickness
    h1 = 1.34e-4   # dm  (from Mathematica: h1 = 1.34×10⁻⁴ dm)
    Dsc = Pscw * h1 / Kscw

    # ── SC binding retardation factor (Chen et al. 2015 via logKow) ───────────
    # Mathematica: BF = 1.37 × 4.2 × Kow^0.31;  IBF = 1/BF  (≡ k1sc/k0sc)
    BF  = 1.37 * 4.2 * Kow ** 0.31
    IBF = 1.0 / BF

    # ── Cotton / cellulose-air partition coefficient ───────────────────────────
    # logKcell-water = logKow − 2.6  (Chiou & Kile 1994)
    logKcellw = logKow - 2.6
    Kcellw    = 10.0 ** logKcellw
    Kclg      = Kcellw * Kwg      # clothing-air partition coefficient [-]

    # ── Viable epidermis / water partition coefficient ────────────────────────
    # Neutral compound (pKa=0): Kvew = Kow^0.38
    # Ionisable: full Poulin-Theil ionisation correction
    if pKa == 0:
        Kvew = Kow ** 0.38
    else:
        fnon = 1.0 / (1.0 + 10.0 ** abs(pH - pKa))
        LogD = logKow + np.log10(fnon)
        if pKa > pH:   # acid
            fu = 1.0 - (0.5578 * np.exp(LogD) + 0.0188) / (0.5578 * np.exp(LogD) + 1.0188)
        else:           # base
            fu = 1.0 - (0.3127 * np.exp(LogD) + 0.5121) / (0.3127 * np.exp(LogD) + 1.5121)
        Kvew = 0.7 * (0.68 + 0.32 / fu + 0.001 * fnon * Kow)

    Kveg  = Kvew * Kwg
    Kvesc = Kvew / Kscw    # VE / SC partition coefficient

    # ── Blood-air partition coefficient (Meulenberg-Vijverberg 2000) ─────────
    import math as _math
    Lhen   = _math.log10(Vp_Pa * MW / (Wsol_mgL * 8.314 * T_REF))
    Lkoair = logKow - Lhen
    Rba    = 0.4445 * 10.0 ** (-Lhen) + 0.005189 * 10.0 ** Lkoair
    Kb_air = Rba    # Rba is the blood:air partition coefficient

    # ── Plasma free-fraction estimate (mechanistic fallback) ─────────────────
    # fup = aqueous pseudo-phase / (aqueous + non-specific lipid partitioning),
    # using the SAME plasma composition as the Poulin-Theil tissue denominator,
    # so the estimate is self-consistent with compute_partition_coefficients().
    # Ionization-corrected via the neutral fraction fnon (only the neutral form
    # partitions into lipid). Captures non-specific neutral-lipid + phospholipid
    # binding ONLY — there is no specific albumin/AGP term, so this OVER-estimates
    # fup (under-estimates binding) for strong plasma-protein binders. It is meant
    # purely as a fallback for chemicals with no measured/httk fup. resolve_fup()
    # below decides when it is used.
    _Vnlp, _Vphp, _Vwp = 0.0035, 0.00225, 0.945
    if pKa == 0:
        _fnon = 1.0
    else:
        _fnon = 1.0 / (1.0 + 10.0 ** abs(pH - pKa))   # matches Kvew ionization form
    _aqueous    = _Vwp + 0.7 * _Vphp
    _lipophilic = (Kow * _fnon) * (_Vnlp + 0.3 * _Vphp)
    fup_est = min(max(_aqueous / (_aqueous + _lipophilic), 1e-4), 1.0)

    return {
        "MW": MW, "logKow": logKow, "Kow": Kow, "Vp_Pa": Vp_Pa,
        "nc": nc, "nh": nh, "nn": nn, "no": no, "nring": nring,
        "H": H, "Kwg": Kwg, "Kb_air": Kb_air, "Rba": Rba,
        "rc": rc, "sumv": sumv,
        "Dssl": Dssl, "Dve": Dve, "Dair": Dair, "Dair_alt": Dair_alt, "Dsc": Dsc,
        "Kscw": Kscw, "Kscg": Kscg,
        "Ksslw": Ksslw, "Ksslg": Ksslg,
        "Kscssl": Kscssl,
        "Kclg": Kclg, "Kcellw": Kcellw,
        "Kvew": Kvew, "Kveg": Kveg, "Kvesc": Kvesc,
        "IBF": IBF, "BF": BF,
        "Pscw": Pscw,
        "fup_est": fup_est,
    }


# ── Plasma free-fraction resolution ───────────────────────────────────────────
_HTTK_FUP_FLOOR = 0.005   # httk imputes ~this value when fup is below the assay LOD.
                          # Values at/below the floor are treated as "no measured data".
                          # Confirm the actual floor in data/chemical_database_httk.json.


def resolve_fup(fup_est, httk_fup=None, user_fup=None, floor=_HTTK_FUP_FLOOR):
    """
    Resolve a plasma free fraction for ANY chemical, with provenance.

    Priority: explicit user value > genuine httk value > mechanistic estimate.
    Never silently returns 1.0 — a missing value falls back to the physchem
    estimate (chem['fup_est']), not to "no binding". fup=1.0 would maximise
    metabolic clearance and MINIMISE predicted internal dose, i.e. the least
    conservative default for an exposure tool, which is why it is avoided.

    Parameters
    ----------
    fup_est  : mechanistic estimate from compute_chemical_params (chem['fup_est']).
    httk_fup : fup_human from lookup_httk (may be None or a floored imputation).
    user_fup : explicit override from the UI (None or <= 0 means "not set").
    floor    : httk values at/below this are treated as imputed, not measured.

    Returns
    -------
    (fup, source) : source is 'user', 'httk', or 'estimated'.
    """
    if user_fup is not None and user_fup > 0:
        return float(min(user_fup, 1.0)), "user"
    if httk_fup is not None and httk_fup > floor:
        return float(min(httk_fup, 1.0)), "httk"
    return float(min(max(fup_est, 1e-4), 1.0)), "estimated"


# ── Activated-carbon parameter provenance & calibration guard ─────────────────
# The default qmax/kL are NOT compound-specific. They are the arithmetic mean of
# the six volatile VOCs (ethanol, acetaldehyde, acetone, toluene, cyclohexane,
# R134a) measured on CECA NC35 coconut activated carbon by Popescu et al. (2013),
# at 20 C in dry air (mean Langmuir constant 46,872 kgair/kg -> kL 46.67; mean
# monolayer capacity 0.51 kg/kg -> qmax 3.55 after the volumetric conversion).
# The source itself rejected Dubinin-Radushkevich for this trace-concentration
# regime (undefined at the origin; wrong mechanism), so there is no theory-based
# way to predict these for a new adsorbate — only measurement of an isotherm for
# the specific compound on the specific carbon will pin them.
AC_PARAM_SOURCE = ("generic six-VOC mean, Popescu et al. 2013 (CECA NC35 coconut "
                   "AC, 20 C dry air) — not calibrated for this compound")

# Least-volatile compound Popescu actually tested was toluene (Vp ~3.8 kPa at 25 C).
# Below this the AC parameters are an extrapolation; every SVOC falls here.
AC_CALIB_VP_MIN_PA = 3.8e3


def ac_param_check(Vp_Pa=None, user_supplied=False) -> dict:
    """
    Guard on the activated-carbon Langmuir parameters.
    Returns {'calibrated': bool, 'source': str, 'flags': [str, ...]}.
    Never blocks a run — it only labels the numbers so a generic default is not
    mistaken for a compound-specific value.
    """
    if user_supplied:
        return {"calibrated": True, "source": "user-supplied", "flags": []}
    flags = []
    calibrated = True
    if Vp_Pa is not None and Vp_Pa < AC_CALIB_VP_MIN_PA:
        calibrated = False
        flags.append(
            f"Vapor pressure {Vp_Pa:.2g} Pa is below Popescu's calibration floor "
            f"({AC_CALIB_VP_MIN_PA:g} Pa, toluene): the default AC parameters are a "
            f"volatile-VOC average and almost certainly under-represent how strongly "
            f"the carbon holds this compound. Supply a measured qmax/kL, or read the "
            f"result as illustrative only.")
    return {"calibrated": calibrated, "source": AC_PARAM_SOURCE, "flags": flags}


# ── Compound-specific AC capacity: Gurvich / Dubinin micropore-volume filling ──
# The saturation capacity is the ROBUST half of pore-filling theory (unlike the
# affinity constant kL, which is hypersensitive to the characteristic energy and
# was rejected). At full loading the micropores hold a liquid's worth of adsorbate
# (Gurvich rule), so:  qmax[g/g] = W0[cm3/g] * rho_liquid[g/cm3].  Compound-specific
# through the density; adsorbent-specific through W0. Validated at scale by Wood
# (2001, Carbon): ~1350 capacities predicted this way to a 0.029 g/g std. dev.
#
# Le Bas additive atomic volumes (cm3/mol) give a density fallback when the lookup
# has no measured value, using atom counts the app already carries.
_LEBAS = {"C": 14.8, "H": 3.7, "O": 7.4, "N": 15.6, "ring": -15.0}


def estimate_liquid_density(MW, nc=0, nh=0, no=0, nn=0, nring=0):
    """Fallback liquid density [g/cm3] from the Le Bas additive molar volume."""
    Vm = (_LEBAS["C"] * nc + _LEBAS["H"] * nh + _LEBAS["O"] * no
          + _LEBAS["N"] * nn + _LEBAS["ring"] * nring)
    if Vm <= 0:
        return None
    return MW / Vm


def estimate_qmax_gurvich(MW, W0_cm3g, ac_loading_gL, density=None,
                          nc=0, nh=0, no=0, nn=0, nring=0):
    """
    Compound-specific activated-carbon capacity for the model's qmax [mg/L fabric].

        qmax[g/g]  = W0[cm3/g] * rho_liquid[g/cm3]     (Gurvich micropore filling)
        qmax[mg/L] = qmax[g/g] * ac_loading[g/L] * 1000

    Parameters
    ----------
    MW           : molecular weight [g/mol]
    W0_cm3g      : carbon micropore volume [cm3/g]  (one number for the fabric)
    ac_loading_gL: carbon loading in the fabric [g carbon / L fabric]
    density      : liquid density [g/cm3]; if None, estimated from atom counts
    nc..nring    : atom counts for the Le Bas density fallback

    Returns a dict {qmax_mgL, q_gg, density, source, flags}. This is a SATURATION
    (upper-bound) capacity; the binding constant kL is deliberately NOT predicted.
    """
    rho = density
    rho_src = "measured density"
    if rho is None or rho <= 0:
        rho = estimate_liquid_density(MW, nc, nh, no, nn, nring)
        rho_src = "Le Bas molar-volume estimate"
    if not rho or rho <= 0 or not W0_cm3g or W0_cm3g <= 0 \
            or not ac_loading_gL or ac_loading_gL <= 0:
        return {"qmax_mgL": None, "q_gg": None, "density": rho, "source": None,
                "flags": ["insufficient inputs (need W0, carbon loading, and a density)"]}
    q_gg = W0_cm3g * rho
    qmax_mgL = q_gg * ac_loading_gL * 1000.0
    return {
        "qmax_mgL": qmax_mgL, "q_gg": q_gg, "density": rho,
        "source": (f"Gurvich micropore-filling (W0={W0_cm3g:g} cm3/g, "
                   f"loading={ac_loading_gL:g} g/L, rho via {rho_src})"),
        "flags": ["saturation upper-bound capacity; kL (binding) not predicted"],
    }


# ── Clothing-layer parameters ─────────────────────────────────────────────────
def compute_clothing_params(
    chem: dict,
    porosity: float = 0.60,
    hcl_dm: float = 0.01,
    kclg_override: float = None,
    has_adsorbent: bool = False,
    qmax_mgL: float = 3.55,
    kL_Lmg: float = 46.67,
    pa_override: float = None,
    qa_override: float = None,
    user_ac_params: bool = False,
    W0_cm3g: float = None,
    ac_loading_gL: float = None,
    density: float = None,
) -> dict:
    """
    Compute clothing-layer transport parameters.

    Parameters
    ----------
    chem           : dict from compute_chemical_params()
    porosity       : fabric void fraction [-]
    hcl_dm         : fabric thickness [dm]
    kclg_override  : supply measured Kclg directly (skips cellulose correlation)
    has_adsorbent  : True for activated carbon fabrics
    qmax_mgL       : Langmuir maximum capacity [mg/L]
    kL_Lmg        : Langmuir equilibrium constant [L/mg]
    W0_cm3g,
    ac_loading_gL  : if BOTH given (with has_adsorbent), qmax is computed
                     compound-specifically via the Gurvich rule and overrides
                     qmax_mgL. density (optional) uses a measured value; otherwise
                     it is estimated from the compound's atom counts.
    """
    Kclg = kclg_override if kclg_override is not None else chem["Kclg"]
    if not (Kclg > 0):
        raise ValueError(
            f"Clothing-air partition coefficient Kclg must be > 0 (got {Kclg}). "
            "Use 0 in the Kmat-air override widget to auto-compute from logKow."
        )
    Dcl  = porosity * chem["Dair"] / Kclg     # [dm²/hr]

    # Compound-specific qmax via Gurvich micropore filling (opt-in; needs W0 + loading)
    gurvich = None
    if has_adsorbent and W0_cm3g and ac_loading_gL:
        gurvich = estimate_qmax_gurvich(
            MW=chem["MW"], W0_cm3g=W0_cm3g, ac_loading_gL=ac_loading_gL,
            density=density if density and density > 0 else chem.get("density"),
            nc=chem.get("nc", 0), nh=chem.get("nh", 0),
            no=chem.get("no", 0), nn=chem.get("nn", 0), nring=chem.get("nring", 0),
        )
        if gurvich["qmax_mgL"]:
            qmax_mgL = gurvich["qmax_mgL"]

    # Dual-sorption retardation: (1 + pa/(1+qa×Ccl)²) dCcl/dt = Dcl d²Ccl/dx²
    # pa_override/qa_override allow direct specification (WebMath uses pa=10, qa=0)
    if pa_override is not None:
        pa = pa_override
        qa = qa_override if qa_override is not None else 0.0
    elif has_adsorbent:
        pa = qmax_mgL * kL_Lmg   # Langmuir: pa = qmax*kL, qa = kL
        qa = kL_Lmg
    else:
        pa = 0.0
        qa = 0.0

    # Guardrail: label the AC parameters and flag out-of-calibration compounds.
    # A Gurvich-derived qmax is compound-specific, so it clears the generic-default
    # warning; user-supplied qmax/kL or pa/qa overrides also clear it.
    _user_ac = (pa_override is not None) or user_ac_params
    if gurvich and gurvich["qmax_mgL"]:
        ac_domain = {"calibrated": True, "source": gurvich["source"],
                     "flags": gurvich["flags"]}
    elif has_adsorbent or pa_override is not None:
        ac_domain = ac_param_check(Vp_Pa=chem.get("Vp_Pa"), user_supplied=_user_ac)
    else:
        ac_domain = {"calibrated": True, "source": "no adsorbent (pa=0)", "flags": []}

    return {
        "Kclg": Kclg, "Dcl": Dcl,
        "porosity": porosity, "hcl": hcl_dm,
        "has_adsorbent": has_adsorbent,
        "pa": pa, "qa": qa,
        "qmax": qmax_mgL, "kL": kL_Lmg,
        "ac_domain": ac_domain,
    }


# ── Physiology ─────────────────────────────────────────────────────────────────
def compute_physiology(BW: float = 70.0) -> dict:
    """
    Compute physiological volumes and blood-flow rates for a BW-kg adult.
    Values match those in the paper (Qcc = 9 L/hr/kg; Poulin-Theil tissue fractions).
    """
    Qcc  = 9.0         # cardiac output coefficient [L/hr/kg]
    Qc   = Qcc * BW   # cardiac output [L/hr]

    # ── Volumes [L] (tissue weight fractions × BW, density ≈ 1 kg/L) ─────────
    Vsk  = 0.0371 * BW   # total skin
    Vde  = (420.0/560.0) * Vsk   # dermis fraction of skin
    Vve  = (129.0/560.0) * Vsk   # viable epidermis fraction
    Vad  = 0.213  * BW
    Vbo  = 0.0857 * BW
    Vbr  = 0.020  * BW
    Vg   = 0.0171 * BW
    Vh   = 0.0047 * BW
    Vk   = 0.0044 * BW
    Vli  = 0.021  * BW
    Vlu  = 0.0076 * BW
    Vmu  = 0.400  * BW
    Vsp  = 0.0026 * BW
    # Blood volume (venous+arterial): 0.0514+0.0257 = 0.0771 fraction of BW
    Vbl  = 0.0771 * BW
    # Rest = BW minus all explicit tissue volumes and blood (Mathematica exact)
    Vre  = max(BW - (Vad+Vbo+Vbr+Vg+Vh+Vk+Vli+Vlu+Vmu+Vsk+Vsp+Vbl), 0.0)

    # ── Blood flows [L/hr] ────────────────────────────────────────────────────
    Qsk  = 0.050 * Qc
    Qad  = 0.050 * Qc
    Qbo  = 0.050 * Qc
    Qbr  = 0.120 * Qc
    Qg   = 0.146462 * Qc
    Qh   = 0.040    * Qc
    Qk   = 0.190    * Qc
    Qli  = 0.215385 * Qc   # total hepatic
    Qmu  = 0.170    * Qc
    Qsp  = 0.017231 * Qc
    Qalv = 2.0   * Qc     # alveolar ventilation
    # Gut and spleen drain into liver (portal), not directly to venous.
    # For Cv conservation: Qc = Qsk+Qad+Qbo+Qbr+Qh+Qk+Qmu+Qli+Qre
    Qre  = Qc - Qsk - Qad - Qbo - Qbr - Qh - Qk - Qmu - Qli
    Qha  = Qli - Qg - Qsp  # hepatic arterial inflow

    return {
        "BW": BW, "Qc": Qc, "Qalv": Qalv,
        "Vde": Vde, "Vve": Vve, "Vad": Vad, "Vbo": Vbo, "Vbr": Vbr,
        "Vg":  Vg,  "Vh":  Vh,  "Vk":  Vk,  "Vli": Vli,
        "Vlu": Vlu, "Vmu": Vmu, "Vsp": Vsp, "Vre": Vre,
        "Qsk": Qsk, "Qad": Qad, "Qbo": Qbo, "Qbr": Qbr,
        "Qg":  Qg,  "Qh":  Qh,  "Qk":  Qk,  "Qli": Qli,
        "Qmu": Qmu, "Qsp": Qsp, "Qre": Qre, "Qha": Qha,
    }


def compute_partition_coefficients(Kow: float, physio: dict,
                                   canonical_pt: bool = False) -> dict:
    """
    Tissue:blood partition coefficients (Poulin-Theil family).

    canonical_pt=False (DEFAULT): reproduces Simon & Biswas (2024). The paper's
      published coefficients (Kli-b=3.44, Kg-b=4.31, Kre-b=2.16) match this form,
      whose hydrophilic term is (Vnl + 0.7*Vw). This is NOT the textbook Poulin &
      Theil (2002) expression; it under-weights plasma water in the denominator,
      inflating every tissue:blood ratio by ~11-15%. Kept as default because the
      rest of the model (notably kf) is calibrated around these values.
    canonical_pt=True: textbook Poulin & Theil (2002), hydrophilic term
      (Vw + 0.7*Vph). Theoretically correct, but shifts all Ri/b by ~11-15% and
      will NOT reproduce the paper unless kf and related parameters are re-tuned.

    Tissue composition from ICRP 2002 adult male reference.
    """
    # Plasma composition
    Vnlp, Vphp, Vwp = 0.0035, 0.00225, 0.945
    BP = 1.0   # blood:plasma ratio

    # Tissue composition (Vnl, Vph, Vw) — Mathematica exact values
    tissues = {
        "ad":  (0.853,  0.0020, 0.120),
        "bo":  (0.074,  0.0011, 0.439),
        "br":  (0.051,  0.0565, 0.770),
        "g":   (0.0487, 0.0163, 0.718),
        "h":   (0.0115, 0.0166, 0.758),
        "k":   (0.0207, 0.0162, 0.783),
        "li":  (0.0348, 0.0252, 0.751),
        "lu":  (0.003,  0.0090, 0.811),
        "mu":  (0.0238, 0.0072, 0.760),
        "sk":  (0.0284, 0.0111, 0.718),
        "sp":  (0.0201, 0.0198, 0.788),
        "re":  (0.0238, 0.0072, 0.760),   # Mathematica uses Rmu for rest
    }

    if canonical_pt:
        denom = Kow * (Vnlp + 0.3 * Vphp) + (Vwp + 0.7 * Vphp)
        def _num(Vnl, Vph, Vw):
            return Kow * (Vnl + 0.3 * Vph) + (Vw + 0.7 * Vph)
    else:
        # Simon & Biswas (2024) form — reproduces the paper's published Ri/b.
        denom = Kow * (Vnlp + 0.3 * Vphp) + (Vnlp + 0.7 * Vwp)
        def _num(Vnl, Vph, Vw):
            return Kow * (Vnl + 0.3 * Vph) + (Vnl + 0.7 * Vw)

    R = {}
    for name, (Vnl, Vph, Vw) in tissues.items():
        R[name] = (_num(Vnl, Vph, Vw) / denom) * 0.5 * BP

    return R


# ── Convective mass transfer coefficients ─────────────────────────────────────
def compute_hm(Dair_cm2s: float,
               v_during: float = 0.3,
               v_after:  float = 34.0) -> tuple:
    """
    Lewis analogy (Chilton-Colburn) convective mass transfer coefficients.
    Matches Mathematica hm1, hm2 derivation (v1=0.3 m/s, v2=34 m/s).

    Parameters
    ----------
    Dair_cm2s : air diffusivity in cm²/s
    v_during  : air velocity during exposure [m/s]
    v_after   : air velocity after exposure [m/s]  (high = rapid removal)

    Returns
    -------
    hm1, hm2 in dm/hr
    """
    Rhoair = 1.184   # kg/m³
    cp     = 1.005   # kJ/(kg·K)
    alpha  = 22.39e-6  # m²/s  thermal diffusivity of air

    def _hm(v):
        hc  = 10.1 * v ** 0.61                      # heat transfer coeff
        Sc_Pr_ratio = (alpha / (Dair_cm2s * 1e-4)) ** (2.0 / 3.0)
        hm_ms = hc / (1000.0 * Rhoair * cp * Sc_Pr_ratio)  # m/s
        return hm_ms * 10.0 * 3600.0                # dm/hr

    return _hm(v_during), _hm(v_after)
