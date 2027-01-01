"""
ODE system and scipy integrator for the transdermal SVOC PBPK model.

Unit convention: dm, hr, mg, L.

The air gap is treated quasi-steady (equilibrates in <1 s vs 8+ hr exposure),
eliminating N1 stiff ODEs and allowing Radau to converge.

State vector  (n = 14 + 4*N1):
  [0]        Qt    – cumulative transdermal absorption [mg]
  [1]        Qtin  – placeholder
  [2..13]    body compartments [mg/L]:
               Cad Cbo Cbr Cg Ch Ck Cli Clu Cmu Csk Csp Crest
  [i0..i0+N1)  Tcl interior nodes [mg/L clothing]
  [i1..i1+N1)  Tssl interior nodes [mg/L SSL]
  [i2..i2+N1)  Ts  interior nodes [mg/L SC]
  [i3..i3+N1)  Tv  interior nodes [mg/L VE]

Boundary nodes are algebraically eliminated via a 5x5 linear system (Tg_r
is still solved for, but the air gap interior nodes are not integrated).
"""

import numpy as np
from scipy.integrate import solve_ivp

from .oc_matrices import build_oc_matrices
from .parameters import stp, compute_hm

_N_BODY = 14
_BODY_NAMES = ["Cad","Cbo","Cbr","Cg","Ch","Ck",
               "Cli","Clu","Cmu","Csk","Csp","Crest"]


def _layer_slices(N1):
    """Start indices for Tcl, Tssl, Ts, Tv interior blocks."""
    b = _N_BODY
    return b, b+N1, b+2*N1, b+3*N1


def make_transport_params(chem, cloth, physio, R,
                          hg_dm=0.010, hssl_dm=1e-4,
                          hs_dm=2e-4, hv_dm=1e-3,
                          Askin_dm2=8.0,
                          Ccl0_mgL=10e-3, t_exp_hr=8.0,
                          kf_liver=0.0, Vmax_liver=0.0, Km_liver=1.0,
                          fup=1.0,
                          Vmaxsk=0.0, Kmsk=1.0,
                          Kkiel=0.0, Ku=0.0,
                          Vmaxki=0.0, Kmki=1.0,
                          use_alt_dg=False,
                          N1=8, bare_skin=False):
    for _lname, _lval, _widget in [
            ("Air gap",  hg_dm,          "hg"),
            ("SSL",      hssl_dm,        "hssl"),
            ("SC",       hs_dm,          "hs"),
            ("VE",       hv_dm,          "hv"),
            ("Clothing", cloth.get("hcl", 1), "clothing thickness (hcl)"),
    ]:
        if _lval <= 0:
            raise ValueError(
                f"{_lname} thickness must be > 0 (got {_lval*100:.4g} mm). "
                f"Check the {_widget} widget."
            )
    x, A, B, N2 = build_oc_matrices(N1)

    A00 = A[0,    0];    A0r = A[0,    N2-1]
    Ar0 = A[N2-1, 0];   Arr = A[N2-1, N2-1]
    A0i = A[0,    1:N1+1].copy()
    Ari = A[N2-1, 1:N1+1].copy()

    Dair_cm2s = chem["Dair"] / 36.0
    hm1, hm2  = compute_hm(Dair_cm2s)
    Dg = chem.get("Dair_alt", chem["Dair"]) if use_alt_dg else chem["Dair"]

    # Override R["k"] with Mathematica Kveg/Rba formula when Rba is available
    if "Rba" in chem:
        R = dict(R)
        R["k"] = chem["Kveg"] / chem["Rba"]

    return dict(
        N1=N1, N2=N2, x=x, A=A, B=B,
        A00=A00, A0r=A0r, Ar0=Ar0, Arr=Arr, A0i=A0i, Ari=Ari,
        Dcl=cloth["Dcl"],  hcl=cloth["hcl"],
        Dg=Dg,             hg=hg_dm,
        Dssl=chem["Dssl"], hssl=hssl_dm,
        Dsc=chem["Dsc"],   hs=hs_dm,
        Dve=chem["Dve"],   hv=hv_dm,
        Kclg=cloth["Kclg"], Ksslg=chem["Ksslg"],
        Kscssl=chem["Kscssl"], Kvesc=chem["Kvesc"],
        IBF=chem["IBF"], Kb_air=chem["Kb_air"],
        pa_cl=cloth["pa"], qa_cl=cloth["qa"],
        hm1=hm1, hm2=hm2,
        Askin=Askin_dm2, Ccl0=Ccl0_mgL, t_exp=t_exp_hr,
        R=R, physio=physio,
        kf=kf_liver, Vmax=Vmax_liver, Km=Km_liver, fup=fup,
        Vmaxsk=Vmaxsk, Kmsk=Kmsk,
        Kkiel=Kkiel, Ku=Ku, Vmaxki=Vmaxki, Kmki=Kmki,
        bare_skin=bare_skin,
    )


def _solve_bare_skin(Tssl_int, Ts_int, Tv_int, Csk, hm, Ccl0_eff, p):
    """
    3x3 boundary system for bare skin (no clothing, no air gap).
    Convection acts directly on the SSL outer surface.
    Variables: [Tssl_0, Tssl_r, Ts_r].
    """
    A00, A0r, Ar0, Arr = p["A00"], p["A0r"], p["Ar0"], p["Arr"]
    A0i, Ari           = p["A0i"], p["Ari"]
    Ksslg  = p["Ksslg"];  Kscssl = p["Kscssl"];  Kvesc = p["Kvesc"]
    asl = p["Dssl"] / p["hssl"]
    asc = p["Dsc"]  / p["hs"]
    ave = p["Dve"]  / p["hv"]
    N1  = p["N1"]

    Tv_r = Csk   # Mathematica: Tv_N2 = Csk/1 (no partition at VE-dermis)

    M   = np.zeros((3, 3))
    rhs = np.zeros(3)

    # Row 0: outer convective BC — air → SSL surface
    M[0, 0] = asl * A00 - hm / Ksslg
    M[0, 1] = asl * A0r
    rhs[0]  = -hm * Ccl0_eff - asl * (A0i @ Tssl_int)

    # Row 1: flux continuity SSL-right / SC-left
    M[1, 0] = asl * Ar0
    M[1, 1] = asl * Arr - asc * A00 * Kscssl
    M[1, 2] = -asc * A0r
    rhs[1]  = asc * (A0i @ Ts_int) - asl * (Ari @ Tssl_int)

    # Row 2: flux continuity SC-right / VE-left
    M[2, 1] = asc * Ar0 * Kscssl
    M[2, 2] = asc * Arr - ave * A00 * Kvesc
    rhs[2]  = ave * (A0i @ Tv_int) + ave * A0r * Tv_r - asc * (Ari @ Ts_int)

    x_bnd = np.linalg.solve(M, rhs)
    if not np.all(np.isfinite(x_bnd)):
        raise RuntimeError(
            "Bare-skin boundary system returned NaN/inf — check Wsol, Vp, and logKow."
        )
    Tssl_0, Tssl_r, Ts_r = x_bnd

    Tssl_0 = max(Tssl_0, 0.0)
    Tssl_r = max(Tssl_r, 0.0)
    Ts_r   = max(Ts_r,   0.0)

    def _full(left, interior, right):
        return np.concatenate([[left], interior, [right]])

    Tcl_f  = np.zeros(N1 + 2)
    Tg_f   = np.zeros(N1 + 2)
    Tssl_f = _full(Tssl_0,          Tssl_int, Tssl_r)
    Ts_f   = _full(Tssl_r * Kscssl, Ts_int,   Ts_r)
    Tv_f   = _full(Ts_r   * Kvesc,  Tv_int,   Tv_r)
    return Tcl_f, Tg_f, Tssl_f, Ts_f, Tv_f


def solve_boundary_nodes(Tcl_int, Tssl_int, Ts_int, Tv_int,
                         Csk, hm, Ccl0_eff, p):
    """
    5x5 linear system for [Tcl_0, Tcl_r, Tg_r, Tssl_r, Ts_r].
    Air gap interior (Tg_int) treated as quasi-steady = 0.
    Uses Fick's law J = -D/h·dC/dxi throughout.
    """
    if p.get("bare_skin", False):
        return _solve_bare_skin(Tssl_int, Ts_int, Tv_int, Csk, hm, Ccl0_eff, p)

    A00,A0r,Ar0,Arr = p["A00"],p["A0r"],p["Ar0"],p["Arr"]
    A0i,Ari         = p["A0i"],p["Ari"]
    Kclg=p["Kclg"]; Ksslg=p["Ksslg"]; Kscssl=p["Kscssl"]; Kvesc=p["Kvesc"]
    acl=p["Dcl"]/p["hcl"]; ag=p["Dg"]/p["hg"]
    asl=p["Dssl"]/p["hssl"]; asc=p["Dsc"]/p["hs"]; ave=p["Dve"]/p["hv"]

    # Sanity-check transport coefficients before building the matrix
    _coeff_names = ["acl","ag","asl","asc","ave","Kclg","Ksslg","Kscssl","Kvesc"]
    _coeff_vals  = [ acl,  ag,  asl,  asc,  ave,  Kclg,  Ksslg,  Kscssl,  Kvesc]
    _bad = [(n, v) for n, v in zip(_coeff_names, _coeff_vals) if not np.isfinite(v)]
    if _bad:
        msg = ", ".join(f"{n}={v}" for n, v in _bad)
        raise RuntimeError(
            f"Non-finite transport coefficient(s): {msg}. "
            "Check layer thicknesses (hcl/hg/hssl/hs/hv), Kclg override, and chemical properties."
        )

    Tv_r = Csk   # Mathematica: Tv_N2 = Csk/1 (no partition at VE-dermis)

    M   = np.zeros((5, 5))
    rhs = np.zeros(5)

    # Row 0: outer convective BC  J=-D/h·dC/dxi  →  -acl*(A@Tcl)[0] = hm*(Ccl0-Tcl_0/Kclg)
    M[0,0] = acl*A00 - hm/Kclg
    M[0,1] = acl*A0r
    rhs[0] = -hm*Ccl0_eff - acl*(A0i @ Tcl_int)

    # Row 1: flux continuity Tcl-right / Tg-left
    # Air gap is quasi-steady → linear profile → J_gap = ag*(Tcl_r/Kclg - Tg_r)
    # Set J_cl_right = J_gap:  -acl*(A@Tcl)[N2-1] = ag*(Tcl_r/Kclg - Tg_r)
    M[1,0] = acl*Ar0
    M[1,1] = acl*Arr + ag/Kclg
    M[1,2] = -ag
    rhs[1] = -acl*(Ari @ Tcl_int)

    # Row 2: flux continuity Tg-right / Tssl-left
    # J_gap = ag*(Tcl_r/Kclg - Tg_r) = J_ssl = -asl*(A@Tssl)[0]
    # → -asl*(A@Tssl)[0] = ag*(Tcl_r/Kclg - Tg_r)
    # Tssl-left BC: Tssl_0 = Tg_r * Ksslg → flux continuity
    M[2,1] = ag / Kclg
    M[2,2] = asl*A00*Ksslg - ag
    M[2,3] = asl*A0r
    rhs[2] = -asl*(A0i @ Tssl_int)

    # Row 3: flux continuity Tssl-right / Ts-left
    M[3,2] = asl*Ar0*Ksslg
    M[3,3] = asl*Arr - asc*A00*Kscssl
    M[3,4] = -asc*A0r
    rhs[3] = asc*(A0i @ Ts_int) - asl*(Ari @ Tssl_int)

    # Row 4: flux continuity Ts-right / Tv-left
    M[4,3] = asc*Ar0*Kscssl
    M[4,4] = asc*Arr - ave*A00*Kvesc
    rhs[4] = ave*(A0i @ Tv_int) + ave*A0r*Tv_r - asc*(Ari @ Ts_int)

    # Check rhs separately — non-finite here means state variables (Csk, Tcl_int…) went NaN
    if not np.all(np.isfinite(rhs)):
        bad_rhs = [(i, rhs[i]) for i in range(len(rhs)) if not np.isfinite(rhs[i])]
        msg = ", ".join(f"rhs[{i}]={v:.3g}" for i, v in bad_rhs)
        raise RuntimeError(
            f"Non-finite in boundary RHS: {msg}. "
            f"Csk={Csk:.3g}  Tcl_int={np.array2string(Tcl_int, precision=3)}  "
            f"Tssl_int={np.array2string(Tssl_int, precision=3)}"
        )

    x_bnd = np.linalg.solve(M, rhs)
    if not np.all(np.isfinite(x_bnd)):
        raise RuntimeError(
            f"linalg.solve returned NaN/inf (near-singular matrix, cond={np.linalg.cond(M):.2e}). "
            f"Kwg check: Kclg={Kclg:.3g}, Ksslg={Ksslg:.3g}."
        )
    Tcl_0, Tcl_r, Tg_r, Tssl_r, Ts_r = x_bnd
    Tssl_0 = Tg_r * Ksslg

    Tcl_0  = max(Tcl_0,  0.0)
    Tcl_r  = max(Tcl_r,  0.0)
    Tg_r   = max(Tg_r,   0.0)
    Tssl_0 = max(Tssl_0, 0.0)
    Tssl_r = max(Tssl_r, 0.0)
    Ts_r   = max(Ts_r,   0.0)

    def _full(left, interior, right):
        return np.concatenate([[left], interior, [right]])

    Tcl_f  = _full(Tcl_0,         Tcl_int,  Tcl_r)
    Tg_f   = _full(Tcl_r/Kclg,   np.zeros(p["N1"]), Tg_r)
    Tssl_f = _full(Tssl_0,        Tssl_int, Tssl_r)
    Ts_f   = _full(Tssl_r*Kscssl, Ts_int,   Ts_r)
    Tv_f   = _full(Ts_r*Kvesc,    Tv_int,   Tv_r)

    return Tcl_f, Tg_f, Tssl_f, Ts_f, Tv_f


def _safe_nonneg(arr):
    """Clamp to [0, ∞), replacing any inf/nan with 0.
    Handles scipy's numerical-Jacobian perturbations that overshoot to inf."""
    return np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)


def ode_rhs(t, y, p):
    N1 = p["N1"]
    i0, i1, i2, i3 = _layer_slices(N1)

    Qt = y[0]
    # Guard body compartments — scipy's num_jac may perturb one to inf
    y_body = np.where(np.isfinite(y[2:14]), y[2:14], 0.0)
    Cad,Cbo,Cbr,Cg,Ch,Ck,Cli,Clu,Cmu,Csk,Csp,Crest = y_body

    Tcl_int  = _safe_nonneg(y[i0:i0+N1])
    Tssl_int = _safe_nonneg(y[i1:i1+N1])
    Ts_int   = _safe_nonneg(y[i2:i2+N1])
    Tv_int   = _safe_nonneg(y[i3:i3+N1])

    physio = p["physio"]; R = p["R"]
    Qc=physio["Qc"]; Qalv=physio["Qalv"]
    Qsk=physio["Qsk"]; Qad=physio["Qad"]; Qbo=physio["Qbo"]
    Qbr=physio["Qbr"]; Qg=physio["Qg"];   Qh=physio["Qh"]
    Qk=physio["Qk"];   Qli=physio["Qli"]; Qmu=physio["Qmu"]
    Qsp=physio["Qsp"]; Qre=physio["Qre"]; Qha=physio["Qha"]
    Vde=physio["Vde"]; Vve=physio["Vve"]; Vad=physio["Vad"]; Vbo=physio["Vbo"]
    Vbr=physio["Vbr"]; Vg=physio["Vg"];   Vh=physio["Vh"]
    Vk=physio["Vk"];   Vli=physio["Vli"]; Vlu=physio["Vlu"]
    Vmu=physio["Vmu"]; Vsp=physio["Vsp"]; Vre=physio["Vre"]

    Rad=R["ad"]; Rbo=R["bo"]; Rbr=R["br"]; Rg=R["g"]
    Rh=R["h"];   Rk=R["k"];   Rli=R["li"]; Rlu=R["lu"]
    Rmu=R["mu"]; Rsk=R["sk"]; Rsp=R["sp"]; Rre=R["re"]

    # Mixed venous (liver venous outflow replaces gut+spleen direct)
    Cv = (Qsk*Csk/Rsk + Qad*Cad/Rad + Qbo*Cbo/Rbo + Qbr*Cbr/Rbr
          + Qli*Cli/Rli + Qh*Ch/Rh + Qk*Ck/Rk
          + Qmu*Cmu/Rmu + Qre*Crest/Rre) / Qc

    Ca = Qc * Cv / (Qalv / p["Kb_air"] + Qc)

    # Exposure switch — use pre-set flag when the solve is split at t_exp,
    # otherwise fall back to stp() for backward compatibility.
    _exp_on = p.get("_exposure_on", None)
    if _exp_on is None:
        s = stp(t, p["t_exp"])
        hm       = p["hm1"]*(1.0-s) + p["hm2"]*s
        Ccl0_eff = p["Ccl0"]*(1.0-s)
    elif _exp_on:
        hm       = p["hm1"]
        Ccl0_eff = p["Ccl0"]
    else:
        hm       = p["hm2"]
        Ccl0_eff = 0.0

    Tcl_f, Tg_f, Tssl_f, Ts_f, Tv_f = solve_boundary_nodes(
        Tcl_int, Tssl_int, Ts_int, Tv_int, Csk, hm, Ccl0_eff, p)

    A=p["A"]; B=p["B"]; N2=p["N2"]
    Dcl,hcl=p["Dcl"],p["hcl"]
    Dssl,hssl=p["Dssl"],p["hssl"]
    Dsc,hs=p["Dsc"],p["hs"]
    Dve,hv=p["Dve"],p["hv"]
    IBF=p["IBF"]; pa_cl=p["pa_cl"]; qa_cl=p["qa_cl"]

    # PDE interior derivatives
    if p.get("bare_skin", False):
        dTcl_dt = np.zeros(N1)
    else:
        dTcl_dt  = (Dcl/hcl**2)  * (B@Tcl_f)[1:N1+1]  / (1.0 + pa_cl/(1.0+qa_cl*Tcl_int)**2)
    dTssl_dt = (Dssl/hssl**2) * (B@Tssl_f)[1:N1+1]
    dTs_dt   = (Dsc/hs**2)   * (B@Ts_f)[1:N1+1]   / (1.0 + IBF)
    Vmaxsk   = p.get("Vmaxsk", 0.0); Kmsk = p.get("Kmsk", 1.0)
    dTv_dt   = ((Dve/hv**2)  * (B@Tv_f)[1:N1+1]
                - Vmaxsk * Tv_int / (Kmsk + Tv_int))

    # Transdermal flux into dermis [mg/hr]
    Jde = -(Dve/hv) * (A@Tv_f)[N2-1] * p["Askin"]

    # Liver metabolism. kf comes from httk CLint, an intrinsic (unbound-basis)
    # clearance, so the first-order term is driven by the UNBOUND liver
    # concentration fup*(Cli/Rli). Cli/Rli is the TOTAL blood-equivalent conc.
    # fup defaults to 1.0 in make_transport_params (no correction) for backward
    # compatibility; the app supplies the resolved value via resolve_fup().
    #
    # CAVEAT: only multiply by fup when kf is the httk/CLint-derived value. If kf
    # was instead hand-fit to observed data, fup is already folded in and this
    # would double-count. MM_rate is left on the total-blood basis on purpose —
    # give it fup only if Vmax/Km were determined on an unbound basis.
    fup      = p.get("fup", 1.0)
    Cli_free = max(Cli/Rli, 0.0)      # total blood-equivalent liver conc [mg/L]
    MM_rate  = p["Vmax"]*Cli_free/(p["Km"]+Cli_free) if p["Vmax"]>0 else 0.0
    FO_rate  = p["kf"]*fup*Cli_free*Vli   # x fup: CLint acts on unbound conc; mg/hr

    dydt = np.empty(len(y))
    dydt[0]  = Jde          # Qt
    dydt[1]  = 0.0          # Qtin placeholder
    dydt[2]  = Qad*(Ca-Cad/Rad)/Vad
    dydt[3]  = Qbo*(Ca-Cbo/Rbo)/Vbo
    dydt[4]  = Qbr*(Ca-Cbr/Rbr)/Vbr
    dydt[5]  = Qg*(Ca-Cg/Rg)/Vg
    dydt[6]  = Qh*(Ca-Ch/Rh)/Vh
    Kkiel = p.get("Kkiel", 0.0); Ku = p.get("Ku", 0.0)
    Vmaxki = p.get("Vmaxki", 0.0); Kmki = p.get("Kmki", 1.0)
    dydt[7]  = (Qk*(Ca-Ck/Rk) - Kkiel*Ck*Vk/Rk - Ku*Ck*Vk/Rk
                - Vmaxki*Ck/(Kmki*Rk+Ck)) / Vk
    dydt[8]  = (Qha*Ca + Qg*Cg/Rg + Qsp*Csp/Rsp - Qli*Cli/Rli - MM_rate - FO_rate)/Vli
    dydt[9]  = Qc*(Cv-Clu/Rlu)/Vlu
    dydt[10] = Qmu*(Ca-Cmu/Rmu)/Vmu
    dydt[11] = (Qsk*(Ca-Csk/Rsk) + Jde) / Vde   # Mathematica: Vd only
    dydt[12] = Qsp*(Ca-Csp/Rsp)/Vsp
    dydt[13] = Qre*(Ca-Crest/Rre)/Vre
    dydt[i0:i0+N1] = dTcl_dt
    dydt[i1:i1+N1] = dTssl_dt
    dydt[i2:i2+N1] = dTs_dt
    dydt[i3:i3+N1] = dTv_dt
    return dydt


def make_y0(N1=8):
    return np.zeros(_N_BODY + 4*N1)



# ── Solver method with automatic fallback ──────────────────────────────────────
# LSODA auto-switches between Adams (non-stiff) and BDF (stiff); on this ODE system
# it is 20-200x faster than Radau with identical results (verified to 4 decimals on
# the JSP/DEP paper scenario, the app-default scenario and DEHP). Radau is kept as
# an automatic fallback for robustness if LSODA ever fails to converge.
_SOLVE_METHODS = ("LSODA", "Radau")

def _solve_ode(rhs, t_span, y0, args, t_eval, rtol, atol_vec, first_step, phase):
    last_msg = "no attempt"
    for _method in _SOLVE_METHODS:
        kw = dict(method=_method, t_eval=t_eval, rtol=rtol, atol=atol_vec,
                  dense_output=False)
        if first_step is not None:
            kw["first_step"] = first_step
        try:
            sol = solve_ivp(rhs, t_span, y0, args=args, **kw)
        except Exception as exc:
            last_msg = str(exc)
            continue
        if sol.success:
            return sol
        last_msg = sol.message
    raise RuntimeError(f"Solver failed ({phase}): {last_msg}")

def run_simulation(p, t_end_hr=None, t_points=500, rtol=1e-6, atol=1e-9):
    N1    = p["N1"]
    y0    = make_y0(N1)
    t_exp = p["t_exp"]
    if t_end_hr is None:
        t_end_hr = 3.0*t_exp

    # first_step hint: always base on the fastest layer timescale (SSL or clothing).
    # For low-volatility chemicals, Kclg is huge → Dcl is tiny → tau_cl >> tau_ssl.
    # Without this hint, scipy auto-selects a huge h₀ that causes Newton non-convergence.
    tau_ssl = p["hssl"] ** 2 / p["Dssl"]        # SSL equilibration time [hr]
    if not p.get("bare_skin", False) and p.get("Dcl", 0) > 0:
        tau_cl     = p["hcl"] ** 2 / p["Dcl"]
        first_step = min(tau_cl, tau_ssl) * 0.1
    else:
        first_step = tau_ssl * 0.1
    first_step = min(first_step, 0.1)            # cap at 6 min

    # Vector atol: scale SSL interior nodes to the expected maximum SSL concentration.
    # When Ksslg is large (low-volatility / wrong-Vp), Tssl can reach Ksslg×Ccl0 >> 1,
    # but Tssl_int starts at 0. With scalar atol=1e-9 the solver takes thousands of
    # atol-dominated steps during the initial transient. Matching atol to the expected
    # scale lets rtol dominate throughout and cuts runtime by 10-100×.
    i0, i1, i2, i3 = _layer_slices(N1)
    n_states = _N_BODY + 4 * N1
    atol_vec = np.full(n_states, atol)
    if p.get("bare_skin", False):
        tssl_scale = p["Ksslg"] * p["Ccl0"]          # bare skin: air→SSL direct
    else:
        tssl_scale = (p["Ksslg"] / p["Kclg"]) * p["Ccl0"]  # clothed: air→gap→SSL
    atol_vec[i1:i1+N1] = max(atol, rtol * tssl_scale)

    # Split at t_exp so the RHS is smooth within each phase (no Heaviside discontinuity).
    # Radau grinds for many minutes when trying to step across the sharp on/off boundary.
    if t_exp > 0 and t_exp < t_end_hr:
        frac1 = t_exp / t_end_hr
        n1    = max(3, round(t_points * frac1))
        n2    = max(3, t_points - n1 + 1)   # +1 so t_exp appears in both phases

        p1 = dict(p, _exposure_on=True)
        p2 = dict(p, _exposure_on=False)

        t_eval1 = np.linspace(0.0, t_exp, n1)
        sol1 = _solve_ode(ode_rhs, [0.0, t_exp], y0, (p1,), t_eval1,
                          rtol, atol_vec, first_step, "exposure phase")

        t_eval2 = np.linspace(t_exp, t_end_hr, n2)
        sol2 = _solve_ode(ode_rhs, [t_exp, t_end_hr], sol1.y[:, -1], (p2,), t_eval2,
                          rtol, atol_vec, None, "washout phase")

        # Merge — drop the duplicate t_exp row from phase 2
        t = np.concatenate([sol1.t, sol2.t[1:]])
        y = np.concatenate([sol1.y, sol2.y[:, 1:]], axis=1)
    else:
        t_eval = np.linspace(0.0, t_end_hr, t_points)
        sol = _solve_ode(ode_rhs, [0.0, t_end_hr], y0, (p,), t_eval,
                         rtol, atol_vec, first_step, "single phase")
        t = sol.t; y = sol.y

    physio=p["physio"]; R=p["R"]
    Qc=physio["Qc"]; Qalv=physio["Qalv"]
    Qsk=physio["Qsk"]; Qad=physio["Qad"]; Qbo=physio["Qbo"]
    Qbr=physio["Qbr"]; Qli=physio["Qli"]; Qh=physio["Qh"]
    Qk=physio["Qk"];   Qmu=physio["Qmu"]; Qre=physio["Qre"]

    Cv_t = (Qsk*y[11]/R["sk"] + Qad*y[2]/R["ad"] + Qbo*y[3]/R["bo"]
            + Qbr*y[4]/R["br"] + Qli*y[8]/R["li"] + Qh*y[6]/R["h"]
            + Qk*y[7]/R["k"]   + Qmu*y[10]/R["mu"] + Qre*y[13]/R["re"]) / Qc
    Ca_t = Qc*Cv_t / (Qalv/p["Kb_air"] + Qc)

    return dict(t=t, y=y, Qt=y[0], Ca=Ca_t, Cv=Cv_t, Csk=y[11],
                body=dict(zip(_BODY_NAMES,[y[2+k] for k in range(12)])),
                success=True)
