"""
PubChem REST API lookup for physicochemical properties.

Returns a dict with keys used by solver/parameters.py:
  MW, logKow, Vp_Pa, Wsol_mgL, H_atm_m3_mol (may be None),
  pKa, nc, nh, nn, no, nring, iupac_name, cid
"""

import os
import re
import urllib.request
import urllib.parse
import json

_HTTK_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              '..', 'data', 'chemical_database_httk.json')
_httk_norm: dict | None = None
_httk_cas:  dict | None = None


def _httk_normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r'\s*\([^)]*\)', '', s)  # strip parenthetical suffixes like "(dep)"
    s = re.sub(r'[\s\-,]', '', s)       # remove spaces, hyphens, commas
    return s


def _load_httk() -> None:
    global _httk_norm, _httk_cas
    if _httk_norm is not None:
        return
    _httk_norm = {}
    _httk_cas  = {}
    try:
        with open(_HTTK_DB_PATH) as f:
            db = json.load(f)
    except Exception:
        return
    for name, entry in db.items():
        _httk_norm[_httk_normalize(name)] = entry
        cas = (entry.get('cas') or '').strip()
        if cas:
            _httk_cas[cas] = entry


_HTTK_HPGL = 117.0   # million hepatocytes per gram liver (httk human default)
_HTTK_LHEN_RT = 0.0821 * 298.15 / 1000.0
# httk 'lhen' is log10 of the dimensionless air/water partition ratio Kaw.
# H [atm·m³/mol] = Kaw · R·T, with R·T = 0.0821 atm·L/(mol·K) · 298.15 K / 1000 L/m³.


def clint_to_kf(clint_human: float | None) -> float:
    """Convert httk CLint (µL/min/10^6 hepatocytes) to liver kf (hr^-1) for the ODE."""
    if not clint_human:
        return 0.0
    return clint_human * _HTTK_HPGL * 60.0 / 1000.0


def lookup_httk(name: str, cas: str | None = None) -> dict | None:
    """
    Search the bundled httk database by name or CAS.
    Returns {'clint_human', 'fup_human', 'kf_estimated'} or None if not found.
    The dict also carries, when the DB entry has them: 'cas', 'MW', 'logKow',
    'Vp_Pa', 'Wsol_mgL', 'lhen' and 'H_atm_m3_mol' (Henry, converted from lhen),
    so the offline database can act as a physicochemical fallback.
    """
    _load_httk()
    entry = None
    if cas:
        entry = _httk_cas.get(cas.strip())
    if entry is None:
        entry = _httk_norm.get(_httk_normalize(name))
    if entry is None:
        return None
    clint = entry.get('clint_human')
    out = {
        'clint_human':  clint,
        'fup_human':    entry.get('fup_human'),
        'kf_estimated': clint_to_kf(clint),
        'cas':          entry.get('cas'),
    }
    if entry.get('mw')        is not None: out['MW']       = float(entry['mw'])
    if entry.get('lkow')      is not None: out['logKow']   = float(entry['lkow'])
    if entry.get('vp_pa')     is not None: out['Vp_Pa']    = float(entry['vp_pa'])
    if entry.get('wsol_mg_l') is not None: out['Wsol_mgL'] = float(entry['wsol_mg_l'])
    if entry.get('lhen')      is not None:
        out['lhen'] = float(entry['lhen'])
        out['H_atm_m3_mol'] = (10.0 ** out['lhen']) * _HTTK_LHEN_RT
    return out


def httk_physchem(name: str, cas: str | None = None) -> dict | None:
    """
    Offline physicochemical fallback from the bundled httk database.
    Returns a dict with whichever of {'MW', 'logKow', 'Vp_Pa', 'Wsol_mgL',
    'H_atm_m3_mol', 'cas'} the DB entry carries, or None if the chemical
    is not in the database. Never touches the network.
    """
    _load_httk()
    entry = None
    if cas:
        entry = _httk_cas.get(cas.strip())
    if entry is None:
        entry = _httk_norm.get(_httk_normalize(name))
    if entry is None:
        return None
    out = {}
    if entry.get('mw')        is not None: out['MW']       = float(entry['mw'])
    if entry.get('lkow')      is not None: out['logKow']   = float(entry['lkow'])
    if entry.get('vp_pa')     is not None: out['Vp_Pa']    = float(entry['vp_pa'])
    if entry.get('wsol_mg_l') is not None: out['Wsol_mgL'] = float(entry['wsol_mg_l'])
    if entry.get('lhen')      is not None:
        out['H_atm_m3_mol'] = (10.0 ** float(entry['lhen'])) * _HTTK_LHEN_RT
    if entry.get('cas'):
        out['cas'] = entry['cas']
    return out or None


_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_PROP = "MolecularWeight,XLogP,CanonicalSMILES,IUPACName,MolecularFormula"


def _get(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def _search_cid(name: str) -> int | None:
    """Resolve a chemical name/CAS to a PubChem CID."""
    enc = urllib.parse.quote(name)
    data = _get(f"{_BASE}/compound/name/{enc}/cids/JSON")
    if data and "IdentifierList" in data:
        ids = data["IdentifierList"].get("CID", [])
        return ids[0] if ids else None
    return None


def _get_props(cid: int) -> dict:
    data = _get(f"{_BASE}/compound/cid/{cid}/property/{_PROP}/JSON")
    if data is None:
        return {}
    props = data.get("PropertyTable", {}).get("Properties", [{}])[0]
    return props


def _count_atoms(formula: str) -> dict:
    """
    Parse a molecular formula string into element counts.
    Returns {C, H, N, O} counts (others ignored).
    """
    counts = {"C": 0, "H": 0, "N": 0, "O": 0}
    for m in re.finditer(r"([A-Z][a-z]?)(\d*)", formula):
        el  = m.group(1)
        num = int(m.group(2)) if m.group(2) else 1
        if el in counts:
            counts[el] += num
    return counts


def _count_rings(smiles: str) -> int:
    """
    Estimate ring count from SMILES ring-closure labels. Each ring opens and
    closes with the same label, so the number of rings is (label occurrences)/2.
    Bracket atoms are stripped first so isotopes/charges (e.g. [13C], [nH+]) are
    not mistaken for ring labels; %nn handles two-digit closures.
    """
    s = re.sub(r"\[[^\]]*\]", "", smiles)      # drop bracketed atoms
    n_two = len(re.findall(r"%\d\d", s))       # two-digit ring closures
    s = re.sub(r"%\d\d", "", s)
    n_one = len(re.findall(r"\d", s))          # remaining single-digit closures
    return (n_one + n_two) // 2


_T25_RE = re.compile(r'\b25\s*°?\s*C\b', re.IGNORECASE)   # matches 25C, 25 C, 25°C, 25 °C


_VP_RE = re.compile(
    r"([\d.]+(?:[eE][+\-]?\d+)?)"   # number in standard form (2.1e-3, 94.8, 60)
    r"\s*"
    r"(mm\s*Hg|torr|Pa|kPa|atm)",   # unit — mm Hg with optional space
    re.IGNORECASE,
)


def _parse_vp_string(sv: str) -> float | None:
    """Extract a vapor pressure in Pa from a PubChem annotation string."""
    # Normalize "2.1X10-3" → "2.1e-3" (PubChem uses ×10 notation)
    sv = re.sub(r"(\d)\s*[Xx×]\s*10([+\-]\d)", r"\1e\2", sv)
    # Strip thousands commas: "13,200" → "13200"
    sv = re.sub(r"(\d),(\d)", r"\1\2", sv)
    # Strip brackets so "[mmHg]" becomes "mmHg"
    sv = sv.replace("[", " ").replace("]", " ")
    m = _VP_RE.search(sv)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2).lower().replace(" ", "")
    if unit in ("mmhg", "torr"): return v * 133.322
    if unit == "pa":             return v
    if unit == "kpa":            return v * 1000.0
    if unit == "atm":            return v * 101325.0
    return None


def _collect_vp_strings(sec: dict, out: list) -> None:
    """Recursively collect all (string, is_25C) tuples from Vapor Pressure sections."""
    if "Vapor" in sec.get("TOCHeading", ""):
        for info in sec.get("Information", []):
            sv = info.get("Value", {}).get("StringWithMarkup", [{}])[0].get("String", "")
            if sv:
                out.append(sv)
    for sub in sec.get("Section", []):
        _collect_vp_strings(sub, out)


def _get_vapor_pressure(cid: int) -> float | None:
    """
    Fetch experimental or predicted vapor pressure from PubChem annotations.
    Prefers entries explicitly at 25 °C; falls back to the first parseable value.
    Returns value in Pa, or None if unavailable.
    """
    data = _get(
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}"
        f"/JSON?heading=Vapor+Pressure"
    )
    if data is None:
        return None
    try:
        strings: list[str] = []
        for sec in data["Record"]["Section"]:
            _collect_vp_strings(sec, strings)

        # First pass: entry explicitly at 25 °C
        for sv in strings:
            if _T25_RE.search(sv):
                v = _parse_vp_string(sv)
                if v is not None:
                    return v

        # Second pass: any parseable entry
        for sv in strings:
            v = _parse_vp_string(sv)
            if v is not None:
                return v
    except Exception:
        pass
    return None


_WSOL_RE = re.compile(
    r"([\d.]+(?:[eE][+\-]?\d+)?)"
    r"\s*(mg/[Ll]|g/[Ll]|mg/mL|g/100\s*mL|g/100\s*g)",
    re.IGNORECASE,
)


def _parse_wsol_string(sv: str) -> float | None:
    """Extract water solubility in mg/L from a PubChem annotation string."""
    sv = re.sub(r"(\d)\s*[Xx×]\s*10([+\-]\d)", r"\1e\2", sv)
    # Strip thousands commas: "13,200" → "13200"
    sv = re.sub(r"(\d),(\d)", r"\1\2", sv)
    sv = sv.replace("[", " ").replace("]", " ")
    m = _WSOL_RE.search(sv)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2).lower().replace(" ", "")
    if unit == "g/l":               return v * 1000.0
    if unit == "mg/ml":             return v * 1000.0
    if unit in ("g/100ml", "g/100g"): return v * 10000.0
    return v   # mg/L


def _collect_wsol_strings(sec: dict, out: list) -> None:
    """Recursively collect all solubility annotation strings."""
    heading = sec.get("TOCHeading", "")
    if "Solubility" in heading and "log" not in heading.lower():
        for info in sec.get("Information", []):
            sv = info.get("Value", {}).get("StringWithMarkup", [{}])[0].get("String", "")
            if sv:
                out.append(sv)
    for sub in sec.get("Section", []):
        _collect_wsol_strings(sub, out)


def _get_water_solubility(cid: int) -> float | None:
    """
    Fetch experimental water solubility from PubChem.
    Prefers entries explicitly at 25 °C; falls back to the first parseable value.
    Returns mg/L or None.
    """
    data = _get(
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}"
        f"/JSON?heading=Solubility"
    )
    if data is None:
        return None
    try:
        strings: list[str] = []
        for sec in data["Record"]["Section"]:
            _collect_wsol_strings(sec, strings)

        # First pass: entry explicitly at 25 °C
        for sv in strings:
            if _T25_RE.search(sv):
                v = _parse_wsol_string(sv)
                if v is not None:
                    return v

        # Second pass: any parseable entry
        for sv in strings:
            v = _parse_wsol_string(sv)
            if v is not None:
                return v
    except Exception:
        pass
    return None


# ── (1) SVOC domain-of-applicability check ────────────────────────────────────
# The model is validated for semivolatile organics (phthalates: Vp ~1e-3..1 Pa,
# logKow ~2.4..4.5). Outside this band the air-partition pathway and the Kow-based
# skin/fabric/cellulose correlations are extrapolations, not predictions.
SVOC_VP_MIN_PA  = 1e-5   # below: effectively nonvolatile — air-to-skin pathway negligible
SVOC_VP_MAX_PA  = 10.0   # above: volatile (VOC) regime
SVOC_LOGKOW_MIN = 0.0    # below: very hydrophilic — skin-lipid correlations invalid
SVOC_LOGKOW_MAX = 6.0    # above: superlipophilic — correlations extrapolated


def svoc_domain_check(logKow=None, Vp_Pa=None) -> dict:
    """
    Flag chemicals outside the semivolatile window the model was validated on.
    Returns {'in_domain': bool, 'flags': [human-readable str, ...]}.
    Intended for a visible warning on the chem card, NOT to block a run.
    """
    flags = []
    if Vp_Pa is not None:
        if Vp_Pa < SVOC_VP_MIN_PA:
            flags.append(
                f"Vapor pressure {Vp_Pa:.2g} Pa is below the SVOC floor "
                f"({SVOC_VP_MIN_PA:g} Pa): effectively nonvolatile, so the air-to-skin "
                f"pathway this model computes is negligible. Results not meaningful.")
        elif Vp_Pa > SVOC_VP_MAX_PA:
            flags.append(
                f"Vapor pressure {Vp_Pa:.2g} Pa is above the SVOC ceiling "
                f"({SVOC_VP_MAX_PA:g} Pa): volatile (VOC) regime, outside validation.")
    if logKow is not None:
        if logKow < SVOC_LOGKOW_MIN:
            flags.append(
                f"log Kow {logKow:.2f} < {SVOC_LOGKOW_MIN:g}: very hydrophilic; the "
                f"Kow-based skin/fabric partition correlations are not valid here.")
        elif logKow > SVOC_LOGKOW_MAX:
            flags.append(
                f"log Kow {logKow:.2f} > {SVOC_LOGKOW_MAX:g}: highly lipophilic; "
                f"partition correlations are extrapolated.")
    return {"in_domain": len(flags) == 0, "flags": flags}


# ── (2) EPA CompTox / CCTE OPERA fallback ─────────────────────────────────────
# Fills Vp / Wsol / logKow / Henry / pKa when PubChem's annotation scrape returns
# nothing, using OPERA QSAR predictions. Requires a free CCTE API key
# (https://api-ccte.epa.gov/docs/), read from the CCTE_API_KEY env var or passed
# explicitly. Returns {} when no key is set, so the app degrades to PubChem-only.
#
# VERIFY LOCALLY: the endpoint paths and JSON field names below are written to the
# CCTE API as documented, but confirm them with one live call and adjust _CCTE_KEYS
# / the unit assumptions if the schema differs. Every failure path returns None/{}
# and never raises, so a wrong guess degrades gracefully rather than breaking a run.
_CCTE_BASE = "https://api-ccte.epa.gov"

# OPERA reports these as base-10 logs; units assumed here (confirm against your key):
#   LogVP  -> log10(mmHg) ;  LogWS -> log10(mol/L) ;  LogHL -> log10(atm·m3/mol)
# First matching key in each list wins (CCTE/OPERA naming varies by endpoint).
_CCTE_KEYS = {
    "logKow":  ["octanolWaterPartition", "logP", "logKow", "LogP_pred"],
    "logVP":   ["vaporPressure", "logVP", "LogVP_pred"],
    "logWS":   ["waterSolubility", "logWS", "LogWS_pred"],
    "logHL":   ["henrysLawConstant", "logHL", "LogHL_pred"],
    "pKa":     ["pkaAcidic", "pKa_a", "ionizationAcidic", "pKa_a_pred"],
}


def _ccte_get(path: str, api_key: str) -> dict | list | None:
    req = urllib.request.Request(_CCTE_BASE + path,
                                 headers={"x-api-key": api_key, "accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def _first(d: dict, keys: list):
    for k in keys:
        v = d.get(k)
        if v is not None:
            return v
    return None


def lookup_comptox(name: str, mw: float | None = None,
                   api_key: str | None = None) -> dict:
    """
    OPERA-predicted properties from EPA CompTox/CCTE, plus identity fields so this
    can stand alone when PubChem fails to resolve a name.

    Returns a dict with any of {MW, formula, smiles, casrn, logKow, Vp_Pa,
    Wsol_mgL, H_atm_m3_mol, pKa} that resolve; missing keys are absent.
    Disabled (returns {}) without an API key. Accepts a name OR a CAS number.
    """
    api_key = api_key or os.environ.get("CCTE_API_KEY") or os.environ.get("COMPTOX_API_KEY")
    if not api_key:
        return {}

    # name or CAS -> DTXSID (the 'equal' endpoint matches names and CAS numbers)
    hit = _ccte_get(f"/chemical/search/equal/{urllib.parse.quote(name)}", api_key)
    dtxsid = None
    if isinstance(hit, list) and hit:
        dtxsid = hit[0].get("dtxsid") or hit[0].get("dtxSid")
    elif isinstance(hit, dict):
        dtxsid = hit.get("dtxsid") or hit.get("dtxSid")
    if not dtxsid:
        return {}

    out = {}

    # identity: MW, formula, SMILES, CAS (lets CompTox seed a from-scratch lookup)
    detail = _ccte_get(f"/chemical/detail/search/by-dtxsid/{dtxsid}", api_key)
    if isinstance(detail, dict):
        mw_ct = (detail.get("averageMass") or detail.get("molecularWeight")
                 or detail.get("monoisotopicMass"))
        if mw_ct:
            try:
                out["MW"] = float(mw_ct)
            except (TypeError, ValueError):
                pass
        formula = detail.get("molFormula") or detail.get("molecularFormula")
        if formula:
            out["formula"] = formula
        smiles = detail.get("smiles") or detail.get("canonicalSmiles")
        if smiles:
            out["smiles"] = smiles
        cas = detail.get("casrn")
        if cas:
            out["casrn"] = cas
        pref = detail.get("preferredName")
        if pref:
            out["name"] = pref

    mw_for_ws = out.get("MW") or mw   # prefer CCTE MW, fall back to caller's

    # predicted (OPERA) properties
    props = _ccte_get(f"/chemical/property/predicted/by-dtxsid/{dtxsid}", api_key)
    flat = {}
    if isinstance(props, list):
        for p in props:
            n = p.get("propertyName") or p.get("name")
            v = p.get("value")
            if n is not None and v is not None:
                flat[n] = v
    elif isinstance(props, dict):
        flat = props

    logKow = _first(flat, _CCTE_KEYS["logKow"])
    if logKow is not None:
        out["logKow"] = float(logKow)
    logVP = _first(flat, _CCTE_KEYS["logVP"])
    if logVP is not None:
        out["Vp_Pa"] = (10.0 ** float(logVP)) * 133.322     # log10(mmHg) -> Pa
    logWS = _first(flat, _CCTE_KEYS["logWS"])
    if logWS is not None and mw_for_ws:
        out["Wsol_mgL"] = (10.0 ** float(logWS)) * float(mw_for_ws) * 1000.0  # log10(mol/L)->mg/L
    logHL = _first(flat, _CCTE_KEYS["logHL"])
    if logHL is not None:
        out["H_atm_m3_mol"] = 10.0 ** float(logHL)           # log10(atm·m3/mol)
    pKa = _first(flat, _CCTE_KEYS["pKa"])
    if pKa is not None:
        try:
            out["pKa"] = float(pKa)
        except (TypeError, ValueError):
            pass
    return out


def _merge_comptox(result: dict, ct: dict, primary: bool) -> None:
    """
    Fold CompTox values into a lookup_chemical result dict.
    primary=True  -> PubChem found nothing; CompTox also supplies MW/formula/SMILES.
    primary=False -> PubChem succeeded; fill only the physchem gaps it left.
    """
    if not ct:
        return
    if primary:
        result["found"] = True
        if ct.get("name"):
            result["iupac_name"] = ct["name"]
        if ct.get("MW"):
            result["MW"] = ct["MW"]
        if ct.get("formula"):
            result["formula"] = ct["formula"]
            c = _count_atoms(ct["formula"])
            result["nc"], result["nh"], result["nn"], result["no"] = c["C"], c["H"], c["N"], c["O"]
        if ct.get("smiles"):
            result["smiles"] = ct["smiles"]
            result["nring"] = _count_rings(ct["smiles"])
    for key in ("logKow", "Vp_Pa", "Wsol_mgL", "H_atm_m3_mol", "pKa"):
        if ct.get(key) is None:
            continue
        if primary or result.get(key) in (None, 0.0):
            result[key] = ct[key]
            result["sources"][key] = "comptox"


def lookup_chemical(name: str, use_comptox: bool = True,
                    comptox_api_key: str | None = None) -> dict:
    """
    Look up physicochemical properties for *name* from PubChem.

    Returns
    -------
    dict with keys:
      name, cid, iupac_name, formula, smiles,
      MW [g/mol], logKow, Vp_Pa, Wsol_mgL,
      nc, nh, nn, no, nring,
      H_atm_m3_mol (None if not computed),
      pKa (0.0 placeholder — PubChem pKa is unreliable),
      found (bool)
    """
    result = {
        "name": name, "cid": None, "iupac_name": name,
        "formula": "", "smiles": "",
        "MW": None, "logKow": None, "Vp_Pa": None, "Wsol_mgL": None,
        "nc": 12, "nh": 14, "nn": 0, "no": 4, "nring": 1,
        "H_atm_m3_mol": None, "pKa": 0.0,
        "found": False,
        # provenance per property: 'pubchem' | 'comptox' | None
        "sources": {k: None for k in ("logKow", "Vp_Pa", "Wsol_mgL", "H_atm_m3_mol", "pKa")},
        "domain": {"in_domain": True, "flags": []},
    }

    cid = _search_cid(name)
    props = _get_props(cid) if cid is not None else None

    if cid is not None and props:
        # ---- PubChem resolved: primary source ----
        result["cid"]        = cid
        result["found"]      = True
        result["iupac_name"] = props.get("IUPACName", name)
        result["smiles"]     = props.get("CanonicalSMILES", "")
        result["formula"]    = props.get("MolecularFormula", "")
        result["MW"]         = float(props.get("MolecularWeight", 0) or 0) or None
        result["logKow"]     = props.get("XLogP")   # may be negative (valid) or None
        if result["logKow"] is not None:
            result["sources"]["logKow"] = "pubchem"

        # Atom counts from formula — always populate when the formula resolves
        if result["formula"]:
            counts = _count_atoms(result["formula"])
            result["nc"], result["nh"] = counts["C"], counts["H"]
            result["nn"], result["no"] = counts["N"], counts["O"]

        # Ring count from SMILES
        if result["smiles"]:
            result["nring"] = _count_rings(result["smiles"])

        # Vapor pressure and solubility (slower annotation endpoints; often miss)
        result["Vp_Pa"]    = _get_vapor_pressure(cid)
        result["Wsol_mgL"] = _get_water_solubility(cid)
        if result["Vp_Pa"]    is not None: result["sources"]["Vp_Pa"]    = "pubchem"
        if result["Wsol_mgL"] is not None: result["sources"]["Wsol_mgL"] = "pubchem"

        # CompTox/OPERA fills only what PubChem left empty
        if use_comptox:
            ct = lookup_comptox(name, mw=result["MW"], api_key=comptox_api_key)
            _merge_comptox(result, ct, primary=False)

    elif use_comptox:
        # ---- PubChem could not resolve the name/CAS: try CompTox from scratch ----
        # (fixes ambiguous class names like "xylene" that PubChem's exact-name
        #  endpoint rejects but CCTE recognizes). MW/formula come from CCTE here.
        ct = lookup_comptox(name, mw=None, api_key=comptox_api_key)
        _merge_comptox(result, ct, primary=True)

    # Prefer a directly-sourced Henry's constant over the fragile Vp/Wsol quotient
    # (parameters.compute_chemical_params uses H_atm_m3_mol when provided).

    # (1) domain-of-applicability check on whatever resolved
    result["domain"] = svoc_domain_check(logKow=result["logKow"], Vp_Pa=result["Vp_Pa"])

    return result


def fill_defaults_dep(result: dict) -> dict:
    """
    Fill missing properties with DEP (diethyl phthalate) values from the paper.
    DEPRECATED for UI use: the app now fills gaps from the bundled httk
    database (httk_physchem) instead, so a failed lookup no longer silently
    substitutes DEP values for an unrelated chemical. Kept for backward
    compatibility; values unified with the widget defaults.
    """
    defaults = dict(MW=222.24, logKow=2.47, Vp_Pa=0.267,
                    Wsol_mgL=1080.0, nc=12, nh=14, nn=0, no=4, nring=1)
    for k, v in defaults.items():
        if result.get(k) is None:
            result[k] = v
    return result
