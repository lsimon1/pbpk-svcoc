# PPE SVOC Transdermal PBPK App

An interactive web application that simulates human dermal uptake of semi-volatile
organic compounds (SVOCs) through personal protective equipment (PPE), built on the
transdermal PBPK model of Simon & Biswas (2024) and generalized to any SVOC
and any PPE material.

The app runs in the browser (Voila over a Jupyter notebook) and lets you:

- Select a chemical by name, with offline lookup of physicochemical parameters
  (MW, log Kow, vapor pressure, water solubility, Henry constant) and
  toxicokinetic parameters (intrinsic clearance, fraction unbound in plasma)
  from the [httk] database, plus optional online lookup via PubChem.
- Choose a PPE material (cotton, polypropylene, Tyvek, spunbond nonwoven, aramid,
  or user-defined) with measured or default layer properties.
- Configure exposure (air concentration, exposure duration, total simulation
  time, skin area, body weight) and layer thicknesses (air gap, fabric, skin,
  substrate).
- Run paired bare-skin vs PPE simulations and get time courses, peak and uptake
  reductions, a breakthrough plot, and a parameter summary card.
- Load the published validation scenario (JSP coverall, diethyl phthalate,
  0.25 mg/m3, 6 h exposure) with one click to reproduce the paper's result.

## Installation

Requires Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Running

Windows: double-click `run_app.bat`, then open http://localhost:8868

Any platform:

```
voila ppe_app.ipynb --port 8868
```

Then open http://localhost:8868 in your browser. Close the console/terminal to
stop the app.

## Scientific notes

- **Clearance model.** By default hepatic clearance uses a first-order rate
  constant kf (the reduced model of the source publication). Optional advanced
  metabolism inputs (skin Michaelis-Menten Vmaxsk/Kmsk, renal Kkiel/Ku) can be
  enabled when measured values are available; the results card always discloses
  which clearance pathways are active. For diethyl phthalate at realistic
  exposure levels the skin and renal pathways are negligible (skin
  concentrations remain far below Kmsk), which is why the published model is
  liver-only.
- **Geometry.** A single set of layer thicknesses is used for both the bare and
  the PPE arm of each comparison; the built-in paper scenario reproduces the
  published clothed configuration.
- **Clothing diffusion.** An alternative air-side effective diffusivity
  correlation (WebMath form) can be toggled in the advanced section.
- **Cardiac output.** The model assumes an elevated (working) cardiac output of
  Qcc = 9 L/hr/kg (Qc = 630 L/hr at 70 kg), the value used in the source
  publication, rather than a resting cardiac output. This assumption affects
  absolute venous concentrations but has little effect on the reported PPE
  reduction percentages.

## Data and credits

- `data/chemical_database_httk.json` is a JSON extract of chemical-specific
  data from the [httk] R package (US EPA), which is MIT licensed. It is
  redistributed here under the terms of that license; see `NOTICE.md`. If you
  use this data, please cite the httk publications listed there.
- `data/materials.json` contains the PPE material property library and is part
  of this repository's MIT license.
- Online PubChem lookups use the public [PubChem] web service.

## Citation

If you use this app in your work, please cite:

> Simon, L. and Biswas, A. (2024). A physiologically based pharmacokinetic
> model for the transdermal uptake of semivolatile organic compounds from the
> atmosphere and through clothing. Journal of Occupational & Environmental
> Hygiene. https://doi.org/10.1080/15459624.2024.2398024

and this software:

> Simon, L. (2027). PPE SVOC Transdermal PBPK App [computer software].
> https://github.com/lsimon1/pbpk-svcoc

## License

MIT. See `LICENSE`.

The software is provided "as is", without warranty of any kind. Simulation
results are for research purposes and are not a substitute for exposure
assessment by a qualified professional.

[httk]: https://CRAN.R-project.org/package=httk
[PubChem]: https://pubchem.ncbi.nlm.nih.gov/
