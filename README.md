# Per-Encounter-Quantification-of-Mascon-Effects-on-LLO-Altitude-Drift
Encounter-based framework for decomposing lunar mascon perturbations in low lunar orbits. Identifies discrete gravitational encounters via threshold-gating, maps per-encounter eccentricity-vector increments using Gauss VoP, and quantifies natural cancellation, establishing a foundation for mascon surfing station-keeping. Built using GRAIL GRGM900C.

The code supporting this study is archived on Zenodo at https://doi.org/10.5281/zenodo.19097158

## Revision after editorial review (December 2026)

The notebooks below supersede the earlier versions and correct the issues raised in review. The original notebooks are kept for the record of what was first submitted.

| Revised notebook | Supersedes | Main changes |
|---|---|---|
| `NB05v3_Per_Encounter_DeltaE_DeltaP_and_Radial_Response.ipynb` | NB05, NB06 | Adds the semilatus-rectum increment Δp, the general-e Gauss form (r·e term), the full-orbit increment next to the gated sum, capture fraction κ, and the intra-orbit radial response from cumulative integrals |
| `NB09v2_Threshold_Sweep_Decomposition_Dependence.ipynb` | NB09 | Fixes handling of windows that wrap across the end of the anomaly grid; reframed as a study of how the decomposition depends on the threshold, not a threshold selection |
| `NB10v3_Fifty_Orbit_Truth_Validation.ipynb` | NB08, NB10 | Correct lunar rotation per revolution (1.034°, not 0.019°); geometric revolution boundaries; frozen increment vs ground-track-aware map vs re-linearized map, each compared with a 50-revolution DOP853 truth |
| `mascon_core.py` | | Shared spherical-harmonic evaluator and corrected Gauss map (imported by NB10v3) |

NB00 to NB04 and NB07 are unchanged. Run the notebooks from the folder that holds `artifacts/` and `gravity_models/` (the GRGM900C coefficient file is not included in this repository).
