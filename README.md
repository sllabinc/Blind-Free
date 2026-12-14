# Blind-Free

Data and code for the paper

> Kim, E. J.-H., Park, Y., Gray, D., Kim, I., Kang, S., & Jin, H.,
> "Tracking Satellites through the Zenith with an Offset-Axis Alt-Alt Direct-Drive Mount", submitted to PASP.

The paper describes an offset-axis Alt-Alt direct-drive (AADD) telescope mount that tracks low-Earth-orbit satellites
through the zenith without interruption. The scripts reproduce the reported numerical results, tables, and figures
from the archived data. The calculations in Section 6 require the TLEs retrieved from Space-Track (see below), and
Figures 4 and 9 require the FITS images in the Zenodo archive.

Archive: Zenodo, DOI 10.5281/zenodo.25182075 (code and all data, including the FITS images).
The GitHub repository holds the code and the data without the FITS images (`data/d1/fits/`, `data/images/fits/`).

## Layout

| Path | Content |
|---|---|
| `data/` | Axis logs, derived tables, image measurements, Section 6 catalogue results, detection-test data, 1.0 m reference record. See `data/README.md`. |
| `code/aadd/` | Shared library: axis-log reading and pre-processing (`logs.py`), angular rates and axis kinematics (`rates.py`), rounding (`util.py`). |
| `code/ch6/` | Section 6 catalogue calculation from TLEs (`leo_pass_stats.py`, `leo_pass_metrics.py`, `leo_detect_zenith.py`, `check_tle.py`). |
| `code/d1/`, `code/images/` | Scripts that measured the detection-test images and the on-sky satellite positions, kept for provenance; they need the full image set. |
| `reproduce/` | Scripts that print the values of the paper from `data/`. |
| `figures/` | Scripts that draw Figures 2-12 into `figures/out/`. Figure 1 is a photograph and a CAD rendering. |

## Reproducing the paper

```
pip install -r requirements.txt
python reproduce/run_all.py
```

| Paper | Script |
|---|---|
| Section 2.1-2.2, Tables 2 and 3, Sections 3.3, 7.2 (200 km, Lafon et al. pass), 7.5 (Moon) | `reproduce/analytic.py` |
| Table A1 (compared with `data/tables/TableA1_per_pass_results.csv`) | `reproduce/table_A1.py` |
| Tables 7, 8 and 9, Sections 5.1-5.3 and 6.5 (axis rates, PCA, zenith passes, equivalent rates), Section 7.2 (required acceleration) | `reproduce/section5.py` (after `table_A1.py`) |
| Recording gaps (Sections 3.4, 5.1, 5.2, Table 9) | `reproduce/gaps.py` |
| Servo-following error (Sections 4.3, 5.1, 7.2, 7.4, Table 13) | `reproduce/servo_error.py` |
| Commanded axis angles against Eq. (7) (Section 5.2) | `reproduce/kinematic_virtual1.py` |
| Image counts, offsets, field check (Sections 5.1, 7.3, Tables 7 and 12, Figure 4) | `reproduce/images.py` |
| SNR by altitude and trail conversion (Section 6.2, Eq. 10) | `reproduce/snr.py` |
| Detection test (Section 6.2) | `reproduce/d1.py` |
| Catalogue results (Section 6, Tables 10 and 11) | `reproduce/ch6.py` |
| 1.0 m telescope sidereal tracking (Section 7.2) | `reproduce/servo_1m.py` |
| Table 3 (this configuration), Sections 4.3 (time correction), 4.4 (virtual-latitude axis angles), 5.1 (on-sky-2 P01 at the pole), 6.4 (limits 1-3 deg/s), 7.2 (200 km, zone-of-avoidance crossing time), 7.4 (closest approach to the singularity), Table 7 note a | `reproduce/additional_values.py` |
| Figures 2, 5, 7 / 3, 12 / 4 / 6 / 8 / 9 / 10 / 11 | `figures/fig02_05_07_skypaths.py`, `fig03_12_onsky1.py`, `fig04_p13_frames.py`, `fig06_zenith_pass.py`, `fig08_snr_altitude.py`, `fig09_d1_examples.py`, `fig10_d1_trail_snr.py`, `fig11_interruption.py` |

Values in the paper are rounded half-up (decimal), as in `code/aadd/util.py`.

### Section 6 from the TLEs

`reproduce/ch6.py` works from the archived results in `data/ch6/`. To recompute them, retrieve from Space-Track the
element sets listed in `data/ch6/tle_norad_epoch.csv` (17,872 NORAD catalogue numbers with their epochs; payloads,
mean motion >= 11.25 rev/day, received 2026-11-23), save them as a three-line TLE file `SatTLEsLEO.txt` and run

```
python code/ch6/check_tle.py SatTLEsLEO.txt
python code/ch6/leo_pass_stats.py SatTLEsLEO.txt --days 3 --out data/ch6
python code/ch6/leo_pass_metrics.py data/ch6/passes_lat+37.32_2026-11-23_3d.csv --out data/ch6
python code/ch6/leo_detect_zenith.py SatTLEsLEO.txt --days 3 --out data/ch6
```

With the same element sets the outputs are identical to the archived files.

## What is not included

- TLEs: obtained from Space-Track and not redistributed under its user agreement. Their NORAD catalogue numbers and
  epochs are listed in `data/tables/test_tle_epochs.csv` (tests) and `data/ch6/tle_norad_epoch.csv` (Section 6).
- Controller logs (motor drive data), servo-control parameters, drive-unit specifications and pointing models: proprietary.
- Passes that are not used in the paper.
- The full image set (about 37 GB): available from the corresponding author on reasonable request.

## Use of generative AI

The analysis and plotting scripts were written with the help of a large language model (Anthropic Claude).
The authors designed the tests, verified every result by re-running these scripts on the original data, and take
full responsibility for the content.

## Licenses

- Code: MIT License (`LICENSE`)
- Data: CC BY 4.0

## Contact

Elijah Jeong-hyun Kim, SLLAB, Inc. / Kyung Hee University (ORCID 0009-0008-2967-3838)
