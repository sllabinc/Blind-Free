# Data

All times are KST (UTC+9) as recorded by the control PC. Only the passes used in the paper are included:
the 76 passes of Table A1 (29 on-sky passes and 47 virtual-tracking runs) and one on-sky pass cited in Section 4.3
(on-sky-3 P05, excluded from the analysis).

Test labels used throughout:

| Label | Paper | Date (KST) | Runs |
|---|---|---|---|
| on-sky-1 | On-sky test 1 | 2026-10-16 | 9 |
| on-sky-2 | On-sky test 2 | 2026-10-30 | 14 |
| on-sky-3 | On-sky test 3 | 2026-11-03 | 6 |
| virtual-1 | Virtual tracking 1 | 2026-10-08 | 6 |
| virtual-2 | Virtual tracking 2 | 2026-10-19–20 | 22 |
| virtual-3 | Virtual tracking 3 | 2026-10-30 | 6 |
| virtual-4 | Virtual tracking 4 | 2026-11-13–14 | 9 |
| virtual-5 | Virtual tracking 5 | 2026-11-25 | 4 |

## axis_logs/

Axis logs (LogTrackingInfo) written by the control software (SiTechExe), one file per pass, original file names.
Rows are not removed and values are not rounded. Eight columns are kept:

| Column | Unit | Description |
|---|---|---|
| DateTime | YYYY/MM/DD-HH:MM:SS:mmm | Control-PC time |
| RtAscHours | h | Commanded right ascension |
| DecDegs | deg | Commanded declination |
| HrAng | h | Hour angle |
| AxisAngleMotPri | deg | Axis-1 motor angle |
| AxisAngleMotSec | deg | Axis-2 motor angle |
| ServoErrorASecsPri | arcsec | Axis-1 servo-following error |
| ServoErrorASecsSec | arcsec | Axis-2 servo-following error |

`index.csv` maps each pass to its log file. Column `use`: `Table A1` for the 76 analysed passes;
`Section 4.3 (excluded from analysis)` for on-sky-3 P05 (STARLINK-11137), whose target left the field because of
the TLE error while the mount kept following the command. This pass is not part of Table A1 or any aggregate. In virtual-4 and virtual-5 the control-software clock was
set to the time of the simulated pass, so `DateTime` shows the simulated date.

## tables/

- `TableA1_per_pass_results.csv` — Table A1 in machine-readable form. `altaz_equiv_az_rate_deg_s` is empty when the
  minimum zenith distance is 10° or more (shown as "…" in the paper). `altaz_equiv_flag = lower_bound` marks the
  on-sky-2 P09 value (≥260°/s; 260–780°/s for a minimum zenith distance of 0.02–0.06°). `pca = 1` marks passes
  through the point of closest approach to the singularity. `note` refers to the table notes a and b.
- `test_tle_epochs.csv` — NORAD catalogue number and epoch (UTC, and in TLE form yyddd.dddddddd) of the element set commanded
  in each pass of Table A1, as written by the control software, so that the same TLE can be retrieved from Space-Track.
  Empty for virtual-1 P06 and virtual-3 P01, whose satellite-tracking records were not saved.
- `servo_error_by_pass.csv` — servo-following error of the 29 on-sky passes (Section 7.2), computed from the axis
  logs from 3 s after the start of tracking. `bearing`: before/after the axis-2 bearing replacement (2026-10-29).

## images/

Satellite positions and SNRs measured in the on-sky images (Sections 5.1 and 6.2), one file per test.
Plate scale 1.078″/pixel (C8 with f/6.3 reducer, measured from star trails); image centre (2391.5, 1594.5) px.

| Column | Unit | Description |
|---|---|---|
| file | | FITS file name |
| time_kst | | Exposure time |
| alt_deg, az_deg | deg | Satellite altitude and azimuth at exposure |
| rate_deg_s | deg/s | Angular rate of the satellite |
| x_px, y_px | px | Measured satellite position |
| dx_arcmin, dy_arcmin, offset_arcmin | arcmin | Offset from the image centre |
| snr | | Peak SNR at the measured position (forced measurement within 60 px of the predicted track) |
| status | | `detected` (SNR ≥ 5), `detected (1st-stage)` (detected in the first-stage search only), `not detected` |
| reason | | Reason for non-detection where recorded |

on-sky-2 was measured on a subset of frames (every 10th frame plus key frames).

`fits/on-sky-1_P13/` holds the eight on-sky-1 P13 (COSMOS 2226) frames of Figure 4 (4784 × 3190 pixels, 2 × 2 binning,
1 s). The full image set (about 37 GB) is available on request (Data Availability).

## ch6/

Results of the catalogue calculation in Section 6 (latitude 37.32°N, 3 days from 2026-11-23), produced by the
scripts in `code/ch6` (`leo_pass_stats.py` → `passes_*`, `leo_pass_metrics.py` → `metrics_pass_*`, `metrics_A_elmax_*`,
`metrics_B_object_*`, `leo_detect_zenith.py` → `detect_zenith_*`, `metrics_detect_zenith_*`). Re-running the scripts on
the same TLE file reproduces these files exactly. Objects are anonymous serial numbers (`obj`); catalogue numbers and
names are not written. The TLEs themselves are not redistributed (see the main README).

| File | Content |
|---|---|
| `passes_lat+37.32_2026-11-23_3d.csv.gz` | One row per pass (197,655 passes) |
| `detect_zenith_lat+37.32_2026-11-23_3d.csv` | Detection-altitude analysis per pass |
| `metrics_pass_…`, `metrics_B_object_…` | Table 11 |
| `metrics_detect_zenith_…` | Table 10, Figure 11 |
| `metrics_A_elmax_…` | Break-off ratio by maximum altitude (Section 6.4) |
| `tle_norad_epoch.csv` | NORAD catalogue numbers and epochs of the 17,872 element sets used (the TLEs themselves are not redistributed) |

## reference_1m/

30 min servo-following-error record of the SLLAB 1.0 m RC fork-equatorial telescope during sidereal tracking
(2024-03-29, Section 7.2), same eight columns as the axis logs.

## d1/

Sidereal-tracking detection test of 2026-11-26 (Section 6.2, Figures 9 and 10). Same IMX455 sensor, different camera
(binning 4, 2.10″/pixel), fields at azimuth 330° and altitudes 20°, 30° and 40°, 1 s exposures.

| File | Content |
|---|---|
| `fits/` | 82 frames: the six frames of Figure 9 and the frames used for the forced measurements. File names `D1_<date>_KST<hhmmss>_Alt<alt>_Az<az>[_SLEW][_PAY\|_RB].fit` |
| `fig_d1_snr_data.csv` | Objects that crossed within 28.7′ of the field centre: trail SNR, null value, detection flag (Figure 10, Section 6.2) |
| `D1_trail_identification.csv` | Automatically detected trails and their identification against the full catalogue |
| `trails.csv` | Trail measurements (end points, direction, width, SNR) |
| `D1_forced_targets_all.csv`, `D1_forced_all.csv`, `D1_forced_snr.csv` | Predicted crossings and forced SNR measurements at the predicted positions |
| `D1_index.csv` | All 1,595 frames of the test (name, time, pointing, objects) |

The full set of 1,595 frames is available on request (Data Availability).
