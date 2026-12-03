# Wearable Heart-Rate Error Propagation Simulation

Monte Carlo simulation of how wrist-worn photoplethysmography (PPG) heart-rate measurement error propagates, across age and sex, into the derived measures that consumer wearables report: **fitness (VO₂max)**, **training load**, **recovery** and **energy expenditure (calories)**.

This repository contains the code written by Donald E. Brown for the paper *AI in Sports Medicine: Promises, Pitfalls and Principles* by Ben Hando, Natalie Kupperman, Donald E. Brown, and Sid Angadi. 

## What the simulation does

The simulation creates **3,000 virtual adults** (300 per sex × age decade, 20–69 years). It generates second-by-second true and device-reported heart rate and true energy expenditure for each person during a 151-minute block of work and exercise:

| Activity | Minutes | Intensity |
|---|---|---|
| Seated rest | 10 | rest |
| Desk work | 30 | ~1.5 METs |
| Walking at 1.34 m/s (4.8 km/h) | 20 | fixed external demand |
| Arm-dominant manual work | 20 | ~4.5 METs |
| Steady run | 25 | 70% of heart-rate reserve |
| Racket sport (5–25 s rallies) | 20 | 55–85% of heart-rate reserve |
| Intervals (1 min easy / 1 min hard) | 16 | 50% / 90% of heart-rate reserve |
| Seated recovery | 10 | rest |

The session is embedded in a 24-hour day (8 h sleep and ~13.5 h light daily living) so that daily energy expenditure can be estimated.

**True physiology.** Each person is given the following characteristics:

- VO₂max from FRIEND registry norms (Kaminsky et al. 2015).
- HRmax scattered around 208 − 0.7·age (Tanaka et al. 2001).
- Resting heart rate, body mass, height and body fat.
- Resting metabolic rate scattered around the Mifflin–St Jeor prediction.
- An individual locomotor-economy factor that reproduces the ~2-fold between-person range in the net cost of walking reported by Gaesser et al. (2018).

**Device model.** The simulated wearable adds the following heart-rate errors:

- A unit offset and a wearer offset.
- Activity-specific correlated noise.
- Motion-artifact episodes (under-reading, or cadence lock while running).
- A 6-s smoothing lag.

These parameters are calibrated so that the simulated bias and MAPE by activity match published validation studies (e.g. Bent et al. 2020; Ceugniez et al. 2025). In the base case the sensor error model is identical for every age and sex, so demographic differences in the derived measures come from physiology and from the population formulas the device applies.

**Derived measures evaluated**

- **Fitness:** VO₂max by the heart-rate-ratio method (Uth et al. 2004) and by sub-maximal walking extrapolation, with a step-wise decomposition of the error into method residual, heart-rate sensor error, age-predicted HRmax and unseen walking economy.
- **Training load:** Banister TRIMP (Morton et al. 1990) and 5-zone %HRmax classification.
- **Recovery:** 60-s heart-rate recovery and resting-heart-rate "readiness" flags.
- **Energy expenditure:** activity, session and 24-hour calories from a wearable-style hybrid HR/accelerometer model and the Keytel et al. (2005) equation. A maintained ±10% change in body weight with adaptive thermogenesis is also modelled (Leibel et al. 1995).

## Repository contents

| File | Description |
|---|---|
| `wearable_hr_sim.py` | Simulation module (v2.1): population model, protocol, heart-rate and energy-expenditure simulation, device error model, derived metrics and weight-perturbation scenario. All parameters are module-level constants. |
| `Wearable_HR_Error_Simulation.ipynb` | Notebook that runs the simulation and reproduces every table, figure and summary statistic in the report. |
| `requirements.txt` | Python package requirements. |
| `figs/` | Created when the notebook runs; contains all figures (`.png`) and result tables (`.csv`, `.json`). |

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/<your-account>/<repository-name>.git
cd <repository-name>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the simulation

Open and run the notebook from the repository folder, so that it can import `wearable_hr_sim.py`:

```bash
jupyter lab Wearable_HR_Error_Simulation.ipynb
```

Then choose **Kernel → Restart Kernel and Run All Cells**. Or run it non-interactively:

```bash
jupyter nbconvert --to notebook --execute --inplace Wearable_HR_Error_Simulation.ipynb
```

A full run takes about 1–2 minutes on a laptop. It simulates the base population, an age-related sensor sensitivity analysis and the two weight-change scenarios. The first code cell checks that `wearable_hr_sim.py` is version 2.1 or later and prints the path of the module it loaded.

The module can also be used directly:

```python
import wearable_hr_sim as sim

pop, res, act, (keep, labels) = sim.run_simulation(n_per_cell=300, seed=2026)
# pop: person-level characteristics; res: person-level derived measures;
# act: person × activity heart-rate and calorie errors
```

## Outputs

Running the notebook writes the following to `figs/`:

| Output | Content |
|---|---|
| `fig1_traces.png` | True and device heart rate for two example participants |
| `fig2_err_pct_hrr.png`, `fig3_bias_boxes.png` | Heart-rate error by activity, sex and age (bpm and % of heart-rate reserve) |
| `fig4_vo2.png`, `fig4b_vo2_decomposition.png` | VO₂max error and its decomposition by source |
| `fig5_load.png` | TRIMP error and heart-rate-zone agreement |
| `fig6_recovery.png` | HRR60 and resting-HR readiness detection |
| `fig7_economy.png`, `fig8_tdee.png`, `fig9_weight.png` | Walking economy, 24-hour energy expenditure error, and weight-change scenarios |
| `*.csv`, `results.json`, `vo2_decomposition.json` | Tables and summary statistics used in the report |

## Reproducibility

All results in the report use `n_per_cell=300` and `seed=2026`, as set in the notebook. Re-running with the same seed and package versions reproduces the reported values. Small differences in the last digit can occur with different NumPy or SciPy versions.

## Changing the model

The main assumptions are constants at the top of `wearable_hr_sim.py` and can be edited directly:

| Constant | Meaning |
|---|---|
| `VO2MAX_P50`, `VO2MAX_CV` | VO₂max norms by sex and decade, and between-person variation |
| `HRMAX_SD` | Individual scatter of HRmax around 208 − 0.7·age |
| `ECON_CV` | Between-person variation in locomotor economy |
| `RMR_RESID_CV` | Scatter of true RMR around the Mifflin–St Jeor prediction |
| `ACTIVITIES` | Session protocol (activity, minutes, intensity) |
| `DEVICE_ERR`, `DEVICE_LAG_TAU`, `DEVICE_UNIT_BIAS_SD`, `PERSON_BIAS_SD` | Device heart-rate error model |
| `DEVICE_HR_THRESHOLD`, `DEVICE_MET_TABLE`, `DEVICE_ACC_CV` | Device calorie model |
| `LEIBEL`, `FFM_SHARE_OF_CHANGE` | Adaptive thermogenesis after weight change |

`run_simulation(..., age_perf_effect=0.01)` adds an age-related increase in sensor noise (1% per year above age 25), as used in the sensitivity analysis.

## Limitations

This is a model, not observational data. Heart-rate error parameters were calibrated to a small number of validation studies, mostly of young, healthy adults and single devices. Skin tone, arrhythmia, temperature, excess post-exercise O₂ consumption and the thermic effect of food are not modelled. One economy factor is applied to all fixed-demand tasks, and the device calorie algorithm is a generic stand-in for proprietary algorithms. Results should be read as plausible ranges that motivate validation studies stratified by age, sex, activity and weight-change status.

## Key references

- Bent B, Goldstein BA, Kibbe WA, Dunn JP. Investigating sources of inaccuracy in wearable optical heart rate sensors. *NPJ Digit Med.* 2020;3:18.
- Ceugniez M, Devanne H, Hermand E. Reliability and accuracy of the Fitbit Charge 4 photoplethysmography heart rate sensor in ecological conditions. *JMIR Mhealth Uhealth.* 2025;13:e54871.
- Doherty C, et al. Keeping pace with wearables: a living umbrella review of systematic reviews evaluating the accuracy of consumer wearable technologies in health measurement. *Sports Med.* 2024;54(11):2907-2926.
- Gaesser GA, Tucker WJ, Sawyer BJ, Bhammar DM, Angadi SS. Cycling efficiency and energy cost of walking in young and older adults. *J Appl Physiol.* 2018;124(2):414-420.
- Kaminsky LA, Arena R, Myers J. Reference standards for cardiorespiratory fitness measured with cardiopulmonary exercise testing: data from the FRIEND registry. *Mayo Clin Proc.* 2015;90(11):1515-1523.
- Keytel LR, et al. Prediction of energy expenditure from heart rate monitoring during submaximal exercise. *J Sports Sci.* 2005;23(3):289-297.
- Leibel RL, Rosenbaum M, Hirsch J. Changes in energy expenditure resulting from altered body weight. *N Engl J Med.* 1995;332(10):621-628.
- Mifflin MD, et al. A new predictive equation for resting energy expenditure in healthy individuals. *Am J Clin Nutr.* 1990;51(2):241-247.
- Morton RH, Fitz-Clarke JR, Banister EW. Modeling human performance in running. *J Appl Physiol.* 1990;69(3):1171-1177.
- Tanaka H, Monahan KD, Seals DR. Age-predicted maximal heart rate revisited. *J Am Coll Cardiol.* 2001;37(1):153-156.
- Uth N, Sørensen H, Overgaard K, Pedersen PK. Estimation of VO₂max from the ratio between HRmax and HRrest – the Heart Rate Ratio Method. *Eur J Appl Physiol.* 2004;91(1):111-115.

The full reference list is in the report and the notebook.

## Citation

If you use this code, please cite:

> Brown DE. *Propagation of Wearable Heart-Rate Error Across Age and Sex: Simulation Code* (version 2.1). School of Data Science, University of Virginia; 2026. https://github.com/<your-account>/<repository-name>

## License

<!-- Choose a license (e.g. MIT or BSD-3-Clause) and add a LICENSE file to the repository. -->

## Contact

Donald E. Brown, School of Data Science, University of Virginia.
