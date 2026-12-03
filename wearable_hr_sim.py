"""
wearable_hr_sim.py — Monte Carlo simulation of wrist-PPG heart-rate measurement error
and its propagation to derived fitness, training-load, recovery and energy-expenditure
(calorie) metrics, stratified by sex and age group.

Version 2.1 (Nov 2026): v2 (body size, locomotor economy, energy expenditure, weight
perturbation) plus intermediate VO2max estimates for a step-wise error decomposition.

Author: Donald E. Brown (with Claude), November 2026.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

__version__ = "2.1"

# --------------------------------------------------------------------------
# 1. Population parameters (approximate published norms)
# --------------------------------------------------------------------------
AGE_GROUPS = [(20, 29), (30, 39), (40, 49), (50, 59), (60, 69)]
AGE_LABELS = [f"{a}-{b}" for a, b in AGE_GROUPS]

# FRIEND registry 50th-percentile treadmill VO2max (ml/kg/min), Kaminsky et al. 2015
VO2MAX_P50 = {"M": [48.0, 42.4, 37.8, 32.6, 28.2],
              "F": [37.6, 30.9, 27.3, 23.4, 20.0]}
VO2MAX_CV = 0.18

HRREST_MEAN = {"M": 66.0, "F": 70.0}
HRREST_SD = 8.0
HRMAX_SD = 9.0             # individual scatter around Tanaka 208-0.7*age

# Body size (approximate US adult means by decade; assumption)
MASS_MEAN = {"M": [84, 89, 91, 91, 90], "F": [72, 76, 78, 79, 78]}   # kg
MASS_SD = {"M": 16.0, "F": 17.0}
HEIGHT_MEAN = {"M": 176.0, "F": 162.0}; HEIGHT_SD = 7.0                # cm
BODYFAT_MEAN = {"M": 0.24, "F": 0.35}; BODYFAT_AGE_SLOPE = 0.002       # fraction per yr over 20

# Individual locomotor economy (Gaesser et al. 2018): net cost of walking at 1.34 m/s
# 2.17 ± 0.33 J/kg/m (CV ~15%), no age effect below 70 y, ~2-fold range min-max.
NET_CW_MEAN = 2.17         # J/kg/m
ECON_CV = 0.15
RMR_RESID_CV = 0.08        # true RMR scatter around Mifflin-St Jeor prediction (assumption)
KCAL_PER_L_O2 = 5.0        # exercise; resting EE handled via RMR directly

# --------------------------------------------------------------------------
# 2. Session protocol (1 Hz). 'abs' tasks have a fixed NET metabolic cost
#    (ml O2/kg/min above rest) that is scaled by the person's economy;
#    'rel'/'int'/'var' tasks are self-paced at a relative intensity (%HRR ≈ %VO2R).
# --------------------------------------------------------------------------
WALK_SPEED = 1.34          # m/s, as in Gaesser et al.
NET_WALK_VO2 = NET_CW_MEAN * WALK_SPEED * 60 / 20.1     # ≈ 8.7 ml/kg/min (Gaesser: 8.6)
ACTIVITIES = [
    # name,               minutes, mode,  value = net VO2 (abs) or %HRR (rel)
    ("Rest (seated)",          10, "abs", 0.0),
    ("Desk work",              30, "abs", 1.75),          # ~1.5 METs
    ("Walking 4.8 km/h",       20, "abs", NET_WALK_VO2),
    ("Manual work",            20, "abs", 12.25),         # ~4.5 METs
    ("Steady run",             25, "rel", 0.70),
    ("Racket sport",           20, "var", (0.55, 0.85)),
    ("Intervals",              16, "int", (0.50, 0.90)),
    ("Recovery (seated)",      10, "abs", 0.0),
]
# 24-h structure around the session (minutes)
SLEEP_MIN = 480
LIVING_MIN = 1440 - SLEEP_MIN - sum(a[1] for a in ACTIVITIES)
LIVING_NET_VO2 = 2.1       # ml/kg/min net, light daily living (~1.6 METs average)
SLEEP_RMR_FACTOR = 0.95

DEVICE_ERR = {
    "Rest (seated)":     dict(noise=1.8, art_rate=0.0005, art_bias=-8,  art_len=15),
    "Desk work":         dict(noise=2.5, art_rate=0.0015, art_bias=-10, art_len=15),
    "Walking 4.8 km/h":  dict(noise=3.0, art_rate=0.003,  art_bias=-12, art_len=20),
    "Manual work":       dict(noise=5.0, art_rate=0.010,  art_bias=-20, art_len=25),
    "Steady run":        dict(noise=3.0, art_rate=0.002,  art_bias=+15, art_len=30),
    "Intervals":         dict(noise=4.5, art_rate=0.006,  art_bias=-18, art_len=20),
    "Racket sport":      dict(noise=9.0, art_rate=0.028,  art_bias=-30, art_len=30),
    "Recovery (seated)": dict(noise=2.0, art_rate=0.0008, art_bias=-8,  art_len=15),
}
DEVICE_LAG_TAU = 6.0
DEVICE_UNIT_BIAS_SD = 1.5
PERSON_BIAS_SD = 2.0
DEVICE_ACC_CV = 0.10       # person-level error of accelerometer estimate of daily-living activity
DEVICE_HR_THRESHOLD = 90   # bpm: device uses HR model above, accelerometer/MET model below
DEVICE_MET_TABLE = {"Rest (seated)": 0.0, "Desk work": 1.75, "Walking 4.8 km/h": NET_WALK_VO2,
                    "Manual work": 12.25, "Recovery (seated)": 0.0}   # population-average net VO2

# Adaptive thermogenesis after maintained ±10% weight change (Leibel et al. 1995),
# kcal per kg fat-free mass per day: loss −6 ± 3 (≈ half resting, half non-resting);
# gain +9 ± 7 (≈ 1–2 thermic effect/resting, 8–9 non-resting).
LEIBEL = {"loss": dict(mean=-6.0, sd=3.0, frac_rest=0.5),
          "gain": dict(mean=+9.0, sd=7.0, frac_rest=0.15)}
FFM_SHARE_OF_CHANGE = 0.25  # fraction of weight change that is fat-free mass (assumption)


def mifflin(mass, height, age, sex):
    """Mifflin-St Jeor resting metabolic rate (kcal/day)."""
    return 10 * mass + 6.25 * height - 5 * age + np.where(sex == "M", 5, -161)


def keytel_kcal_min(hr, mass, age, sex):
    """Keytel et al. 2005 HR-based energy expenditure without VO2max (kJ/min -> kcal/min)."""
    m = (-55.0969 + 0.6309 * hr + 0.1988 * mass + 0.2017 * age)
    f = (-20.4022 + 0.4472 * hr - 0.1263 * mass + 0.074 * age)
    return np.where(sex == "M", m, f) / 4.184


def make_population(n_per_cell=300, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for sex in ["M", "F"]:
        for gi, (lo, hi) in enumerate(AGE_GROUPS):
            n = n_per_cell
            age = rng.uniform(lo, hi + 1, n)
            vo2 = VO2MAX_P50[sex][gi] * np.exp(rng.normal(0, VO2MAX_CV, n) - VO2MAX_CV**2 / 2)
            vo2 = np.clip(vo2, 14, 75)
            hrmax = 208 - 0.7 * age + rng.normal(0, HRMAX_SD, n)
            z_fit = (np.log(vo2 / VO2MAX_P50[sex][gi])) / VO2MAX_CV
            hrrest = np.clip(HRREST_MEAN[sex] - 2.5 * z_fit + rng.normal(0, HRREST_SD * 0.95, n), 42, 95)
            mass = np.clip(rng.normal(MASS_MEAN[sex][gi], MASS_SD[sex], n), 45, 160)
            height = rng.normal(HEIGHT_MEAN[sex], HEIGHT_SD, n)
            bf = np.clip(BODYFAT_MEAN[sex] + BODYFAT_AGE_SLOPE * (age - 20)
                         + 0.004 * (mass - MASS_MEAN[sex][gi]) + rng.normal(0, 0.05, n), 0.08, 0.55)
            econ = np.exp(rng.normal(0, ECON_CV, n) - ECON_CV**2 / 2)     # 1.0 = average
            rmr_resid = rng.normal(0, RMR_RESID_CV, n)
            for i in range(n):
                rows.append(dict(sex=sex, age_group=AGE_LABELS[gi], age=age[i], vo2max=vo2[i],
                                 hrmax=hrmax[i], hrrest=hrrest[i], mass=mass[i], height=height[i],
                                 bodyfat=bf[i], econ=econ[i], rmr_resid=rmr_resid[i]))
    df = pd.DataFrame(rows)
    df["hrr"] = df.hrmax - df.hrrest
    df["ffm"] = df.mass * (1 - df.bodyfat)
    df["rmr"] = mifflin(df.mass, df.height, df.age, df.sex.values) * (1 + df.rmr_resid)
    df["adapt_rest"] = 0.0     # kcal/day adaptive change in resting EE
    df["net_cw"] = NET_CW_MEAN * df.econ
    return df


def perturb_weight(pop, change, seed=7):
    """Return a copy of `pop` after a maintained weight change (e.g. -0.10 or +0.10),
    with adaptive thermogenesis drawn from Leibel et al. 1995. Absolute VO2max (L/min)
    is held constant; the non-resting adaptation is applied as a change in economy on
    the absolute (non-self-paced) tasks, so it also changes heart rate."""
    rng = np.random.default_rng(seed)
    p = pop.copy()
    key = "loss" if change < 0 else "gain"
    L = LEIBEL[key]
    dmass = p.mass * change
    p["mass"] = p.mass + dmass
    p["ffm"] = p.ffm + FFM_SHARE_OF_CHANGE * dmass
    p["bodyfat"] = 1 - p.ffm / p.mass
    p["vo2max"] = pop.vo2max * pop.mass / p.mass
    adapt = rng.normal(L["mean"], L["sd"], len(p)) * p.ffm        # kcal/day, total
    p["adapt_total"] = adapt
    p["adapt_rest"] = adapt * L["frac_rest"]
    p["rmr"] = mifflin(p.mass, p.height, p.age, p.sex.values) * (1 + p.rmr_resid) + p.adapt_rest
    abs_net_vo2_min = sum(a[3] * a[1] for a in ACTIVITIES if a[2] == "abs") + LIVING_NET_VO2 * LIVING_MIN
    base_abs_kcal = p.econ * abs_net_vo2_min * p.mass * KCAL_PER_L_O2 / 1000
    p["econ"] = np.clip(p.econ * (1 + adapt * (1 - L["frac_rest"]) / base_abs_kcal), 0.3, 3.0)
    p["net_cw"] = NET_CW_MEAN * p.econ
    p["hrr"] = p.hrmax - p.hrrest
    return p


def build_protocol(pop, rng):
    """Per-second true net VO2 fraction of VO2 reserve (N x T) and activity labels (T)."""
    N = len(pop)
    labels, blocks = [], []
    for act in ACTIVITIES:
        n = act[1] * 60
        labels += [act[0]] * n
        name, minutes, mode, val = act
        if mode == "abs":
            f = ((val * pop.econ.values) / (pop.vo2max.values - 3.5))[:, None] * np.ones(n)
        elif mode == "rel":
            f = np.full((N, n), val)
        elif mode == "int":
            f = np.tile(np.where((np.arange(n) // 60) % 2 == 0, val[0], val[1]), (N, 1))
        else:
            f = np.empty((N, n))
            for i in range(N):
                t = 0
                while t < n:
                    L = rng.integers(5, 25); f[i, t:t + L] = rng.uniform(*val); t += L
        blocks.append(np.clip(f, 0, 0.98))
    return np.concatenate(blocks, axis=1), np.array(labels)


def simulate_population(pop, rng, age_perf_effect=0.0):
    """Vectorised simulation. Returns true HR, measured HR, true EE (kcal/min) and labels."""
    f, labels = build_protocol(pop, rng)
    N, T = f.shape
    hrrest, hrr, hrmax, age = (pop[c].values[:, None] for c in ["hrrest", "hrr", "hrmax", "age"])
    target = hrrest + f * hrr
    run = labels == "Steady run"
    target[:, run] += 0.15 * np.arange(run.sum()) / 60
    target = np.minimum(target, hrmax)
    tau_on, tau_off = 25.0, (100.0 + 1.5 * age[:, 0])
    hr = np.empty((N, T)); hr[:, 0] = target[:, 0]
    for t in range(1, T):
        d = target[:, t] - hr[:, t - 1]
        hr[:, t] = hr[:, t - 1] + d / np.where(d > 0, tau_on, tau_off)
    phys = lfilter([1], [1, -0.95], rng.normal(0, 1.5 * np.sqrt(1 - 0.95**2), (N, T)), axis=1)
    hr_true = hr + phys

    # true energy expenditure: RMR + net VO2 with first-order VO2 kinetics (tau 30 s)
    a_v = 1 / 30.0
    f_k = lfilter([a_v], [1, -(1 - a_v)], f - f[:, :1], axis=1) + f[:, :1]
    net_vo2 = f_k * (pop.vo2max.values[:, None] - 3.5)                  # ml/kg/min
    ee_true = (pop.rmr.values[:, None] / 1440
               + net_vo2 * pop.mass.values[:, None] * KCAL_PER_L_O2 / 1000)   # kcal/min

    # device HR error model
    noise_mult = (1.0 + age_perf_effect * (age - 25))
    unit_bias = rng.normal(0, DEVICE_UNIT_BIAS_SD, (N, 1))
    person_bias = rng.normal(0, PERSON_BIAS_SD, (N, 1))
    rate = np.array([DEVICE_ERR[l]["art_rate"] for l in labels])
    abias = np.array([DEVICE_ERR[l]["art_bias"] for l in labels])
    alen = np.array([DEVICE_ERR[l]["art_len"] for l in labels])
    art = np.zeros((N, T))
    onsets = np.argwhere(rng.random((N, T)) < rate * noise_mult)
    for i, t in onsets:
        L = int(rng.exponential(alen[t])) + 3
        art[i, t:t + L] = abias[t] * rng.uniform(0.5, 1.5)
    noise_sd = np.array([DEVICE_ERR[l]["noise"] for l in labels])[None, :] * noise_mult
    white = lfilter([1], [1, -0.8], rng.normal(0, 1, (N, T)), axis=1) * np.sqrt(1 - 0.8**2) * noise_sd
    raw = hr_true + unit_bias + person_bias + white + art
    a = 1 / DEVICE_LAG_TAU
    hr_meas = lfilter([a], [1, -(1 - a)], raw - raw[:, :1], axis=1) + raw[:, :1]
    return hr_true, hr_meas, ee_true, labels


# --------------------------------------------------------------------------
# 3. Derived metrics
# --------------------------------------------------------------------------
def trimp(hr, hrrest, hrmax, sex):
    x = np.clip((hr - hrrest) / (hrmax - hrrest), 0, 1.2)
    k, b = (0.64, 1.92) if sex == "M" else (0.86, 1.67)
    return np.sum(x * k * np.exp(b * x)) / 60.0


def zones(hr, hrmax):
    return np.digitize(hr / hrmax, [0.6, 0.7, 0.8, 0.9])


def device_ee(hr, lab, mass, rmr_est, hrrest_dev, hrmax_age, vo2max_est):
    """Wearable-style 'hybrid' calorie model (kcal/min for each 1-s sample).
    Above the HR threshold: fraction of HR reserve (device resting HR, age-predicted HRmax)
    x the device's own VO2max estimate (%HRR ≈ %VO2R), plus predicted RMR.
    Below it: activity-recognition MET table with population-average economy + predicted RMR."""
    met_net = np.array([DEVICE_MET_TABLE.get(l, 0.0) for l in lab])
    low = rmr_est / 1440 + met_net * mass * KCAL_PER_L_O2 / 1000
    x = np.clip((hr - hrrest_dev) / (hrmax_age - hrrest_dev), 0, 1.1)
    high = rmr_est / 1440 + x * (vo2max_est - 3.5) * mass * KCAL_PER_L_O2 / 1000
    return np.where(hr >= DEVICE_HR_THRESHOLD, high, low)


def submax_vo2max(hr_walk, hr_rest, hr_max, net_walk_vo2=NET_WALK_VO2):
    """Sub-maximal extrapolation: VO2 rises linearly with HR from (HRrest, 3.5) through
    (HRwalk, 3.5 + net walking VO2) and is extrapolated to HRmax."""
    return 3.5 + net_walk_vo2 * (hr_max - hr_rest) / max(hr_walk - hr_rest, 3)


def run_simulation(n_per_cell=300, seed=1, age_perf_effect=0.0, chunk=400, keep_idx=(), pop=None):
    rng = np.random.default_rng(seed)
    if pop is None:
        pop = make_population(n_per_cell, seed)
    acc_err = np.random.default_rng(seed + 99).normal(0, DEVICE_ACC_CV, len(pop))
    out, act_rows, keep = [], [], {}
    for c0 in range(0, len(pop), chunk):
        sub = pop.iloc[c0:c0 + chunk]
        hr_t_all, hr_m_all, ee_all, lab = simulate_population(sub, rng, age_perf_effect)
        _summarise(sub, hr_t_all, hr_m_all, ee_all, lab, out, act_rows, acc_err[c0:c0 + chunk])
        for j, idx in enumerate(sub.index):
            if idx in keep_idx:
                keep[idx] = (hr_t_all[j].copy(), hr_m_all[j].copy(), ee_all[j].copy())
    return pop, pd.DataFrame(out), pd.DataFrame(act_rows), (keep, lab)


def _summarise(pop, hr_t_all, hr_m_all, ee_all, lab, out, act_rows, acc_err):
    roll = lambda x: np.convolve(x, np.ones(60) / 60, "valid")
    rest = lab == "Rest (seated)"
    walk_lab = "Walking 4.8 km/h"
    walk = np.where(lab == walk_lab)[0][-300:]
    ex = np.isin(lab, ["Steady run", "Intervals", "Racket sport", "Manual work"])
    iv_end = np.where(lab == "Intervals")[0][-1]
    ext = submax_vo2max                      # device assumes average economy by default
    for i, p in enumerate(pop.itertuples()):
        hr_t, hr_m, ee_t = hr_t_all[i], hr_m_all[i], ee_all[i]
        err = hr_m - hr_t
        rmr_est = float(mifflin(p.mass, p.height, p.age, np.array(p.sex)))   # device: entered weight
        hrrest_dev = roll(hr_m[rest]).min()
        hrrest_obs = roll(hr_t[rest]).min()
        hrmax_age = 208 - 0.7 * p.age
        hrw_t, hrw_m = hr_t[walk].mean(), hr_m[walk].mean()
        vo2_sub_dev = ext(hrw_m, hrrest_dev, hrmax_age)        # device's own VO2max estimate
        ee_dev = device_ee(hr_m, lab, p.mass, rmr_est, hrrest_dev, hrmax_age, vo2_sub_dev)
        ee_dev_trueHR = device_ee(hr_t, lab, p.mass, rmr_est, hrrest_obs, hrmax_age,
                                  ext(hrw_t, hrrest_obs, hrmax_age))
        ee_keytel = np.maximum(keytel_kcal_min(hr_m, p.mass, p.age, np.array(p.sex)), rmr_est / 1440)
        for a in ACTIVITIES:
            m = lab == a[0]
            act_rows.append(dict(sex=p.sex, age_group=p.age_group, activity=a[0],
                                 bias=err[m].mean(), mae=np.abs(err[m]).mean(),
                                 mape=np.mean(np.abs(err[m]) / hr_t[m]) * 100,
                                 err_pct_hrr=err[m].mean() / p.hrr * 100,
                                 abs_err_pct_hrr=np.abs(err[m]).mean() / p.hrr * 100,
                                 ee_true=ee_t[m].sum() / 60, ee_dev=ee_dev[m].sum() / 60,
                                 ee_dev_trueHR=ee_dev_trueHR[m].sum() / 60))
        hrr60_t = hr_t[iv_end - 5:iv_end].mean() - hr_t[iv_end + 55:iv_end + 65].mean()
        hrr60_m = hr_m[iv_end - 5:iv_end].mean() - hr_m[iv_end + 55:iv_end + 65].mean()
        # ---- 24-h energy budget (kcal/day)
        sess_true, sess_dev, sess_dev_tHR = ee_t.sum() / 60, ee_dev.sum() / 60, ee_dev_trueHR.sum() / 60
        sleep_true = SLEEP_RMR_FACTOR * p.rmr * SLEEP_MIN / 1440
        sleep_dev = SLEEP_RMR_FACTOR * rmr_est * SLEEP_MIN / 1440
        liv_net = LIVING_NET_VO2 * p.mass * KCAL_PER_L_O2 / 1000 * LIVING_MIN
        living_true = p.rmr * LIVING_MIN / 1440 + p.econ * liv_net
        living_dev = rmr_est * LIVING_MIN / 1440 + liv_net * (1 + acc_err[i])
        walk_m = lab == walk_lab
        net_walk_i = NET_WALK_VO2 * p.econ     # the person's own net walking cost
        out.append(dict(
            sex=p.sex, age_group=p.age_group, age=p.age, vo2max=p.vo2max, mass=p.mass, ffm=p.ffm,
            econ=p.econ, net_cw=p.net_cw, rmr=p.rmr, rmr_est=rmr_est,
            adapt_total=getattr(p, "adapt_total", 0.0),
            hrmax=p.hrmax, hrrest=p.hrrest, hrr=p.hrr, hrmax_age=hrmax_age,
            hrrest_dev=hrrest_dev, hrrest_obs=hrrest_obs,
            hr_walk_true=hrw_t, hr_walk_dev=hrw_m,
            vo2_uth_true=15.3 * p.hrmax / hrrest_obs,
            vo2_uth_sensor=15.3 * p.hrmax / hrrest_dev,
            vo2_uth_dev=15.3 * hrmax_age / hrrest_dev,
            vo2_sub_true=ext(hrw_t, hrrest_obs, p.hrmax),
            vo2_sub_sensor=ext(hrw_m, hrrest_dev, p.hrmax),
            vo2_sub_dev=vo2_sub_dev,
            # step-wise decomposition of the sub-maximal estimate (v2.1)
            vo2_sub_oracle=ext(hrw_t, hrrest_obs, p.hrmax, net_walk_i),       # true HR, HRmax, economy
            vo2_sub_s=ext(hrw_m, hrrest_dev, p.hrmax, net_walk_i),            # + device HR
            vo2_sub_sf=ext(hrw_m, hrrest_dev, hrmax_age, net_walk_i),         # + age-predicted HRmax
            trimp_true=trimp(hr_t, p.hrrest, p.hrmax, p.sex),
            trimp_sensor=trimp(hr_m, p.hrrest, p.hrmax, p.sex),
            trimp_dev=trimp(hr_m, hrrest_dev, hrmax_age, p.sex),
            zone_agree_sensor=np.mean(zones(hr_t[ex], p.hrmax) == zones(hr_m[ex], p.hrmax)),
            zone_agree=np.mean(zones(hr_t[ex], p.hrmax) == zones(hr_m[ex], hrmax_age)),
            hrr60_true=hrr60_t, hrr60_dev=hrr60_m,
            walk_ee_true=ee_t[walk_m].mean() / p.mass, walk_ee_dev=ee_dev[walk_m].mean() / p.mass,
            session_ee_keytel=ee_keytel.sum() / 60,
            session_ee_true=sess_true, session_ee_dev=sess_dev, session_ee_dev_trueHR=sess_dev_tHR,
            tdee_true=sleep_true + living_true + sess_true,
            tdee_dev=sleep_dev + living_dev + sess_dev,
            tdee_dev_trueHR=sleep_dev + living_dev + sess_dev_tHR))


def readiness_detection(n=20000, shift=5.0, night_bio_sd=2.5, dev_sd=(0.0, 1.5, 3.0),
                        baseline_nights=14, alpha=0.05, seed=3):
    rng = np.random.default_rng(seed)
    from scipy.stats import norm
    zc = norm.ppf(1 - alpha)
    res = []
    for d in dev_sd:
        sd = np.sqrt(night_bio_sd**2 + d**2)
        base = rng.normal(0, sd, (n, baseline_nights))
        mu, s = base.mean(1), base.std(1, ddof=1)
        fa = np.mean((rng.normal(0, sd, n) - mu) / s > zc)
        sens = np.mean((shift + rng.normal(0, sd, n) - mu) / s > zc)
        res.append(dict(device_night_sd=d, total_sd=sd, false_alarm=fa, sensitivity=sens))
    return pd.DataFrame(res)
