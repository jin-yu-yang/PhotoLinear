import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------- CSV parsing (matches your uploaded file structure) ----------
def parse_photoelectric_csv(path, colors=("red", "green", "blue"), R_ohms=1e6):
    raw = pd.read_csv(path)
    colors = set(c.lower() for c in colors)
    blocks = {}

    def extract_block(start_row):
        V = raw.iloc[start_row, 1:].astype(float).to_numpy()
        sV = raw.iloc[start_row + 1, 1:].astype(float).to_numpy()
        dvm = raw.iloc[start_row + 2, 1:].astype(float).to_numpy()
        sdvm = raw.iloc[start_row + 3, 1:].astype(float).to_numpy()
        mask = ~(np.isnan(V) | np.isnan(sV) | np.isnan(dvm) | np.isnan(sdvm))
        
        df = pd.DataFrame({"V": V[mask], "sV": sV[mask], "dvm": dvm[mask], "sdvm": sdvm[mask]})
        
        # Convert to anode current in µA.
        # dvm is the voltage drop across the sense resistor.
        #   I[A] = V/R  ->  I[µA] = (V/R) * 1e6
        df["I_uA"] = (df["dvm"] / float(R_ohms)) * 1e6
        df["sI_uA"] = (df["sdvm"] / float(R_ohms)) * 1e6
        
        return df

    first_name = raw.columns[0].strip().lower()
    r = 0
    if first_name in colors:
        blocks[first_name] = extract_block(0)
        r = 4

    while r < len(raw):
        tag = str(raw.iloc[r, 0]).strip().lower()
        if tag in colors and (r + 4) < len(raw):
            blocks[tag] = extract_block(r + 1)
            r += 5
        else:
            r += 1

    return blocks


# ---------- weighted linear regression ----------
def weighted_line_fit(x, y, sy):
    """
    Weighted least squares fit y = m x + b.
    Returns (m, b, cov[[m,b]], chi2, dof).
    Covariance inflated by reduced chi^2 (robust-ish against mild nonlinearity).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sy = np.asarray(sy, dtype=float)

    # Numerical hygiene: zero/negative uncertainties explode weights.
    # Replace any non-positive sy with the smallest positive sy in the window.
    sy_fixed = np.where(sy > 0, sy, np.nan)
    min_pos = np.nanmin(sy_fixed)
    if not np.isfinite(min_pos):
        raise ValueError("All provided uncertainties are non-positive/NaN; cannot do weighted fit.")
    sy = np.where(np.isfinite(sy_fixed), sy_fixed, min_pos)

    w = 1.0 / (sy**2)
    W = np.sum(w)
    if not np.isfinite(W) or W <= 0:
        raise ValueError("Invalid weights in weighted fit (check sy values).")
    xbar = np.sum(w * x) / W
    ybar = np.sum(w * y) / W

    Sxx = np.sum(w * (x - xbar) ** 2)
    Sxy = np.sum(w * (x - xbar) * (y - ybar))

    if not np.isfinite(Sxx) or Sxx <= 0:
        raise ValueError("Degenerate weighted fit: Sxx is zero/invalid (x has no spread).")

    m = Sxy / Sxx
    b = ybar - m * xbar

    yfit = m * x + b
    chi2 = np.sum(((y - yfit) / sy) ** 2)
    dof = max(1, len(x) - 2)
    s2 = chi2 / dof

    cov = np.array([
        [1.0 / Sxx,          -xbar / Sxx],
        [-xbar / Sxx, (1.0 / W + xbar**2 / Sxx)],
    ]) * s2

    return m, b, cov, chi2, dof


def choose_baseline_region(V, y, sy,
                           min_pts=6, max_pts=30,
                           slope_sig_weight=0.01, # one might use 0.15 or 0.05 for general usage; but I deliberately changed this to a smaller value to ease the criterion to select more
                           length_bonus=10): # one might use 0.02 or 0.05 for general usage; but I deliberately changed this to a significantly larger value since our daseline is wonky
    """
    Baseline is high-V region. Try the last N points and select a window that:
      - has small reduced chi^2 (line explains data well)
      - has small-ish slope significance (close to flat), but not too strict
      - is encouraged to include more points via length_bonus
    """
    n = len(V)
    best = None

    for pts in range(min_pts, min(max_pts, n) + 1):
        start = n - pts
        m, b, cov, chi2, dof = weighted_line_fit(V[start:], y[start:], sy[start:])

        red_chi2 = chi2 / max(1, dof)  # <-- key change vs. your current chi2 sum :contentReference[oaicite:1]{index=1}
        sig_m = math.sqrt(max(cov[0, 0], 0.0))
        slope_sig = abs(m) / (sig_m + 1e-15)  # “how many sigmas from flat?”

        # Lower score is better:
        score = red_chi2 + slope_sig_weight * slope_sig - length_bonus * pts

        if best is None or score < best["score"]:
            best = dict(start=start, pts=pts, m=m, b=b, cov=cov,
                        chi2=chi2, dof=dof, red_chi2=red_chi2,
                        slope_sig=slope_sig, score=score)

    return best


# ---------- signal region picking WITHOUT subtracting baseline ----------
def pick_linear_signal_region_raw(V, y, sy, yB_pred, end_before,
                                  min_pts=4, max_pts=10, signal_strength=0.25):
    """
    Choose a window in the early, negative-current part of the curve that is linear,
    avoiding the transition curve near the baseline.

    Requirements for a candidate window [i:j]:
      - y < 0 for all points (photocurrent negative region)
      - y is meaningfully below baseline: y < yB_pred - margin
      - slope m > 0 (current rising toward baseline as V increases)
      - window ends before transition zone (end_before)

    signal_strength controls how far below baseline we insist the window is.
    """
    best = None

    # Estimate a characteristic "depth" of the negative signal:
    # use the most negative point relative to baseline (based on current baseline estimate)
    depth = np.min(y - yB_pred)  # negative number, e.g. -0.30 V
    depth_mag = abs(depth) if depth < 0 else 0.0
    margin = signal_strength * depth_mag  # require at least this much separation from baseline

    for j in range(min_pts, end_before + 1):
        for pts in range(min_pts, max_pts + 1):
            i = j - pts
            if i < 0:
                continue

            # Negative photocurrent region
            if np.any(y[i:j] > 0):
                continue

            # Ensure we're still in the "linear signal" zone, not in the transition toward baseline
            if np.any(y[i:j] > (yB_pred[i:j] - margin)):
                continue

            m, b, cov, chi2, dof = weighted_line_fit(V[i:j], y[i:j], sy[i:j])
            if m <= 0:
                continue

            red = chi2 / max(1, dof)
            score = red - 0.03 * pts  # slight preference for longer windows if still linear

            if best is None or score < best["score"]:
                best = dict(i=i, j=j, pts=pts, m=m, b=b, cov=cov, chi2=chi2, dof=dof, score=score)

    if best is None:
        raise RuntimeError(
            "No clean linear negative signal window found. "
            "Try lowering signal_strength (e.g. 0.15) or adjusting min_pts/max_pts."
        )

    return best


def line_intersection(m1, b1, m2, b2):
    """
    Intersection x where m1 x + b1 = m2 x + b2.
    """
    denom = (m1 - m2)
    if abs(denom) < 1e-12:
        return np.nan
    return (b2 - b1) / denom


# ---------- main V0 estimator: intersection of raw signal line with baseline line ----------
def stopping_potential_V0_no_subtract(df,
                                      baseline_min_pts=6, baseline_max_pts=15,
                                      signal_min_pts=4, signal_max_pts=10,
                                      signal_strength=0.25,
                                      mc_samples=10000, seed=0):
    df = df.sort_values("V")
    V = df["V"].to_numpy()
    sV = df["sV"].to_numpy()

    # Use current consistently everywhere (fit + MC + plots).
    y = df["I_uA"].to_numpy()
    sy = df["sI_uA"].to_numpy()

    # 1) baseline fit
    base = choose_baseline_region(V, y, sy, min_pts=baseline_min_pts, max_pts=baseline_max_pts)
    startB = base["start"]
    mB, bB, covB = base["m"], base["b"], base["cov"]

    # baseline prediction using best-fit params
    yB_pred = mB * V + bB

    # 2) define a safe "end_before": stop searching for signal windows before the transition region.
    # We say transition begins when y gets within a small fraction of the (baseline-relative) depth.
    depth = np.min(y - yB_pred)  # negative
    eps = 0.02 * abs(depth) if depth < 0 else 0.0

    idx = np.where((y - yB_pred) > -eps)[0]
    if len(idx) > 0:
        end_before = min(idx[0], startB)
    else:
        end_before = startB
    end_before = max(end_before, signal_min_pts)

    # 3) pick the linear signal region on RAW y (negative), explicitly avoiding transition
    sig = pick_linear_signal_region_raw(
        V, y, sy, yB_pred, end_before=end_before,
        min_pts=signal_min_pts, max_pts=signal_max_pts,
        signal_strength=signal_strength
    )
    i, j = sig["i"], sig["j"]
    mS, bS, covS = sig["m"], sig["b"], sig["cov"]

    # 4) stopping potential = intersection of signal line and baseline line
    V0 = line_intersection(mS, bS, mB, bB)

    # 5) Monte Carlo uncertainty (includes V and y measurement noise)
    rng = np.random.default_rng(seed)

    V0_samples = []
    for _ in range(mc_samples):
        Vs = V + rng.normal(0.0, sV)
        ys = y + rng.normal(0.0, sy)

        # Fit baseline on same baseline window (by indices)
        mBs, bBs, *_ = weighted_line_fit(Vs[startB:], ys[startB:], sy[startB:])

        # Fit signal on same chosen signal indices
        mSs, bSs, *_ = weighted_line_fit(Vs[i:j], ys[i:j], sy[i:j])

        xint = line_intersection(mSs, bSs, mBs, bBs)
        if np.isfinite(xint):
            V0_samples.append(xint)

    V0_samples = np.array(V0_samples)
    sigma_V0_mc = float(np.std(V0_samples, ddof=1))

    return {
        "V0": float(V0),
        "sigma_V0_mc": sigma_V0_mc,
        "signal_window_idx": (int(i), int(j)),
        "baseline_start_idx": int(startB),
        "baseline_fit": (float(mB), float(bB)),
        "signal_fit_raw": (float(mS), float(bS)),
        "end_before_idx": int(end_before),
    }


def plot_diagnostic_raw(df, result, title=""):
    df = df.sort_values("V")
    V = df["V"].to_numpy()
    y = df["I_uA"].to_numpy()     # Changed from "dvm"
    sy = df["sI_uA"].to_numpy()   # Changed from "sdvm"

    mB, bB = result["baseline_fit"]
    mS, bS = result["signal_fit_raw"]
    V0 = result["V0"]
    i, j = result["signal_window_idx"]
    startB = result["baseline_start_idx"]

    xs = np.linspace(V.min(), V.max(), 400)
    plt.figure()
    plt.errorbar(V, y, yerr=sy, fmt="o", capsize=2, label="raw data")
    plt.plot(xs, mB * xs + bB, linewidth=2, label="baseline fit (high V)")
    plt.plot(xs, mS * xs + bS, linewidth=2, label="signal fit (picked linear negative region)")
    plt.axvline(V0, linestyle="--", linewidth=2, label=f"V0 = {V0:.4f} V")

    plt.scatter(V[i:j], y[i:j], s=80, facecolors='none', edgecolors='k', label="picked signal points")
    plt.scatter(V[startB:], y[startB:], s=80, facecolors='none', edgecolors='gray', label="baseline points")

    plt.xlabel("Retarding potential V (V)")
    plt.ylabel("Anode Current I (µA)")  # Updated label
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    path = "photoelectric_effect.csv"  # adjust if needed

    blocks = parse_photoelectric_csv(path)

    for color, dfc in blocks.items():
        res = stopping_potential_V0_no_subtract(
            dfc,
            baseline_min_pts=6, baseline_max_pts=24,
            signal_min_pts=4, signal_max_pts=10,
            signal_strength=0.25,   # stricter -> further from transition
            mc_samples=10000, seed=1
        )
        print(
            f"{color:>5s}: V0 = {res['V0']:.4f} ± {res['sigma_V0_mc']:.4f} V (MC)  "
            f"signal idx={res['signal_window_idx']}, baseline start={res['baseline_start_idx']}"
        )

        # Uncomment to visualize the chosen regions and intersection:
        plot_diagnostic_raw(dfc, res, title=f"{color} LED")