#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# === System Identification from real flight pickle ===
# - Reads data via your convertToPickle.get_data(['script', pickle_path])
# - Extracts estimator, telemetry, and (optionally) radio command topics
# - Computes body-frame velocity from world velocity using attitude (quat or RPY)
# - Builds |accel| and a thrust-compensated |accel_z| (with robust fallback if thrust not logged)
# - Fits quadratic drag: |a_i| ≈ (c_Di/mass) * v_i^2  =>  c_Di = A_i * mass
# - Plots and prints the identified coefficients
# Author: ChatGPT
# Date: 2025-10-30

import numpy as np
import matplotlib.pyplot as plt
import warnings

# SciPy is used only for Rotation and curve_fit. If absent, raise a clear message.
try:
    import scipy as sp
    from scipy.spatial.transform import Rotation
    from scipy.optimize import curve_fit
except Exception as e:
    raise ImportError("This script requires SciPy (spatial.transform.Rotation and optimize.curve_fit). "
                      "Please install scipy>=1.7.0. Original error: %s" % str(e))

# Optional styling if seaborn is available
try:
    import seaborn as sns
    sns.set_style("whitegrid")
except Exception:
    pass

from convertToPickle import get_data  # provided by your environment


# -------------------------------
# Helpers
# -------------------------------

def _has_keys(d, keys):
    return all(k in d for k in keys)


def _extract_rotation_matrices(est):
    """
    Return R (Nx3x3) where each R maps body->world.
    Tries quaternions first (qx,qy,qz,qw or est['att'] Nx4), then falls back to RPY in radians.
    """
    N = None

    # Case 1: est['att'] as Nx4
    if 'att' in est and isinstance(est['att'], np.ndarray) and est['att'].ndim == 2 and est['att'].shape[1] == 4:
        q = est['att']
        N = q.shape[0]
        # Assume [x, y, z, w] (common in robotics); try both orders if needed.
        try:
            R_b2w = Rotation.from_quat(q).as_matrix()
        except Exception:
            # Try [w, x, y, z] reorder
            q2 = np.stack([q[:,1], q[:,2], q[:,3], q[:,0]], axis=1)
            R_b2w = Rotation.from_quat(q2).as_matrix()
        return R_b2w

    # Case 2: separate quaternion fields
    if _has_keys(est, ['qx', 'qy', 'qz', 'qw']):
        q = np.stack([est['qx'], est['qy'], est['qz'], est['qw']], axis=1)
        N = q.shape[0]
        R_b2w = Rotation.from_quat(q).as_matrix()
        return R_b2w

    # Case 3: Euler RPY in radians (roll=x, pitch=y, yaw=z)
    for r_keys in (['roll', 'pitch', 'yaw'], ['eulx', 'euly', 'eulz'], ['rx', 'ry', 'rz']):
        if _has_keys(est, r_keys):
            rpy = np.stack([est[r_keys[0]], est[r_keys[1]], est[r_keys[2]]], axis=1)
            N = rpy.shape[0]
            # 'xyz' means intrinsic rotations about x (roll), then y (pitch), then z (yaw)
            R_b2w = Rotation.from_euler('xyz', rpy).as_matrix()
            return R_b2w

    # If nothing is found, default to identity (assume small angles). Warn the user.
    if N is None:
        # Try infer N from a common array
        for k in ('t', 'velx', 'posx'):
            if k in est:
                N = len(est[k])
                break
        if N is None:
            raise ValueError("Cannot infer sample count to build rotation matrices.")
    warnings.warn("No attitude found in estimator. Assuming identity rotation (body≈world). "
                  "Results may be inaccurate.")
    return np.tile(np.eye(3), (N, 1, 1))


def _interp_timeseries(t_src, data_src, t_dst):
    """
    Interpolate data_src (N x C) from t_src onto t_dst using 1D linear interpolation per column.
    Returns array of shape (len(t_dst), C).
    """
    data_src = np.asarray(data_src)
    if data_src.ndim == 1:
        data_src = data_src[:, None]
    C = data_src.shape[1]
    out = np.empty((len(t_dst), C), dtype=float)
    for c in range(C):
        out[:, c] = np.interp(t_dst, t_src, data_src[:, c], left=np.nan, right=np.nan)
    return out


def _get_world_velocity(est):
    # Prefer explicit world-velocity keys
    if _has_keys(est, ['velx', 'vely', 'velz']):
        return np.stack([est['velx'], est['vely'], est['velz']], axis=1)
    if 'vel' in est and isinstance(est['vel'], np.ndarray) and est['vel'].ndim == 2 and est['vel'].shape[1] >= 3:
        return est['vel'][:, :3]
    # Some logs might have body-vel directly
    if _has_keys(est, ['velbx', 'velby', 'velbz']):
        v_body = np.stack([est['velbx'], est['velby'], est['velbz']], axis=1)
        return v_body, True  # flag: already body-frame
    raise KeyError("No velocity fields found in estimator (expected velx/vely/velz or vel[:,3]).")


def _get_accelerometer_body(tel):
    # Prefer packed 3-column 'accelerometer'
    if 'accelerometer' in tel and isinstance(tel['accelerometer'], np.ndarray) and tel['accelerometer'].ndim == 2 and tel['accelerometer'].shape[1] >= 3:
        return tel['accelerometer'][:, :3]
    # Otherwise separate fields
    for a_keys in (['ax', 'ay', 'az'], ['accx', 'accy', 'accz'], ['acc_bx', 'acc_by', 'acc_bz']):
        if _has_keys(tel, a_keys):
            return np.stack(-[tel[a_keys[0]], -tel[a_keys[1]], tel[a_keys[2]]-9.81], axis=1)
    raise KeyError("No accelerometer fields found in telemetry (expected 'accelerometer' or ax/ay/az).")


def _robust_z_thrust_per_mass(accel_b, speed_b=None):
    """
    Estimate thrust_per_mass (≈ constant offset in accel_b[:,2]) robustly.
    - If speed provided, use the lowest-speed percentile (drag≈0) to estimate the median.
    - Otherwise, use global median of accel_z.
    Returns scalar thrust_over_mass.
    """
    az = accel_b[:, 2]
    if speed_b is not None and len(speed_b) == len(az):
        # Use bottom 20% speed samples to reduce drag influence
        thresh = np.nanpercentile(speed_b, 20.0)
        mask = speed_b <= thresh
        if np.any(mask):
            return np.nanmedian(az[mask])
    return np.nanmedian(az)


def auto_system_identification(mass, body_vel, abs_acceleration, plot=False, title_suffix=""):
    """
    AUTOMATIC SYSTEM IDENTIFICATION
    Inputs:
        mass, the mass of the UAV, kg
        body_vel, (N,3) velocity of the UAV in the body axes, m/s
        abs_acceleration, (N,3) absolute value of accelerometer measurements minus thrust on z, m/s^2
        plot, bool to plot accelerometer vs speed.
    Outputs:
        (c_Dx, c_Dy, c_Dz) fitted drag coefficients for a quadratic drag model F_D = -c_D * |V| * V.
    """
    def parabola(x, A):
        return A * (x ** 2)

    xdata = body_vel.astype(float)
    ydata = abs_acceleration.astype(float)

    # Use absolute velocity magnitude per-axis to better condition the fit
    xfit = np.abs(xdata)

    # Light NaN/outlier handling
    def fit_axis(i, color='k', label=''):
        xi = xfit[:, i]
        yi = ydata[:, i]
        mask = np.isfinite(xi) & np.isfinite(yi)
        xi, yi = xi[mask], yi[mask]
        if len(xi) < 10:
            raise RuntimeError(f"Not enough valid samples to fit axis {i}.")
        # Clip extreme outliers (top/bottom 1%)
        lo, hi = np.percentile(yi, [1, 99])
        m2 = (yi >= lo) & (yi <= hi)
        xi, yi = xi[m2], yi[m2]
        # Fit with nonnegative A
        A, _ = curve_fit(parabola, xi, yi, p0=[0.01], bounds=(0, np.inf), maxfev=20000)
        A = float(A[0])
        return A, xi, yi

    Ax, xix, yix = fit_axis(0, color='r', label='X')
    Ay, xiy, yiy = fit_axis(1, color='g', label='Y')
    Az, xiz, yiz = fit_axis(2, color='b', label='Z')

    c_Dx = Ax * mass
    c_Dy = Ay * mass
    c_Dz = Az * mass

    if plot:
        fig, axes = plt.subplots(nrows=3, ncols=1, sharex=True, num=f"Fitting Data {title_suffix}")
        # X
        ax = axes[0]
        ax.plot(xix, yix, '.', markersize=4, label="Data")
        xs = np.linspace(0, max(1e-9, np.nanmax(xix)), 200)
        ax.plot(xs, Ax * (xs ** 2), '-', label="Quadratic Fit")
        ax.set_ylabel("|Accel X| [m/s²]")
        ax.legend()
        # Y
        ax = axes[1]
        ax.plot(xiy, yiy, '.', markersize=4, label="Data")
        xs = np.linspace(0, max(1e-9, np.nanmax(xiy)), 200)
        ax.plot(xs, Ay * (xs ** 2), '-', label="Quadratic Fit")
        ax.set_ylabel("|Accel Y| [m/s²]")
        ax.legend()
        # Z
        ax = axes[2]
        ax.plot(xiz, yiz, '.', markersize=4, label="Data")
        xs = np.linspace(0, max(1e-9, np.nanmax(xiz)), 200)
        ax.plot(xs, Az * (xs ** 2), '-', label="Quadratic Fit")
        ax.set_xlabel("|Body Velocity| [m/s] per-axis")
        ax.set_ylabel("|Accel Z| [m/s²] (minus thrust)")
        ax.legend()
        plt.tight_layout()

    return (c_Dx, c_Dy, c_Dz)


def run_system_id(
    pickle_file_path,
    vehicle_id="119",
    mass=0.81,
    time_window_s=(3.0, 42.0),
    min_speed_for_fit=0.1,
    do_plots=True,
):
    """
    Orchestrates:
    - read pickle
    - align times
    - compute body velocity and (|accel| with z minus thrust)
    - fit and return (c_Dx, c_Dy, c_Dz)
    """
    # --- Load data ---
    dat, fname = get_data(['script', pickle_file_path])
    print("Loaded pickle:", fname)

    # Topics
    est = dat['/estimator' + vehicle_id]
    tel = dat['/telemetry' + vehicle_id]
    radio = dat.get('/radio_command' + vehicle_id, {})  # optional

    # --- Time alignment & slicing ---
    t_est = np.asarray(est['t'], dtype=float)
    t_tel = np.asarray(tel['t'], dtype=float)

    t0 = float(t_est[0])
    t_rel_est = t_est - t0
    t_rel_tel = t_tel - t0

    t_start_s, t_end_s = time_window_s
    mask_est = (t_rel_est >= t_start_s) & (t_rel_est <= t_end_s)
    if not np.any(mask_est):
        raise ValueError("time_window_s selects no samples in estimator times. "
                         f"Avail. range: [{t_rel_est.min():.3f}, {t_rel_est.max():.3f}] s")

    # Slice estimator time grid
    t_rel = t_rel_est[mask_est]

    # --- Velocities ---
    # May return world vel, or (v_body, True) if already body frame
    v_world_or_body = _get_world_velocity(est)
    already_body = False
    if isinstance(v_world_or_body, tuple):
        v_body = v_world_or_body[0][mask_est]
        already_body = True
    else:
        v_world = v_world_or_body[mask_est]

    # --- Rotations ---
    if not already_body:
        R_b2w_full = _extract_rotation_matrices(est)
        R_b2w = R_b2w_full[mask_est]  # (N,3,3)
        # v_body = R^T * v_world
        v_body = np.einsum('nij,nj->ni', np.transpose(R_b2w, (0, 2, 1)), v_world)

    # --- Accelerometer in body frame ---
    acc_body_full = _get_accelerometer_body(tel)
    acc_body = _interp_timeseries(t_rel_tel, acc_body_full, t_rel)  # align to est grid

    # --- Build |accel| with z minus thrust (robust fallback) ---
    speed_b = np.linalg.norm(v_body, axis=1)
    thrust_over_m_est = _robust_z_thrust_per_mass(acc_body, speed_b=speed_b)
    # Absolute values per-axis; subtract thrust/mass on z only
    abs_accel = np.abs(acc_body.copy())
    abs_accel[:, 2] = np.abs(acc_body[:, 2] - thrust_over_m_est)

    # --- Optional: gate small speeds to avoid dividing by near-zero & to reduce noise
    fit_mask = speed_b >= float(min_speed_for_fit)
    if np.count_nonzero(fit_mask) < 50:
        warnings.warn("Very few samples above min_speed_for_fit; relaxing threshold to 0 m/s.")
        fit_mask = np.isfinite(speed_b)

    v_body_fit = v_body[fit_mask]
    abs_accel_fit = abs_accel[fit_mask]

    # --- Fit aero coefficients ---
    c_Dx, c_Dy, c_Dz = auto_system_identification(
        mass=mass,
        body_vel=v_body_fit,
        abs_acceleration=abs_accel_fit,
        plot=do_plots,
        title_suffix=f"(ID {vehicle_id})"
    )

    print("\n=== Identified Quadratic Drag Coefficients ===")
    print(f"c_Dx = {c_Dx:.6f}  [N·s²/m²]")
    print(f"c_Dy = {c_Dy:.6f}  [N·s²/m²]")
    print(f"c_Dz = {c_Dz:.6f}  [N·s²/m²] (approx; relies on thrust_z estimate)")

    if do_plots:
        # Quick context plots (XYX pos/vel/acc if available), optional
        try:
            fig = plt.figure(figsize=(14, 7))
            fig.suptitle("Body Vel & Acc (windowed)")
            ax1 = fig.add_subplot(2, 1, 1)
            ax1.plot(t_rel, v_body[:, 0], label='v_bx')
            ax1.plot(t_rel, v_body[:, 1], label='v_by')
            ax1.plot(t_rel, v_body[:, 2], label='v_bz')
            ax1.set_ylabel("Body vel [m/s]")
            ax1.legend()

            ax2 = fig.add_subplot(2, 1, 2)
            ax2.plot(t_rel, abs_accel[:, 0], label='|acc_x|')
            ax2.plot(t_rel, abs_accel[:, 1], label='|acc_y|')
            ax2.plot(t_rel, abs_accel[:, 2], label='|acc_z - thrust/m|')
            ax2.axhline(thrust_over_m_est, linestyle='--', linewidth=1, label='thrust/m est (z baseline)')
            ax2.set_xlabel("t [s]")
            ax2.set_ylabel("[m/s²]")
            ax2.legend()
            plt.tight_layout()
            plt.show()
        except Exception as e:
            warnings.warn(f"Plotting failed: {e}")

    return dict(c_Dx=c_Dx, c_Dy=c_Dy, c_Dz=c_Dz,
                thrust_over_m_est=thrust_over_m_est)


if __name__ == "__main__":
    # --- USER CONFIG ---
    pickle_file_path = "./windest/data/flight_1.bag"   # <-- set your file
    vehicle_id = "119"
    mass = 0.81  # kg
    # Choose the time window [s] you used for plotting: (3, 42)
    time_window_s = (3.0, 42.0)
    # Only keep samples with body-speed >= this for fitting (reduces hover/noise bias)
    min_speed_for_fit = 0.1  # m/s

    results = run_system_id(
        pickle_file_path=pickle_file_path,
        vehicle_id=vehicle_id,
        mass=mass,
        time_window_s=time_window_s,
        min_speed_for_fit=min_speed_for_fit,
        do_plots=True,
    )
    print("Results:", results)