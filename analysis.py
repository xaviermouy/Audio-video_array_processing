import sys
sys.path.insert(0, r'C:\Users\xavier.mouy\Documents\GitHub\XAV-arrays\localization')
sys.path.insert(0, r'C:\Users\xavier.mouy\Documents\GitHub\XAV-arrays\new')

import itertools
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import ecosound.core.tools
from ecosound.core.annotation import Annotation
from ecosound.core.audiotools import Sound, upsample as _upsample
from ecosound.core.measurement import Measurement
import ecosound
import localization
import tools as loc_tools
from tdoa import gcc, gcc_phat
from scipy.signal import hilbert
import os

matplotlib.use('Qt5Agg')
plt.ion()

# Consistent hydrophone colours — tab10 palette, indexed by channel number
_HP_COLORS = plt.cm.tab10.colors   # 10 RGBA colours (tuple)

def _hpc(ch):
    """Return the tab10 colour for hydrophone channel ch (int)."""
    return _HP_COLORS[int(ch) % 10]


# =============================================================================
# Processing functions
# =============================================================================

def upsample_stack(waveform_stack, fs, upsample_res_sec):
    """Upsample all waveforms to upsample_res_sec resolution.

    Returns the upsampled stack and the new sampling frequency.
    If upsample_res_sec >= 1/fs the stack and fs are returned unchanged.
    """
    if upsample_res_sec is not None and upsample_res_sec < (1 / fs):
        upsampled      = [_upsample(wf, 1 / fs, upsample_res_sec) for wf in waveform_stack]
        waveform_stack = [wf_up for wf_up, _ in upsampled]
        fs             = upsampled[0][1]
    return waveform_stack, fs


def tighten_waveforms(waveform_stack, fs, ref_channel, method='envelope',
                      energy_window_perc=90,
                      peak_half_width_sec=0.010,
                      envelope_threshold_perc=10,
                      envelope_pad_sec=0.002):
    """Crop all waveforms to a tight window around the signal on ref_channel.

    method : 'cumulative_energy' | 'peak_window' | 'envelope'

    Returns the cropped stack and the time axis in ms (at the given fs).
    """
    ref_wf = waveform_stack[ref_channel]
    if method == 'cumulative_energy':
        chunk = ecosound.core.tools.tighten_signal_limits(ref_wf, energy_window_perc)
    elif method == 'peak_window':
        chunk = ecosound.core.tools.tighten_signal_peak_window(ref_wf, fs, peak_half_width_sec)
    else:  # 'envelope'
        chunk = ecosound.core.tools.tighten_signal_envelope(
            ref_wf, fs, envelope_threshold_perc, envelope_pad_sec
        )
    waveform_stack = [wf[chunk[0]:chunk[1]] for wf in waveform_stack]
    t_ms = np.arange(len(waveform_stack[0])) / fs * 1000
    return waveform_stack, t_ms


def compute_tdoas(waveform_stack, pairs, fs, tdoa_max_sec, method='gcc_phat'):
    """Estimate TDOAs for all hydrophone pairs using GCC or GCC-PHAT.

    method : 'gcc' | 'gcc_phat'

    Returns
    -------
    tdoa_sec  : ndarray (n_pairs, 1) — TDOA in seconds
    corr      : ndarray (n_pairs, 1) — peak correlation value
    cc_list   : list of ndarray — correlation function per pair
    lags_list : list of ndarray — lag samples per pair
    """
    fn = gcc_phat if method == 'gcc_phat' else gcc
    tdoa_list, corr_list, cc_list, lags_list = [], [], [], []
    for pair in pairs:
        tdoa, corr, cc, lags = fn(waveform_stack[pair[0]], waveform_stack[pair[1]],
                                   fs, tdoa_max_sec)
        tdoa_list.append(tdoa)
        corr_list.append(corr)
        cc_list.append(cc)
        lags_list.append(lags)
    tdoa_sec = np.array(tdoa_list).reshape(-1, 1)
    corr     = np.array(corr_list).reshape(-1, 1)
    return tdoa_sec, corr, cc_list, lags_list


def grid_search_localize(tdoa_ref_sec, corr_ref, modelled_tdoa_grid,
                          grid_coords, min_corr_val, CI_percentage):
    """Grid-search localization with PPD credibility intervals.

    Returns
    -------
    m      : ndarray (3,) — best-fit (x, y, z) in metres
    Px_CI, Py_CI, Pz_CI : [low, high] credibility interval per axis
    loc_ok : bool — False if any pair correlation is below min_corr_val
    """
    loc_ok = bool(np.min(corr_ref) >= min_corr_val)

    delta_tdoa      = modelled_tdoa_grid - tdoa_ref_sec   # (n_pairs, n_grid_pts)
    delta_tdoa_norm = np.linalg.norm(delta_tdoa, axis=0)
    min_idx         = np.argmin(delta_tdoa_norm)
    m               = grid_coords[min_idx]

    if not loc_ok:
        return m, [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan], loc_ok, None

    tdoa_err_std = np.sqrt(
        np.sum(delta_tdoa[:, min_idx] ** 2) / (delta_tdoa[:, min_idx].size - 1)
    )
    L   = np.exp(-delta_tdoa_norm ** 2 / (2 * tdoa_err_std ** 2))
    PPD = L / L.sum()

    PPD_xr = pd.DataFrame({
        'x': grid_coords[:, 0], 'y': grid_coords[:, 1],
        'z': grid_coords[:, 2], 'PPD': PPD,
    }).set_index(['x', 'y', 'z']).to_xarray()

    Px = PPD_xr.PPD.sum('z').sum('y')
    Py = PPD_xr.PPD.sum('x').sum('z')
    Pz = PPD_xr.PPD.sum('x').sum('y')

    Px_CI = localization.GridSearch.calc_credibility_interval(
        Px['x'].values, Px.to_numpy(), m[0], CI_percentage)
    Py_CI = localization.GridSearch.calc_credibility_interval(
        Py['y'].values, Py.to_numpy(), m[1], CI_percentage)
    Pz_CI = localization.GridSearch.calc_credibility_interval(
        Pz['z'].values, Pz.to_numpy(), m[2], CI_percentage)

    return m, Px_CI, Py_CI, Pz_CI, loc_ok, PPD_xr


# =============================================================================
# Plot functions
# =============================================================================

def _det_title(detec_idx, detec):
    return (f'Detection {detec_idx + 1} | '
            f't=[{detec["time_min_offset"]:.3f}, {detec["time_max_offset"]:.3f}] s  '
            f'f=[{detec["frequency_min"]:.0f}, {detec["frequency_max"]:.0f}] Hz')


def plot_waveform_stack(waveform_stack, fs, hp_channels, ref_channel,
                        detec_idx, detec, title_suffix='', vlines_ms=None):
    """One subplot per hydrophone, stacked vertically."""
    n_ch  = len(waveform_stack)
    t_ms  = np.arange(len(waveform_stack[0])) / fs * 1000
    fig, axes = plt.subplots(n_ch, 1, figsize=(10, 2 * n_ch), sharex=True)
    if n_ch == 1:
        axes = [axes]
    for ch_idx, (ax, wf) in enumerate(zip(axes, waveform_stack)):
        ax.plot(t_ms, wf, lw=0.6, color=_hpc(hp_channels[ch_idx]))
        if vlines_ms is not None:
            for v in vlines_ms:
                ax.axvline(v, color='red', lw=1.0, ls='--', alpha=0.8)
        ax.set_ylabel(f'CH{hp_channels[ch_idx]}', fontsize=8)
        ax.yaxis.set_tick_params(labelsize=7)
        if ch_idx == ref_channel:
            ax.set_facecolor('#f0f4ff')
    axes[-1].set_xlabel('Time (ms)')
    fig.suptitle(f'{_det_title(detec_idx, detec)}  —  {title_suffix}')
    fig.tight_layout()
    return fig


def plot_waveforms_overlaid(waveform_stack, t_ms, hp_channels, ref_channel,
                             detec_idx, detec, title_suffix='tightened waveforms'):
    """All channels normalised and overlaid on one axes."""
    fig, ax = plt.subplots(figsize=(10, 3))
    for ch_idx, wf in enumerate(waveform_stack):
        ax.plot(t_ms, wf / (np.max(np.abs(wf)) or 1),
                color=_hpc(hp_channels[ch_idx]),
                lw=1.2 if ch_idx == ref_channel else 0.7,
                alpha=1.0 if ch_idx == ref_channel else 0.75,
                label=f'CH{hp_channels[ch_idx]}')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Norm. amplitude')
    ax.legend(fontsize=7, ncol=len(waveform_stack))
    ax.set_title(f'{_det_title(detec_idx, detec)}  —  {title_suffix}')
    fig.tight_layout()
    return fig


def plot_tightening_comparison(waveform_stack, fs, ref_channel, hp_channels,
                                chunk_m1, chunk_m2, chunk_m3,
                                peak_half_width_sec, envelope_threshold_perc,
                                detec_idx, detec):
    """Waveform + envelope with the three tightening windows overlaid."""
    ref_wf    = waveform_stack[ref_channel]
    t_ms      = np.arange(len(ref_wf)) / fs * 1000
    envelope  = np.abs(hilbert(ref_wf))

    fig, (ax_wf, ax_env) = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    ax_wf.plot(t_ms, ref_wf,  color='#444', lw=0.6, label='waveform')
    ax_env.plot(t_ms, envelope, color='#444', lw=0.8, label='envelope')
    ax_env.axhline(envelope.max() * envelope_threshold_perc / 100,
                   color='C2', lw=0.8, ls=':',
                   label=f'M3 threshold ({envelope_threshold_perc}%)')

    for label, chunk, color in [
        ('M1 cumul. energy', chunk_m1, 'C0'),
        (f'M2 peak ±{peak_half_width_sec*1000:.0f} ms', chunk_m2, 'C1'),
        (f'M3 envelope >{envelope_threshold_perc}%', chunk_m3, 'C2'),
    ]:
        dur_ms = (chunk[1] - chunk[0]) / fs * 1000
        for ax in (ax_wf, ax_env):
            ax.axvline(chunk[0] / fs * 1000, color=color, lw=1.2, ls='--')
            ax.axvline(chunk[1] / fs * 1000, color=color, lw=1.2, ls='--',
                       label=f'{label}  ({dur_ms:.1f} ms)')

    ax_wf.set_ylabel('Amplitude')
    ax_env.set_ylabel('Envelope')
    ax_env.set_xlabel('Time (ms)')
    ax_wf.legend(fontsize=7, loc='upper right')
    ax_env.legend(fontsize=7, loc='upper right')
    fig.suptitle(f'{_det_title(detec_idx, detec)}  —  '
                 f'tightening comparison (ref CH{hp_channels[ref_channel]})')
    fig.tight_layout()
    return fig


def plot_tdoa_pairs(waveform_stack, fs, pairs, pair_labels, hp_channels,
                    cc_list, lags_list, tdoa_sec_list, corr_list,
                    tdoa_max_sec, detec_idx, detec, method_name='GCC-PHAT'):
    """One column per pair: normalised waveform overlay (top) + correlation (bottom)."""
    n_pairs = len(pairs)
    fig, axes = plt.subplots(2, n_pairs, figsize=(5 * n_pairs, 5), squeeze=False)

    for col, (pair, label, cc, lags, tdoa, corr) in enumerate(
        zip(pairs, pair_labels, cc_list, lags_list, tdoa_sec_list, corr_list)
    ):
        ch_i, ch_j = pair
        t_ms   = np.arange(len(waveform_stack[ch_i])) / fs * 1000
        lag_ms = lags / fs * 1000

        # row 0 — waveforms
        ax_wv = axes[0, col]
        ax_wv.plot(t_ms, waveform_stack[ch_i] / (np.max(np.abs(waveform_stack[ch_i])) or 1),
                   color=_hpc(hp_channels[ch_i]), lw=0.7, label=f'CH{hp_channels[ch_i]}')
        ax_wv.plot(t_ms, waveform_stack[ch_j] / (np.max(np.abs(waveform_stack[ch_j])) or 1),
                   color=_hpc(hp_channels[ch_j]), lw=0.7, alpha=0.7, label=f'CH{hp_channels[ch_j]}')
        ax_wv.set_xlabel('Time (ms)')
        ax_wv.set_ylabel('Norm. amplitude')
        ax_wv.legend(fontsize=7)
        ax_wv.set_title(label, fontsize=9)

        # row 1 — correlation function
        ax_cc    = axes[1, col]
        # Use the computed TDOA to find the correct peak index (search-window peak,
        # not global argmax which can point to a spurious out-of-window peak).
        peak_idx = int(np.argmin(np.abs(lags - round(tdoa * fs))))
        ax_cc.plot(lag_ms, cc, color='black', lw=0.8)
        ax_cc.axvline(lag_ms[peak_idx], color='tab:red', lw=1.2, ls='--')
        ax_cc.scatter([lag_ms[peak_idx]], [cc[peak_idx]], color='tab:red', zorder=5, s=40)
        ax_cc.text(lag_ms[peak_idx], cc[peak_idx],
                   f'  {tdoa * 1000:+.3f} ms\n  corr={corr:.3f}',
                   fontsize=7, va='top', color='tab:red')
        ax_cc.axvspan(-tdoa_max_sec * 1000, tdoa_max_sec * 1000,
                      alpha=0.08, color='green')
        ax_cc.set_xlabel('Lag (ms)')
        ax_cc.set_ylabel(method_name)
        cc_margin = 0.1 * max(cc.max() - cc.min(), 1e-6)
        ax_cc.set_ylim(cc.min() - cc_margin, cc.max() + cc_margin)

    fig.suptitle(f'{_det_title(detec_idx, detec)}  —  {method_name} cross-correlations')
    fig.tight_layout()
    return fig


def plot_localization_3d(m, Px_CI, Py_CI, Pz_CI, loc_ok,
                          hp_x, hp_y, hp_z, hp_channels,
                          x_unique, y_unique, z_unique,
                          corr_ref, min_corr_val, detec_idx, detec):
    """3D scatter: hydrophones + best-fit location + 68% CI cross-hair."""
    fig = plt.figure(figsize=(7, 6))
    ax  = fig.add_subplot(111, projection='3d')

    for i in range(len(hp_x)):
        ax.scatter([hp_x[i]], [hp_y[i]], [hp_z[i]], c=[_hpc(hp_channels[i])],
                   s=40, marker='o', depthshade=False, zorder=5,
                   label=f'CH{hp_channels[i]}')

    if loc_ok:
        ax.scatter([m[0]], [m[1]], [m[2]],
                   c='0.7', marker='*', s=150, label='Location', zorder=6,
                   edgecolors='k', linewidths=0.5)
        ax.plot([Px_CI[0], Px_CI[1]], [m[1],     m[1]    ], [m[2],     m[2]    ],
                color='0.4', lw=1.0, label='68% CI')
        ax.plot([m[0],     m[0]    ], [Py_CI[0], Py_CI[1]], [m[2],     m[2]    ],
                color='0.4', lw=1.0)
        ax.plot([m[0],     m[0]    ], [m[1],     m[1]    ], [Pz_CI[0], Pz_CI[1]],
                color='0.4', lw=1.0)
        ci_str = (f'68% CI: x±{(Px_CI[1]-Px_CI[0])/2:.3f}  '
                  f'y±{(Py_CI[1]-Py_CI[0])/2:.3f}  '
                  f'z±{(Pz_CI[1]-Pz_CI[0])/2:.3f} m')
        fig.suptitle(f'{_det_title(detec_idx, detec)}\n'
                     f'x={m[0]:.3f}  y={m[1]:.3f}  z={m[2]:.3f} m  |  {ci_str}',
                     fontsize=8)
    else:
        fig.suptitle(f'{_det_title(detec_idx, detec)}\n'
                     f'REJECTED  (min corr={np.min(corr_ref):.3f} < {min_corr_val})',
                     fontsize=8, color='tab:red')

    ax.set_xlim(x_unique[0], x_unique[-1])
    ax.set_ylim(y_unique[0], y_unique[-1])
    ax.set_zlim(z_unique[0], z_unique[-1])
    ax.set_box_aspect([x_unique[-1] - x_unique[0],
                       y_unique[-1] - y_unique[0],
                       z_unique[-1] - z_unique[0]])
    ax.set_xlabel('X (m)', fontsize=8)
    ax.set_ylabel('Y (m)', fontsize=8)
    ax.set_zlabel('Z (m)', fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_localization_2d(m, Px_CI, Py_CI, Pz_CI, loc_ok,
                         hp_x, hp_y, hp_z, hp_channels,
                         x_unique, y_unique, z_unique,
                         detec_idx, detec, figsize=(15.1, 7.52)):
    """Orthogonal 2D projections of the MAP estimate and CI cross-hairs.

    Same layout as plot_ppd_slices (XY left column, XZ/YZ stacked right) but
    without the PPD heatmap — shows hydrophone positions, MAP star, and
    credibility-interval cross-hairs projected onto each plane.
    """
    x0, y0, z0 = m

    # Data ranges from grid
    dx = x_unique[-1] - x_unique[0]
    dy = y_unique[-1] - y_unique[0]
    dz = z_unique[-1] - z_unique[0]

    # ── Fixed margins & gaps (identical to plot_ppd_slices) ──────────────────
    m_left   = 0.60
    m_right  = 0.80
    m_bottom = 0.50
    m_top    = 0.60
    gap_row  = 0.55
    cb_gap   = 0.25
    cb_w     = 0.20

    fig_w, fig_h = figsize

    ax_xy_h = fig_h - m_bottom - m_top
    ax_w_l  = ax_xy_h * dx / dy
    ax_w_r  = (ax_xy_h - gap_row) / (dz * (1.0/dx + 1.0/dy))
    ax_xz_h = ax_w_r * dz / dx
    ax_yz_h = ax_w_r * dz / dy
    gap_col = fig_w - m_left - ax_w_l - ax_w_r - cb_gap - cb_w - m_right

    fig = plt.figure(figsize=figsize)

    def _pos(l, b, w, h):
        return [l/fig_w, b/fig_h, w/fig_w, h/fig_h]

    col2  = m_left + ax_w_l + gap_col
    ax_xy = fig.add_axes(_pos(m_left, m_bottom,                      ax_w_l, ax_xy_h))
    ax_xz = fig.add_axes(_pos(col2,   m_bottom + ax_yz_h + gap_row,  ax_w_r, ax_xz_h))
    ax_yz = fig.add_axes(_pos(col2,   m_bottom,                       ax_w_r, ax_yz_h))

    # Axis display limits
    px = 0.06 * dx;  xlim = [x_unique[0] - px, x_unique[-1] + px]
    py = 0.06 * dy;  ylim = [y_unique[0] - py, y_unique[-1] + py]
    pz = 0.06 * dz;  zlim = [z_unique[0] - pz, z_unique[-1] + pz]

    hp_kw  = dict(s=55, marker='o', zorder=5, edgecolors='white', linewidths=0.5)
    fs_ax  = 10;  fs_tk = 9;  fs_leg = 8
    ci_kw  = dict(color='0.4', lw=1.0, zorder=4)

    def _style(ax):
        ax.tick_params(labelsize=fs_tk)
        ax.grid(True, color='0.4', lw=0.6, alpha=0.6, zorder=3, linestyle='--')

    # ---- XY (top view) ----
    for i in range(len(hp_x)):
        ax_xy.scatter(hp_x[i], hp_y[i], color=_hpc(hp_channels[i]),
                      label=f'CH{hp_channels[i]}', **hp_kw)
    if loc_ok:
        ax_xy.scatter([x0], [y0], c='0.5', marker='*', s=180, zorder=6,
                      edgecolors='k', linewidths=0.5, label='MAP')
        ax_xy.plot([Px_CI[0], Px_CI[1]], [y0, y0], **ci_kw, label='68% CI')
        ax_xy.plot([x0, x0], [Py_CI[0], Py_CI[1]], **ci_kw)
    ax_xy.set_xlim(xlim);  ax_xy.set_ylim(ylim)
    ax_xy.set_xlabel('X (m)', fontsize=fs_ax)
    ax_xy.set_ylabel('Y (m)', fontsize=fs_ax)
    ax_xy.set_title(f'XY  (z = {z0:.2f} m)', fontsize=fs_ax)
    ax_xy.legend(fontsize=fs_leg, framealpha=0.9, edgecolor='0.7',
                 loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0)
    _style(ax_xy)

    # ---- XZ (front view) ----
    for i in range(len(hp_x)):
        ax_xz.scatter(hp_x[i], hp_z[i], color=_hpc(hp_channels[i]), **hp_kw)
    if loc_ok:
        ax_xz.scatter([x0], [z0], c='0.5', marker='*', s=180, zorder=6,
                      edgecolors='k', linewidths=0.5)
        ax_xz.plot([Px_CI[0], Px_CI[1]], [z0, z0], **ci_kw)
        ax_xz.plot([x0, x0], [Pz_CI[0], Pz_CI[1]], **ci_kw)
    ax_xz.set_xlim(xlim);  ax_xz.set_ylim(zlim)
    ax_xz.set_xlabel('X (m)', fontsize=fs_ax)
    ax_xz.set_ylabel('Z (m)', fontsize=fs_ax)
    ax_xz.set_title(f'XZ  (y = {y0:.2f} m)', fontsize=fs_ax)
    _style(ax_xz)

    # ---- YZ (side view) ----
    for i in range(len(hp_y)):
        ax_yz.scatter(hp_y[i], hp_z[i], color=_hpc(hp_channels[i]), **hp_kw)
    if loc_ok:
        ax_yz.scatter([y0], [z0], c='0.5', marker='*', s=180, zorder=6,
                      edgecolors='k', linewidths=0.5)
        ax_yz.plot([Py_CI[0], Py_CI[1]], [z0, z0], **ci_kw)
        ax_yz.plot([y0, y0], [Pz_CI[0], Pz_CI[1]], **ci_kw)
    ax_yz.set_xlim(ylim);  ax_yz.set_ylim(zlim)
    ax_yz.set_xlabel('Y (m)', fontsize=fs_ax)
    ax_yz.set_ylabel('Z (m)', fontsize=fs_ax)
    ax_yz.set_title(f'YZ  (x = {x0:.2f} m)', fontsize=fs_ax)
    _style(ax_yz)

    if loc_ok:
        ci_str = (f'68% CI: x±{(Px_CI[1]-Px_CI[0])/2:.3f}  '
                  f'y±{(Py_CI[1]-Py_CI[0])/2:.3f}  '
                  f'z±{(Pz_CI[1]-Pz_CI[0])/2:.3f} m')
        title = (f'{_det_title(detec_idx, detec)}  —  '
                 f'x={x0:.3f}  y={y0:.3f}  z={z0:.3f} m  |  {ci_str}')
    else:
        title = (f'{_det_title(detec_idx, detec)}  —  REJECTED')

    fig.text(0.5, (m_bottom + ax_xy_h + m_top * 0.55) / fig_h,
             title, ha='center', va='bottom', fontsize=10)
    return fig


def plot_ppd_slices(PPD_xr, m, hp_x, hp_y, hp_z, hp_channels, detec_idx, detec,
                    figsize=(15.1, 7.52)):
    """Three orthogonal PPD slices through the MAP estimate m=(x0,y0,z0).

    Layout: XY (top view) left column; XZ and YZ stacked on the right.

    Panel sizes are solved analytically in inches so that:
      • every panel has equal spatial scale (metres per inch), and
      • top of XY aligns with top of XZ, bottom of XY aligns with bottom of YZ.

    A single shared colorbar is placed on the far right.
    figsize defaults to (15.1, 7.52) — resize the window and pass the new value to change.
    """
    x0, y0, z0 = m

    slice_xy = PPD_xr.PPD.sel(z=z0, method='nearest')
    slice_xz = PPD_xr.PPD.sel(y=y0, method='nearest')
    slice_yz = PPD_xr.PPD.sel(x=x0, method='nearest')

    # Shared colour scale
    vmin = min(slice_xy.values.min(), slice_xz.values.min(), slice_yz.values.min())
    vmax = max(slice_xy.values.max(), slice_xz.values.max(), slice_yz.values.max())
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    # Data coordinates and ranges
    x_vals = slice_xy['x'].values;  dx = x_vals[-1] - x_vals[0]
    y_vals = slice_xy['y'].values;  dy = y_vals[-1] - y_vals[0]
    z_vals = slice_xz['z'].values;  dz = z_vals[-1] - z_vals[0]

    # ── Fixed margins & gaps (inches) ────────────────────────────────────────
    m_left   = 0.60   # room for y-axis labels
    m_right  = 0.80   # room for colorbar tick labels + 'PPD' label
    m_bottom = 0.50   # room for x-axis labels
    m_top    = 0.60   # room for suptitle
    gap_row  = 0.55   # vertical gap between XZ and YZ rows
    cb_gap   = 0.25   # gap before colorbar
    cb_w     = 0.20   # colorbar width

    fig_w, fig_h = figsize

    # ── Panel dimensions back-calculated from figsize ─────────────────────────
    # XY height fills the available figure height; width follows equal-aspect.
    ax_xy_h = fig_h - m_bottom - m_top
    ax_w_l  = ax_xy_h * dx / dy           # equal-aspect width for XY

    # Right-column width: solve so XZ + gap_row + YZ == ax_xy_h exactly.
    ax_w_r  = (ax_xy_h - gap_row) / (dz * (1.0/dx + 1.0/dy))
    ax_xz_h = ax_w_r * dz / dx
    ax_yz_h = ax_w_r * dz / dy

    # Remaining width becomes the horizontal gap between columns.
    gap_col = fig_w - m_left - ax_w_l - ax_w_r - cb_gap - cb_w - m_right

    fig = plt.figure(figsize=figsize)

    def _pos(l, b, w, h):
        """Inch → normalised figure coordinates [left, bottom, width, height]."""
        return [l/fig_w, b/fig_h, w/fig_w, h/fig_h]

    col2  = m_left + ax_w_l + gap_col
    ax_xy = fig.add_axes(_pos(m_left, m_bottom,                      ax_w_l, ax_xy_h))
    ax_xz = fig.add_axes(_pos(col2,   m_bottom + ax_yz_h + gap_row,  ax_w_r, ax_xz_h))
    ax_yz = fig.add_axes(_pos(col2,   m_bottom,                       ax_w_r, ax_yz_h))
    ax_cb = fig.add_axes(_pos(col2 + ax_w_r + cb_gap, m_bottom,       cb_w,   ax_xy_h))

    # Axis display limits (small padding so scatter markers are not clipped)
    px = 0.06 * dx;  xlim = [x_vals[0] - px, x_vals[-1] + px]
    py = 0.06 * dy;  ylim = [y_vals[0] - py, y_vals[-1] + py]
    pz = 0.06 * dz;  zlim = [z_vals[0] - pz, z_vals[-1] + pz]

    hp_kw  = dict(s=55, marker='o', zorder=5, edgecolors='white', linewidths=0.5)
    fs_ax  = 10;  fs_tk = 9;  fs_leg = 8

    def _style(ax):
        ax.tick_params(labelsize=fs_tk)
        ax.grid(True, color='0.4', lw=0.6, alpha=0.6, zorder=4, linestyle='--')

    map_kw = dict(c='white', marker='*', s=80, zorder=6,
                  edgecolors='0.4', linewidths=0.4)

    # ---- XY (top view) ----
    X, Y = np.meshgrid(x_vals, y_vals, indexing='ij')
    im = ax_xy.pcolormesh(X, Y, slice_xy.values, cmap='hot_r', shading='auto', norm=norm)
    for i in range(len(hp_x)):
        ax_xy.scatter(hp_x[i], hp_y[i], color=_hpc(hp_channels[i]),
                      label=f'CH{hp_channels[i]}', **hp_kw)
    ax_xy.scatter([x0], [y0], label='Localized source (MAP)', **map_kw)
    ax_xy.set_xlim(xlim);  ax_xy.set_ylim(ylim)
    ax_xy.set_xlabel('X (m)', fontsize=fs_ax)
    ax_xy.set_ylabel('Y (m)', fontsize=fs_ax)
    ax_xy.set_title(f'XY  (z = {z0:.2f} m)', fontsize=fs_ax)
    ax_xy.legend(fontsize=fs_leg, framealpha=0.9, edgecolor='0.7',
                 loc='upper left')
    _style(ax_xy)

    # ---- XZ (front view) ----
    X, Z = np.meshgrid(x_vals, z_vals, indexing='ij')
    ax_xz.pcolormesh(X, Z, slice_xz.values, cmap='hot_r', shading='auto', norm=norm)
    for i in range(len(hp_x)):
        ax_xz.scatter(hp_x[i], hp_z[i], color=_hpc(hp_channels[i]), **hp_kw)
    ax_xz.scatter([x0], [z0], **map_kw)
    ax_xz.set_xlim(xlim);  ax_xz.set_ylim(zlim)
    ax_xz.set_xlabel('X (m)', fontsize=fs_ax)
    ax_xz.set_ylabel('Z (m)', fontsize=fs_ax)
    ax_xz.set_title(f'XZ  (y = {y0:.2f} m)', fontsize=fs_ax)
    _style(ax_xz)

    # ---- YZ (side view) ----
    Y, Z = np.meshgrid(y_vals, z_vals, indexing='ij')
    ax_yz.pcolormesh(Y, Z, slice_yz.values, cmap='hot_r', shading='auto', norm=norm)
    for i in range(len(hp_y)):
        ax_yz.scatter(hp_y[i], hp_z[i], color=_hpc(hp_channels[i]), **hp_kw)
    ax_yz.scatter([y0], [z0], **map_kw)
    ax_yz.set_xlim(ylim);  ax_yz.set_ylim(zlim)
    ax_yz.set_xlabel('Y (m)', fontsize=fs_ax)
    ax_yz.set_ylabel('Z (m)', fontsize=fs_ax)
    ax_yz.set_title(f'YZ  (x = {x0:.2f} m)', fontsize=fs_ax)
    _style(ax_yz)

    # ── Single shared colorbar ────────────────────────────────────────────────
    cbar = fig.colorbar(im, cax=ax_cb)
    cbar.set_label('PPD', fontsize=fs_ax)
    cbar.ax.tick_params(labelsize=fs_tk)

    fig.text(0.5, (m_bottom + ax_xy_h + m_top * 0.55) / fig_h,
             f'{_det_title(detec_idx, detec)}  —  PPD slices through MAP estimate',
             ha='center', va='bottom', fontsize=11)
    return fig


def plot_all_localizations_2d(localizations_df, hp_x, hp_y, hp_z, hp_channels,
                               x_unique, y_unique, z_unique, figsize=(15.1, 7.52)):
    """Orthogonal 2D projections of all localizations, coloured by detection time.

    Same layout as plot_localization_2d.  Accepted detections are shown as stars
    coloured by time_min_offset; CI cross-hairs share the same colour.
    A time colorbar is placed on the far right.
    """
    ok  = localizations_df[localizations_df['loc_ok']]

    # Data ranges from grid
    dx = x_unique[-1] - x_unique[0]
    dy = y_unique[-1] - y_unique[0]
    dz = z_unique[-1] - z_unique[0]

    # ── Layout (identical to plot_localization_2d / plot_ppd_slices) ─────────
    m_left   = 0.60
    m_right  = 0.80
    m_bottom = 0.50
    m_top    = 0.60
    gap_row  = 0.55
    cb_gap   = 0.25
    cb_w     = 0.20

    fig_w, fig_h = figsize

    ax_xy_h = fig_h - m_bottom - m_top
    ax_w_l  = ax_xy_h * dx / dy
    ax_w_r  = (ax_xy_h - gap_row) / (dz * (1.0/dx + 1.0/dy))
    ax_xz_h = ax_w_r * dz / dx
    ax_yz_h = ax_w_r * dz / dy
    gap_col = fig_w - m_left - ax_w_l - ax_w_r - cb_gap - cb_w - m_right

    fig = plt.figure(figsize=figsize)

    def _pos(l, b, w, h):
        return [l/fig_w, b/fig_h, w/fig_w, h/fig_h]

    col2  = m_left + ax_w_l + gap_col
    ax_xy = fig.add_axes(_pos(m_left, m_bottom,                      ax_w_l, ax_xy_h))
    ax_xz = fig.add_axes(_pos(col2,   m_bottom + ax_yz_h + gap_row,  ax_w_r, ax_xz_h))
    ax_yz = fig.add_axes(_pos(col2,   m_bottom,                       ax_w_r, ax_yz_h))
    ax_cb = fig.add_axes(_pos(col2 + ax_w_r + cb_gap, m_bottom,       cb_w,   ax_xy_h))

    # Axis display limits
    px = 0.06 * dx;  xlim = [x_unique[0] - px, x_unique[-1] + px]
    py = 0.06 * dy;  ylim = [y_unique[0] - py, y_unique[-1] + py]
    pz = 0.06 * dz;  zlim = [z_unique[0] - pz, z_unique[-1] + pz]

    hp_kw  = dict(s=55, marker='o', zorder=5, color='0.85', edgecolors='k', linewidths=0.6)
    fs_ax  = 10;  fs_tk = 9;  fs_leg = 8

    def _style(ax):
        ax.tick_params(labelsize=fs_tk)
        ax.grid(True, color='0.4', lw=0.6, alpha=0.6, zorder=3, linestyle='--')

    # ── Colour map: time ──────────────────────────────────────────────────────
    cmap = plt.cm.viridis
    if len(ok):
        t_vals = ok['time_min_offset'].values
        t_min, t_max = t_vals.min(), t_vals.max()
        norm_t = plt.Normalize(vmin=t_min, vmax=t_max)
    else:
        norm_t = plt.Normalize(vmin=0, vmax=1)

    def _tcol(t):
        return cmap(norm_t(t))

    # ── Hydrophones (all three panels) ───────────────────────────────────────
    for i in range(len(hp_x)):
        ax_xy.scatter(hp_x[i], hp_y[i], **hp_kw)
        ax_xz.scatter(hp_x[i], hp_z[i], **hp_kw)
        ax_yz.scatter(hp_y[i], hp_z[i], **hp_kw)

    # ── Accepted localizations ────────────────────────────────────────────────
    for _, row in ok.iterrows():
        col   = _tcol(row['time_min_offset'])
        ci_kw = dict(color=col, lw=0.8, alpha=0.8, zorder=4)
        mk_kw = dict(s=55, marker='o', zorder=6, color=col, alpha=0.7,
                     edgecolors='k', linewidths=0.6)

        x0, y0, z0 = row['x_m'], row['y_m'], row['z_m']

        # XY
        ax_xy.scatter([x0], [y0], **mk_kw)
        ax_xy.plot([row['x_ci_low'], row['x_ci_high']], [y0, y0], **ci_kw)
        ax_xy.plot([x0, x0], [row['y_ci_low'], row['y_ci_high']], **ci_kw)

        # XZ
        ax_xz.scatter([x0], [z0], **mk_kw)
        ax_xz.plot([row['x_ci_low'], row['x_ci_high']], [z0, z0], **ci_kw)
        ax_xz.plot([x0, x0], [row['z_ci_low'], row['z_ci_high']], **ci_kw)

        # YZ
        ax_yz.scatter([y0], [z0], **mk_kw)
        ax_yz.plot([row['y_ci_low'], row['y_ci_high']], [z0, z0], **ci_kw)
        ax_yz.plot([y0, y0], [row['z_ci_low'], row['z_ci_high']], **ci_kw)

    # ── Legend: 2 entries (hydrophones | localizations + CI) ─────────────────
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    hp_proxy  = Line2D([0], [0], marker='o', linestyle='none', markersize=7,
                       mfc='0.85', mec='k', mew=0.6, label='Hydrophones')
    loc_dot   = Line2D([0], [0], marker='o', linestyle='none', markersize=7,
                       mfc=cmap(0.5), mec='k', mew=0.6)
    ci_cross  = Line2D([0], [0], marker='+', linestyle='none', markersize=9,
                       color=cmap(0.5), mew=1.2)

    # ── Axis formatting ───────────────────────────────────────────────────────
    ax_xy.set_xlim(xlim);  ax_xy.set_ylim(ylim)
    ax_xy.set_xlabel('X (m)', fontsize=fs_ax)
    ax_xy.set_ylabel('Y (m)', fontsize=fs_ax)
    ax_xy.set_title('XY', fontsize=fs_ax)
    ax_xy.legend(handles=[hp_proxy, (loc_dot, ci_cross)],
                 labels=['Hydrophones', 'Localizations + CI'],
                 handler_map={tuple: HandlerTuple(ndivide=None)},
                 fontsize=fs_leg, framealpha=0.9, edgecolor='0.7',
                 loc='upper left')
    _style(ax_xy)

    ax_xz.set_xlim(xlim);  ax_xz.set_ylim(zlim)
    ax_xz.set_xlabel('X (m)', fontsize=fs_ax)
    ax_xz.set_ylabel('Z (m)', fontsize=fs_ax)
    ax_xz.set_title('XZ', fontsize=fs_ax)
    _style(ax_xz)

    ax_yz.set_xlim(ylim);  ax_yz.set_ylim(zlim)
    ax_yz.set_xlabel('Y (m)', fontsize=fs_ax)
    ax_yz.set_ylabel('Z (m)', fontsize=fs_ax)
    ax_yz.set_title('YZ', fontsize=fs_ax)
    _style(ax_yz)

    # ── Time colorbar ─────────────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_t)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax_cb)
    cbar.set_label('Time (s)', fontsize=fs_ax)
    cbar.ax.tick_params(labelsize=fs_tk)

    fig.text(0.5, (m_bottom + ax_xy_h + m_top * 0.55) / fig_h,
             f'All localizations  —  {len(ok)}/{len(localizations_df)} accepted',
             ha='center', va='bottom', fontsize=11)
    return fig


def plot_all_localizations_3d(localizations_df, hp_x, hp_y, hp_z, hp_channels,
                               x_unique, y_unique, z_unique):
    """3D scatter of all accepted localizations overlaid on the hydrophone array."""
    fig = plt.figure(figsize=(8, 7))
    ax  = fig.add_subplot(111, projection='3d')

    # Hydrophones — light grey, black edge
    ax.scatter(hp_x, hp_y, hp_z, c='0.85', s=40, marker='o',
               depthshade=False, zorder=5, label='Hydrophones',
               edgecolors='k', linewidths=0.6)

    # Colour map: time (same as plot_all_localizations_2d)
    ok  = localizations_df[localizations_df['loc_ok']]
    cmap = plt.cm.viridis
    if len(ok):
        t_vals = ok['time_min_offset'].values
        norm_t = plt.Normalize(vmin=t_vals.min(), vmax=t_vals.max())
    else:
        norm_t = plt.Normalize(vmin=0, vmax=1)

    # Accepted localizations — circle, coloured by time, with CI bars
    if len(ok):
        cols = [cmap(norm_t(t)) for t in ok['time_min_offset'].values]
        ax.scatter(ok['x_m'], ok['y_m'], ok['z_m'],
                   c=cols, marker='o', s=55, zorder=6, alpha=0.7,
                   depthshade=False, edgecolors='k', linewidths=0.6,
                   label=f'Localized (n={len(ok)})')
        for (_, row), col in zip(ok.iterrows(), cols):
            x0, y0, z0 = row['x_m'], row['y_m'], row['z_m']
            ci_kw = dict(color=col, lw=0.8, alpha=0.6, zorder=5)
            ax.plot([row['x_ci_low'], row['x_ci_high']], [y0, y0],     [z0, z0],     **ci_kw)
            ax.plot([x0, x0],                             [row['y_ci_low'], row['y_ci_high']], [z0, z0],     **ci_kw)
            ax.plot([x0, x0],                             [y0, y0],     [row['z_ci_low'], row['z_ci_high']], **ci_kw)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_t)
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label='Time (s)', shrink=0.6, pad=0.1)

    ax.set_xlim(x_unique[0], x_unique[-1])
    ax.set_ylim(y_unique[0], y_unique[-1])
    ax.set_zlim(z_unique[0], z_unique[-1])
    ax.set_box_aspect([x_unique[-1] - x_unique[0],
                       y_unique[-1] - y_unique[0],
                       z_unique[-1] - z_unique[0]])
    ax.set_xlabel('X (m)', fontsize=8)
    ax.set_ylabel('Y (m)', fontsize=8)
    ax.set_zlabel('Z (m)', fontsize=8)
    ax.legend(fontsize=8)
    ax.set_title(f'All localizations  —  {len(ok)}/{len(localizations_df)} accepted',
                 fontsize=9)
    ax.grid(True)
    fig.tight_layout()
    return fig


# =============================================================================
# Save / display helpers
# =============================================================================

def _show_save(fig, show, save_path):
    """Save fig to save_path (if given) and close it if show is False."""
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if not show:
        plt.close(fig)


def _fig_path(out_dir, stem, detec_idx, detec, plot_type):
    """Build a per-detection figure filename."""
    fname = (f'{stem}'
             f'_det{detec_idx + 1:03d}'
             f'_t{detec["time_min_offset"]:.3f}s'
             f'_{plot_type}.png')
    return os.path.join(out_dir, fname)


def _fig_path_summary(out_dir, stem, plot_type):
    """Build a summary figure filename."""
    return os.path.join(out_dir, f'{stem}_{plot_type}.png')


# =============================================================================
# Configuration
# =============================================================================

hydrophones_config_file  = r'E:\Backup_puerto_rico\2026-02-10\2025_PuertoRico_RedHind\Fieldwork\Deployment_mobile-array_2026-02-10\Analysis\hydrophones_config.csv'
localization_config_file = r'E:\Backup_puerto_rico\2026-02-10\2025_PuertoRico_RedHind\Fieldwork\Deployment_mobile-array_2026-02-10\Analysis\localization_config.yaml'
#annot_file               = r'E:\Backup_puerto_rico\2026-02-10\2025_PuertoRico_RedHind\Fieldwork\Deployment_mobile-array_2026-02-10\Analysis\AC8_6_spiadc.Table.1.selections.txt'
annot_file               = r'E:\Backup_puerto_rico\2026-02-10\2025_PuertoRico_RedHind\Fieldwork\Deployment_mobile-array_2026-02-10\Analysis\AC8_8_spiadc.Table.1.selections.txt'
tdoa_grid_file           = r'E:\Backup_puerto_rico\2026-02-10\2025_PuertoRico_RedHind\Fieldwork\Deployment_mobile-array_2026-02-10\Analysis\tdoa_grid.npz'

# Output directory for saved figures (set to None to disable all saving)
out_dir = r'E:\Backup_puerto_rico\2026-02-10\2025_PuertoRico_RedHind\Fieldwork\Deployment_mobile-array_2026-02-10\Analysis\Figures'


deployment_date = pd.Timestamp('2026-02-10')
CI_percentage   = 0.68

# Tightening method: 'cumulative_energy' | 'peak_window' | 'envelope'
tighten_method             = 'envelope'
energy_window_perc         = 90     # M1: % of cumulative energy to retain
peak_window_half_width_sec = 0.010  # M2: ±10 ms around energy peak
envelope_threshold_perc    = 10     # M3: % of envelope peak
envelope_pad_sec           = 0.002  # M3: padding each side (s)

# TDOA method: 'gcc' | 'gcc_phat'
tdoa_method = 'gcc'

# Plot control — figures are only displayed when the plot_* flag is True.
# PNG files are only saved when both out_dir is set and the save_png_* flag is True.
plot_waveforms       = False  ; save_png_waveforms  = False  # raw stacked + overlaid (step 1)
plot_tightening      = False  ; save_png_tightening = False  # tightened overlaid (step 2)
plot_tdoas           = False  ; save_png_tdoas       = True  # cross-correlation panels (step 4)
plot_loc_3d          = False  ; save_png_loc_3d      = True  # per-detection 3D scatter (step 5)
plot_loc_2d          = False  ; save_png_loc_2d      = True  # per-detection 2D projections (step 5)
plot_ppd             = False  ; save_png_ppd         = True  # PPD slices (step 5)
plot_all_2d          = True   ; save_png_all_2d      = True   # summary 2D projections
plot_all_3d          = True   ; save_png_all_3d      = True   # summary 3D scatter
save_nc              = True                                    # save results as .nc (Measurement)


# =============================================================================
# Setup
# =============================================================================

# Load configs
hydrophones_config = pd.read_csv(hydrophones_config_file, skipinitialspace=True,
                                  dtype={'name': str, 'file_name_root': str})
localization_config = ecosound.core.tools.read_yaml(localization_config_file)

sound_speed_mps  = localization_config['ENVIRONMENT']['sound_speed_mps']
ref_channel      = localization_config['TDOA']['ref_channel']
upsample_res_sec = localization_config['TDOA']['upsample_res_sec']
min_corr_val     = localization_config['TDOA']['min_corr_val']

# Hydrophone pairs
n_hydrophones   = len(hydrophones_config)
ref_pairs       = localization.defineReceiverPairs(n_hydrophones, ref_receiver=ref_channel)
ref_pair_labels = [f'CH{i}-CH{j}' for i, j in ref_pairs]
all_pairs       = [[i, j] for i, j in itertools.combinations(range(n_hydrophones), 2)]
all_pair_labels = [f'CH{i}-CH{j}' for i, j in all_pairs]

# Hydrophone geometry
hp_x        = hydrophones_config['x'].values
hp_y        = hydrophones_config['y'].values
hp_z        = hydrophones_config['z'].values
hp_channels = hydrophones_config['array_channel'].astype(int).values

# Max TDOA from array geometry
dist_matrix  = loc_tools.calc_hydrophones_distances(hydrophones_config)
tdoa_max_sec = np.max(dist_matrix) / sound_speed_mps

# TDOA grid
localization.GridSearch.create_tdoa_grid(
    localization_config['GRIDSEARCH']['x_limits_m'],
    localization_config['GRIDSEARCH']['y_limits_m'],
    localization_config['GRIDSEARCH']['z_limits_m'],
    localization_config['GRIDSEARCH']['spacing_m'],
    hydrophones_config, ref_channel, sound_speed_mps, tdoa_grid_file,
)
tdoa_grid          = localization.GridSearch.load_tdoa_grid(tdoa_grid_file)
modelled_tdoa_grid = tdoa_grid['tdoa']        # (n_pairs, n_grid_points)
grid_coords        = tdoa_grid['grid_coord']  # (n_grid_points, 3)
x_unique = np.unique(grid_coords[:, 0])
y_unique = np.unique(grid_coords[:, 1])
z_unique = np.unique(grid_coords[:, 2])

# Detections
detections = Annotation()
detections.from_raven(annot_file)

# Audio files and sampling frequency
first_detec    = detections.data.iloc[0]
audio_filename  = first_detec['audio_file_name'] + first_detec['audio_file_extension']
audio_file_stem = first_detec['audio_file_name']   # used for figure filenames
audio_files    = loc_tools.find_audio_files(audio_filename, hydrophones_config)
ref_sound      = Sound(audio_files['path'][0])
ref_sound.read(channel=audio_files['channel'][0], chunk=[0, 1], unit='sec')
fs_raw         = ref_sound.waveform_sampling_frequency

detections.data['audio_sampling_frequency'] = fs_raw
detections.data['time_min_date'] = deployment_date + pd.to_timedelta(
    detections.data['time_min_offset'], unit='s')
detections.data['time_max_date'] = deployment_date + pd.to_timedelta(
    detections.data['time_max_offset'], unit='s')


# =============================================================================
# Detection loop
# =============================================================================

localizations_list = []

for detec_idx, detec in detections.data.iterrows():

    fs = fs_raw  # reset — upsampling overwrites fs inside the loop

    print(f'\n=== Detection {detec_idx + 1}/{len(detections)} '
          f'  t=[{detec["time_min_offset"]:.3f}, {detec["time_max_offset"]:.3f}] s'
          f'  f=[{detec["frequency_min"]:.0f}, {detec["frequency_max"]:.0f}] Hz ===')

    # ------------------------------------------------------------------
    # 1. Load waveforms  (padded by ±tdoa_max_sec, bandpass filtered)
    # ------------------------------------------------------------------
    waveform_stack = loc_tools.stack_waveforms(audio_files, detec, tdoa_max_sec)
    if plot_waveforms or save_png_waveforms:
        fig = plot_waveform_stack(waveform_stack, fs, hp_channels, ref_channel,
                                  detec_idx, detec, title_suffix='raw (padded)')
        _show_save(fig, plot_waveforms,
                   _fig_path(out_dir, audio_file_stem, detec_idx, detec, 'waveforms_stacked')
                   if (save_png_waveforms and out_dir) else None)
        t_raw_ms = np.arange(len(waveform_stack[0])) / fs * 1000
        fig = plot_waveforms_overlaid(waveform_stack, t_raw_ms, hp_channels, ref_channel,
                                      detec_idx, detec, title_suffix='raw waveforms overlaid')
        _show_save(fig, plot_waveforms,
                   _fig_path(out_dir, audio_file_stem, detec_idx, detec, 'waveforms_overlaid')
                   if (save_png_waveforms and out_dir) else None)

    # ------------------------------------------------------------------
    # 2. Tighten signal window on ref channel, apply to all channels
    # ------------------------------------------------------------------
    waveform_stack, t_wf_ms = tighten_waveforms(
        waveform_stack, fs, ref_channel, method=tighten_method,
        energy_window_perc=energy_window_perc,
        peak_half_width_sec=peak_window_half_width_sec,
        envelope_threshold_perc=envelope_threshold_perc,
        envelope_pad_sec=envelope_pad_sec,
    )
    if plot_tightening or save_png_tightening:
        fig =plot_waveforms_overlaid(waveform_stack, t_wf_ms, hp_channels, ref_channel,
                                      detec_idx, detec, title_suffix='tightened waveforms overlaid')
        _show_save(fig, plot_tightening,
                   _fig_path(out_dir, audio_file_stem, detec_idx, detec, 'tightening')
                   if (save_png_tightening and out_dir) else None)

    # ------------------------------------------------------------------
    # 3. Upsample for sub-sample TDOA precision
    # ------------------------------------------------------------------
    waveform_stack, fs = upsample_stack(waveform_stack, fs, upsample_res_sec)

    # ------------------------------------------------------------------
    # 4. Compute TDOAs (GCC or GCC-PHAT)
    # ------------------------------------------------------------------
    tdoa_ref_sec, corr_ref, cc_list, lags_list = compute_tdoas(
        waveform_stack, ref_pairs, fs, tdoa_max_sec, method=tdoa_method
    )
    if plot_tdoas or save_png_tdoas:
        fig =plot_tdoa_pairs(waveform_stack, fs, ref_pairs, ref_pair_labels, hp_channels,
                              cc_list, lags_list, tdoa_ref_sec.ravel(), corr_ref.ravel(),
                              tdoa_max_sec, detec_idx, detec, method_name=tdoa_method.upper())
        _show_save(fig, plot_tdoas,
                   _fig_path(out_dir, audio_file_stem, detec_idx, detec, 'tdoas')
                   if (save_png_tdoas and out_dir) else None)

    print('  TDOAs (ref pairs):')
    for lbl, tdoa, corr in zip(ref_pair_labels, tdoa_ref_sec.ravel(), corr_ref.ravel()):
        print(f'    {lbl}: {tdoa * 1000:+.4f} ms   corr={corr:.3f}')

    # ------------------------------------------------------------------
    # 5. Grid-search localization + PPD credibility intervals
    # ------------------------------------------------------------------
    m, Px_CI, Py_CI, Pz_CI, loc_ok, PPD_xr = grid_search_localize(
        tdoa_ref_sec, corr_ref, modelled_tdoa_grid,
        grid_coords, min_corr_val, CI_percentage
    )
    if plot_loc_3d or save_png_loc_3d:
        fig = plot_localization_3d(m, Px_CI, Py_CI, Pz_CI, loc_ok,
                                   hp_x, hp_y, hp_z, hp_channels,
                                   x_unique, y_unique, z_unique,
                                   corr_ref, min_corr_val, detec_idx, detec)
        _show_save(fig, plot_loc_3d,
                   _fig_path(out_dir, audio_file_stem, detec_idx, detec, 'loc3d')
                   if (save_png_loc_3d and out_dir) else None)
    if plot_loc_2d or save_png_loc_2d:
        fig = plot_localization_2d(m, Px_CI, Py_CI, Pz_CI, loc_ok,
                                   hp_x, hp_y, hp_z, hp_channels,
                                   x_unique, y_unique, z_unique,
                                   detec_idx, detec)
        _show_save(fig, plot_loc_2d,
                   _fig_path(out_dir, audio_file_stem, detec_idx, detec, 'loc2d')
                   if (save_png_loc_2d and out_dir) else None)
    if (plot_ppd or save_png_ppd) and loc_ok:
        fig = plot_ppd_slices(PPD_xr, m, hp_x, hp_y, hp_z, hp_channels, detec_idx, detec)
        _show_save(fig, plot_ppd,
                   _fig_path(out_dir, audio_file_stem, detec_idx, detec, 'ppd')
                   if (save_png_ppd and out_dir) else None)

    if loc_ok:
        print(f'  Location : x={m[0]:.3f} m  y={m[1]:.3f} m  z={m[2]:.3f} m')
        print(f'  68% CI   : x=[{Px_CI[0]:.3f},{Px_CI[1]:.3f}]  '
              f'y=[{Py_CI[0]:.3f},{Py_CI[1]:.3f}]  '
              f'z=[{Pz_CI[0]:.3f},{Pz_CI[1]:.3f}] m')
    else:
        print(f'  REJECTED  (min corr={np.min(corr_ref):.3f} < threshold={min_corr_val})')

    # ------------------------------------------------------------------
    # 6. Store result
    # ------------------------------------------------------------------
    localizations_list.append({
        'detection_id'    : detec_idx,
        'time_min_offset' : detec['time_min_offset'],
        'x_m'             : m[0], 'y_m': m[1], 'z_m': m[2],
        'x_ci_low'        : Px_CI[0], 'x_ci_high': Px_CI[1],
        'y_ci_low'        : Py_CI[0], 'y_ci_high': Py_CI[1],
        'z_ci_low'        : Pz_CI[0], 'z_ci_high': Pz_CI[1],
        'loc_ok'          : loc_ok,
        **{f'tdoa_{lbl}_ms': v * 1000
           for lbl, v in zip(ref_pair_labels, tdoa_ref_sec.ravel())},
        **{f'corr_{lbl}': v
           for lbl, v in zip(ref_pair_labels, corr_ref.ravel())},
    })


# =============================================================================
# Summary
# =============================================================================

localizations_df = pd.DataFrame(localizations_list).set_index('detection_id')
print('\n=== Localization summary ===')
print(localizations_df[['x_m', 'y_m', 'z_m',
                          'x_ci_low', 'x_ci_high',
                          'y_ci_low', 'y_ci_high',
                          'z_ci_low', 'z_ci_high', 'loc_ok']])

# =============================================================================
# Save localizations as netCDF (ecosound Measurement format)
# =============================================================================

if save_nc and out_dir:
    meas_cols = [
        'x_m', 'y_m', 'z_m',
        'x_err_low_m', 'x_err_high_m', 'x_err_span_m',
        'y_err_low_m', 'y_err_high_m', 'y_err_span_m',
        'z_err_low_m', 'z_err_high_m', 'z_err_span_m',
        'loc_ok', 'tdoa_sec', 'corr_val',
    ]
    loc_meas = Measurement(
        measurer_name='GridSearch',
        measurer_version='0.1',
        measurements_name=meas_cols,
        measurements_parameters=localization_config,
    )

    # Merge detection annotation data with localization results.
    # Both are aligned by detection index (0-based integer from iterrows).
    merged = detections.data.reset_index(drop=True).copy()

    # Fill integer fields Raven doesn't populate — _enforce_dtypes casts to
    # non-nullable int64, which raises IntCastingNaNError on NaN values.
    merged['audio_channel']            = merged['audio_channel'].fillna(ref_channel).astype(int)
    merged['audio_sampling_frequency'] = merged['audio_sampling_frequency'].fillna(int(fs_raw)).astype(int)
    merged['audio_bit_depth']          = merged['audio_bit_depth'].fillna(0).astype(int)

    ldf = localizations_df.reset_index(drop=True)   # strip detection_id index

    tdoa_cols_ms = [c for c in ldf.columns if c.startswith('tdoa_') and c.endswith('_ms')]
    corr_cols    = [c for c in ldf.columns if c.startswith('corr_')]

    merged['x_m']          = ldf['x_m'].values
    merged['y_m']          = ldf['y_m'].values
    merged['z_m']          = ldf['z_m'].values
    merged['x_err_low_m']  = ldf['x_ci_low'].values
    merged['x_err_high_m'] = ldf['x_ci_high'].values
    merged['x_err_span_m'] = (ldf['x_ci_high'] - ldf['x_ci_low']).values
    merged['y_err_low_m']  = ldf['y_ci_low'].values
    merged['y_err_high_m'] = ldf['y_ci_high'].values
    merged['y_err_span_m'] = (ldf['y_ci_high'] - ldf['y_ci_low']).values
    merged['z_err_low_m']  = ldf['z_ci_low'].values
    merged['z_err_high_m'] = ldf['z_ci_high'].values
    merged['z_err_span_m'] = (ldf['z_ci_high'] - ldf['z_ci_low']).values
    merged['loc_ok']       = ldf['loc_ok'].values
    # Store TDOA array (converted ms → s) and corr array as strings, matching
    # the format used by localization.GridSearch.run_localization.
    merged['tdoa_sec'] = [
        str(list(row.values / 1000.0)) for _, row in ldf[tdoa_cols_ms].iterrows()
    ]
    merged['corr_val'] = [
        str(list(row.values)) for _, row in ldf[corr_cols].iterrows()
    ]

    loc_meas.data = merged

    os.makedirs(out_dir, exist_ok=True)
    nc_path = os.path.join(out_dir, audio_file_stem + '_localizations.nc')
    loc_meas.to_netcdf(nc_path)
    print(f'Localizations saved to {nc_path}')

if plot_all_2d or save_png_all_2d:
    fig = plot_all_localizations_2d(localizations_df, hp_x, hp_y, hp_z, hp_channels,
                                    x_unique, y_unique, z_unique)
    _show_save(fig, plot_all_2d,
               _fig_path_summary(out_dir, audio_file_stem, 'all_localizations_2d')
               if (save_png_all_2d and out_dir) else None)
if plot_all_3d or save_png_all_3d:
    fig = plot_all_localizations_3d(localizations_df, hp_x, hp_y, hp_z, hp_channels,
                                    x_unique, y_unique, z_unique)
    _show_save(fig, plot_all_3d,
               _fig_path_summary(out_dir, audio_file_stem, 'all_localizations_3d')
               if (save_png_all_3d and out_dir) else None)

print('Finished')
