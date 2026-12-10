"""Plots for one forward-PINN run, read from results/<name>/ (no retraining).

    python scripts/plot_pinn.py --name pinn_pipe

Writes plots/<name>/training_curves.png, fields_full.png, fields_zoom.png, diagnostics.png.
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# fixed categorical order (slot 1, 2, 3, 4); reference data in neutral ink
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
INK, MUTED, GRID = '#2b2b29', '#8a8984', '#e4e3df'
REF_KW = dict(color=INK, lw=2, label='COMSOL')
PINN_KW = dict(color=C[0], lw=2, ls='--', label='PINN')
SEQ = LinearSegmentedColormap.from_list('seq', ['#cde2fb', '#6da7ec', '#2a78d6', '#184f95', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('div', ['#184f95', '#6da7ec', '#f0efec', '#f08a6c', '#b3261e'])

plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'figure.dpi': 130, 'savefig.bbox': 'tight',
})


def load(name):
    d = os.path.join(EXP_DIR, 'results', name)
    with open(os.path.join(d, 'metrics.json')) as f:
        metrics = json.load(f)
    with open(os.path.join(d, 'history.csv')) as f:
        hist = list(csv.DictReader(f))
    npz = dict(np.load(os.path.join(d, 'predictions.npz')))
    return metrics, hist, npz


def training_curves(metrics, hist, fields, out):
    step = np.array([float(h['step']) for h in hist])
    col = lambda k: np.array([float(h[k]) for h in hist])
    lbfgs_start = next((float(h['step']) for h in hist if h['phase'] == 'lbfgs'), None)
    best = metrics['best_val_step']

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    for k, lab, c in [('train_loss', 'train total', C[0]), ('train_pde', 'train PDE', C[1]),
                      ('train_bc', 'train BC (unweighted)', C[2]), ('val_loss', 'validation total', C[3])]:
        ax.semilogy(step, col(k), color=c, lw=2, label=lab)
    ax.set_title('Physics loss (no data term)', loc='left')
    ax.set_xlabel('step')
    ax = axes[1]
    for f, c in zip(fields, C):
        ax.semilogy(step, col(f'rel_l2_{f}_all'), color=c, lw=2, label=f'${f}$')
    ax.set_title('Rel. $L^2$ error vs COMSOL (monitoring only)', loc='left')
    ax.set_xlabel('step')
    for ax in axes:
        if lbfgs_start is not None:
            ax.axvline(lbfgs_start, color=MUTED, lw=1, ls=':')
            ax.text(lbfgs_start, 1.0, ' L-BFGS', transform=ax.get_xaxis_transform(), va='top',
                    color=MUTED, fontsize=8)
        ax.axvline(best, color=INK, lw=1, ls='--')
        ax.text(best, 0.02, ' best val', transform=ax.get_xaxis_transform(), color=INK, fontsize=8)
        ax.legend(fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def triangulation(h, v, case, cfg):
    """Delaunay in coordinates scaled to the unit box; drop triangles inside the cylinder."""
    hs = (h - h.min()) / np.ptp(h)
    vs = (v - v.min()) / np.ptp(v)
    tri = mtri.Triangulation(h, v, triangles=mtri.Triangulation(hs, vs).triangles)
    if case == 'cylinder':
        R = cfg['physics']['D'] / 2
        hc, vc = h[tri.triangles].mean(1), v[tri.triangles].mean(1)
        tri.set_mask(np.hypot(hc, vc) < R)
    return tri


def field_norm(a, b):
    """Shared colour scale (cmap, norm, levels) for COMSOL and PINN panels of one field."""
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    m = max(abs(lo), abs(hi), 1e-12)
    if lo < -0.05 * m:                                   # signed field -> diverging around 0
        return DIV, TwoSlopeNorm(0.0, -m, m), np.linspace(-m, m, 65)
    hi = max(hi, lo + 1e-12)
    return SEQ, plt.Normalize(lo, hi), np.linspace(lo, hi, 65)


def fields_figure(metrics, npz, fields, out, zoom=None):
    case, cfg = metrics['case'], metrics['config']
    if case == 'pipe':
        h, v, hl, vl = npz['coord_z'], npz['coord_r'], '$z$', '$r$'
        keep = npz['mask_all']
    else:
        h, v, hl, vl = npz['coord_x'], npz['coord_y'], '$x$', '$y$'
        keep = np.ones_like(h, bool)
    tri = triangulation(h, v, case, cfg)
    aspect = 'auto' if case == 'pipe' else 'equal'       # pipe: r axis stretched (60:1 domain)
    width = 15 if case == 'pipe' else 13

    fig, axes = plt.subplots(len(fields), 3, figsize=(width, 2.4 * len(fields) + 0.6),
                             constrained_layout=True)
    for i, f in enumerate(fields):
        ref, pinn = npz[f'ref_{f}'], npz[f'pinn_{f}']
        err = np.where(keep, pinn - ref, 0.0)
        cmap, norm, levels = field_norm(ref, pinn)
        em = max(np.abs(err).max(), 1e-12)
        for j, (z, title, cm, nm, lv) in enumerate([
                (ref, f'COMSOL ${f}$', cmap, norm, levels),
                (pinn, f'PINN ${f}$', cmap, norm, levels),
                (err, f'PINN $-$ COMSOL, ${f}$', DIV, TwoSlopeNorm(0.0, -em, em),
                 np.linspace(-em, em, 65))]):
            ax = axes[i, j]
            cs = ax.tricontourf(tri, np.clip(z, lv[0], lv[-1]), levels=lv, cmap=cm, norm=nm)
            ax.set_title(title, loc='left', fontsize=10)
            ax.set_aspect(aspect)
            ax.grid(False)
            if zoom:
                ax.set_xlim(zoom['h'])
                ax.set_ylim(zoom['v'])
            ax.set_xlabel(hl)
            ax.set_ylabel(vl)
            fig.colorbar(cs, ax=ax, shrink=0.9, format='%.2g')
    fig.savefig(out)
    plt.close(fig)


def diagnostics_pipe(metrics, npz, out):
    b = metrics['best']
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), constrained_layout=True)
    axes = axes.ravel()
    ax = axes[3]
    ax.axhline(1.0, color=INK, lw=2, label='inlet value (exact everywhere)')
    ax.plot(npz['flux_z_pinn'], npz['flux_ratio_pinn'], **PINN_KW)
    ax.set_ylim(min(0.0, npz['flux_ratio_pinn'].min() - 0.05), max(1.1, npz['flux_ratio_pinn'].max() + 0.05))
    ax.set_title(r'Flow rate $Q(z)/Q_\mathrm{in}$, $Q=\int_0^R 2\pi r\,w\,dr$', loc='left', fontsize=10)
    ax.set_xlabel('$z/D$')
    ax.legend(fontsize=8)
    ax = axes[0]
    ax.plot(npz['cl_z_ref'], npz['cl_w_ref'], **REF_KW)
    ax.plot(npz['cl_z_pinn'], npz['cl_w_pinn'], **PINN_KW)
    ax.axhline(2.0, color=MUTED, lw=1, ls=':', label='Poiseuille, $w_c=2$')
    for L, c in [(b['entrance_length_ref'], INK), (b['entrance_length_pinn'], C[0])]:
        ax.axvline(L, color=c, lw=1, ls=':')
    ax.set_title(f'Centerline $w(r=0,z)$ · $L_e$: COMSOL {b["entrance_length_ref"]:.1f}, '
                 f'PINN {b["entrance_length_pinn"]:.1f}', loc='left', fontsize=10)
    ax.set_xlabel('$z/D$')
    ax.legend(fontsize=8)
    ax = axes[1]
    r = npz['prof_r_pinn']
    ax.plot(npz['prof_r_ref'], npz['prof_w_ref'], 'o', color=INK, ms=4, label='COMSOL nodes')
    ax.plot(r, npz['prof_w_pinn'], **PINN_KW)
    ax.plot(r, 2 * (1 - (r / 0.5)**2), color=MUTED, lw=1, ls=':', label='$2(1-(r/R)^2)$')
    zp = metrics['config']['eval']['profile_z']
    ax.set_title(f'Axial profile at $z={zp:g}$', loc='left', fontsize=10)
    ax.set_xlabel('$r$')
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(npz['cl_z_ref'], npz['cl_p_ref'], **REF_KW)
    ax.plot(npz['cl_z_pinn'], npz['cl_p_pinn'], **PINN_KW)
    ax.set_title(f'Centerline $p$ · $dp/dz$: COMSOL {b["dpdz_ref"]:.4f}, PINN {b["dpdz_pinn"]:.4f} '
                 f'(exact {b["dpdz_exact"]:.2f})', loc='left', fontsize=10)
    ax.set_xlabel('$z/D$')
    ax.legend(fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def diagnostics_cylinder(metrics, npz, out):
    b = metrics['best']
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True)
    ax = axes[0]
    ax.plot(npz['wake_x_ref'], npz['wake_u_ref'], **REF_KW)
    ax.plot(npz['wake_x_pinn'], npz['wake_u_pinn'], **PINN_KW)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_title(f'Wake centerline $u(x, y=0)$ · $L_r/D$: COMSOL {b["L_recirc_over_D_ref"]:.2f}, '
                 f'PINN {b["L_recirc_over_D_pinn"]:.2f}', loc='left', fontsize=10)
    ax.set_xlabel('$x$')
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(np.degrees(npz['surf_theta_ref']), npz['surf_p_ref'], **REF_KW)
    ax.plot(np.degrees(npz['surf_theta_pinn']), npz['surf_p_pinn'], **PINN_KW)
    ax.set_title(f'Surface pressure · $C_{{d,p}}$: COMSOL {b["Cd_pressure_ref"]:.2f}, PINN '
                 f'{b["Cd_pressure_pinn"]:.2f} · $C_d$ PINN {b["Cd_pinn"]:.2f} '
                 f'(COMSOL {b["Cd_ref_partner_abs"]:.2f})', loc='left', fontsize=10)
    ax.set_xlabel(r'$\theta$ (deg, 0 = rear, $\pm$180 = front)')
    ax.legend(fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    name = ap.parse_args().name
    metrics, hist, npz = load(name)
    fields = ('u', 'w', 'p') if metrics['case'] == 'pipe' else ('u', 'v', 'p')
    out = os.path.join(EXP_DIR, 'plots', name)
    os.makedirs(out, exist_ok=True)
    training_curves(metrics, hist, fields, os.path.join(out, 'training_curves.png'))
    fields_figure(metrics, npz, fields, os.path.join(out, 'fields_full.png'))
    fields_figure(metrics, npz, fields, os.path.join(out, 'fields_zoom.png'),
                  zoom=metrics['config']['plot']['zoom'])
    diag = diagnostics_pipe if metrics['case'] == 'pipe' else diagnostics_cylinder
    diag(metrics, npz, os.path.join(out, 'diagnostics.png'))
    print('wrote', out)


if __name__ == '__main__':
    main()
