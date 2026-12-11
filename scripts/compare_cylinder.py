"""Cylinder point-budget ladder: errors/diagnostics table + difference panels.

    python scripts/compare_cylinder.py pinn_cylinder_n200 pinn_cylinder_n2000 pinn_cylinder

Reads results/<run>/{metrics.json,predictions.npz}; writes plots/cylinder_ladder/cylinder_ladder.png
and results/cylinder_ladder/summary.json. Rows: fields (u, p); columns: runs, each panel showing
PINN − COMSOL on a colour scale shared across the row, plus a last column with COMSOL itself.
"""

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from plot_pinn import DIV, SEQ, triangulation, field_norm  # noqa: E402

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIELDS = ('u', 'p')


def main(names):
    runs = []
    for n in names:
        d = os.path.join(EXP_DIR, 'results', n)
        m = json.load(open(os.path.join(d, 'metrics.json')))
        runs.append((n, m, dict(np.load(os.path.join(d, 'predictions.npz')))))

    summary = {}
    for n, m, _ in runs:
        sc, b = m['config']['sampling'], m['best']
        summary[n] = {
            'n_pde': sc['n_pde'], 'n_bc_per_boundary': sc['n_bc'], 'n_cylinder': sc['n_cylinder'],
            'rel_l2_u_pct': 100 * b['rel_l2_u_all'], 'rel_l2_v_pct': 100 * b['rel_l2_v_all'],
            'rel_l2_p_pct': 100 * b['rel_l2_p_all'], 'Cd': b['Cd_pinn'], 'Cd_ref_partner': b['Cd_ref_partner_abs'],
            'Cd_pressure': b['Cd_pressure_pinn'], 'Cd_pressure_ref': b['Cd_pressure_ref'],
            'Cl': b['Cl_pinn'], 'L_recirc_over_D': b['L_recirc_over_D_pinn'],
            'L_recirc_over_D_ref': b['L_recirc_over_D_ref'], 'val_div_rms': b['val_div_rms'],
            'train_time_s': m['train_time_s'], 'best_val_step': m['best_val_step'],
        }

    z0 = runs[0][2]
    x, y = z0['coord_x'], z0['coord_y']
    tri = triangulation(x, y, 'cylinder', runs[0][1]['config'])
    zoom = runs[0][1]['config']['plot']['zoom']
    ncol = len(runs) + 1
    fig, axes = plt.subplots(len(FIELDS), ncol, figsize=(3.6 * ncol, 2.9 * len(FIELDS) + 0.4),
                             constrained_layout=True)
    for i, f in enumerate(FIELDS):
        ref = z0[f'ref_{f}']
        errs = [z[f'pinn_{f}'] - ref for _, _, z in runs]
        em = max(np.abs(e).max() for e in errs)
        levels = np.linspace(-em, em, 65)
        for j, ((n, m, z), e) in enumerate(zip(runs, errs)):
            ax = axes[i, j]
            cs = ax.tricontourf(tri, np.clip(e, -em, em), levels=levels, cmap=DIV, norm=TwoSlopeNorm(0, -em, em))
            sc = m['config']['sampling']
            ax.set_title(f'PINN − COMSOL, ${f}$ · {sc["n_pde"]:,} PDE / {sc["n_bc"]:,} BC pts', loc='left', fontsize=9)
            ax.set_aspect('equal'); ax.grid(False)
            ax.set_xlim(zoom['h']); ax.set_ylim(zoom['v'])
            if j == len(runs) - 1:
                fig.colorbar(cs, ax=ax, shrink=0.9, format='%.2g')
        ax = axes[i, -1]
        cmap, norm, lv = field_norm(ref, ref)
        cs = ax.tricontourf(tri, np.clip(ref, lv[0], lv[-1]), levels=lv, cmap=cmap, norm=norm)
        ax.set_title(f'COMSOL ${f}$', loc='left', fontsize=9)
        ax.set_aspect('equal'); ax.grid(False)
        ax.set_xlim(zoom['h']); ax.set_ylim(zoom['v'])
        fig.colorbar(cs, ax=ax, shrink=0.9, format='%.2g')
    out = os.path.join(EXP_DIR, 'plots', 'cylinder_ladder')
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, 'cylinder_ladder.png'))

    sdir = os.path.join(EXP_DIR, 'results', 'cylinder_ladder')
    os.makedirs(sdir, exist_ok=True)
    with open(os.path.join(sdir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
