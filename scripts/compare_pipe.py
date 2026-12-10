"""Overlay pipe runs: centerline w(z), flow rate Q(z)/Q_in, centerline p(z).

    python scripts/compare_pipe.py pinn_pipe pinn_pipe_psi pinn_pipe_psi_hard
    python scripts/compare_pipe.py --out pipe150_Re_sweep --x_over_re pinn_pipe150_Re200 ...

Writes plots/<out>/<out>.png and results/<out>/summary.json (default out: pipe_comparison).
With --x_over_re the z axis is z/(Re D), on which the entrance flows collapse.
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from plot_pinn import C, INK, MUTED, REF_KW  # noqa: E402  (also applies the shared rcParams)

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
STYLES = ['--', '-', '-.', ':', (0, (5, 1)), (0, (1, 1))]
COLORS = C + ['#e87ba4', '#008300']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+')
    ap.add_argument('--out', default='pipe_comparison')
    ap.add_argument('--x_over_re', action='store_true')
    args = ap.parse_args()
    names, tag = args.names, args.out
    runs = []
    for n in names:
        d = os.path.join(EXP_DIR, 'results', n)
        with open(os.path.join(d, 'metrics.json')) as f:
            m = json.load(f)
        runs.append((n, m, dict(np.load(os.path.join(d, 'predictions.npz')))))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    axes[1].axhline(1.0, color=INK, lw=2, label='exact')
    same_ref = len({m['config']['data_file'] for _, m, _ in runs}) == 1
    for i, (n, m, z) in enumerate(runs):
        Re = m['config']['physics']['Re']
        sx = 1.0 / Re if args.x_over_re else 1.0
        if same_ref and i == 0 or not same_ref:
            rk = dict(REF_KW, color=COLORS[i] if not same_ref else INK, lw=1, alpha=0.6,
                      label='COMSOL' if same_ref else None)
            axes[0].plot(z['cl_z_ref'] * sx, z['cl_w_ref'], **rk)
            axes[2].plot(z['cl_z_ref'] * sx, z['cl_p_ref'] * (Re / 32 if args.x_over_re else 1), **rk)
        kw = dict(color=COLORS[i], lw=2, ls=STYLES[i], label=n)
        axes[0].plot(z['cl_z_pinn'] * sx, z['cl_w_pinn'], **kw)
        axes[1].plot(z['flux_z_pinn'] * sx, z['flux_ratio_pinn'], **kw)
        axes[2].plot(z['cl_z_pinn'] * sx, z['cl_p_pinn'] * (Re / 32 if args.x_over_re else 1), **kw)
    if not same_ref:
        axes[0].plot([], [], color=MUTED, lw=1, label='COMSOL (thin, same colour)')
    axes[0].set_title('Centerline $w(r=0, z)$', loc='left')
    axes[1].set_title(r'Flow rate $Q(z)/Q_\mathrm{in}$', loc='left')
    axes[2].set_title('Centerline $p\\,Re/32$' if args.x_over_re else 'Centerline $p(z)$', loc='left')
    for ax in axes:
        ax.set_xlabel('$z/(Re\\,D)$' if args.x_over_re else '$z/D$')
        ax.legend(fontsize=8)
    out = os.path.join(EXP_DIR, 'plots', tag)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f'{tag}.png'))

    keys = ['rel_l2_u_core', 'rel_l2_w_core', 'rel_l2_p_core', 'val_pde', 'val_bc', 'val_div_rms', 'dpdz_pinn',
            'dpdz_exact', 'entrance_length_pinn', 'entrance_length_ref',
            'flow_rate_ratio_min_pinn', 'flow_rate_ratio_outlet_pinn']
    summary = {n: {'Re': m['config']['physics']['Re'], 'n_params': m['n_params'], 'train_time_s': m['train_time_s'],
                   'best_val_step': m['best_val_step'], 'best_val_loss': m['best_val_loss'],
                   **{k: m['best'].get(k) for k in keys}} for n, m, _ in runs}
    sdir = os.path.join(EXP_DIR, 'results', tag)
    os.makedirs(sdir, exist_ok=True)
    with open(os.path.join(sdir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
