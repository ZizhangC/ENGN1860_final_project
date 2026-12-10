"""Physics checks for the COMSOL pipe-entrance exports (run on a compute node).

    python data/engn1860_comsol/check_pipe_data.py

Checks each file against fully developed Poiseuille flow (w_c = 2, dp/dz = -32/Re), the
entrance-length correlation of Durst et al. (2005), boundary conditions and outlet
artifacts, and compares the 150D Re = 200 run with the original 30D run.
Writes quality_check_pipe.json and plots/pipe_Re_sweep_centerline.png next to this file.
"""

import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = 0.5
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']


def load(path):
    d = np.loadtxt(path, comments='%')
    return {'r': d[:, 0], 'z': d[:, 1], 'u': d[:, 2], 'w': d[:, 3], 'p': d[:, 4]}


def axis(d):
    k = d['r'] == 0
    o = np.argsort(d['z'][k])
    return d['z'][k][o], d['w'][k][o], d['p'][k][o]


def check(d, Re):
    L = d['z'].max()
    z, w, p = axis(d)
    w_dev = float(np.interp(0.93 * L, z, w))
    win = (z >= 0.6 * L) & (z <= 0.9 * L)
    slope, icpt = np.polyfit(z[win], p[win], 1)
    Le = float(z[np.argmax(w >= 0.99 * w_dev)])
    Le_durst = (0.619**1.6 + (0.0567 * Re)**1.6)**(1 / 1.6)
    corner = (d['r'] == R) & (d['z'] == 0)
    wall = (np.abs(d['r'] - R) < 1e-12) & ~corner
    au = np.abs(d['u'])
    dz = np.diff(np.unique(np.round(z, 9)))
    return {
        'Re': Re, 'length_D': float(L), 'nodes': int(len(d['r'])),
        'axial_spacing_min': float(dz.min()), 'axial_spacing_max': float(dz.max()),
        'w_centerline_developed': w_dev, 'flow_rate_ratio_est': w_dev / 2.0,
        'dpdz_developed': float(slope), 'dpdz_exact': -32.0 / Re,
        'dpdz_rel_err': float(slope / (-32.0 / Re) - 1),
        'entrance_length_99pct': Le, 'entrance_length_durst2005': float(Le_durst),
        'entrance_length_over_Re': Le / Re,
        # excess entrance pressure drop K = (p_in - developed line at z = 0) / (rho U^2 / 2), on the axis
        'K_excess_axis': float((p[0] - icpt) / 0.5),
        'max_abs_u_last_5pct': float(au[d['z'] > 0.95 * L].max()),
        'max_abs_u_middle': float(au[(d['z'] > 0.4 * L) & (d['z'] < 0.9 * L)].max()),
        'max_abs_w_wall_no_corner': float(np.abs(d['w'][wall]).max()),
        'max_abs_p_outlet': float(np.abs(d['p'][d['z'] == L]).max()),
    }


def main():
    files = sorted(glob.glob(os.path.join(HERE, 'pipe_Re_sweep_150D', '*.txt')),
                   key=lambda f: int(re.search(r'Re(\d+)', f).group(1)))
    runs = {}
    for f in files:
        Re = int(re.search(r'Re(\d+)', f).group(1))
        runs[Re] = load(f)
    out = {'sweep_150D': {str(Re): check(d, Re) for Re, d in runs.items()}}

    first = next(iter(runs.values()))
    out['same_mesh_all_Re'] = bool(all(np.array_equal(d['r'], first['r']) and
                                       np.array_equal(d['z'], first['z']) for d in runs.values()))

    old = load(os.path.join(HERE, 'pipe_entrance_Re200.txt'))
    out['original_30D_Re200'] = check(old, 200)
    zo, wo, po = axis(old)
    zn, wn, pn = axis(runs[200])
    zs = [0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 25]
    out['Re200_30D_vs_150D_centerline_w'] = {
        str(z): {'30D': float(np.interp(z, zo, wo)), '150D': float(np.interp(z, zn, wn))} for z in zs}
    out['Re200_30D_vs_150D_dpdz_near_inlet'] = {
        f'{a}-{b}': {k: float(np.polyfit(zz[(zz >= a) & (zz <= b)], pp[(zz >= a) & (zz <= b)], 1)[0])
                     for k, zz, pp in [('30D', zo, po), ('150D', zn, pn)]}
        for a, b in [(0, 2), (2, 5), (5, 10)]}

    with open(os.path.join(HERE, 'quality_check_pipe.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))

    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e4e3df', 'legend.frameon': False, 'font.size': 10})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for i, (Re, d) in enumerate(runs.items()):
        z, w, p = axis(d)
        kw = dict(color=C[i], lw=2, label=f'Re = {Re}')
        axes[0].plot(z, w, **kw)
        axes[1].plot(z / Re, w, **kw)
        axes[2].plot(z, p * Re / 32, **kw)
    axes[0].plot(zo, wo, color='#2b2b29', lw=1.5, ls='--', label='Re = 200, original 30D run')
    axes[0].set_title('Centerline $w(r=0,z)$', loc='left')
    axes[0].set_xlabel('$z/D$')
    axes[1].set_title('Same, against $z/(Re\\,D)$: entrance flows collapse', loc='left')
    axes[1].set_xlabel('$z/(Re\\,D)$')
    axes[1].set_xlim(0, 0.12)
    axes[2].set_title('Centerline $p\\,Re/32$ (developed slope $= -1$)', loc='left')
    axes[2].set_xlabel('$z/D$')
    for ax in axes:
        ax.legend(fontsize=8)
    os.makedirs(os.path.join(HERE, 'plots'), exist_ok=True)
    fig.savefig(os.path.join(HERE, 'plots', 'pipe_Re_sweep_centerline.png'), dpi=130, bbox_inches='tight')


if __name__ == '__main__':
    main()
