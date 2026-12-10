"""Where does the radial-velocity error live? (run as a batch job)

    python scripts/diag_u_error.py pinn_pipe150_scaled_Re200 pinn_pipe150_Re200 pinn_pipe_psi_hard_bc1_nocorner

For each run: field scales (RMS, max) of u, w, p over the COMSOL nodes; relative and absolute
errors; and the u error split into the inlet region (z < z_split) and the rest, with the share
of the u energy in each. Writes results/pipe_u_diagnosis/summary.json.
"""

import json
import os
import sys

import numpy as np

EXP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
Z_SPLIT = 2.0


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main(names):
    out = {}
    for n in names:
        d = np.load(os.path.join(EXP, 'results', n, 'predictions.npz'))
        k = d['mask_core'] if 'mask_core' in d else d['mask_all']
        z = d['coord_z'][k]
        res = {'n_nodes': int(k.sum())}
        for f in ('u', 'w', 'p'):
            ref, pr = d[f'ref_{f}'][k], d[f'pinn_{f}'][k]
            res[f] = {'rms_ref': float(np.sqrt(np.mean(ref**2))), 'max_abs_ref': float(np.abs(ref).max()),
                      'rel_l2_pct': 100 * rel(pr, ref),
                      'abs_rms_err': float(np.sqrt(np.mean((pr - ref)**2))),
                      'abs_max_err': float(np.abs(pr - ref).max())}
        ref, pr = d['ref_u'][k], d['pinn_u'][k]
        inl = z < Z_SPLIT
        res['u_split'] = {
            'z_split': Z_SPLIT,
            'share_of_nodes_inlet_pct': 100 * float(inl.mean()),
            'share_of_u_energy_inlet_pct': 100 * float(np.sum(ref[inl]**2) / np.sum(ref**2)),
            'share_of_u_sq_error_inlet_pct': 100 * float(np.sum((pr - ref)[inl]**2) / np.sum((pr - ref)**2)),
            'rel_l2_pct_inlet_only': 100 * rel(pr[inl], ref[inl]),
            'rel_l2_pct_rest_only': 100 * rel(pr[~inl], ref[~inl]),
            'max_abs_ref_rest': float(np.abs(ref[~inl]).max()),
            'abs_rms_err_rest': float(np.sqrt(np.mean((pr - ref)[~inl]**2))),
        }
        # error location: node with the largest |u error|
        i = int(np.argmax(np.abs(pr - ref)))
        res['u_worst_node'] = {'r': float(d['coord_r'][k][i]), 'z': float(z[i]),
                               'u_ref': float(ref[i]), 'u_pinn': float(pr[i])}
        out[n] = res
    os.makedirs(os.path.join(EXP, 'results', 'pipe_u_diagnosis'), exist_ok=True)
    with open(os.path.join(EXP, 'results', 'pipe_u_diagnosis', 'summary.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
