"""Forward PINN (PDE + BC loss only, no interior data) for the two COMSOL cases.

    python scripts/train_pinn.py --config configs/pinn_pipe.yaml
    python scripts/train_pinn.py --config configs/pinn_cylinder.yaml

Cases
-----
pipe      steady axisymmetric pipe entrance flow, Re = 200, D = U = rho = 1.
          Unknowns u (radial), w (axial), p on (r, z) in [0, 0.5] x [0, 30].
cylinder  steady 2-D flow past a cylinder (R = 0.1 at the origin) in a slip-wall
          channel, Re = 20 (U = 1, D = 0.2, nu = 0.01).

The COMSOL fields are used ONLY for evaluation (monitoring + final metrics).
The checkpoint is chosen by the validation physics loss (PDE + BC residuals on a
fixed, separately seeded point set), never by the COMSOL data.

Outputs (run name = config `name`):
    results/<name>/metrics.json, history.csv, predictions.npz
    checkpoints/<name>/best.pt, last.pt
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import yaml

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO = EXP_DIR
sys.path.insert(0, REPO)
from architectures.mlp import MLP  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def grad(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def trunc_exp(rng, n, scale, upper):
    """Samples on [0, upper] with density ~ exp(-t / scale)."""
    u = rng.random(n)
    return -scale * np.log(1.0 - u * (1.0 - math.exp(-upper / scale)))


def rel_l2(pred, ref):
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


# ---------------------------------------------------------------------------
# Pipe: axisymmetric Navier-Stokes in (r, z)
# ---------------------------------------------------------------------------

class PipeCase:
    """Symmetry about the axis is built in: the net sees s = r^2, and u = r g(s, z).

    Then u is odd in r and w, p are even, so u = 0 and dw/dr = 0 on the axis hold
    exactly, and every 1/r term in the equations cancels analytically. With
    d/dr = 2r d/ds the residuals become (r-momentum divided by r):

        R_r = g (g + 2 s g_s) + w g_z + 2 p_s - nu (8 g_s + 4 s g_ss + g_zz)
        R_z = 2 s g w_s + w w_z + p_z - nu (4 w_s + 4 s w_ss + w_zz)
        R_c = 2 g + 2 s g_s + w_z

    `model.formulation` selects how (g, w) come out of the network:

    primitive   net -> (g, w, p).
    psi         net -> (phi, p); Stokes streamfunction psi = s phi, so
                u = -psi_z / r = -r phi_z  (g = -phi_z),  w = psi_r / r = 2 (phi + s phi_s).
                Continuity (R_c = 0) holds identically.
    psi_hard    as psi, with phi = 1 - s / (2R^2) + F(s) eta, net -> (eta, p).
                The first part is Poiseuille (psi = s - s^2 / (2R^2)); the wall factor F
                vanishes with its s-derivative at the wall. So psi(R, z) = R^2 / 2 (flow rate
                pi R^2 U at every z), u = w = 0 on the wall, all exactly.
                F(s) = (R^2 - s)^2 by default: it damps the correction over a thick layer
                ((R - r)^2 ~ 1e-3 at R - r = 0.03). With `model.wall_decay: delta` (in r
                units) F(s) = (1 - exp(-(R^2 - s) / (2 R delta)))^2 instead, which has the
                same two zeros at the wall but is O(1) one delta away from it.

    `model.scale: true` puts pressure and momentum on the scale of developed pipe flow:
    p = (32 L / Re) p_hat (the developed pressure drop over the pipe), and R_r, R_z are
    divided by 32 / Re (the developed |dp/dz|). Both are then O(1) at every Re; without
    it a flat pressure leaves a residual of only (32/Re)^2 in the loss. The outlet loss is
    taken on p_hat.
    """

    fields = ('u', 'w', 'p')

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.nu = 1.0 / cfg['physics']['Re']
        self.R = cfg['domain']['r_max']
        self.L = cfg['domain']['z_max']
        self.form = cfg['model'].get('formulation', 'primitive')
        self.wall_decay = cfg['model'].get('wall_decay', None)   # None -> polynomial wall factor
        scale = cfg['model'].get('scale', False)
        self.p_scale = 32.0 * self.nu * self.L if scale else 1.0
        self.res_scale = 32.0 * self.nu if scale else 1.0
        n_out = 3 if self.form == 'primitive' else 2
        self.net = MLP(2, n_out, cfg['model']['hidden'], cfg['model']['activation']).to(device)

    def _net(self, s, z):
        """(g, w, p) at (s = r^2, z). For psi forms the graph to s, z is kept (create_graph)."""
        if self.form == 'primitive':
            out = self.net(self._scale(s, z))
            return out[:, 0:1], out[:, 1:2], self.p_scale * out[:, 2:3]
        with torch.enable_grad():
            if not s.requires_grad:
                s = s.detach().requires_grad_(True)
            if not z.requires_grad:
                z = z.detach().requires_grad_(True)
            out = self.net(self._scale(s, z))
            a, p = out[:, 0:1], out[:, 1:2]
            R2 = self.R**2
            if self.form == 'psi':
                phi = a
            else:
                F = ((R2 - s)**2 if self.wall_decay is None
                     else (1.0 - torch.exp(-(R2 - s) / (2 * self.R * self.wall_decay)))**2)
                phi = 1.0 - s / (2 * R2) + F * a
            phi_s, phi_z = torch.autograd.grad(phi, (s, z), torch.ones_like(phi), create_graph=True)
            return -phi_z, 2.0 * (phi + s * phi_s), self.p_scale * p

    def _scale(self, s, z):
        return torch.cat([2.0 * s / self.R**2 - 1.0, 2.0 * z / self.L - 1.0], dim=1)

    def predict(self, r, z):
        g, w, p = self._net(r**2, z)
        return r * g, w, p

    # -- sampling -----------------------------------------------------------
    def _z(self, rng, n):
        sc = self.cfg['sampling']
        k = int(n * sc['inlet_frac'])
        kc = int(n * sc.get('corner_frac', 0.0))      # extra cluster at the inlet corner (z ~ exp(-z / corner_scale))
        return np.concatenate([trunc_exp(rng, kc, sc.get('corner_scale', 0.5), self.L),
                               trunc_exp(rng, k, sc['inlet_scale'], self.L),
                               rng.uniform(0, self.L, n - k - kc)])

    def _r(self, rng, n):
        sc = self.cfg['sampling']
        k = int(n * sc['wall_frac'])
        return np.concatenate([self.R - trunc_exp(rng, k, sc['wall_scale'], self.R),
                               rng.uniform(0, self.R, n - k)])

    def sample(self, rng, n_pde, n_bc):
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device).reshape(-1, 1)
        r = self._r(rng, n_pde)
        z = self._z(rng, n_pde)
        rng.shuffle(z)
        pts = {'pde': (t(r), t(z))}
        # inlet_r_max < 1 drops inlet points next to the wall, where w = 1 contradicts no slip
        r_in = self.R * self.cfg['sampling'].get('inlet_r_max', 1.0)
        pts['inlet'] = (t(rng.uniform(0, r_in, n_bc)), t(np.zeros(n_bc)))
        pts['wall'] = (t(np.full(n_bc, self.R)), t(self._z(rng, n_bc)))
        pts['outlet'] = (t(rng.uniform(0, self.R, n_bc)), t(np.full(n_bc, self.L)))
        return pts

    # -- losses -------------------------------------------------------------
    def pde_residuals(self, r, z):
        s = (r**2).detach().requires_grad_(True)
        z = z.detach().requires_grad_(True)
        g, w, p = self._net(s, z)
        g_s, g_z = grad(g, s), grad(g, z)
        w_s, w_z = grad(w, s), grad(w, z)
        p_s, p_z = grad(p, s), grad(p, z)
        g_ss, g_zz = grad(g_s, s), grad(g_z, z)
        w_ss, w_zz = grad(w_s, s), grad(w_z, z)
        nu = self.nu
        R_r = g * (g + 2 * s * g_s) + w * g_z + 2 * p_s - nu * (8 * g_s + 4 * s * g_ss + g_zz)
        R_z = 2 * s * g * w_s + w * w_z + p_z - nu * (4 * w_s + 4 * s * w_ss + w_zz)
        R_c = 2 * g + 2 * s * g_s + w_z
        return R_r / self.res_scale, R_z / self.res_scale, R_c

    def bc_losses(self, pts):
        u, w, _ = self.predict(*pts['inlet'])
        L_in = ((w - 1.0)**2).mean() + (u**2).mean()
        u, w, _ = self.predict(*pts['wall'])
        L_wall = (u**2).mean() + (w**2).mean()
        _, _, p = self.predict(*pts['outlet'])
        L_out = ((p / self.p_scale)**2).mean()
        return {'inlet': L_in, 'wall': L_wall, 'outlet': L_out}

    # -- evaluation ---------------------------------------------------------
    def load_reference(self, path):
        d = np.loadtxt(path, comments='%')
        ref = {'r': d[:, 0], 'z': d[:, 1], 'u': d[:, 2], 'w': d[:, 3], 'p': d[:, 4]}
        ev = self.cfg['eval']
        corner = (np.abs(ref['r'] - self.R) < 1e-9) & (np.abs(ref['z']) < 1e-9)
        ref['mask_all'] = ~corner
        ref['mask_core'] = ~corner & (ref['z'] <= ev['exclude_outlet_z'])
        return ref

    def eval_nodes(self, ref):
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device).reshape(-1, 1)
        with torch.no_grad():
            u, w, p = self.predict(t(ref['r']), t(ref['z']))
        a = lambda q: q.detach().cpu().numpy().ravel()
        return {'u': a(u), 'w': a(w), 'p': a(p)}

    def errors(self, ref, pred):
        out = {}
        for m in ('all', 'core'):
            k = ref['mask_' + m]
            for f in self.fields:
                out[f'rel_l2_{f}_{m}'] = rel_l2(pred[f][k], ref[f][k])
        return out

    def diagnostics(self, ref):
        """Centerline w(z), developed profile, axial pressure gradient, entrance length."""
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device).reshape(-1, 1)
        ev = self.cfg['eval']
        zl = np.linspace(0, self.L, 3001)
        rl = np.linspace(0, self.R, 201)
        zq = np.linspace(0, self.L, 121)                   # flow-rate stations
        RR, ZZ = np.meshgrid(rl, zq)
        with torch.no_grad():
            _, wc, pc = self.predict(t(np.zeros_like(zl)), t(zl))
            _, wp, _ = self.predict(t(rl), t(np.full_like(rl, ev['profile_z'])))
            _, wq, _ = self.predict(t(RR.ravel()), t(ZZ.ravel()))
        wc, pc, wp, wq = (a.detach().cpu().numpy().ravel() for a in (wc, pc, wp, wq))
        # Q(z) / Q_in with Q = int 2 pi r w dr and Q_in = pi R^2 (uniform inlet w = 1)
        q = np.trapezoid(2 * np.pi * rl * wq.reshape(RR.shape), rl, axis=1) / (np.pi * self.R**2)

        ax = ref['r'] == 0
        order = np.argsort(ref['z'][ax])
        z_ax, w_ax, p_ax = ref['z'][ax][order], ref['w'][ax][order], ref['p'][ax][order]
        sel = np.abs(ref['z'] - ev['profile_z']) < ev['profile_dz']
        o2 = np.argsort(ref['r'][sel])

        z0, z1 = ev['gradient_window']

        def slope(z, p):
            k = (z >= z0) & (z <= z1)
            return float(np.polyfit(z[k], p[k], 1)[0])

        def entrance(z, w):
            w_dev = np.interp(ev['developed_z'], z, w)
            hit = w >= 0.99 * w_dev
            return (float(z[np.argmax(hit)]) if hit.any() else float('nan')), float(w_dev)

        Le_pinn, wdev_pinn = entrance(zl, wc)
        Le_ref, wdev_ref = entrance(z_ax, w_ax)
        diag = {
            'dpdz_pinn': slope(zl, pc), 'dpdz_ref': slope(z_ax, p_ax), 'dpdz_exact': -32.0 * self.nu,
            'w_centerline_dev_pinn': wdev_pinn, 'w_centerline_dev_ref': wdev_ref,
            'entrance_length_pinn': Le_pinn, 'entrance_length_ref': Le_ref,
            'flow_rate_ratio_min_pinn': float(q.min()), 'flow_rate_ratio_max_pinn': float(q.max()),
            'flow_rate_ratio_outlet_pinn': float(q[-1]),
        }
        lines = {
            'flux_z_pinn': zq, 'flux_ratio_pinn': q,
            'cl_z_pinn': zl, 'cl_w_pinn': wc, 'cl_p_pinn': pc,
            'cl_z_ref': z_ax, 'cl_w_ref': w_ax, 'cl_p_ref': p_ax,
            'prof_r_pinn': rl, 'prof_w_pinn': wp,
            'prof_r_ref': ref['r'][sel][o2], 'prof_w_ref': ref['w'][sel][o2],
        }
        return diag, lines


# ---------------------------------------------------------------------------
# Cylinder in a slip-wall channel: 2-D Cartesian Navier-Stokes
# ---------------------------------------------------------------------------

class CylinderCase:
    fields = ('u', 'v', 'p')

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        ph, dm = cfg['physics'], cfg['domain']
        self.nu = ph['U'] * ph['D'] / ph['Re']
        self.U, self.D = ph['U'], ph['D']
        self.Rc = ph['D'] / 2
        self.x0, self.x1 = dm['x']
        self.y0, self.y1 = dm['y']
        self.net = MLP(2, 3, cfg['model']['hidden'], cfg['model']['activation']).to(device)

    def predict(self, x, y):
        xs = torch.cat([2 * (x - self.x0) / (self.x1 - self.x0) - 1,
                        2 * (y - self.y0) / (self.y1 - self.y0) - 1], dim=1)
        out = self.net(xs)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

    def sample(self, rng, n_pde, n_bc):
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device).reshape(-1, 1)
        sc = self.cfg['sampling']
        n_near = int(n_pde * sc['near_frac'])
        xs, ys = [], []
        while sum(len(a) for a in xs) < n_pde - n_near:          # uniform, outside cylinder
            x = rng.uniform(self.x0, self.x1, n_pde)
            y = rng.uniform(self.y0, self.y1, n_pde)
            k = x**2 + y**2 > self.Rc**2
            xs.append(x[k]); ys.append(y[k])
        x_u = np.concatenate(xs)[:n_pde - n_near]
        y_u = np.concatenate(ys)[:n_pde - n_near]
        rr = self.Rc + trunc_exp(rng, n_near, sc['near_scale'], sc['near_max'])
        th = rng.uniform(0, 2 * np.pi, n_near)
        x_n, y_n = rr * np.cos(th), rr * np.sin(th)
        x_n = np.clip(x_n, self.x0, self.x1)
        y_n = np.clip(y_n, self.y0, self.y1)
        pts = {'pde': (t(np.concatenate([x_u, x_n])), t(np.concatenate([y_u, y_n])))}
        pts['inlet'] = (t(np.full(n_bc, self.x0)), t(rng.uniform(self.y0, self.y1, n_bc)))
        pts['outlet'] = (t(np.full(n_bc, self.x1)), t(rng.uniform(self.y0, self.y1, n_bc)))
        xw = rng.uniform(self.x0, self.x1, n_bc)
        yw = np.where(rng.random(n_bc) < 0.5, self.y0, self.y1)
        pts['walls'] = (t(xw), t(yw))
        th = rng.uniform(0, 2 * np.pi, sc['n_cylinder'])
        pts['cylinder'] = (t(self.Rc * np.cos(th)), t(self.Rc * np.sin(th)))
        return pts

    def pde_residuals(self, x, y):
        x = x.detach().requires_grad_(True)
        y = y.detach().requires_grad_(True)
        u, v, p = self.predict(x, y)
        u_x, u_y = grad(u, x), grad(u, y)
        v_x, v_y = grad(v, x), grad(v, y)
        p_x, p_y = grad(p, x), grad(p, y)
        u_xx, u_yy = grad(u_x, x), grad(u_y, y)
        v_xx, v_yy = grad(v_x, x), grad(v_y, y)
        R_x = u * u_x + v * u_y + p_x - self.nu * (u_xx + u_yy)
        R_y = u * v_x + v * v_y + p_y - self.nu * (v_xx + v_yy)
        R_c = u_x + v_y
        return R_x, R_y, R_c

    def bc_losses(self, pts):
        u, v, _ = self.predict(*pts['inlet'])
        L_in = ((u - self.U)**2).mean() + (v**2).mean()
        _, _, p = self.predict(*pts['outlet'])
        L_out = (p**2).mean()
        x, y = (a.detach().requires_grad_(True) for a in pts['walls'])
        u, v, _ = self.predict(x, y)
        L_wall = (v**2).mean() + (grad(u, y)**2).mean()          # slip: v = 0, du/dy = 0
        u, v, _ = self.predict(*pts['cylinder'])
        L_cyl = (u**2).mean() + (v**2).mean()
        return {'inlet': L_in, 'outlet': L_out, 'walls': L_wall, 'cylinder': L_cyl}

    def load_reference(self, path):
        d = np.loadtxt(path, comments='%')
        ref = {'x': d[:, 0], 'y': d[:, 1], 'u': d[:, 2], 'v': d[:, 3], 'p': d[:, 4]}
        ref['mask_all'] = np.ones(len(d), bool)
        return ref

    def eval_nodes(self, ref):
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device).reshape(-1, 1)
        with torch.no_grad():
            u, v, p = self.predict(t(ref['x']), t(ref['y']))
        return {'u': u.cpu().numpy().ravel(), 'v': v.cpu().numpy().ravel(),
                'p': p.cpu().numpy().ravel()}

    def errors(self, ref, pred):
        return {f'rel_l2_{f}_all': rel_l2(pred[f], ref[f]) for f in self.fields}

    def diagnostics(self, ref):
        """Drag/lift (pressure + viscous, via autograd), surface pressure, wake length."""
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device).reshape(-1, 1)
        ev = self.cfg['eval']
        n = ev['n_surface']
        th = np.linspace(-np.pi, np.pi, n, endpoint=False)
        nx, ny = np.cos(th), np.sin(th)                           # outward from the body
        x = t(self.Rc * nx).requires_grad_(True)
        y = t(self.Rc * ny).requires_grad_(True)
        u, v, p = self.predict(x, y)
        u_x, u_y, v_x, v_y = grad(u, x), grad(u, y), grad(v, x), grad(v, y)
        a = lambda q: q.detach().cpu().numpy().ravel()
        p, u_x, u_y, v_x, v_y = a(p), a(u_x), a(u_y), a(v_x), a(v_y)
        mu = self.nu                                              # rho = 1
        tx = -p * nx + mu * (2 * u_x * nx + (u_y + v_x) * ny)
        ty = -p * ny + mu * ((u_y + v_x) * nx + 2 * v_y * ny)
        ds = self.Rc * 2 * np.pi / n
        q = 0.5 * self.U**2 * self.D
        Cd, Cl = tx.sum() * ds / q, ty.sum() * ds / q
        Cd_p, Cl_p = (-p * nx).sum() * ds / q, (-p * ny).sum() * ds / q

        # reference: pressure part only (COMSOL export has no gradients)
        rr = np.hypot(ref['x'], ref['y'])
        k = np.abs(rr - self.Rc) < 1e-6
        th_r = np.arctan2(ref['y'][k], ref['x'][k])
        o = np.argsort(th_r)
        th_r, p_r = th_r[o], ref['p'][k][o]
        th_c = np.concatenate([th_r, th_r[:1] + 2 * np.pi])
        p_c = np.concatenate([p_r, p_r[:1]])
        pm, dth, tm = 0.5 * (p_c[1:] + p_c[:-1]), np.diff(th_c), 0.5 * (th_c[1:] + th_c[:-1])
        Cd_p_ref = float((-pm * np.cos(tm) * self.Rc * dth).sum() / q)
        Cl_p_ref = float((-pm * np.sin(tm) * self.Rc * dth).sum() / q)

        # wake centerline u(x, y = 0) behind the cylinder
        xl = np.linspace(self.Rc, self.x1, 2001)
        with torch.no_grad():
            uw, _, _ = self.predict(t(xl), t(np.zeros_like(xl)))
        uw = uw.cpu().numpy().ravel()
        kw = (np.abs(ref['y']) < ev['wake_dy']) & (ref['x'] > self.Rc)
        ow = np.argsort(ref['x'][kw])
        xw_r, uw_r = ref['x'][kw][ow], ref['u'][kw][ow]

        def bubble(xq, uq):
            neg = xq[uq < 0]
            return float((neg.max() - self.Rc) / self.D) if len(neg) else 0.0

        diag = {
            'Cd_pinn': float(Cd), 'Cl_pinn': float(Cl),
            'Cd_pressure_pinn': float(Cd_p), 'Cl_pressure_pinn': float(Cl_p),
            'Cd_pressure_ref': Cd_p_ref, 'Cl_pressure_ref': Cl_p_ref,
            'Cd_ref_partner_abs': ev['Cd_ref_partner_abs'],
            'L_recirc_over_D_pinn': bubble(xl, uw), 'L_recirc_over_D_ref': bubble(xw_r, uw_r),
        }
        lines = {
            'surf_theta_pinn': th, 'surf_p_pinn': p, 'surf_theta_ref': th_r, 'surf_p_ref': p_r,
            'wake_x_pinn': xl, 'wake_u_pinn': uw, 'wake_x_ref': xw_r, 'wake_u_ref': uw_r,
        }
        return diag, lines


CASES = {'pipe': PipeCase, 'cylinder': CylinderCase}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def physics_loss(case, pts, w_pde, w_bc):
    R = case.pde_residuals(*pts['pde'])
    L_pde = sum((r**2).mean() for r in R)
    bcs = case.bc_losses(pts)
    L_bc = sum(bcs.values())
    total = w_pde * L_pde + w_bc * L_bc
    parts = {'pde': L_pde.item(), 'bc': L_bc.item(), 'div_rms': R[2].pow(2).mean().sqrt().item()}
    parts.update({f'bc_{k}': v.item() for k, v in bcs.items()})
    return total, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--smoke', action='store_true', help='tiny run to check the pipeline')
    ap.add_argument('--eval_only', action='store_true',
                    help='skip training; re-evaluate checkpoints/<name>/{best,last}.pt')
    ap.add_argument('--run_name', default=None,
                    help='write to results/<run_name>/ instead of results/<config name>/')
    ap.add_argument('--snapshots', action='store_true',
                    help='also save the prediction on the COMSOL nodes during training '
                         '(results/<name>/snapshots.npz); does not change training')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    tr, sc, lw = cfg['training'], cfg['sampling'], cfg['loss_weights']
    name = args.run_name or (cfg['name'] + ('_smoke' if args.smoke else ''))
    if args.smoke:
        tr = dict(tr, adam_steps=200, lbfgs_iters=100, eval_every=50)
        sc = dict(sc, n_pde=2000, n_val_pde=2000)

    res_dir = os.path.join(EXP_DIR, 'results', name)
    ckpt_dir = os.path.join(EXP_DIR, 'checkpoints', name)
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(cfg['seed'])
    case = CASES[cfg['case']](cfg, device)
    n_params = sum(p.numel() for p in case.net.parameters())
    ref = case.load_reference(os.path.join(REPO, cfg['data_file']))

    rng = np.random.default_rng(cfg['seed'])
    val_pts = case.sample(np.random.default_rng(cfg['seed'] + 10_000), sc['n_val_pde'], sc['n_val_bc'])
    pts = case.sample(rng, sc['n_pde'], sc['n_bc'])

    history, best = [], {'val': float('inf'), 'step': -1}
    t0 = time.time()

    # snapshot schedule (Adam steps; L-BFGS every 500 iterations)
    SNAP_ADAM = {1, 25, 50, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000}
    SNAP_ADAM |= set(range(6000, tr['adam_steps'] + 1, 1000))
    snaps = {'steps': [], 'phase': [], 'pred': [], 'train_loss': [], 'train_pde': [], 'train_bc': [],
             'val_loss': [], **{f'rel_l2_{f}': [] for f in case.fields}}

    def snapshot(step, phase, train_parts, train_total):
        pred = case.eval_nodes(ref)
        _, vp = physics_loss(case, val_pts, lw['pde'], lw['bc'])
        errs = case.errors(ref, pred)
        snaps['steps'].append(step)
        snaps['phase'].append(phase)
        snaps['pred'].append(np.stack([pred[f] for f in case.fields]).astype(np.float32))
        snaps['train_loss'].append(train_total)
        snaps['train_pde'].append(train_parts['pde'])
        snaps['train_bc'].append(train_parts['bc'])
        snaps['val_loss'].append(lw['pde'] * vp['pde'] + lw['bc'] * vp['bc'])
        for f in case.fields:
            snaps[f'rel_l2_{f}'].append(errs[f'rel_l2_{f}_all'])

    def evaluate(step, phase, train_parts, train_total):
        _, vp = physics_loss(case, val_pts, lw['pde'], lw['bc'])
        val = lw['pde'] * vp['pde'] + lw['bc'] * vp['bc']
        errs = case.errors(ref, case.eval_nodes(ref))
        row = {'step': step, 'phase': phase, 'time_s': round(time.time() - t0, 1),
               'train_loss': train_total, **{f'train_{k}': v for k, v in train_parts.items()},
               'val_loss': val, 'val_div_rms': vp['div_rms'], **errs}
        history.append(row)
        if math.isfinite(val) and val < best['val']:
            best.update(val=val, step=step)
            torch.save(case.net.state_dict(), os.path.join(ckpt_dir, 'best.pt'))
        e = ' '.join(f'{k.replace("rel_l2_", "")}={v:.3e}' for k, v in errs.items())
        print(f'step {step:6d} [{phase}] loss={train_total:.3e} pde={train_parts["pde"]:.3e} '
              f'bc={train_parts["bc"]:.3e} val={val:.3e} {e} t={row["time_s"]}s', flush=True)

    if args.eval_only:
        # re-evaluate an existing run's checkpoints (e.g. after adding a diagnostic)
        with open(os.path.join(res_dir, 'metrics.json')) as f:
            old = json.load(f)
        with open(os.path.join(res_dir, 'history.csv')) as f:
            history = list(csv.DictReader(f))
        train_time = old['train_time_s']
        best.update(val=old['best_val_loss'], step=old['best_val_step'])
        case.net.load_state_dict(torch.load(os.path.join(ckpt_dir, 'last.pt'), weights_only=True))
    else:
        # -- phase 1: Adam with cosine decay, collocation resampled periodically --
        opt = torch.optim.Adam(case.net.parameters(), lr=tr['lr'])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tr['adam_steps'], eta_min=tr['lr_final'])
        diverged = False
        for step in range(1, tr['adam_steps'] + 1):
            if sc['resample_every'] and step % sc['resample_every'] == 0:
                pts = case.sample(rng, sc['n_pde'], sc['n_bc'])
            opt.zero_grad()
            loss, parts = physics_loss(case, pts, lw['pde'], lw['bc'])
            if not math.isfinite(loss.item()):
                print(f'non-finite loss at Adam step {step}; stopping', flush=True)
                diverged = True
                break
            loss.backward()
            opt.step()
            sched.step()
            if step % tr['eval_every'] == 0 or step == 1:
                evaluate(step, 'adam', parts, loss.item())
            if args.snapshots and step in SNAP_ADAM:
                snapshot(step, 'adam', parts, loss.item())

        # -- phase 2: L-BFGS on a fixed point set ---------------------------------
        adam_end = step
        if tr['lbfgs_iters'] and not diverged:
            lbfgs = torch.optim.LBFGS(case.net.parameters(), lr=1.0, max_iter=tr['lbfgs_chunk'],
                                      history_size=50, line_search_fn='strong_wolfe',
                                      tolerance_grad=1e-12, tolerance_change=1e-14)
            state = {}

            def closure():
                lbfgs.zero_grad()
                loss, parts = physics_loss(case, pts, lw['pde'], lw['bc'])
                loss.backward()
                state.update(loss=loss.item(), parts=parts)
                return loss

            done = 0
            while done < tr['lbfgs_iters']:
                lbfgs.step(closure)
                done += tr['lbfgs_chunk']
                if not math.isfinite(state['loss']):
                    print(f'non-finite loss in L-BFGS at iter {done}; stopping', flush=True)
                    break
                if done % tr['eval_every'] == 0 or done >= tr['lbfgs_iters']:
                    evaluate(adam_end + done, 'lbfgs', state['parts'], state['loss'])
                if args.snapshots and done % 500 == 0:
                    snapshot(adam_end + done, 'lbfgs', state['parts'], state['loss'])

        train_time = time.time() - t0
        torch.save(case.net.state_dict(), os.path.join(ckpt_dir, 'last.pt'))

    # -- final evaluation: last step, then best-validation weights -----------
    pred_last = case.eval_nodes(ref)
    err_last = case.errors(ref, pred_last)
    diag_last, _ = case.diagnostics(ref)
    case.net.load_state_dict(torch.load(os.path.join(ckpt_dir, 'best.pt'), weights_only=True))
    pred = case.eval_nodes(ref)
    err = case.errors(ref, pred)
    diag, lines = case.diagnostics(ref)
    _, vp = physics_loss(case, val_pts, lw['pde'], lw['bc'])

    metrics = {
        'name': name, 'case': cfg['case'], 'seed': cfg['seed'], 'n_params': n_params,
        'device': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
        'train_time_s': round(train_time, 1), 'best_val_step': best['step'],
        'best_val_loss': best['val'],
        'last_step': int(float(history[-1]['step'])) if history else 0,
        'best': {**err, **diag, 'val_div_rms': vp['div_rms'], 'val_pde': vp['pde'], 'val_bc': vp['bc'],
                 'rel_mse': {f: err[k]**2 for f in case.fields
                             for k in err if k == f'rel_l2_{f}_all'}},
        'last': {**err_last, **diag_last},
        'config': cfg,
    }
    with open(os.path.join(res_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(res_dir, 'history.csv'), 'w', newline='') as f:
        keys = list(dict.fromkeys(k for row in history for k in row))
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(history)
    coords = {k: ref[k] for k in ref if not k.startswith('mask') and k not in case.fields}
    np.savez(os.path.join(res_dir, 'predictions.npz'),
             **{f'coord_{k}': v for k, v in coords.items()},
             **{f'ref_{f}': ref[f] for f in case.fields},
             **{f'pinn_{f}': pred[f] for f in case.fields},
             **{k: v for k, v in ref.items() if k.startswith('mask')},
             **lines)
    if args.snapshots and snaps['steps']:
        preds = np.stack(snaps['pred'])                      # (S, n_fields, N)
        np.savez(os.path.join(res_dir, 'snapshots.npz'),
                 steps=np.array(snaps['steps']), phase=np.array(snaps['phase']),
                 **{f'coord_{k}': v for k, v in coords.items()},
                 **{f'ref_{f}': ref[f] for f in case.fields},
                 **{f'pinn_{f}': preds[:, i] for i, f in enumerate(case.fields)},
                 train_loss=np.array(snaps['train_loss']), train_pde=np.array(snaps['train_pde']),
                 train_bc=np.array(snaps['train_bc']), val_loss=np.array(snaps['val_loss']),
                 **{f'rel_l2_{f}': np.array(snaps[f'rel_l2_{f}']) for f in case.fields})
        print(f'snapshots: {len(snaps["steps"])} saved to {res_dir}/snapshots.npz')
    print(json.dumps({k: metrics[k] for k in ('name', 'n_params', 'train_time_s', 'best_val_step')}))
    print(json.dumps(metrics['best'], indent=1))


if __name__ == '__main__':
    main()
