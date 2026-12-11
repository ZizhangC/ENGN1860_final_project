# ENGN1860 Final Project — PINNs on COMSOL laminar flows

## Status

`running` — the cylinder works (round 1). The pipe at Re = 200, 30 D works after rounds 2–3 (streamfunction with exact wall + flow rate, $\lambda_\text{BC}=1$: $w$ 0.67 %, $p$ 0.37 %).
The 150 D Re sweep works after round 5 (pressure/momentum scaling): $w$ 1.6–1.9 %, $p$ 0.4–1.2 % at Re = 200–1600; the radial $u$ near the inlet corner is the open item (rounds 6–7: neither more collocation there nor a short-decay wall factor helps; treated as a known limitation).
Presentation deck: [slides/ENGN1860_final_slides.pptx](slides/ENGN1860_final_slides.pptx) (built by `scripts/make_slides.py`).
Repository overview: [README.md](README.md).

## Data

[`data/engn1860_comsol/`](data/engn1860_comsol/) (COMSOL 6.4, steady laminar; see its
README for setup and the quality check).

- **pipe**: axisymmetric pipe entrance flow, $Re=200$ ($D=U=\rho=1$, $\nu=1/Re$),
  $r\in[0,0.5]$, $z\in[0,30]$; 10,426 nodes with $(u, w, p)$.
- **cylinder**: steady flow past a cylinder in a slip-wall channel, $Re=20$
  ($U=1$, $D=0.2$, $\nu=0.01$), $x\in[-0.3,2.7]$, $y\in[-1.2,0.8]$; 9,938 nodes with $(u,v,p)$.

Round 1 uses **no simulation data in training**. The COMSOL nodes are the test set:
they are used only for the monitoring curves and the final errors.

## Architecture

Fully connected tanh MLP, [`architectures/mlp.py`](architectures/mlp.py),
6 hidden layers × 64, inputs scaled to $[-1,1]$, 3 outputs.

- **cylinder**: $(x,y)\mapsto(u,v,p)$.
- **pipe**: axis symmetry is built in. The net takes $(s=r^2, z)$ and returns
  $(g, w, p)$ with $u = r\,g$. So $u$ is odd in $r$, and $w$ and $p$ are even: $u=0$ and
  $\partial_r w = 0$ hold exactly on the axis, and every $1/r$ term cancels analytically
  (see below). No axis boundary loss is needed.

## Governing equations and loss

**Cylinder** (2-D steady incompressible Navier–Stokes, $\nu = UD/Re$):

$$R_x = u u_x + v u_y + p_x - \nu(u_{xx}+u_{yy}),\quad
R_y = u v_x + v v_y + p_y - \nu(v_{xx}+v_{yy}),\quad R_c = u_x + v_y .$$

**Pipe** (axisymmetric, no swirl, $\nu=1/Re$). In $(r,z)$:

$$u u_r + w u_z = -p_r + \nu\Big(u_{rr} + \frac{u_r}{r} - \frac{u}{r^2} + u_{zz}\Big),\qquad
u w_r + w w_z = -p_z + \nu\Big(w_{rr} + \frac{w_r}{r} + w_{zz}\Big),\qquad
u_r + \frac{u}{r} + w_z = 0 .$$

With $u = r\,g(s,z)$, $s=r^2$ and $\partial_r = 2r\,\partial_s$, the residuals are regular
at $r=0$ (the radial equation is divided by $r$):

$$R_r = g\,(g + 2 s g_s) + w g_z + 2 p_s - \nu\,(8 g_s + 4 s g_{ss} + g_{zz}),$$
$$R_z = 2 s\, g\, w_s + w w_z + p_z - \nu\,(4 w_s + 4 s w_{ss} + w_{zz}),\qquad
R_c = 2g + 2 s g_s + w_z .$$

**Loss** (no data term):

$$\mathcal{L} = \lambda_\text{PDE}\big(\overline{R_1^2}+\overline{R_2^2}+\overline{R_c^2}\big)
+ \lambda_\text{BC}\sum_{b}\mathcal{L}_b,\qquad \lambda_\text{PDE}=1,\ \lambda_\text{BC}=10,$$

where each boundary term $\mathcal{L}_b$ is the mean squared violation on that boundary:

- **pipe**: inlet $w=1, u=0$; wall $u=w=0$; outlet $p=0$.
- **cylinder**: inlet $u=1, v=0$; slip walls $v=0,\ \partial_y u=0$; cylinder $u=v=0$; outlet $p=0$.

## Hyperparameters

Configs: [configs/pinn_pipe.yaml](configs/pinn_pipe.yaml),
[configs/pinn_cylinder.yaml](configs/pinn_cylinder.yaml).

- **Collocation**: 20,000 PDE points, resampled every 1,000 Adam steps.
  - pipe: half of the $z$ samples are drawn $\propto e^{-z/3}$ (entrance region), and 30% of the $r$ samples sit near the wall.
  - cylinder: 30% of the points are in a ring around the cylinder.
- **Boundary points**: 1,000 per boundary.
- **Optimizer**: Adam for 30,000 steps (learning rate $10^{-3}\to10^{-5}$, cosine), then L-BFGS for 5,000 iterations (strong Wolfe) on the last point set.
- **Checkpoint selection**: lowest validation physics loss on a fixed, separately seeded set (10,000 PDE points + 1,000 per boundary).
- **Seed**: 0.

## Training Loss Curve

- cylinder: [plots/pinn_cylinder/training_curves.png](plots/pinn_cylinder/training_curves.png)
- pipe: [plots/pinn_pipe/training_curves.png](plots/pinn_pipe/training_curves.png)

Each figure shows the physics loss and the COMSOL error against step.

## Errors / Metrics

### Round 1 — forward PINN, PDE + BC only (seed 0, best-validation checkpoint, 2026-12-09)

Relative $L^2$ error vs the COMSOL nodes. Wall time is per run on one L40S, jobs 10381733 / 10381732.

| Case | n_params | $u$ | $v$ / $w$ | $p$ | div RMS | Wall |
|---|---|---|---|---|---|---|
| cylinder | 21,187 | **0.13 %** | 0.43 % | 0.28 % | 4.2e-3 | 9.1 min |
| pipe | 21,187 | 74 % | 70 % | 100 % | 5.2e-2 | 6.9 min |

**Cylinder: works.** The PINN matches COMSOL on all the physics diagnostics:

| | PINN | COMSOL |
|---|---|---|
| $C_d$ (pressure + viscous) | 3.615 | 3.588 (partner's value, sign corrected) |
| $C_{d,p}$ (pressure only) | 2.288 | 2.290 |
| $C_l$ | −0.0030 | −0.0026 (pressure only); the partner's +0.0038 has the same flipped sign as their $C_d$ |
| $L_r/D$ | 1.105 | 1.083 |

The best-validation step is the last step (35,000). The L-BFGS phase cut the loss 17× (9e-4 → 5.6e-5) and was still improving, so more L-BFGS iterations would likely help.

**Pipe: fails.** The PINN converged to a wrong solution that loses mass:

- The centerline $w$ rises to 1.15 near the inlet and then decays to 0.09 at the outlet (COMSOL: 1 → 1.99).
- $p\approx 0$ everywhere, so $dp/dz = -3\times10^{-5}$ (exact −0.16).

Each point violates continuity only slightly (div RMS 0.05), but over 30 D these small errors add up and the flow rate leaks away. With zero flow and zero pressure, the wall and outlet conditions hold exactly; only the inlet and continuity terms carry a small residual. The validation loss plateaued at about 2e-2, versus 6e-5 for the cylinder. L-BFGS stopped almost immediately (about 15 s), probably because its line search failed.

### Round 2 — pipe with a Stokes streamfunction (submitted 2026-12-09, pending)

Same settings as `pinn_pipe`; only `model.formulation` changes. In $s=r^2$, $\psi = s\,\phi$, so
$u=-\psi_z/r=-r\phi_z$ and $w=\psi_r/r=2(\phi+s\phi_s)$. Continuity then holds identically.

- `pinn_pipe_psi`: the network outputs $(\phi, p)$. The wall, inlet and outlet conditions stay soft.
- `pinn_pipe_psi_hard`: $\phi = 1 - \frac{s}{2R^2} + (R^2-s)^2\,\eta$, and the network outputs $(\eta, p)$.
  The first two terms are the Poiseuille streamfunction. This makes $\psi(R,z)=R^2/2$ (so
  the flow rate is exactly $Q=\pi R^2 U$ at every $z$) and $u=w=0$ on the wall. The inlet
  and outlet stay soft.
- `pinn_pipe` is re-evaluated (`--eval_only`) to add the flow-rate diagnostic $Q(z)/Q_\text{in}$.

Comparison: [plots/pipe_comparison/pipe_comparison.png](plots/pipe_comparison/pipe_comparison.png),
`results/pipe_comparison/summary.json`. Seed 0, best-validation checkpoint, 1 L40S each.

| Method | n_params | $u$ | $w$ | $p$ | $Q_\text{out}/Q_\text{in}$ | $dp/dz$ (exact −0.16) | Wall |
|---|---|---|---|---|---|---|---|
| primitive (`pinn_pipe`) | 21,187 | 74 % | 69 % | 100 % | 0.038 | −0.00003 | 6.9 min |
| streamfunction, soft wall (`pinn_pipe_psi`) | 21,122 | 79 % | 59 % | 99 % | 0.159 | −0.0001 | 18.1 min |
| streamfunction, exact wall + $Q$ (`pinn_pipe_psi_hard`) | 21,122 | 13 % | **1.8 %** | 84 % | 1.000 | −0.0044 | 20.5 min |

Errors are relative $L^2$ over the core region ($z\le 28.5$).

- **Exact continuity alone does not help.** With a soft wall, mass leaks out through the wall instead of
  through continuity ($Q$ drops to 16 %).
- **Exact wall + exact $Q$ fixes the velocity.** The entrance profile matches COMSOL to 1.8 % and $L_e$ is
  19.9 D vs 11.4 D. The pressure, however, goes flat after $z\approx10$. The developed momentum balance
  needs $p_z=-0.16$, but the PINN gives −0.0044.
- **Likely cause: the inlet–wall corner.** The soft inlet asks for $w=1$ right up to $r=R$, while the
  wall forces $w=0$ exactly. Those few inlet points cannot be satisfied, and at $\lambda_\text{BC}=10$
  they make up ~90 % of the final loss (0.075 of 0.081). The optimizer works on them instead of on the
  momentum residual.
- L-BFGS made no progress on any pipe run (its loss stayed constant from the first iteration).

### Round 3 — inlet-corner fix (Re = 200, 30 D; done 2026-12-10)

All three runs are `pinn_pipe_psi_hard` with one change each. Plot: [plots/pipe_corner_fix/pipe_corner_fix.png](plots/pipe_corner_fix/pipe_corner_fix.png).
Seed 0, best-validation checkpoint, 1 L40S each. Errors are relative $L^2$ over $z\le28.5$.

| Method | $\lambda_\text{BC}$ | inlet $r_\max$ | $u$ | $w$ | $p$ | val PDE | $dp/dz$ (exact −0.16) | $L_e$ (COMSOL 11.4) | Wall |
|---|---|---|---|---|---|---|---|---|---|
| streamfunction, exact wall + $Q$ | 10 | $R$ | 13 % | 1.8 % | 84 % | — | −0.0044 | 19.9 | 20.5 min |
| + corner dropped | 10 | $0.98R$ | 15 % | 2.0 % | 82 % | 8.0e-3 | −0.0046 | 8.4 | 20.9 min |
| + $\lambda_\text{BC}=1$ | 1 | $R$ | 13 % | **0.52 %** | **0.36 %** | 4.3e-4 | −0.1622 | 11.3 | 19.0 min |
| + both | 1 | $0.98R$ | 20 % | 0.67 % | 0.37 % | **2.5e-4** | **−0.1604** | 9.1 | 21.0 min |

- **The BC weight was the problem, not the corner points.** At $\lambda_\text{BC}=1$ the pressure is right
  (0.36 % error, $dp/dz$ within 1 % of $-32/Re$) and $w$ is within 0.5–0.7 % of COMSOL. Dropping the
  corner points alone changes nothing.
- **Selection.** Without COMSOL data (lowest validation PDE residual, $dp/dz$ closest to exact), the
  choice is `pinn_pipe_psi_hard_bc1_nocorner`. COMSOL errors for the two $\lambda_\text{BC}=1$ runs are
  nearly equal; `bc1` gets $L_e$ closer (11.3 vs 9.1).
- **$u$ error stays 13–20 %.** The radial velocity is small everywhere except in the first ~1 D next to
  the inlet corner, so its relative error is dominated by that singular region.

### Round 4 — Reynolds sweep, 150 D (done 2026-12-10): pressure fails again

`pinn_pipe150_Re*` use the `bc1_nocorner` settings with $z_\max=150$. Plot:
[plots/pipe150_Re_sweep/pipe150_Re_sweep.png](plots/pipe150_Re_sweep/pipe150_Re_sweep.png).
Errors are relative $L^2$ over $z\le142.5$.

| Re | $u$ | $w$ | $p$ | $dp/dz$ (exact) | $L_e$ PINN / COMSOL | Wall |
|---|---|---|---|---|---|---|
| 200 | 17 % | 2.3 % | 77 % | −0.012 (−0.16) | 6.7 / 11.4 | 21.3 min |
| 400 | 18 % | 2.9 % | 98 % | ≈0 (−0.08) | 25.1 / 22.6 | 18.8 min |
| 800 | 27 % | 4.4 % | 99 % | ≈0 (−0.04) | 122 / 44.8 | 19.1 min |
| 1200 | 41 % | 4.0 % | 99 % | ≈0 (−0.027) | 123 / 66.8 | 19.1 min |
| 1600 | 37 % | 5.2 % | 100 % | ≈0 (−0.02) | 128 / 86.6 | 19.6 min |

The exact flow rate keeps $w$ within 2–5 %, but the pressure is flat at every Re, even Re = 200, where
the same settings work on 30 D.

**Likely cause: scaling.**
- The developed pressure drop is $32L/Re$: 24 at Re = 200, 150 D, against 4.8 at 30 D. The network's
  $O(1)$ output has to grow to that range.
- The momentum residual a flat pressure leaves behind is only $(32/Re)^2$: 4e-4 at Re = 1600. That is
  below the other loss terms, so the optimizer barely notices it.

### Round 5 — Re sweep with pressure/momentum scaling (done 2026-12-10): pressure fixed at every Re

`pinn_pipe150_scaled_Re{200,…,1600}` are identical to round 4 plus `model.scale: true`:

- The network's pressure output is scaled: $p = (32L/Re)\,\hat p$.
- The momentum residuals $R_r, R_z$ are divided by $32/Re$.
- The outlet condition is applied to $\hat p$.

This puts the developed momentum balance at $O(1)$ for every Re. Comparison:
[plots/pipe150_scaled_Re_sweep/pipe150_scaled_Re_sweep.png](plots/pipe150_scaled_Re_sweep/pipe150_scaled_Re_sweep.png),
`results/pipe150_scaled_Re_sweep/summary.json`. Done 2026-12-10 (jobs 10412596–10412600, ~21 min each on one L40S).
Errors are relative $L^2$ over $z\le142.5$; the round-4 (unscaled) numbers are repeated for comparison.

| Re | $w$ unscaled → scaled | $p$ unscaled → scaled | $u$ scaled | $dp/dz$ scaled (exact) | $L_e$ scaled / COMSOL |
|---|---|---|---|---|---|
| 200 | 2.3 %  →  **1.8 %** | 77 %  →  **0.60 %** | 66 % | −0.1605 (−0.16) | 13.0 / 11.4 |
| 400 | 2.9 %  →  **1.6 %** | 98 %  →  **0.52 %** | 57 % | −0.0802 (−0.08) | 26.9 / 22.6 |
| 800 | 4.4 %  →  **1.8 %** | 99 %  →  **1.2 %** | 58 % | −0.0398 (−0.04) | 43.0 / 44.8 |
| 1200 | 4.0 %  →  **1.9 %** | 99 %  →  **0.82 %** | 57 % | −0.0269 (−0.0267) | 83.7 / 66.8 |
| 1600 | 5.2 %  →  **1.6 %** | 100 %  →  **0.41 %** | 54 % | −0.0200 (−0.02) | 92.2 / 86.6 |

- **The scaling fixes the pressure at every Re**: 0.4–1.2 % error, and $dp/dz$ within 1 % of $-32/Re$.
  The axial velocity improves to 1.6–1.9 %.
- **The radial velocity got worse** (54–66 % vs 17–41 % unscaled). $u$ is tiny except in the first
  diameter at the inlet corner, and on the 150 D domain with the same 20,000 collocation points that
  region is sampled 5× more sparsely than at 30 D; rescaling the momentum residual also lowers the
  relative weight of the inlet region. Worth a dedicated look (more inlet collocation, or a $z/Re$
  input scaling) before the sparse-data tasks.
- Entrance lengths have the right trend with Re but scatter at high Re, where the profile develops
  over most of the pipe and the 99 % criterion is sensitive to small errors.

### Round 6 — Re sweep with extra collocation at the inlet corner (done 2026-12-10): no gain

Diagnosis of the round-5 radial-velocity error (`scripts/diag_u_error.py`,
`results/pipe_u_diagnosis/summary.json`, Re = 200): $u$ is tiny (RMS 0.0078 vs 1.28 for $w$),
97.5 % of its energy and 99.9 % of its squared error sit in $z<2$ D, and the worst node is at
the inlet corner ($r=0.44$, $z=0.1$: COMSOL −0.168, PINN −0.028). In absolute terms the $u$
error (RMS 0.005) is smaller than the $w$ error (0.023). Downstream of 2 D the $u$ error is 2e-4.

`pinn_pipe150_corner_Re{200,…,1600}` = round 5 + `sampling.corner_frac: 0.25`,
`corner_scale: 0.5`: a quarter of the collocation (and wall) points are drawn with
$z \sim e^{-z/0.5}$, on top of the existing inlet bias; $n_\text{PDE}$ stays 20,000.
Comparison: [plots/pipe150_corner_Re_sweep/pipe150_corner_Re_sweep.png](plots/pipe150_corner_Re_sweep/pipe150_corner_Re_sweep.png);
jobs 10414873–10414877, ~22 min each on one L40S. Relative $L^2$ error over $z\le142.5$, round 5 → round 6:

| Re | $u$ | $w$ | $p$ | $L_e$ round 6 / COMSOL |
|---|---|---|---|---|
| 200 | 66 % → 67 % | 1.8 % → 2.0 % | 0.60 % → 0.74 % | 11.8 / 11.4 |
| 400 | 57 % → 61 % | 1.6 % → 1.8 % | 0.52 % → 0.39 % | 28.2 / 22.6 |
| 800 | 58 % → 66 % | 1.8 % → 2.4 % | 1.17 % → 0.47 % | 56.7 / 44.8 |
| 1200 | 57 % → 67 % | 1.9 % → 2.6 % | 0.82 % → 1.55 % | 73.2 / 66.8 |
| 1600 | 54 % → 64 % | 1.6 % → 2.6 % | 0.41 % → 0.89 % | 86.2 / 86.6 |

- **Sampling density is not the bottleneck.** With 5,000 extra points in the first ~1.5 D the $u$
  error is unchanged or slightly worse, $w$ is slightly worse, $p$ moves both ways (single seed).
  The worst node is the same one ($r=0.44$, $z=0.1$): COMSOL $u=-0.168$, PINN $-0.028$ (round 5)
  vs $-0.019$ (round 6).
- **Likely cause: the hard-wall form itself.** The correction term in
  $\psi = \psi_\text{Pois} + r^2(R^2-r^2)^2\,\eta$ carries the factor $(R-r)^2(R+r)^2$, which is
  $\approx 3\times10^{-3}$ at the worst node ($R-r=0.06$). Near the inlet the boundary layer is
  thinner than that ($\delta\sim\sqrt{\nu z}\approx 0.02$ at $z=0.1$), so the physical $u$ there is
  large while the ansatz suppresses the correction over a layer several $\delta$ thick; $\eta$ would
  have to reach $O(50)$ to compensate. The constraint that fixes the flow rate therefore
  over-damps the entrance-region radial velocity. A wall factor that decays over a shorter
  distance (e.g. $(1-e^{-(R^2-s)/\ell^2})^2$ with small $\ell$, or a stretched wall coordinate as
  an extra input) would keep the exactness and free the near-wall correction — not run.
- **Decision:** round 5 (`pinn_pipe150_scaled_Re*`) stays the reported sweep; round 6 is kept as
  a negative result.

### Round 7 — short-decay wall factor (done 2026-12-10): worse on every metric

Test of the round-6 hypothesis. `model.wall_decay: 0.03` replaces the wall factor
$(R^2-s)^2$ in the `psi_hard` ansatz by $\bigl(1-e^{-(R^2-s)/(2R\,\delta)}\bigr)^2$ with
$\delta = 0.03$: the same two zeros at the wall (so $u=w=0$ and the flow rate stay exact), but
$O(1)$ one $\delta$ away from it instead of $\sim10^{-3}$.

- `pinn_pipe_psi_sharp`: 30 D, Re = 200, otherwise `pinn_pipe_psi_hard_bc1_nocorner`.
- `pinn_pipe150_sharp_Re200`: 150 D, Re = 200, otherwise `pinn_pipe150_scaled_Re200`.

Comparisons: [plots/pipe_wall_factor/pipe_wall_factor.png](plots/pipe_wall_factor/pipe_wall_factor.png),
[plots/pipe150_wall_factor/pipe150_wall_factor.png](plots/pipe150_wall_factor/pipe150_wall_factor.png);
u diagnosis in `results/pipe_u_diagnosis/summary.json`. Jobs 10422217–10422218, 20–22 min on one L40S.

| Run | wall factor | $u$ | $w$ | $p$ | $dp/dz$ (exact −0.16) | $L_e$ (COMSOL 11.4) |
|---|---|---|---|---|---|---|
| 30 D, `pinn_pipe_psi_hard_bc1_nocorner` | $(R^2-s)^2$ | 20 % | **0.67 %** | **0.37 %** | −0.1604 | 9.1 |
| 30 D, `pinn_pipe_psi_sharp` | $\delta = 0.03$ | 37 % | 1.78 % | 1.82 % | −0.1556 | 11.0 |
| 150 D, `pinn_pipe150_scaled_Re200` | $(R^2-s)^2$ | 66 % | **1.77 %** | **0.60 %** | −0.1605 | 13.0 |
| 150 D, `pinn_pipe150_sharp_Re200` | $\delta = 0.03$ | 99 % | 6.81 % | 3.38 % | −0.1532 | 102 |

- **The hypothesis is not supported.** Freeing the near-wall correction did not recover the corner
  inflow: at the worst node the PINN went from −0.084 to −0.032 (30 D) and from −0.028 to 0.000
  (150 D) against COMSOL −0.224 / −0.168. Everything else degraded too, most at 150 D, where the
  entrance length came out at 102 D.
- Likely reason: the sharp factor makes the ansatz stiff in a layer of width $\delta$ (large
  $s$-derivatives of $F$ enter $w = 2(\phi + s\phi_s)$ and the viscous terms), which is harder to
  train with the same optimiser budget; the smooth polynomial factor is the better-conditioned
  choice even though it damps the corner.
- **Conclusion for the corner error:** neither sampling density (round 6) nor the wall factor
  (round 7) is the lever. What remains is the singularity itself — a smooth tanh network cannot
  represent the corner inflow with this budget — together with the optimiser (L-BFGS stalls on the
  pipe). Treated as a known limitation; rounds 3 and 5 stay the reported pipe results.

Findings to date: [notes/FINDINGS.md](notes/FINDINGS.md).

### Cylinder point-budget ladder (done 2026-12-11)

`pinn_cylinder_n{200,2000,6000}`: identical to `pinn_cylinder` except the point counts (PDE and
boundary points scaled together, ratio 20:1; same ring fraction, same resampling every 1,000 steps,
same 10,000-point validation set). Comparison: [plots/cylinder_ladder/cylinder_ladder.png](plots/cylinder_ladder/cylinder_ladder.png),
`results/cylinder_ladder/summary.json`. One run each; the 200 and 6,000 runs were on an RTX A6000
(gpu-debug), the others on an L40S.

| PDE points | per boundary | $u$ | $v$ | $p$ | $C_d$ (COMSOL 3.59) | $L_r/D$ (1.08) | best-val step | wall |
|---|---|---|---|---|---|---|---|---|
| 20,000 | 1,000 | 0.13 % | 0.43 % | 0.28 % | 3.61 | 1.10 | 35,000 | 9 min |
| 6,000 | 300 | **0.14 %** | **0.36 %** | **0.26 %** | 3.62 | 1.11 | 35,000 | 18 min (A6000) |
| 2,000 | 100 | 38 % | 80 % | 105 % | 0.07 | 0.88 | 500 | 9 min |
| 200 | 10 | 50 % | 88 % | 106 % | 0.04 | — | 8,500 | 17 min (A6000) |

- **A sharp cliff between 2,000 and 6,000 points.** 6,000 is as good as 20,000; 2,000 collapses to a
  near-zero flow ($C_d$ 0.07, flat pressure).
- **The failure is collocation overfitting, and the held-out validation set catches it.** The
  2,000-point run's best validation loss is at step 500 and never improves afterwards; the
  200-point run reaches a training PDE residual of 2e-6 (below the baseline's) while its validation
  loss is 16.6. A training loss near zero says nothing on its own.
- With resampling every 1,000 steps the small-budget runs still see many distinct points over
  training (6,000 for the 200-point run), so the limit is points per step, i.e. how well one
  draw constrains the network between redraws.

## Qualitative predictions

- cylinder: [fields_full](plots/pinn_cylinder/fields_full.png), [fields_zoom](plots/pinn_cylinder/fields_zoom.png), [diagnostics](plots/pinn_cylinder/diagnostics.png)
- pipe: [fields_full](plots/pinn_pipe/fields_full.png), [fields_zoom](plots/pinn_pipe/fields_zoom.png), [diagnostics](plots/pinn_pipe/diagnostics.png)

## Reproducibility

`sbatch -J <run> scripts/run_pinn.sbatch <run>` (L40S condo, 1 GPU), seed 0.

## Notes

- Course final project for ENGN1860; the template is the user's APMA 2070 cavity-PINN
  project (`reference/`).
