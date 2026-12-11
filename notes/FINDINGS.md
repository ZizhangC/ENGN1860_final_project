# Findings so far (2026-12-10, after round 7)

PINNs trained on the Navier–Stokes equations and boundary conditions only, graded against
Savanah Herrera's COMSOL solutions. All errors are relative $L^2$ errors over the COMSOL mesh
nodes, in percent; one training run (seed 0) per case unless stated. Details, tables and
figures: [../EXPERIMENT_REPORT.md](../EXPERIMENT_REPORT.md).

## 1. The cylinder (Re = 20) is solved by a plain PINN

A 6 × 64 tanh network with fixed loss weights (PDE 1, boundary 10), 20,000 collocation points,
Adam + L-BFGS, 9 min on one GPU:

| u | v | p | $C_d$ (COMSOL 3.59) | $C_{d,p}$ (2.29) | $L_r/D$ (1.08) |
|---|---|---|---|---|---|
| 0.13 % | 0.43 % | 0.28 % | 3.61 | 2.29 | 1.10 |

Nothing special was needed: smooth 2-D flow, $O(1)$ pressure, compact domain.

## 2. The same recipe fails on the pipe, and the failure looks plausible

On the 30 D pipe at Re = 200 the loss decreased, the fields were smooth, and the answer was
wrong: the flow rate fell to **4 %** of its inlet value by the outlet; $w$ error 69 %, $p$ error
100 %. Continuity is only a penalty, so small violations at every point accumulate over 60
diameters, and a zero-flow/zero-pressure field satisfies the wall and outlet conditions exactly.

**Diagnostic that catches it:** the flow rate $Q(z)/Q_\text{in}$, which must be 1. Neither the loss
value nor a field plot shows the problem.

## 3. Mass conservation alone is not enough; wall and flow rate must be exact too

| Pipe formulation (Re = 200, 30 D) | $w$ | $p$ | $Q_\text{out}/Q_\text{in}$ |
|---|---|---|---|
| velocities and $p$ as outputs | 69 % | 100 % | 0.04 |
| streamfunction $\psi$, soft wall | 59 % | 99 % | 0.16 |
| $\psi$ with exact wall and flow rate | 1.8 % | 84 % | 1.00 |

With a streamfunction and a soft wall the fluid leaks through the wall instead of through
continuity. Writing $\psi$ as the Poiseuille streamfunction plus a correction that vanishes with
its slope at the wall fixes the velocity, but the pressure stays flat.

## 4. The flat pressure was a loss-weighting problem

The inlet condition ($w = 1$ up to the wall) and the exact no-slip wall contradict each other at
the corner. At boundary weight 10 those few points were ~90 % of the loss and the momentum
balance that sets $p$ was ignored. Weight 1 fixes it; dropping the corner points alone does not.

| $\lambda_\text{BC}$ | inlet corner | $w$ | $p$ | $dp/dz$ (exact −0.16) |
|---|---|---|---|---|
| 10 | kept | 1.8 % | 84 % | −0.004 |
| 10 | dropped | 2.0 % | 82 % | −0.005 |
| 1 | kept | 0.52 % | 0.36 % | −0.162 |
| 1 | dropped | 0.67 % | 0.37 % | −0.160 |

The two checks that need no reference solution — lowest validation residual and $dp/dz$ closest
to $-32/Re$ — pick the same runs as the COMSOL error does.

## 5. In the 150 D pipe the pressure fails again until it is rescaled

With the 30 D settings the velocity stays within 2–5 % at Re = 200–1600 (the flow rate is exact)
but $p$ is flat at every Re. Two scaling problems: the pressure drop $32L/Re$ is 24 at Re = 200,
far from an $O(1)$ network output, and a flat pressure leaves a momentum residual of only
$(32/Re)^2$ (4e-4 at Re = 1600). Outputting $p$ in units of $32L/Re$ and dividing the momentum
residuals by $32/Re$ fixes it:

| Re | $w$ | $p$ | $dp/dz$ PINN (exact) |
|---|---|---|---|
| 200 | 1.8 % | 0.60 % | −0.1605 (−0.160) |
| 400 | 1.6 % | 0.52 % | −0.0802 (−0.080) |
| 800 | 1.8 % | 1.2 % | −0.0398 (−0.040) |
| 1200 | 1.9 % | 0.82 % | −0.0269 (−0.0267) |
| 1600 | 1.6 % | 0.41 % | −0.0200 (−0.020) |

## 6. The remaining error is the radial velocity at the inlet corner

$u$ has 54–66 % relative error in the 150 D runs (13–20 % at 30 D), but $u$ is tiny: its RMS is
0.008 against 1.28 for $w$, and in absolute terms its error (0.005) is smaller than that of $w$
(0.023). 97.5 % of $u$'s energy and 99.9 % of its squared error sit in the first 2 D; beyond that
the absolute $u$ error is 2e-4. The worst node is next to the inlet–wall corner ($r = 0.44$,
$z = 0.1$): COMSOL −0.168, PINN −0.028. The corner is a genuine singularity (uniform inlet meets
no slip), the pipe analogue of the cavity's lid corners.

- **More collocation points there do not help** (round 6: a quarter of the points within ~1.5 D of
  the inlet; $u$ unchanged, $w$ and $p$ slightly worse).
- **A sharper wall factor does not help either** (round 7). The correction in $\psi$ carries the
  factor $(R-r)^2(R+r)^2$, about 3e-3 at the worst node, so we suspected it damps the correction
  over a layer thicker than the boundary layer (~0.02). Replacing it by a factor that decays over
  0.03 (same zeros at the wall) made every metric worse: 30 D $w$ 0.67 % → 1.8 %, $p$ 0.37 % →
  1.8 %; 150 D $w$ 1.8 % → 6.8 %, $p$ 0.6 % → 3.4 %, and the corner inflow went to zero. The sharp
  factor makes the ansatz stiff near the wall and harder to train.
- **Conclusion:** the corner error is a limitation of a smooth network at a singular corner with
  this training budget, not of the sampling or the wall factor. It is reported as such.

## 7. What the diagnostics taught us

Three quantities that need no reference solution caught every failure: the flow rate
$Q(z)/Q_\text{in}$, the developed pressure gradient $dp/dz = -32/Re$, and the validation PDE
residual. The relative $L^2$ error of a small field ($u$) exaggerates a local problem; absolute
error and a spatial split tell the real story.

## Open items

- Radial velocity at the inlet corner (see 6; two fixes tried, neither helped); entrance lengths
  scatter at Re ≥ 1200 (84 D vs 67 D at Re = 1200), probably for the same reason.
- One seed per case; no error bars yet.
- L-BFGS made no progress on any pipe run.
- Not started: reconstruction from sparse measurements, noise, self-adaptive weights, inferring an
  unknown Re from sparse data (the APMA-style tasks).

## Data

Savanah's COMSOL exports pass every check against theory (developed centerline 1.993 vs 2,
$dp/dz$ within 0.4 % of $-32/Re$, entrance length 11.4 D vs the Durst correlation, drag
3.59 with the right sign convention). Two caveats: the 150 D sweep came without a description, and
the cylinder inlet is only 1.5 D upstream, so $C_d$ is higher than the unconfined value (fine for a
PINN-vs-COMSOL comparison).
