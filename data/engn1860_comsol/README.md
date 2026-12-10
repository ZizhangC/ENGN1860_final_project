# Dataset: ENGN1860 COMSOL laminar flows (pipe entrance, cylinder in a channel)

## Origin

Steady laminar incompressible Navier–Stokes solutions computed in **COMSOL 6.4**
(Stationary study) by the ENGN1860 project partner, received 2026-12-09 as
`repinnsimulations.zip` (kept here as received). Their plots are in [`plots/`](plots/).
Used by the scripts in [`scripts/`](../../scripts/).

## Files

| File | Columns | Rows |
|---|---|---|
| `pipe_entrance_Re200.txt` | $r$, $z$, $u$ (radial), $w$ (axial), $p$ | 10,426 mesh vertices |
| `Data_cylinder_Re20.txt` | $x$, $y$, $u$, $v$, $p$ | 9,938 mesh vertices |

Plain text, 9 header lines starting with `%`; load with
`np.loadtxt(path, comments='%')`. Only mesh **vertices** are exported (the P2
mid-side velocity nodes are not), and the node set is unstructured, so use
interpolation, not reshaping, to get a grid. Velocity gradients and vorticity are
not exported.

## Case 1 — pipe entrance flow (2-D axisymmetric)

- Dimensionless: $D=U=\rho=1$, $\mu=0.005$, so $Re=200$ and $\nu=1/Re$.
- Domain $r\in[0,0.5]$, $z\in[0,30]$ (30 D); flow in $+z$.
- BCs: inlet $z=0$: $w=1$, $u=0$ (uniform); wall $r=0.5$: no slip; outlet $z=30$: $p=0$;
  axis $r=0$: symmetry.
- Mesh: mapped quads, 400 × 25 elements (refined towards the inlet and the wall), P2+P1.

## Case 2 — cylinder in a channel (2-D)

- $U=1$, $D=0.2$, $\rho=1$, $\mu=0.01$, so $Re=20$ (steady, below shedding onset ≈ 47).
- Domain $x\in[-0.3,2.7]$, $y\in[-1.2,0.8]$; cylinder of radius 0.1 at the origin
  (off the channel centreline).
- BCs: inlet $x=-0.3$: $u=1$, $v=0$; top and bottom walls: slip; cylinder: no slip;
  outlet $x=2.7$: $p=0$.
- Mesh: free triangles, refined to 0.005 at the cylinder.

## Quality check (2026-12-09)

Computed from the files, not taken from the partner's notes:

| Quantity | Value | Note |
|---|---|---|
| Pipe developed centreline $w$ | 1.9926 (z ≈ 25) | exact 2; 0.37 % low |
| Pipe $dp/dz$, $z\in[20,25]$ | −0.1595 | exact $-32/Re=-0.16$; same 0.37 % deficit → the flow rate is 0.37 % below nominal (probably the inlet–wall corner node, where $w=0.5$) |
| Pipe entrance length (99 % of developed $w_c$) | ≈ 11.3 D | correlations give 0.057–0.06 Re ≈ 11.3–12 D (the partner's "14.4 D" is too large) |
| Pipe outlet region $z>28.5$ | radial $u$ up to 0.05, $w_c$ dips | outlet-condition artifact; drop from metrics |
| Pipe inlet–wall corner $(0.5, 0)$ | radial $u$ up to 0.23 nearby | geometric singularity (uniform inlet meets no slip), like the cavity lid corners |
| Cylinder BCs | exact to ~1e-6 | inlet, slip walls, no slip on all 128 surface nodes, outlet $p\approx 0$ |
| Cylinder pressure drag (surface $p$ integral) | $C_{d,p}\approx +2.29$ | the partner's $C_d=-3.59$ has the wrong sign; $+3.59$ total is consistent with $C_{d,p}$ |
| Cylinder recirculation length | $L_r/D\approx 1.08$ | unconfined literature ≈ 0.93 at Re = 20 |
| Cylinder inlet | only 1.5 D upstream | centreline $u$ is already 0.95 just 0.05 downstream of the inlet; $C_d$ and $L_r$ are inflated vs unconfined values (fine for PINN-vs-COMSOL comparisons, not for literature comparisons) |

## Case 3 — pipe Reynolds sweep, 150 D (received 2026-12-10)

`higherreentranceflowcase.zip` (kept as received) → [`pipe_Re_sweep_150D/`](pipe_Re_sweep_150D/):
`pipe_entrance_150D_Re{200,400,800,1200,1600}.txt`, same columns as Case 1 (headers carry
`@ Re=…`). COMSOL model `pipe_entrance_Re_sweep.mph`. The partner sent no notes; the setup is
presumably Case 1 with $z\in[0,150]$ and $\nu = 1/Re$ (to be confirmed).

- Same 10,426-node mesh for every Re (coordinates identical), so the files stack directly
  into a parametric dataset. Axial spacing 0.096–0.96, i.e. 3.2× coarser than Case 1.
- Check script: [`check_pipe_data.py`](check_pipe_data.py) (run as a batch job), output
  [`quality_check_pipe.json`](quality_check_pipe.json) and
  [`plots/pipe_Re_sweep_centerline.png`](plots/pipe_Re_sweep_centerline.png).

| Re | $dp/dz$ (exact $-32/Re$) | dev. $w_c$ | $L_e$ (99 %) | Durst 2005 | outlet max $\lvert u\rvert$ |
|---|---|---|---|---|---|
| 200 | −0.1594 (−0.4 %) | 1.993 | 11.4 D | 11.4 D | 0.011 |
| 400 | −0.0797 (−0.4 %) | 1.993 | 22.6 D | 22.7 D | 0.006 |
| 800 | −0.0399 (−0.4 %) | 1.993 | 44.8 D | 45.4 D | 0.003 |
| 1200 | −0.0266 (−0.2 %) | 1.992 | 66.8 D | 68.1 D | 0.002 |
| 1600 | −0.0201 (+0.4 %) | 1.990 | 86.6 D | 90.7 D | 0.002 |

- **Agrees with theory at every Re.** Plotted against $z/(Re\,D)$, the centreline curves collapse onto one
  entrance-flow curve. The wall no-slip condition holds exactly. The same ~0.4 % flow-rate
  deficit as Case 1 is present (the inlet–wall corner).
- **Mesh is fine despite being coarser.** At Re = 200 the 150 D run matches the original 30 D run to ≤ 4e-4 in the
  centreline $w$ and ≤ 0.1 % in $dp/dz$ near the inlet.
- **Outlet artifact is 5× smaller** than in Case 1 (radial $u$ ≤ 0.011 vs 0.051).
- **Re = 1600 is only just long enough.** $L_e\approx 87$–91 D, so the flow is fully developed only over the last
  ~40 % of the pipe. That explains the slightly larger $L_e$ and $dp/dz$ deviations, which
  come from measuring "developed" values in a still-developing region.

Partner's plots: `Lift_cylinder_Re20.png` shows only the geometry (no lift), and
`Velocity_field_2D_pipe_entrance_Re200.png` is unreadable at the 60:1 aspect ratio.
