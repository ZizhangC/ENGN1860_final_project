# Physics-informed neural networks for laminar pipe-entrance and cylinder flows

ENGN1860 Advanced Fluid Mechanics, Brown University — final project by **Zizhang Chen** and
**Savanah Herrera** (December 2026).

Two classical laminar flows are simulated in COMSOL and then solved again with a
physics-informed neural network (PINN) trained **only on the Navier–Stokes equations and the
boundary conditions** — no simulation data in training. COMSOL is used to grade the result.

| Case | Flow | Re | PINN vs COMSOL (relative L2) |
|---|---|---|---|
| cylinder | steady flow past a cylinder (D = 0.2) in a slip-wall channel | 20 | u 0.13 %, v 0.43 %, p 0.28 %; Cd 3.61 vs 3.59 |
| pipe, 30 D | axisymmetric entrance flow | 200 | w 0.67 %, p 0.37 %; dp/dz −0.160 vs exact −0.16 |
| pipe, 150 D | the same, Reynolds sweep | 200 – 1600 | w 1.6 – 1.9 %, p 0.4 – 1.2 % after rescaling |

The pipe needed three things built into the network before it worked — a streamfunction
(mass conservation, wall condition and flow rate exact), a lower boundary-loss weight, and
physical scaling of pressure and momentum. The failures on the way (a 96 % mass leak and a flat
pressure) and their diagnosis are the core of the report.

- Findings in one page: [notes/FINDINGS.md](notes/FINDINGS.md)
- Full write-up, all rounds and tables: [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)
- Slides (12 min): [slides/ENGN1860_final_slides.pptx](slides/ENGN1860_final_slides.pptx)
- How a PINN gets its derivatives: [notes/autodiff_in_pinns.md](notes/autodiff_in_pinns.md)
- COMSOL data and its quality check: [data/engn1860_comsol/README.md](data/engn1860_comsol/README.md)

## Layout

```
configs/<run>.yaml          one config per training run (the file stem is the run name)
scripts/train_pinn.py       PINN trainer: both cases, primitive / streamfunction formulations
scripts/plot_pinn.py        figures for one run          scripts/compare_pipe.py   overlay several pipe runs
scripts/diag_u_error.py     where the radial-velocity error lives
scripts/run_pinn.sbatch     Slurm launcher (1 GPU)        scripts/make_slides.py    builds the deck (needs the template, not included)
architectures/mlp.py        the network (fully connected tanh MLP)
data/engn1860_comsol/       COMSOL exports (pipe 30 D at Re 200, cylinder Re 20, pipe 150 D at Re 200–1600) + checks
results/<run>/              metrics.json, history.csv, predictions.npz      plots/<run>/   figures
```

## Running

```bash
conda env create -f environment.yml && conda activate engn1860_pinn
mkdir -p logs
python scripts/train_pinn.py --config configs/pinn_cylinder.yaml          # ~9 min on one L40S
python scripts/plot_pinn.py --name pinn_cylinder
# or, on a Slurm cluster, from the repo root:
sbatch -J pinn_cylinder scripts/run_pinn.sbatch pinn_cylinder
```

Final pipe configuration: `configs/pinn_pipe_psi_hard_bc1_nocorner.yaml` (30 D) and
`configs/pinn_pipe150_scaled_Re*.yaml` (150 D sweep). Every run keeps the checkpoint with the
lowest physics loss on a separate validation point set; COMSOL is never used for selection.

## Data

The COMSOL simulations (COMSOL 6.4, steady laminar, axisymmetric pipe and 2-D cylinder) were
set up and run by Savanah Herrera; see the data README for the setup, the boundary conditions
and the validation against exact developed-flow results.
