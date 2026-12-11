"""Assemble the standalone GitHub repo for this project (re-runnable snapshot).

    python scripts/export_standalone_repo.py [/path/to/target]

Copies the project folder, the COMSOL data and architectures/mlp.py into a self-contained
repo (default target: /oscar/data/gk/zchen306/ENGN1860_final_project), rewriting the
paths that assume the fluid-ml-research layout. Leaves out: reference/ (1 GB zip and the two
template decks), checkpoints/, logs/, slides/preview and slides/assets, smoke runs, the
partner's message file, and the raw zip files. Does no git operations.
"""

import os
import re
import shutil
import sys

EXP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO = os.path.abspath(os.path.join(EXP, '..', '..'))
TARGET = sys.argv[1] if len(sys.argv) > 1 else '/oscar/data/gk/zchen306/ENGN1860_final_project'
DATA = os.path.join(REPO, 'data', 'engn1860_comsol')


def copy_tree(src, dst, skip=lambda rel: False):
    for root, dirs, files in os.walk(src):
        rel_root = os.path.relpath(root, src)
        dirs[:] = [d for d in dirs if not skip(os.path.normpath(os.path.join(rel_root, d)) + '/')]
        for f in files:
            rel = os.path.normpath(os.path.join(rel_root, f))
            if skip(rel):
                continue
            out = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            shutil.copy2(os.path.join(root, f), out)


def rewrite(path, subs):
    s = open(path).read()
    for a, b in subs:
        s = s.replace(a, b)
    open(path, 'w').write(s)


# ---------------------------------------------------------------------------
os.makedirs(TARGET, exist_ok=True)

def run_incomplete(rel):
    """results/<run>/ and plots/<run>/ of runs without a finished metrics/summary file."""
    parts = rel.split('/')
    if parts[0] in ('results', 'plots') and len(parts) > 1 and parts[1]:
        d = os.path.join(EXP, 'results', parts[1])
        return not (os.path.exists(os.path.join(d, 'metrics.json')) or os.path.exists(os.path.join(d, 'summary.json')))
    return False


skip_project = lambda rel: (
    run_incomplete(rel)
    or rel.startswith(('reference/', 'checkpoints/', 'logs/', 'tmp/', 'slides/preview/', 'slides/assets/'))
    or '__pycache__' in rel or '_smoke' in rel or rel.endswith(('.pyc', '.zip', '.docx'))
    or rel == 'README.md'                      # replaced by the standalone README below
)
copy_tree(EXP, TARGET, skip_project)

skip_data = lambda rel: rel.endswith('.zip') or rel == 'message_from_partner.txt' or '__pycache__' in rel
copy_tree(DATA, os.path.join(TARGET, 'data', 'engn1860_comsol'), skip_data)

os.makedirs(os.path.join(TARGET, 'architectures'), exist_ok=True)
shutil.copy2(os.path.join(REPO, 'architectures', 'mlp.py'), os.path.join(TARGET, 'architectures', 'mlp.py'))
open(os.path.join(TARGET, 'architectures', '__init__.py'), 'a').close()

# ---------------------------------------------------------------------------
# path fixes: in the standalone repo the project folder IS the repo root
for f in ('train_pinn.py', 'make_slides.py'):
    rewrite(os.path.join(TARGET, 'scripts', f),
            [("REPO = os.path.abspath(os.path.join(EXP_DIR, '..', '..'))", "REPO = EXP_DIR"),
             ("REPO = os.path.abspath(os.path.join(EXP, '..', '..'))", "REPO = EXP")])
rewrite(os.path.join(TARGET, 'scripts', 'run_pinn.sbatch'), [
    ('#SBATCH --output=/oscar/data/gk/zchen306/fluid-ml-research/experiments/20261209_engn1860_final_project/logs/slurm_%x_%j.out',
     '#SBATCH --output=logs/slurm_%x_%j.out'),
    ('cd /oscar/data/gk/zchen306/fluid-ml-research/experiments/20261209_engn1860_final_project',
     'cd "$SLURM_SUBMIT_DIR"            # submit from the repo root; logs/ must exist'),
])
for f in ('EXPERIMENT_REPORT.md', os.path.join('notes', 'autodiff_in_pinns.md')):
    rewrite(os.path.join(TARGET, f), [('../../data/engn1860_comsol', 'data/engn1860_comsol'),
                                      ('../../architectures/mlp.py', 'architectures/mlp.py'),
                                      ('../../baselines/', 'baselines/'),
                                      ('Folder rules: [README.md](README.md).', 'Repository overview: [README.md](README.md).')])
rewrite(os.path.join(TARGET, 'data', 'engn1860_comsol', 'README.md'),
        [('[`experiments/20261209_engn1860_final_project/`](../../experiments/20261209_engn1860_final_project/)',
          'the scripts in [`scripts/`](../../scripts/)'),
         ('The partner\'s own description is\n[`message_from_partner.txt`](message_from_partner.txt); their plots are in [`plots/`](plots/).',
          'Their plots are in [`plots/`](plots/).')])

# ---------------------------------------------------------------------------
open(os.path.join(TARGET, '.gitignore'), 'w').write("""__pycache__/
*.pyc
checkpoints/
logs/
tmp/
slides/preview/
slides/assets/
*.pt
*.pth
*.log
slurm-*.out
.ipynb_checkpoints/
.DS_Store
""")

open(os.path.join(TARGET, 'LICENSE'), 'w').write("""MIT License

Copyright (c) 2026 Zizhang Chen and Savanah Herrera

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
""")

open(os.path.join(TARGET, 'environment.yml'), 'w').write("""name: engn1860_pinn
channels:
  - pytorch
  - nvidia
  - conda-forge
dependencies:
  - python=3.11
  - pytorch=2.5
  - pytorch-cuda=12.1      # drop for a CPU-only install
  - numpy
  - scipy
  - matplotlib
  - pyyaml
  - pillow
  - lxml
  - pip
  - pip:
    - python-pptx          # only for scripts/make_slides.py and preview_slides.py
""")

open(os.path.join(TARGET, 'README.md'), 'w').write("""# Physics-informed neural networks for laminar pipe-entrance and cylinder flows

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
""")

print('exported to', TARGET)
for root, dirs, files in os.walk(TARGET):
    dirs[:] = [d for d in dirs if d != '.git']
    for f in files:
        p = os.path.join(root, f)
        if os.path.getsize(p) > 5e6:
            print('large file:', os.path.relpath(p, TARGET), round(os.path.getsize(p) / 1e6, 1), 'MB')
