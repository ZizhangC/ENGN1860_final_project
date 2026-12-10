"""Build the ENGN1860 final-presentation deck on the APMA 2070 template (run as a batch job).

    python scripts/make_slides.py

Template: reference/APMA2070_Final_Zizhang_Chen.pptx (slide 1 kept and re-titled; the title and
slide-number shapes of its content slides are copied onto every new slide). Figures come from
plots/ and data/engn1860_comsol/plots/; equations are rendered with matplotlib mathtext into
slides/assets/. Output: slides/ENGN1860_final_slides.pptx. Preview: scripts/preview_slides.py.

Layout: a flowing grid. Every block is placed with `Col.put(...)`, which returns the y below the
block, so tables that grow when their cells wrap never collide with what follows.
"""

import copy
import json
import os
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import MSO_ANCHOR  # noqa: E402
from pptx.util import Inches, Pt, Emu  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from lxml import etree  # noqa: E402

EXP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO = EXP
TEMPLATE = os.path.join(EXP, 'reference', 'APMA2070_Final_Zizhang_Chen.pptx')
OUT_DIR = os.path.join(EXP, 'slides')
ASSETS = os.path.join(OUT_DIR, 'assets')
PLOTS = os.path.join(EXP, 'plots')
DATA_PLOTS = os.path.join(REPO, 'data', 'engn1860_comsol', 'plots')
os.makedirs(ASSETS, exist_ok=True)

NAVY = RGBColor(0x1F, 0x49, 0x7D)
GREY = RGBColor(0x59, 0x59, 0x59)
BLACK = RGBColor(0, 0, 0)
W, H = 13.333, 7.5
LM, RM = 0.5, 12.83            # left margin, right edge of content
TOP, BOTTOM = 1.25, 6.9        # content band (below title + takeaway, above logo)
GUT = 0.4                      # column gutter
BODY, TABLE, CAP, HEAD = 13, 11, 10, 16   # font sizes (pt)
CHAR_W, LINE_H = 0.56, 1.2     # text-height estimate: em per character, line height in em


# ---------------------------------------------------------------------------
# Equations
# ---------------------------------------------------------------------------

def render_eq(name, tex, fontsize=22):
    plt.rcParams['mathtext.fontset'] = 'stix'
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, tex, fontsize=fontsize)
    path = os.path.join(ASSETS, f'eq_{name}.png')
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.04, transparent=True)
    plt.close(fig)
    return path


EQ = {
    'ns': render_eq('ns', r'$(\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \frac{1}{Re}\,\nabla^2\mathbf{u},'
                          r'\qquad \nabla\cdot\mathbf{u} = 0$'),
    'loss': render_eq('loss', r'$\mathcal{L}(\theta) = \overline{R_1^2} + \overline{R_2^2} + \overline{R_c^2}'
                              r'\;+\;\lambda_{BC}\sum_{b}\,\overline{(\mathrm{BC\ violation})_b^2}$'),
    'psi': render_eq('psi', r'$u = -\frac{1}{r}\frac{\partial\psi}{\partial z},\qquad '
                            r'w = \frac{1}{r}\frac{\partial\psi}{\partial r},\qquad Q = 2\pi\,\psi(R,z)$'),
    'psi2': render_eq('psi2', r'$\psi = \left(r^2 - \frac{r^4}{2R^2}\right)_{\mathrm{Poiseuille}}'
                              r' + \;r^2\,(R^2-r^2)^2\,\eta_\theta(r^2, z)$'),
    'scale': render_eq('scale', r'$p = \frac{32\,L}{Re}\,\hat p_\theta,\qquad '
                                r'R_z \leftarrow \frac{Re}{32}\,R_z$', fontsize=20),
}


# ---------------------------------------------------------------------------
# Template handling
# ---------------------------------------------------------------------------

prs = Presentation(TEMPLATE)
tpl6 = prs.slides[5]
TITLE_XML = SLDNUM_XML = None
LOGO = None
for sh in tpl6.shapes:
    if sh.name == 'Title 3':
        TITLE_XML = copy.deepcopy(sh._element)
    elif sh.name.startswith('Slide Number'):
        SLDNUM_XML = copy.deepcopy(sh._element)
    elif sh.shape_type == 13 and sh.name == '图片 2':
        LOGO = (sh.left, sh.top, sh.width, sh.height)
        with open(os.path.join(ASSETS, 'logo.png'), 'wb') as f:
            f.write(sh.image.blob)
assert TITLE_XML is not None and SLDNUM_XML is not None and LOGO is not None

sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst)[1:]:
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)

s1 = prs.slides[0]
for sh in s1.shapes:
    if sh.name == 'Title 1':
        p = sh.text_frame.paragraphs[0]
        p.runs[0].text = 'Physics-Informed Neural Networks for Laminar Pipe-Entrance and Cylinder Flows'
        p.runs[-1].text = 'ENGN1860 Final Presentation'
    elif sh.name == 'Subtitle 2':
        tf = sh.text_frame
        lines = [('Zizhang Chen  &  Savanah Herrera', 18), ('ENGN1860 Advanced Fluid Mechanics', 14),
                 ('School of Engineering, Brown University', 14), ('December 2026', 14)]
        paras = tf.paragraphs
        for i, (txt, sz) in enumerate(lines):
            para = paras[i] if i < len(paras) else tf.add_paragraph()
            if para.runs:
                para.runs[0].text = txt
                for r in para.runs[1:]:
                    r.text = ''
            else:
                para.add_run().text = txt
            for r in para.runs:
                r.font.size = Pt(sz)
                r.font.name = 'Arial'
        for para in paras[len(lines):]:
            for r in para.runs:
                r.text = ''


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def set_text(sp_el, text):
    ts = sp_el.findall('.//' + qn('a:t'))
    ts[0].text = text
    for t in ts[1:]:
        t.text = ''


def n_lines(text, width_in, size_pt):
    cpl = max(4, int(width_in / (CHAR_W * size_pt / 72)))
    return sum(len(textwrap.wrap(p, cpl) or ['']) for p in text.split('\n'))


def text_h(paras, width_in, size_pt, space_after=0, indent=0.0):
    """Estimated height (in) of paragraphs in a box of width width_in."""
    h = 0.1
    for t in paras:
        h += n_lines(t, width_in - indent - 0.1, size_pt) * LINE_H * size_pt / 72 + space_after / 72
    return h


def _bullet(para, level=0):
    pPr = para._p.get_or_add_pPr()
    pPr.set('marL', str(Emu(Inches(0.22 + 0.25 * level))))
    pPr.set('indent', str(-Emu(Inches(0.2))))
    bu = etree.SubElement(pPr, qn('a:buChar'))
    bu.set('char', '•')


def new_slide(title, takeaway, notes, presenter):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    t = copy.deepcopy(TITLE_XML)
    set_text(t, title)
    t.find('.//' + qn('a:ext')).set('cx', str(Inches(11.5)))
    slide.shapes._spTree.append(t)
    slide.shapes._spTree.append(copy.deepcopy(SLDNUM_XML))
    slide.shapes.add_picture(os.path.join(ASSETS, 'logo.png'), *LOGO)
    if takeaway:
        tb = slide.shapes.add_textbox(Inches(LM), Inches(0.58), Inches(RM - LM), Inches(0.6))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP
        r = tf.paragraphs[0].add_run()
        r.text = takeaway
        r.font.size = Pt(14)
        r.font.italic = True
        r.font.color.rgb = NAVY
    slide.notes_slide.notes_text_frame.text = f'[{presenter}] ' + notes
    return slide


class Col:
    """A column of the content grid; put() places a block and advances y."""

    def __init__(self, slide, x, w, y=TOP):
        self.slide, self.x, self.w, self.y = slide, x, w, y

    def gap(self, dy):
        self.y += dy
        return self

    def heading(self, s, size=HEAD):
        tb = self.slide.shapes.add_textbox(Inches(self.x), Inches(self.y), Inches(self.w), Inches(0.38))
        tb.text_frame.margin_left = tb.text_frame.margin_top = 0
        r = tb.text_frame.paragraphs[0].add_run()
        r.text = s
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = NAVY
        self.y += 0.42
        return self

    def bullets(self, items, size=BODY, space=5, color=BLACK):
        """items: str or [(text, bold), ...] runs."""
        paras = [''.join(t for t, _ in it) if isinstance(it, list) else it for it in items]
        h = text_h(paras, self.w, size, space, indent=0.22)
        tb = self.slide.shapes.add_textbox(Inches(self.x), Inches(self.y), Inches(self.w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.05)
        for i, it in enumerate(items):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            runs = it if isinstance(it, list) else [(it, False)]
            for txt, bold in runs:
                r = para.add_run()
                r.text = txt
                r.font.size = Pt(size)
                r.font.bold = bold
                r.font.color.rgb = color
            para.space_after = Pt(space)
            _bullet(para)
        self.y += h + 0.08
        return self

    def text(self, s, size=CAP, color=GREY, italic=False, bold=False):
        h = text_h([s], self.w, size)
        tb = self.slide.shapes.add_textbox(Inches(self.x), Inches(self.y), Inches(self.w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.05)
        r = tf.paragraphs[0].add_run()
        r.text = s
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.italic = italic
        r.font.bold = bold
        self.y += h + 0.06
        return self

    def caption(self, s):
        return self.text(s, CAP, GREY, italic=True)

    def picture(self, path, maxh=None, w=None, center=True):
        iw, ih = Image.open(path).size
        w = w or self.w
        scale = w / iw
        if maxh and ih * scale > maxh:
            scale = maxh / ih
        pw, ph = iw * scale, ih * scale
        x = self.x + (self.w - pw) / 2 if center else self.x
        self.slide.shapes.add_picture(path, Inches(x), Inches(self.y), Inches(pw), Inches(ph))
        self.y += ph + 0.06
        return self

    def table(self, rows, col_w, size=TABLE, header=True, row_h=0.3):
        nr, nc = len(rows), len(rows[0])
        # estimated final height: rows grow when a cell wraps
        est = 0
        for i, row in enumerate(rows):
            lines = max(n_lines(str(c[0] if isinstance(c, tuple) else c), cw - 0.14, size)
                        for c, cw in zip(row, col_w))
            est += max(row_h, lines * LINE_H * size / 72 + 0.09)
        shp = self.slide.shapes.add_table(nr, nc, Inches(self.x), Inches(self.y),
                                          Inches(sum(col_w)), Inches(row_h * nr))
        tbl = shp.table
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Inches(cw)
        for i, row in enumerate(rows):
            tbl.rows[i].height = Inches(row_h)
            for j, val in enumerate(row):
                cell = tbl.cell(i, j)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                bold = False
                if isinstance(val, tuple):
                    val, bold = val
                r = cell.text_frame.paragraphs[0].add_run()
                r.text = str(val)
                r.font.size = Pt(size)
                r.font.bold = bold or (header and i == 0)
        self.y += est + 0.1
        return self


P = lambda *a: os.path.join(PLOTS, *a)
D = lambda *a: os.path.join(DATA_PLOTS, *a)
LW = 7.4                      # default wide left column
RX, RW = LM + LW + GUT, RM - (LM + LW + GUT)   # right column (8.3 .. 12.83)

# ---------------------------------------------------------------------------
# Slide 2 — problem and goal
# ---------------------------------------------------------------------------

s = new_slide('Problem and Goal',
              'Can a neural network solve two classical laminar flows from the governing equations alone — '
              'and how close does it get to COMSOL?',
              'Two flows from this course: the entrance flow into a circular pipe and the steady flow past a '
              'cylinder in a channel. Savanah computed both in COMSOL. We then ask whether a physics-informed '
              'neural network can reproduce them using only the Navier-Stokes equations and the boundary '
              'conditions, with no simulation data in training. COMSOL is the ground truth we grade against.',
              'Savanah')
L = Col(s, LM, LW)
L.heading('Two laminar flows')
L.table([
    ['', 'Pipe entrance flow', 'Cylinder in a channel'],
    ['Geometry', 'Axisymmetric pipe, D = 1, 30 D or 150 D long', 'Cylinder D = 0.2 in a 3 × 2 channel'],
    ['Reynolds number', '200 (sweep 200 – 1600)', '20 (steady; shedding at Re ≈ 47)'],
    ['Inlet', 'Uniform axial velocity w = 1', 'Uniform u = 1'],
    ['Walls', 'No slip', 'Cylinder no slip; channel walls slip'],
    ['Outlet', 'p = 0', 'p = 0'],
    ['Known exactly', 'w = 2(1 − (r/R)²), dp/dz = −32/Re', 'Reference drag and wake length'],
], [1.4, 3.2, 2.8])
L.gap(0.15).heading('Plan')
L.bullets([
    [('1  COMSOL reference solutions', True), (' — setup and validation against exact results', False)],
    [('2  Physics-informed neural network', True), (' — solve the same flows from the equations only', False)],
    [('3  Failure modes and fixes', True), (' — what went wrong in the pipe, and how physics fixed it', False)],
    [('4  Reynolds-number sweep', True), (' — the same recipe at Re = 200 … 1600', False)],
])
R = Col(s, RX, RW)
R.picture(D('Velocity_cylinder_Re20.png'))
R.caption('COMSOL velocity magnitude and streamlines past the cylinder, Re = 20')
R.gap(0.15).heading('Why a PINN?')
R.bullets(['No mesh; derivatives are exact.',
           'Measured data can be added later to reconstruct a flow from sparse sensors.',
           'Metric here: relative L2 error vs COMSOL, plus physical checks — flow rate, dp/dz, '
           'entrance length, drag.'], size=12)

# ---------------------------------------------------------------------------
# Slide 3 — COMSOL reference solutions
# ---------------------------------------------------------------------------

s = new_slide('Reference Solutions in COMSOL',
              'Both simulations agree with the exact developed-flow results, so they can serve as ground truth',
              'Pipe: axisymmetric, steady, laminar, mapped quad mesh of 400 by 25 elements refined at the inlet '
              'and the wall, P2-P1 elements, converged in 5 Newton steps. Far downstream the profile is the '
              'exact parabola, the centerline velocity is 1.993 against 2, and the pressure gradient is '
              '-0.1595 against the exact -0.16; the 0.4 percent deficit comes from the singular inlet-wall '
              'corner node. The entrance length, where the centerline reaches 99 percent of its developed '
              'value, is 11.4 D, the same as the Durst correlation. In the Reynolds sweep all five '
              'centerline curves collapse when z is scaled by Re D. Cylinder: free triangular mesh refined '
              'to 0.005 at the surface; drag coefficient 3.59, lift nearly zero because the cylinder is '
              'slightly off the channel centerline, recirculation length 1.08 D. The inlet is only 1.5 D '
              'upstream, so drag is higher than the unconfined value of about 2.0; that is fine for a '
              'PINN-versus-COMSOL comparison.',
              'Savanah')
L = Col(s, LM, 6.6)
L.heading('Pipe entrance flow: checks against theory')
L.table([
    ['Quantity', 'COMSOL', 'Exact / correlation'],
    ['Developed centerline velocity', '1.993', '2'],
    ['Developed dp/dz (Re = 200)', '−0.1595', '−32/Re = −0.16'],
    ['Developed profile', 'parabola 2(1 − (r/R)²)', '—'],
    ['Entrance length (99 %)', '11.4 D', 'Durst 2005: 11.4 D'],
    ['Le / (Re·D), Re = 200 … 1600', '0.054 – 0.057', '≈ 0.057'],
], [2.7, 1.9, 2.0])
R = Col(s, 7.5, RM - 7.5)
R.picture(D('Developed_profile_pipe_entrance_Re200.png'), maxh=2.35)
R.caption('Developed axial profile against the exact parabola (the two curves coincide)')
y0 = max(L.y, R.y) + 0.1
B = Col(s, LM, 8.5, y0)
B.picture(D('pipe_Re_sweep_centerline.png'), maxh=BOTTOM - y0 - 0.4)
B.caption('Reynolds sweep, 150 D pipe: centerline velocity; the same against z/(Re·D); scaled pressure p·Re/32')
C = Col(s, 9.4, RM - 9.4, y0)
C.heading('Cylinder, Re = 20')
C.table([
    ['Quantity', 'COMSOL'],
    ['Drag coefficient Cd', '3.59'],
    ['    pressure part', '2.29'],
    ['Lift coefficient Cl', '≈ 0 (−0.003)'],
    ['Recirculation length', '1.08 D'],
], [2.0, 1.4])

# ---------------------------------------------------------------------------
# Slide 4 — method
# ---------------------------------------------------------------------------

s = new_slide('Method: Physics-Informed Neural Network',
              'A small network trained to satisfy the Navier–Stokes equations and boundary conditions; '
              'no simulation data in training',
              'The network maps a position to velocity and pressure. We evaluate the momentum and continuity '
              'residuals at 20,000 random collocation points and the boundary-condition violations at 1,000 '
              'points per boundary, and minimise their mean squares. The spatial derivatives in the residual '
              'come from automatic differentiation, which gives the exact derivative of the network at each '
              'point, so no grid is needed. The network is six layers of 64 tanh units, about 21,000 '
              'parameters. Adam for 30,000 steps with a cosine learning-rate decay, then L-BFGS. We keep the '
              'checkpoint with the lowest physics loss on a separate validation point set; COMSOL is used '
              'only for scoring, never for training or model selection. For the pipe the network takes r '
              'squared as input, which makes the axis symmetry exact and removes the 1/r terms.',
              'Zizhang')
L = Col(s, LM, 6.9)
L.heading('Equations and loss')
L.picture(EQ['ns'], maxh=0.55, w=5.8)
L.gap(0.1).text('Momentum residuals R₁, R₂ and continuity residual R_c, evaluated at random collocation points:',
                size=12, color=BLACK)
L.picture(EQ['loss'], maxh=0.6, w=6.2)
L.gap(0.2).bullets([
    'Boundary terms: inlet velocity, no slip on walls, p = 0 at the outlet (slip channel walls).',
    'Derivatives by automatic differentiation: exact at each point, no grid.',
    'Training sees only the equations and boundary conditions; COMSOL is used for scoring only.',
    'Model selection: lowest physics loss on a separate validation set — never the COMSOL error.',
    'Pipe: the input is (r², z), so the axis symmetry is exact and the 1/r terms cancel.',
], space=7)
R = Col(s, 7.8, RM - 7.8)
R.heading('Settings (all runs)')
R.table([
    ['Network', '6 × 64, tanh; ≈ 21,000 parameters'],
    ['Inputs → outputs', '(x, y) or (r², z) → (u, v, p) or (ψ, p)'],
    ['Collocation points', '20,000, resampled every 1,000 steps'],
    ['Boundary points', '1,000 per boundary'],
    ['Loss weights', 'PDE 1; boundary λ = 10 (cylinder), 1 (pipe)'],
    ['Optimizer', 'Adam 30k steps (cosine lr), L-BFGS 5k'],
    ['Hardware', '1 L40S GPU; 9 – 21 min per run'],
    ['Adaptive weights', 'none (fixed weights)'],
], [1.6, 3.4], header=False, row_h=0.36)
R.gap(0.15).text('Same idea as the APMA 2070 cavity project; the difference is what is built into the network '
                 'for the pipe: axis symmetry, mass conservation and the wall condition (next slides).',
                 size=11)

# ---------------------------------------------------------------------------
# Slide 5 — cylinder results
# ---------------------------------------------------------------------------

s = new_slide('Cylinder, Re = 20: the PINN Matches COMSOL',
              'Relative L2 errors below 0.5 % for all fields, and the same drag, lift and wake length',
              'Rows: u, v, p. Columns: COMSOL, PINN, difference. Note the difference colour scales are 100 '
              'times smaller than the field scales. Errors are 0.13 percent in u, 0.43 percent in v and 0.28 '
              'percent in p over all 9,938 mesh nodes. The physical diagnostics agree too: the drag '
              'coefficient from the PINN, integrating pressure and viscous stress on the surface with '
              'automatic differentiation, is 3.61 against 3.59, the pressure part 2.29 against 2.29, and '
              'the recirculation bubble is 1.10 D long against 1.08 D. The L-BFGS phase cut the loss by '
              'another factor of 17 and was still improving, so this could be pushed further. One run, '
              '9 minutes on one GPU.',
              'Zizhang')
L = Col(s, LM, 7.5, TOP - 0.1)
L.picture(P('pinn_cylinder', 'fields_zoom.png'), maxh=4.7)
L.caption('u, v, p near the cylinder: COMSOL, PINN, and PINN − COMSOL (right column; note the 100× smaller scale)')
L.gap(0.05).bullets(['A plain PINN with fixed loss weights is enough here: smooth 2-D flow, O(1) pressure, '
                     'compact domain.'], size=12)
R = Col(s, 8.4, RM - 8.4)
R.heading('Errors and diagnostics')
R.table([
    ['', 'PINN', 'COMSOL'],
    ['Error u / v / p', '0.13 / 0.43 / 0.28 %', '—'],
    ['Drag coefficient Cd', '3.61', '3.59'],
    ['    pressure part', '2.29', '2.29'],
    ['Lift coefficient Cl', '−0.003', '−0.003'],
    ['Recirc. length / D', '1.10', '1.08'],
    ['Training time', '9 min, 1 GPU', '—'],
], [1.7, 1.75, 0.95])
R.gap(0.15).picture(P('pinn_cylinder', 'diagnostics.png'))
R.caption('Wake centerline velocity (left) and surface pressure (right): PINN dashed, COMSOL solid')

# ---------------------------------------------------------------------------
# Slide 6 — pipe: failure
# ---------------------------------------------------------------------------

s = new_slide('Pipe, First Attempt: a Plausible-Looking Failure',
              'The same recipe converged to a wrong flow that loses 96 % of the fluid along the pipe',
              'Same network and loss, applied to the pipe. The loss went down, the fields looked smooth, and '
              'the answer was wrong: the centerline velocity rises a little near the inlet and then decays '
              'towards zero, and the pressure is flat. The diagnostic that exposes it is the flow rate '
              'through each cross-section, which should be constant: it falls to 4 percent of the inlet '
              'value by the outlet. Continuity is only a penalty in the loss, so it is violated slightly at '
              'every point, and over 60 diameters those small violations add up. A zero-flow, zero-pressure '
              'field satisfies the wall and outlet conditions exactly, so the optimiser drifts there. '
              'Making continuity exact with a streamfunction is not enough on its own: with a soft wall '
              'condition the fluid leaks through the wall instead, and the flow rate still falls to 16 '
              'percent. Only when the wall condition and the flow rate are also exact does the velocity '
              'come right. This is the kind of visually plausible but physically wrong PINN solution that '
              'a global diagnostic catches and a field plot does not.',
              'Zizhang')
F = Col(s, LM, RM - LM, TOP - 0.1)
F.picture(P('pipe_comparison', 'pipe_comparison.png'), maxh=2.85)
F.caption('Centerline velocity, flow rate Q(z)/Q_in and centerline pressure for three pipe formulations (Re = 200, 30 D)')
y0 = F.y + 0.1
L = Col(s, LM, 6.6, y0)
L.heading('What happened')
L.bullets([
    'The fields look smooth and converged — but the flow rate Q(z) falls to 4 % of its inlet value.',
    'Continuity is only a penalty: small violations at every point add up over 60 diameters.',
    'Zero flow and zero pressure satisfy the wall and outlet conditions exactly, so the optimiser drifts there.',
    [('Detection: ', True), ('a global conservation check, Q(z)/Q_in = 1 — not the loss value or a field plot.', False)],
], size=12)
R = Col(s, 7.5, RM - 7.5, y0)
R.heading('Three formulations')
R.table([
    ['Network output', 'w error', 'p error', 'Q_out / Q_in'],
    ['Velocities and p', '69 %', '100 %', '0.04'],
    ['Streamfunction ψ, soft wall', '59 %', '99 %', '0.16'],
    ['ψ, exact wall + flow rate', '1.8 %', '84 %', '1.00'],
], [2.4, 0.9, 0.9, 1.1], row_h=0.32)
R.caption('Relative L2 error vs COMSOL, z ≤ 28.5 D. The last row is where the next slide starts.')

# ---------------------------------------------------------------------------
# Slide 7 — pipe: building in the physics
# ---------------------------------------------------------------------------

s = new_slide('Pipe: Building the Physics into the Network',
              'A streamfunction with exact wall and flow rate fixes the velocity; the pressure needed a '
              'lower boundary weight',
              'Instead of outputting the velocities, the network outputs a Stokes streamfunction psi, and '
              'the velocities are its derivatives, so continuity holds identically. The flow rate equals '
              '2 pi psi at the wall, so fixing psi at the wall fixes the flow rate at every cross-section. '
              'We write psi as the exact Poiseuille streamfunction plus a correction that vanishes at the '
              'wall together with its slope, which makes no slip and the flow rate exact. That brought the '
              'axial velocity to within 2 percent, but the pressure stayed flat. The reason was the loss '
              'weighting: the inlet condition asks for w = 1 right up to the wall, where no slip now forces '
              'w = 0, so a few inlet points can never be satisfied. With the boundary weight at 10 they made '
              'up about 90 percent of the loss and the optimiser ignored the momentum balance that sets the '
              'pressure. Lowering the weight to 1 fixed the pressure: 0.4 percent error and the developed '
              'gradient within 1 percent of -32/Re. Dropping the corner points alone did nothing. The two '
              'choices without COMSOL data, lowest validation residual and dp/dz closest to the exact value, '
              'both pick the weight-1 runs.',
              'Zizhang')
L = Col(s, LM, 6.9)
L.heading('Fix 1 — streamfunction ψ')
L.picture(EQ['psi'], maxh=0.55, w=5.6)
L.gap(0.08).picture(EQ['psi2'], maxh=0.7, w=6.2)
L.gap(0.12).bullets([
    'Velocities are derivatives of ψ → continuity holds identically.',
    'ψ(R, z) = R²/2 is fixed → the flow rate πR²U is exact at every z.',
    'The correction vanishes with its slope at the wall → u = w = 0 there, exactly.',
    'Costs one more derivative order: ~20 min per run instead of 7.',
], size=12, space=4)
L.gap(0.15).heading('Fix 2 — boundary weight λ_BC: 10 → 1')
L.bullets([
    'Inlet w = 1 meets no slip w = 0 at the corner: a few points can never be satisfied.',
    'At λ_BC = 10 they were ~90 % of the loss, and the momentum balance that sets p was ignored.',
], size=12, space=4)
R = Col(s, 7.8, RM - 7.8)
R.heading('Re = 200, 30 D: four variants')
R.table([
    ['λ_BC', 'Inlet corner', 'w error', 'p error', 'dp/dz'],
    ['10', 'kept', '1.8 %', '84 %', '−0.004'],
    ['10', 'dropped', '2.0 %', '82 %', '−0.005'],
    ['1', 'kept', ('0.5 %', True), ('0.4 %', True), '−0.162'],
    ['1', 'dropped', '0.7 %', '0.4 %', ('−0.160', True)],
], [0.75, 1.25, 1.0, 1.0, 1.0], row_h=0.3)
R.caption('Exact developed gradient: dp/dz = −0.16')
R.gap(0.1).picture(P('pipe_corner_fix', 'pipe_corner_fix.png'))
R.caption('The two λ_BC = 1 runs lie on the COMSOL pressure line; the λ_BC = 10 runs are flat')
R.gap(0.1).bullets([
    'Choosing without COMSOL — lowest validation residual, dp/dz closest to −32/Re — also picks λ_BC = 1.',
    'A self-adaptive weighting (as in APMA 2070) would likely have found this automatically.',
], size=11, space=3)

# ---------------------------------------------------------------------------
# Slide 8 — pipe final
# ---------------------------------------------------------------------------

s = new_slide('Pipe, Re = 200: Final Result',
              'Axial velocity within 0.7 %, pressure within 0.4 %; developed gradient −0.160 vs the exact −0.16',
              'Final pipe model: streamfunction with exact wall and flow rate, boundary weight 1, inlet '
              'corner points dropped. The entrance region is shown, the first five diameters. The '
              'differences are small everywhere except in the first diameter next to the inlet corner, '
              'where the uniform inlet meets the no-slip wall and the exact solution is singular, the same '
              'kind of corner as the lid corners of the cavity. That corner is why the small radial '
              'velocity has a large relative error, 13 to 20 percent, although it is tiny everywhere else. '
              'The entrance length comes out at 9 to 11 D against 11.4 D. Twenty minutes on one GPU.',
              'Zizhang')
L = Col(s, LM, 8.0, TOP - 0.1)
L.picture(P('pinn_pipe_psi_hard_bc1_nocorner', 'fields_zoom.png'), maxh=4.25)
L.caption('Entrance region (z ≤ 5 D, r stretched): radial u, axial w and p — COMSOL, PINN, and their difference')
L.gap(0.05).bullets([
    'The remaining error sits in the first diameter at the inlet–wall corner, where the exact solution is singular.',
    'The radial velocity is tiny away from that corner, so its relative error is dominated by it.',
], size=12)
R = Col(s, 8.9, RM - 8.9)
R.heading('Final numbers')
R.table([
    ['Quantity', 'PINN', 'COMSOL'],
    ['Error, w', '0.67 %', '—'],
    ['Error, p', '0.37 %', '—'],
    ['Error, u (radial)', '20 %', '—'],
    ['dp/dz developed', '−0.160', '−0.1595'],
    ['Entrance length', '9.1 D', '11.4 D'],
    ['Flow rate Q/Q_in', '1.000', '1'],
    ['Training time', '21 min', '—'],
], [1.7, 1.1, 1.1])
R.gap(0.15).bullets(['L-BFGS made no progress on any pipe run; a longer first-order phase or a better '
                     'second-order step is a next step.'], size=11)

# ---------------------------------------------------------------------------
# Slide 9 — Reynolds sweep
# ---------------------------------------------------------------------------

rows = [['Re', 'w error', 'p error', 'w error', 'p error', 'dp/dz (exact)']]
unscaled = {200: ('2.3 %', '77 %'), 400: ('2.9 %', '98 %'), 800: ('4.4 %', '99 %'),
            1200: ('4.0 %', '99 %'), 1600: ('5.2 %', '100 %')}
exact = {200: '−0.160', 400: '−0.080', 800: '−0.040', 1200: '−0.0267', 1600: '−0.020'}
for Re in (200, 400, 800, 1200, 1600):
    f = os.path.join(EXP, 'results', f'pinn_pipe150_scaled_Re{Re}', 'metrics.json')
    b = json.load(open(f))['best']
    rows.append([str(Re), *unscaled[Re], f"{100 * b['rel_l2_w_core']:.1f} %", f"{100 * b['rel_l2_p_core']:.1f} %",
                 f"{b['dpdz_pinn']:.4f} ({exact[Re]})"])

s = new_slide('Reynolds Sweep in a 150 D Pipe',
              'The same recipe fails on the pressure at every Re — until pressure and momentum are put on '
              'their physical scales',
              'Savanah ran the pipe at five Reynolds numbers in a 150 D pipe. With the settings that worked '
              'at 30 D, the velocity stays within 2 to 5 percent at every Re, because the flow rate is '
              'exact, but the pressure is flat again, even at Re = 200. Two scaling problems: the pressure '
              'drop over the pipe is 32 L over Re, which is 24 at Re = 200, far from the order-one output of '
              'the network; and the momentum residual that a flat pressure leaves behind is only 32 over Re '
              'squared, 4e-4 at Re = 1600, so the optimiser barely notices it. The fix is to output the '
              'pressure in units of the developed pressure drop and to divide the momentum residuals by '
              'the developed gradient, so both are order one at every Re. With that, the pressure error '
              'drops from about 80 to 100 percent to about 1 percent, and the axial velocity improves too.',
              'Zizhang')
L = Col(s, LM, 7.1)
L.heading('30 D settings (left pair)  →  rescaled (right pair)')
L.table(rows, [0.7, 1.05, 1.05, 1.05, 1.05, 2.2], row_h=0.3)
L.caption('Relative L2 error vs COMSOL over z ≤ 142.5 D')
L.gap(0.15).heading('Why, and the fix')
L.bullets([
    'Pressure drop over the pipe is 32 L/Re = 24 at Re = 200 — far from an O(1) network output.',
    'A flat pressure leaves a momentum residual of only (32/Re)² = 4e-4 at Re = 1600 — invisible in the loss.',
    'Rescale so both are O(1) at every Re:',
], size=12, space=4)
L.picture(EQ['scale'], maxh=0.6, w=4.2, center=False)
R = Col(s, 7.9, RM - 7.9)
R.picture(P('pinn_pipe150_scaled_Re200', 'diagnostics.png'))
R.caption('Rescaled run, Re = 200, 150 D: centerline velocity, developed profile, centerline pressure and flow rate')
R.gap(0.1).bullets([
    'After rescaling: p error 0.4 – 1.2 % and w error 1.6 – 1.9 % at every Re; dp/dz within 1 % of −32/Re.',
    'Entrance length, PINN vs COMSOL (D): 13/11, 27/23, 43/45, 84/67, 92/87 — the right trend; noisy at '
    'high Re, where the flow develops over most of the pipe.',
], size=11, space=3)

# ---------------------------------------------------------------------------
# Slide 10 — summary
# ---------------------------------------------------------------------------

s = new_slide('Summary and Next Steps', None,
              'Summary: a plain PINN solves the cylinder flow to better than half a percent. The pipe '
              'exposed two failure modes that looked fine on the surface: a mass leak and a flat pressure. '
              'Both were fixed with physics rather than with a bigger network: building continuity, the '
              'wall condition and the flow rate into the network, weighting the boundary terms correctly, '
              'and putting pressure and momentum on their physical scales. Global diagnostics, flow rate '
              'and the developed pressure gradient, caught every failure, and both can be checked without '
              'any reference solution. Next: add sparse measurements and study where to place them, add '
              'noise, use self-adaptive weights, and infer an unknown Reynolds number from sparse data '
              'using the sweep.',
              'Both')
L = Col(s, LM, 7.0, 1.15)
L.heading('What we found')
L.bullets([
    [('Cylinder, Re = 20: ', True), ('a plain PINN matches COMSOL to < 0.5 % in u, v and p, with the same drag and wake length.', False)],
    [('Pipe: two failures that looked fine on the surface — ', True), ('a mass leak (96 % of the flow lost over 30 D) and a flat pressure.', False)],
    [('Fixed with physics, not a bigger network: ', True), ('streamfunction (continuity, wall and flow rate exact), correct boundary weighting, physical scaling of p and momentum.', False)],
    [('Final pipe accuracy: ', True), ('w 0.7 %, p 0.4 % at Re = 200; w ≤ 1.9 %, p ≤ 1.2 % over Re = 200 – 1600 in a 150 D pipe.', False)],
    [('Two checks that need no reference solution caught every failure: ', True), ('the flow rate Q(z)/Q_in and the developed gradient dp/dz = −32/Re.', False)],
], size=15, space=14)
R = Col(s, 7.9, RM - 7.9, 1.15)
R.heading('Next steps')
R.bullets([
    'Reconstruction from sparse measurements: how many points, and where — entrance region or developed flow, wake or upstream.',
    'Noise on the measurements; self-adaptive loss weights instead of a hand-tuned λ_BC.',
    'Infer an unknown Reynolds number from sparse data, using the sweep as ground truth.',
    'A better second-order optimiser for the pipe (L-BFGS stalled).',
    'Several seeds per case for error bars (one run per case so far).',
], size=14, space=12)
Col(s, LM, RM - LM, 6.55).text('Code, configs, results and the experiment report: '
                               'experiments/20261209_engn1860_final_project/ in the fluid-ml-research repository.')

# ---------------------------------------------------------------------------
# Save + geometry QA
# ---------------------------------------------------------------------------

out = os.path.join(OUT_DIR, 'ENGN1860_final_slides.pptx')
prs.save(out)
print('wrote', out, 'slides:', len(prs.slides))
for i, sl in enumerate(prs.slides, 1):
    for sh in sl.shapes:
        x1 = Emu(sh.left).inches + Emu(sh.width).inches
        y1 = Emu(sh.top).inches + Emu(sh.height).inches
        if x1 > W + 0.01 or y1 > H + 0.01:
            print(f'slide {i}: {sh.name!r} off-slide, right {x1:.2f} bottom {y1:.2f}')
        if i > 1 and y1 > BOTTOM + 0.15 and 'Slide Number' not in sh.name and sh.shape_type != 13:
            print(f'slide {i}: {sh.name!r} ends at {y1:.2f} (band bottom {BOTTOM})')
