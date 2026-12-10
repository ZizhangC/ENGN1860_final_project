"""Approximate PNG previews of a .pptx (no LibreOffice on Oscar), for layout QA.

    python scripts/preview_slides.py slides/ENGN1860_final_slides.pptx

Draws every shape at its real position with its real font size (DejaVu Sans, a little wider
than Calibri, so overflow shown here is a pessimistic estimate). Tables grow their rows when
cell text wraps, as PowerPoint does. Writes slides/preview/slide-NN.png.
"""

import io
import os
import sys
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.util import Emu  # noqa: E402

CHAR_W = 0.52      # average character width in em (Calibri ~0.5; DejaVu ~0.55)
LINE_H = 1.2       # line height in em


def wrap(text, width_in, size_pt):
    cpl = max(4, int(width_in / (CHAR_W * size_pt / 72)))
    out = []
    for para in text.split('\n'):
        out += textwrap.wrap(para, cpl) or ['']
    return out


def para_info(para, default=14):
    size, bold, italic, color = default, False, False, '#000000'
    for r in para.runs:
        if r.font.size:
            size = r.font.size.pt
        bold = bold or bool(r.font.bold)
        italic = italic or bool(r.font.italic)
        try:
            if r.font.color and r.font.color.type is not None and r.font.color.rgb is not None:
                color = '#' + str(r.font.color.rgb)
        except Exception:
            pass
    return size, bold, italic, color


def draw_text(ax, x, y, w, h, tf, default=14, bullet_pad=0.0, box=True):
    """Returns the height the text actually needs."""
    cy = y + 0.05
    for para in tf.paragraphs:
        txt = ''.join(r.text for r in para.runs)
        if not txt.strip():
            cy += 0.1
            continue
        size, bold, italic, color = para_info(para, default)
        has_bullet = para._p.pPr is not None and para._p.pPr.find(
            '{http://schemas.openxmlformats.org/drawingml/2006/main}buChar') is not None
        indent = 0.22 if has_bullet else 0.0
        lines = wrap(('• ' if has_bullet else '') + txt, w - indent - 0.1, size)
        for k, ln in enumerate(lines):
            ax.text(x + 0.05 + (indent if k else 0) + (0.0 if has_bullet else 0), cy + size / 72 * 0.9, ln,
                    fontsize=size * 0.98, fontweight='bold' if bold else 'normal',
                    fontstyle='italic' if italic else 'normal', color=color, va='baseline', ha='left')
            cy += LINE_H * size / 72
        sa = para.space_after.pt if para.space_after else 0
        cy += sa / 72
    need = cy - y + 0.05
    if box:
        over = need > h + 0.02
        ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.6,
                               ec='#d33' if over else '#bbb', ls='-' if over else ':'))
        if over:
            ax.text(x + w, y + h, f'overflow {need - h:.2f}"', fontsize=7, color='#d33', ha='right', va='top')
    return need


def draw_table(ax, x, y, tbl):
    cols = [Emu(c.width).inches for c in tbl.columns]
    cy = y
    for i, row in enumerate(tbl.rows):
        min_h = Emu(row.height).inches
        cells = []
        for j, cell in enumerate(row.cells):
            size, bold, _, _ = para_info(cell.text_frame.paragraphs[0], 12)
            lines = []
            for para in cell.text_frame.paragraphs:
                lines += wrap(''.join(r.text for r in para.runs), cols[j] - 0.14, size)
            cells.append((lines, size, bold))
        rh = max([min_h] + [len(l) * LINE_H * s / 72 + 0.08 for l, s, _ in cells])
        cx = x
        for j, (lines, size, bold) in enumerate(cells):
            face = '#4F81BD' if i == 0 else ('#DCE6F1' if i % 2 else '#FFFFFF')
            ax.add_patch(Rectangle((cx, cy), cols[j], rh, fc=face, ec='white', lw=1))
            for k, ln in enumerate(lines):
                ax.text(cx + 0.07, cy + 0.06 + (k + 0.85) * LINE_H * size / 72, ln, fontsize=size * 0.98,
                        fontweight='bold' if (bold or i == 0) else 'normal',
                        color='white' if i == 0 else 'black', va='baseline')
            cx += cols[j]
        cy += rh
    return cy - y


def main(path):
    prs = Presentation(path)
    W, H = Emu(prs.slide_width).inches, Emu(prs.slide_height).inches
    out = os.path.join(os.path.dirname(os.path.abspath(path)), 'preview')
    os.makedirs(out, exist_ok=True)
    for n, slide in enumerate(prs.slides, 1):
        fig = plt.figure(figsize=(W, H), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis('off')
        for sh in slide.shapes:
            x, y = Emu(sh.left).inches, Emu(sh.top).inches
            w, h = Emu(sh.width).inches, Emu(sh.height).inches
            if sh.shape_type == 13:
                img = Image.open(io.BytesIO(sh.image.blob)).convert('RGBA')
                ax.imshow(img, extent=(x, x + w, y + h, y), aspect='auto', zorder=1)
            elif sh.has_table:
                th = draw_table(ax, x, y, sh.table)
                if th > h + 0.02:
                    ax.text(x + w, y + th, f'table grew to {th:.2f}" (set {h:.2f}")', fontsize=7,
                            color='#d33', ha='right', va='bottom')
            elif sh.has_text_frame:
                if 'Slide Number' in sh.name:
                    ax.text(x + w / 2, y + h / 2, str(n), fontsize=10, ha='center', va='center', color='#777')
                    continue
                default = 24 if sh.name.startswith('Title') else 14
                draw_text(ax, x, y, w, h, sh.text_frame, default, box=not sh.name.startswith('Title'))
        fig.savefig(os.path.join(out, f'slide-{n:02d}.png'))
        plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1])
