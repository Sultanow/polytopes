"""Rebuild the mathematics.art logo files (mark "m." + wordmark "mathematics.art").

The wordmark is set in the brand display face (src/assets/fonts/mathematics-art-display-light.woff2:
Outfit Light with the mark's round "m"), shaped with HarfBuzz (kerning on) and +20/1000 em tracking,
then written as outlines – exactly how the original logo files were produced.

usage (from apps/polytope5d):
  python scripts/generate_brand_logos.py src/assets/fonts/mathematics-art-display-light.woff2 public/brand
needs: fonttools, brotli, uharfbuzz   (pip install fonttools brotli uharfbuzz)
"""
import io, sys
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.boundsPen import BoundsPen

font_path, out_dir = sys.argv[1], sys.argv[2]
TEXT, TRACK = 'mathematics.art', 20
OX, BASE = 1750.04, 820          # wordmark origin inside the logo (mark sits to the left of it)
MARK = '<g transform="translate(-1973.63 -1337.93) scale(26.76)"><path d="M10 50V30A9 9 0 0 1 28 30V50M28 30A9 9 0 0 1 46 30V50" fill="none" {stroke} stroke-width="3.29" stroke-linejoin="round"/><circle cx="55" cy="46.53" r="3.47" {accent}/></g>'
VARIANTS = {
    'dark': dict(ink='fill="#f5f4ef"', stroke='stroke="#f5f4ef"', accent='fill="#70dce5"'),
    'light': dict(ink='fill="#1a1a1a"', stroke='stroke="#1a1a1a"', accent='fill="#3e797e"'),
    'mono': dict(ink='fill="currentColor"', stroke='stroke="currentColor"', accent='style="fill:var(--logo-accent,#70dce5)"'),
}

tt = TTFont(font_path)
tt.flavor = None
buf_ttf = io.BytesIO(); tt.save(buf_ttf)
gs, glyph_order = tt.getGlyphSet(), tt.getGlyphOrder()

hb_font = hb.Font(hb.Face(hb.Blob(buf_ttf.getvalue())))
buf = hb.Buffer(); buf.add_str(TEXT); buf.guess_segment_properties()
hb.shape(hb_font, buf, {'kern': True, 'liga': False})

runs = {'ink1': '', 'dot': '', 'ink2': ''}   # "mathematics" | "." | "art"
x, right = 0, 0
for ch, info, pos in zip(TEXT, buf.glyph_infos, buf.glyph_positions):
    name = glyph_order[info.codepoint]
    pen = SVGPathPen(gs, ntos=lambda v: f'{v:.2f}'.rstrip('0').rstrip('.'))
    gs[name].draw(TransformPen(pen, (1, 0, 0, -1, x + pos.x_offset, 0)))
    bp = BoundsPen(gs); gs[name].draw(bp)
    if bp.bounds:
        right = max(right, x + pos.x_offset + bp.bounds[2])
    key = 'dot' if ch == '.' else ('ink2' if runs['dot'] else 'ink1')
    runs[key] += pen.getCommands()
    x += pos.x_advance + TRACK

width = OX + right
for variant, c in VARIANTS.items():
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.2f} 830" width="{round(width / 10)}" height="83" '
           f'role="img" aria-labelledby="t"><title id="t">mathematics.art</title><g transform="translate({OX} {BASE})">'
           + MARK.format(stroke=c['stroke'], accent=c['accent'])
           + f'<path {c["ink"]} d="{runs["ink1"]}"/><path {c["accent"]} d="{runs["dot"]}"/><path {c["ink"]} d="{runs["ink2"]}"/></g></svg>')
    with open(f'{out_dir}/mathematics-art-logo-{variant}.svg', 'w') as fh:
        fh.write(svg)
    print(f'mathematics-art-logo-{variant}.svg  width {width:.2f}')
