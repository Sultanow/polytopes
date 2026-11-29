"""Outfit Light (wght 300) with the brand mark's round 'm'.

The 'm' is rebuilt from the mark's construction (/brand/mathematics-art-mark-dark.svg):
three stems, two semicircular arches, no spur – scaled to Outfit's x-height and stem weight.
Outfit is SIL OFL 1.1 without Reserved Font Names; the modified font is renamed and stays OFL
(licence text: src/assets/fonts/OFL.txt).

Rebuild the site font:
  python scripts/generate_brand_font.py \
    node_modules/@fontsource-variable/outfit/files/outfit-latin-wght-normal.woff2 \
    src/assets/fonts/mathematics-art-display-light.woff2

usage: python scripts/generate_brand_font.py <font.woff2|ttf> <out.woff2> [<out.ttf>] [--wght/--stem/--top/--lsb/--rsb/--round-ends/--family]
"""
import math, sys
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools import subset

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('out_woff2'); ap.add_argument('out_ttf', nargs='?')
ap.add_argument('--wght', type=float, default=300, help='instance a variable font at this weight (ignored for static fonts)')
ap.add_argument('--stem', type=float, default=70.5, help='stem width of the source weight')
ap.add_argument('--top', type=float, default=480, help='outer arch top incl. overshoot')
ap.add_argument('--lsb', type=float, default=71); ap.add_argument('--rsb', type=float, default=61)
ap.add_argument('--round-ends', action='store_true', help='semicircular stem terminals (e.g. Comfortaa)')
ap.add_argument('--family', default='Mathematics Art Display'); ap.add_argument('--ps', default='MathematicsArtDisplay')
ap.add_argument('--based-on', default='Outfit')
a = ap.parse_args()
src, out_woff2, out_ttf, FAMILY = a.src, a.out_woff2, a.out_ttf, a.family

font = TTFont(src)
if 'fvar' in font:
    font = instantiateVariableFont(font, {'wght': a.wght}, inplace=False, updateFontNames=False)
font.flavor = None
glyf, hmtx = font['glyf'], font['hmtx']

# --- geometry -----------------------------------------------------------------------------
s = a.stem               # stem width of the source weight (measured from its own 'm')
h = s / 2
top = a.top              # outer arch top = the font's round overshoot height (o, n, h)
ratio = 20 / 9           # mark: arch centre height / arch radius  (stems 50→30, r = 9)
r = (top - h) / (1 + ratio)       # centre-line radius
cy = ratio * r                    # arch centre height
lsb, rsb = a.lsb, a.rsb           # keep the source 'm' side bearings
x0 = lsb + h; x1 = x0 + 2 * r; x2 = x1 + 2 * r
R_out, R_in = r + h, r - h


def arc(pen, cx, cy_, rad, a0, a1, first=False):
    """Quadratic approximation of a circular arc (degrees, y-up), segments ≤ 30°."""
    n = max(1, math.ceil(abs(a1 - a0) / 30))
    step = (a1 - a0) / n
    pt = lambda a: (cx + rad * math.cos(math.radians(a)), cy_ + rad * math.sin(math.radians(a)))
    if first:
        pen.moveTo(pt(a0))
    for i in range(n):
        a = a0 + i * step; b = a + step; m = (a + b) / 2
        k = rad / math.cos(math.radians(step / 2))
        ctrl = (cx + k * math.cos(math.radians(m)), cy_ + k * math.sin(math.radians(m)))
        pen.qCurveTo(ctrl, pt(b))


c1, c2 = x0 + r, x1 + r
theta = math.degrees(math.atan2(math.sqrt(R_out ** 2 - r ** 2), r))   # crotch between the arches

pen = TTGlyphPen(None)
base = h if a.round_ends else 0       # stem terminals: flat (mark) or semicircular


def foot(x):
    """bottom of a stem, drawn from its right side to its left side"""
    if a.round_ends:
        pen.lineTo((x + h, h))
        arc(pen, x, h, h, 0, -180)
    else:
        pen.lineTo((x + h, 0))
        pen.lineTo((x - h, 0))


pen.moveTo((x0 - h, base))
pen.lineTo((x0 - h, cy))
arc(pen, c1, cy, R_out, 180, theta)              # outer arch 1 (clockwise over the top)
arc(pen, c2, cy, R_out, 180 - theta, 0)          # outer arch 2
foot(x2)
pen.lineTo((x2 - h, cy))
arc(pen, c2, cy, R_in, 0, 180)                   # inner arch 2
foot(x1)
pen.lineTo((x1 - h, cy))
arc(pen, c1, cy, R_in, 0, 180)                   # inner arch 1
if a.round_ends:
    pen.lineTo((x0 + h, h))
    arc(pen, x0, h, h, 0, -180)
else:
    pen.lineTo((x0 + h, 0))
pen.closePath()

g = pen.glyph()
# round coordinates to integers (TrueType)
g.coordinates.toInt()
glyf['m'] = g
g.recalcBounds(glyf)
hmtx['m'] = (round(x2 + h + rsb), g.xMin)

# --- names -------------------------------------------------------------------------------
name = font['name']
for rec in list(name.names):
    if rec.nameID in (1, 16):
        rec.string = FAMILY
    elif rec.nameID == 2 or rec.nameID == 17:
        rec.string = 'Light'
    elif rec.nameID == 4:
        rec.string = f'{FAMILY} Light'
    elif rec.nameID == 6:
        rec.string = f'{a.ps}-Light'
    elif rec.nameID == 3:
        rec.string = f'{a.ps}-Light;based-on-{a.based_on}'
name.setName(f'Modified version of {a.based_on} (SIL OFL 1.1): lowercase m redrawn after the mathematics.art brand mark.', 10, 3, 1, 0x409)
name.setName('This Font Software is licensed under the SIL Open Font License, Version 1.1.', 13, 3, 1, 0x409)
name.setName('https://scripts.sil.org/OFL', 14, 3, 1, 0x409)
font['OS/2'].usWeightClass = 300

if out_ttf:
    font.save(out_ttf)

# --- subset to Basic Latin + common punctuation, keep kerning -------------------------------
opts = subset.Options()
opts.flavor = 'woff2'
opts.layout_features = ['kern', 'liga', 'calt']
opts.name_IDs = ['*']
sub = subset.Subsetter(opts)
sub.populate(unicodes=list(range(0x20, 0x7F)) + [0xA9, 0x2013, 0x2014, 0x2019, 0x201C, 0x201D, 0x2192, 0xB7])
sub.subset(font)
font.flavor = 'woff2'
font.save(out_woff2)
print(f'm: r={r:.1f} cy={cy:.1f} stems {x0:.1f}/{x1:.1f}/{x2:.1f} adv={hmtx["m"][0]} -> {out_woff2}')
