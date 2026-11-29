# Outlines "lehja" from the bundled Instrument Sans (OFL) so the wordmark needs no font at runtime.
import json, sys
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.varLib.instancer import instantiateVariableFont

font = TTFont("web/fonts/instrument-sans-latin-standard-normal.woff2")
if "fvar" in font:
    font = instantiateVariableFont(font, {"wght": float(sys.argv[1]) if len(sys.argv) > 1 else 400, "wdth": 100})
gs, cmap = font.getGlyphSet(), font.getBestCmap()
upm = font["head"].unitsPerEm
out = {"upm": upm, "xHeight": getattr(font["OS/2"], "sxHeight", 0), "ascender": font["hhea"].ascent, "glyphs": {}}
for ch in "lehja":
    name = cmap[ord(ch)]
    pen = SVGPathPen(gs)
    gs[name].draw(TransformPen(pen, (1, 0, 0, -1, 0, 0)))   # flip y for SVG
    bp = __import__("fontTools.pens.boundsPen", fromlist=["BoundsPen"]).BoundsPen(gs)
    gs[name].draw(bp)
    out["glyphs"][ch] = {"d": pen.getCommands(), "adv": gs[name].width, "bounds": bp.bounds}
json.dump(out, open("web/brand/src/glyphs.json", "w"))
print(upm, out["xHeight"], {k: (v["adv"], v["bounds"]) for k, v in out["glyphs"].items()})
