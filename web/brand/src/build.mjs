// Builds the lehja brand files from the same geometry the live voice uses (web/js/ink.js).
//   node web/brand/src/build.mjs
// Writes: mark.svg, mark-reverse.svg, lockup.svg, lockup-reverse.svg, wordmark.svg, app-icon.svg, favicon.svg
import { readFileSync, writeFileSync } from "node:fs";
import { MARK, markPath, circle } from "../../js/ink.js";

const INK = "#1C1C1B", PAPER = "#FFFFFF", ORANGE = "#F38B2B";
const here = new URL("..", import.meta.url);
const out = (name, svg) => writeFileSync(new URL(name, here), svg.trim() + "\n");
const G = JSON.parse(readFileSync(new URL("src/glyphs.json", here)));

const svg = (w, h, body, title) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="${title}"><title>${title}</title>${body}</svg>`;

// ---- the mark ----
const mark = (ink, dot = ORANGE) => `<path fill="${ink}" d="${markPath()}"/><path fill="${dot}" d="${circle(MARK.dot)}"/>`;
const PAD = 2;
const mw = MARK.w - 7, mh = MARK.h - 4; // tight box around the drawn nodes
out("mark.svg", svg(mw, mh, `<g transform="translate(${-PAD} ${-PAD})">${mark(INK)}</g>`, "lehja"));
out("mark-reverse.svg", svg(mw, mh, `<g transform="translate(${-PAD} ${-PAD})">${mark(PAPER)}</g>`, "lehja"));

// ---- the wordmark: "lehja", lowercase, light, widely spaced, outlined from Instrument Sans (OFL) ----
function wordmark(fill, track = 190) {
  let x = 0, d = "";
  const letters = [..."lehja"];
  letters.forEach((ch, i) => {
    const g = G.glyphs[ch];
    d += `<path transform="translate(${x} 0)" d="${g.d}"/>`;
    x += g.adv + (i < letters.length - 1 ? track : 0);
  });
  const left = G.glyphs.l.bounds[0], right = x - (G.glyphs.a.adv - G.glyphs.a.bounds[2]);
  return { body: `<g fill="${fill}">${d}</g>`, x0: left, w: right - left, top: -720, bottom: 215 };
}
{
  const w = wordmark(INK);
  out("wordmark.svg", svg(Math.round(w.w), 935, `<g transform="translate(${-w.x0} 720)">${w.body}</g>`, "lehja"));
}

// ---- the lockup: mark above, wordmark centred under it ----
function lockup(ink) {
  const w = wordmark(ink);
  const s = 0.031;                        // ascender (720 units) about 22 px against a 153 px mark
  const W = mw + 24, mx = 12;
  const wy = mh + 22 + 720 * s;           // baseline
  const wx = (W - w.w * s) / 2 - w.x0 * s;
  const H = Math.ceil(wy + 6);
  return svg(W, H, `<g transform="translate(${mx - PAD} ${-PAD})">${mark(ink)}</g><g transform="translate(${wx.toFixed(2)} ${wy.toFixed(2)}) scale(${s})">${w.body}</g>`, "lehja");
}
out("lockup.svg", lockup(INK));
out("lockup-reverse.svg", lockup(PAPER));

// ---- the app icon: the mark in paper on an ink rounded square, orange dot kept ----
function icon(size = 512, radius = 0.225) {
  const r = size * radius;
  // the mark spans about 70% of the tile, centred on its own optical middle (the line, not the peak)
  const s = (size * 0.7) / mw;
  const tx = (size - mw * s) / 2 - PAD * s, ty = size / 2 - 32 * s;
  return svg(size, size, `<rect width="${size}" height="${size}" rx="${r}" fill="${INK}"/><g transform="translate(${tx.toFixed(2)} ${ty.toFixed(2)}) scale(${s.toFixed(4)})">${mark(PAPER)}</g>`, "lehja");
}
out("app-icon.svg", icon(512));
out("favicon.svg", icon(64, 0.24));
console.log("brand built");
