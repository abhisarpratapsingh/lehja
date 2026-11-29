// ink.js: the geometry of the lehja mark, shared by the logo and the live voice.
//
// A voice is a string of round nodes. Each node is a circle (where it sits is the pitch, how big it
// is is the loudness). Neighbours that belong to the same breath are joined by a neck: two smooth
// curves that leave each circle along its own tangent and pinch to a waist between them. The neck
// is computed, not blurred, so it stays crisp at any size and prints like the logo.
//
//   chain(nodes, opts) -> SVG path data for circles + necks, one winding, one fill
//   neck(a, b, waist)  -> path data for the neck between two circles (or "" when they cannot join)
//
// nodes: [{x, y, r, join}] where `join` (default true) says whether this node melts into the next.

const f = (v) => (Math.round(v * 100) / 100).toString();

export function circle({ x, y, r }) {
  if (!(r > 0.01)) return "";
  // two clockwise half arcs (sweep 1): the same winding as every neck, so nothing cancels
  return `M${f(x - r)} ${f(y)}A${f(r)} ${f(r)} 0 1 1 ${f(x + r)} ${f(y)}A${f(r)} ${f(r)} 0 1 1 ${f(x - r)} ${f(y)}Z`;
}

// waist: the neck's thickness at its narrowest, as a fraction of the smaller radius (0..1)
export function neck(a, b, waist = 0.3, { spread = 0.95, pull = 0.62 } = {}) {
  const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy);
  const r1 = a.r, r2 = b.r, rm = Math.min(r1, r2);
  if (!(r1 > 0.01 && r2 > 0.01) || d <= Math.abs(r1 - r2) + 0.01) return "";
  const ux = dx / d, uy = dy / d, nx = uy, ny = -ux;            // u along the line, n to its left
  const gap = d - r1 - r2;                                      // negative when the circles overlap
  // the waist: never thinner than the overlap's own chord, so overlapping nodes still read as one
  let h = Math.max(0.04, waist) * rm;
  if (gap < 0) {
    const ax = (r1 * r1 - r2 * r2 + d * d) / (2 * d);
    const chord = Math.sqrt(Math.max(0, r1 * r1 - ax * ax));
    h = Math.max(h, Math.min(rm * 0.96, chord + (rm - chord) * 0.55));
  }
  // the outer tangent (a straight hull, like a capsule) is the limit of a full neck
  const hull1 = Math.acos(Math.max(-1, Math.min(1, (r1 - r2) / d)));
  const hull2 = Math.PI - hull1;
  const mt = r1 + Math.max(0, gap) * (r1 / (r1 + r2)) + (gap < 0 ? gap * (r1 / (r1 + r2)) : 0);
  const hullH = r1 + (r2 - r1) * (mt / d);                      // hull half-width at the waist
  h = Math.min(h, hullH * 0.999);
  const full = Math.min(1, Math.max(0, (h / hullH - 0.55) / 0.45)) ** 1.5;   // 0 thin neck .. 1 hull
  // where the neck leaves each circle: a thin neck leaves near the front, a full one at the hull
  const reach = Math.min(1, Math.max(0, gap) / (rm * 2.4));
  const th1 = (0.62 + 0.5 * (h / r1) + 0.18 * reach) * spread * (1 - full) + hull1 * full;
  const th2 = (0.62 + 0.5 * (h / r2) + 0.18 * reach) * spread * (1 - full) + hull2 * full;
  const mx = a.x + ux * mt, my = a.y + uy * mt;
  const side = (s) => {
    const c1 = Math.cos(th1), s1 = Math.sin(th1), c2 = Math.cos(th2), s2 = Math.sin(th2);
    const P1 = [a.x + r1 * (c1 * ux + s * s1 * nx), a.y + r1 * (c1 * uy + s * s1 * ny)];
    const P2 = [b.x + r2 * (-c2 * ux + s * s2 * nx), b.y + r2 * (-c2 * uy + s * s2 * ny)];
    const M = [mx + s * h * nx, my + s * h * ny];
    // along the line for a thin neck, along the hull for a full one
    const H1 = [a.x + r1 * (Math.cos(hull1) * ux + s * Math.sin(hull1) * nx), a.y + r1 * (Math.cos(hull1) * uy + s * Math.sin(hull1) * ny)];
    const H2 = [b.x + r2 * (-Math.cos(hull2) * ux + s * Math.sin(hull2) * nx), b.y + r2 * (-Math.cos(hull2) * uy + s * Math.sin(hull2) * ny)];
    const hl = Math.hypot(H2[0] - H1[0], H2[1] - H1[1]) || 1;
    let wx = ux * (1 - full) + ((H2[0] - H1[0]) / hl) * full, wy = uy * (1 - full) + ((H2[1] - H1[1]) / hl) * full;
    const wl = Math.hypot(wx, wy) || 1; wx /= wl; wy /= wl;
    // tangents: along each circle at its attachment point, along the line at the waist
    const t1 = [s1 * ux - s * c1 * nx, s1 * uy - s * c1 * ny];
    const t2 = [s2 * ux + s * c2 * nx, s2 * uy + s * c2 * ny];
    // a bell: a short handle off the circle (it flares), a long one into the waist (it pinches slowly)
    const L1 = Math.hypot(M[0] - P1[0], M[1] - P1[1]), L2 = Math.hypot(P2[0] - M[0], P2[1] - M[1]);
    const out = pull * 0.62 * (1 - full) + full / 3, inn = pull * 1.25 * (1 - full) + full / 3;
    return { P1, P2, M, h1: [P1[0] + t1[0] * L1 * out, P1[1] + t1[1] * L1 * out], m1: [M[0] - wx * L1 * inn, M[1] - wy * L1 * inn],
      m2: [M[0] + wx * L2 * inn, M[1] + wy * L2 * inn], h2: [P2[0] - t2[0] * L2 * out, P2[1] - t2[1] * L2 * out] };
  };
  const L = side(1), R = side(-1);
  const p = (q) => `${f(q[0])} ${f(q[1])}`;
  // left side forward, right side back: in screen space (y down) this runs clockwise like the circles
  return `M${p(R.P1)}L${p(L.P1)}C${p(L.h1)} ${p(L.m1)} ${p(L.M)}C${p(L.m2)} ${p(L.h2)} ${p(L.P2)}` +
    `L${p(R.P2)}C${p(R.h2)} ${p(R.m2)} ${p(R.M)}C${p(R.m1)} ${p(R.h1)} ${p(R.P1)}Z`;
}

// a whole phrase: every node, and a neck wherever a node joins the next
export function chain(nodes, { waist = 0.3, waistOf = null, spread, pull } = {}) {
  let d = "";
  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    if (!a || !(a.r > 0.01)) continue;
    d += circle(a);
    const b = nodes[i + 1];
    if (b && b.r > 0.01 && a.join !== false) d += neck(a, b, waistOf ? waistOf(a, b, i) : waist, { spread, pull });
  }
  return d;
}

// the lehja mark, in its own 160 x 56 box: five nodes rising and falling like a spoken line,
// and the orange dot that stands apart (a question, an unclear yes). Measured from the brand artwork.
export const MARK = {
  w: 160, h: 56,
  nodes: [
    { x: 9, y: 34, r: 6.2 },
    { x: 38, y: 32, r: 9 },
    { x: 75, y: 17, r: 11.2, w: 0.92 },
    { x: 90, y: 39, r: 9.2 },
    { x: 122, y: 34.5, r: 7.6 },
  ],
  waists: [0.17, 0.2, 1, 0.16],
  dot: { x: 146, y: 34, r: 7 },
};
export function markPath(m = MARK) {
  return chain(m.nodes, { waistOf: (a, b, i) => m.waists[i] });
}
