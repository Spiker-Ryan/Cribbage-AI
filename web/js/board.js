// The scoreboard: a real cribbage board in plain wood. Two lanes run up the
// left, round the top, down the right, round the bottom and up the middle to
// the game hole: 120 holes a lane in groups of five, as on a continuous
// three-leg board. Each player has two pegs and leapfrogs: the back peg
// jumps past the front one by the points scored. Brass pegs are the
// computer's, steel pegs yours. It stands upright beside the table, and lies
// on its side, start at the left, when the screen is narrow.
import { el, svg } from './dom.js';

const W = 152, H = 606, D = 6.5, P = 10.5, G = 7, LEG = 39 * P + 7 * G;
const XL = 38, XM = 76, XR = 114, RT = 38, RB = 19;
const YT = 66.5, YB = YT + LEG, YCT = YT - 8, YCB = YB + 8;
const LANE = [1, 0];                         // you take the inner lane, the computer the outer
const LANE_X = [[XL - D, XR + D, XM - D], [XL + D, XR - D, XM + D]];
const KIND = ['steel', 'brass'];             // by player
const NAMES = ['You', 'Computer'];
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const narrow = matchMedia('(max-width: 900px)');
const along = (k) => k * P + Math.floor(k / 5) * G;

// where hole n (1-120) is for a player, on the upright board; 0 is a start
// hole (each lane has a front and a back one), 121 the game hole
function spot(player, n, back = false) {
  const lane = LANE[player];
  if (n <= 0) return [LANE_X[lane][0], YB + (back ? 28 : 16)];
  if (n >= 121) return [XM, YT - 16];
  const leg = Math.floor((n - 1) / 40), k = (n - 1) % 40;
  return [LANE_X[lane][leg], leg === 1 ? YT + along(k) : YB - along(k)];
}

// the grain, the same every time
function grain() {
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const lines = [];
  for (let i = 0; i < 26; i++) {
    let x = rnd() * W;
    const pts = [];
    for (let y = 0; y <= H; y += H / 6) { pts.push([x, y]); x += (rnd() - 0.5) * 5; }
    let d = `M${pts[0][0].toFixed(1)} 0`;
    for (let j = 1; j < pts.length; j++) {
      const [px, py] = pts[j - 1], [qx, qy] = pts[j];
      d += ` C${px.toFixed(1)} ${(py + H / 18).toFixed(1)} ${qx.toFixed(1)} ${(qy - H / 18).toFixed(1)} ${qx.toFixed(1)} ${qy.toFixed(1)}`;
    }
    const dark = rnd() > 0.3;
    lines.push(svg('path', { d, class: dark ? 'grain' : 'grain light',
      'stroke-opacity': (dark ? 0.12 + rnd() * 0.2 : 0.05 + rnd() * 0.1).toFixed(2),
      'stroke-width': (0.5 + rnd() * (dark ? 1.6 : 4)).toFixed(1) }));
  }
  return lines;
}

const stops = (...s) => s.map(([offset, color]) => svg('stop', { offset, 'stop-color': color }));

export class Board {
  constructor(svgEl, tallyEl) {
    this.svg = svgEl;
    this.at = [[0, 0], [0, 0]];
    this.timers = [null, null];
    const rows = [1, 0].map((p) => {
      const score = el('b', { class: 'score' }, '0');
      const plus = el('span', { class: 'plus', 'aria-hidden': 'true' });
      const crib = el('span', { class: 'crib-tag', hidden: true }, 'crib');
      const row = el('div', { class: `row ${KIND[p]}` },
        el('i', { class: `pegdot ${KIND[p]}`, 'aria-hidden': 'true' }), el('span', { class: 'name' }, NAMES[p]), crib, score, plus);
      return { p, row, score, plus, crib, shown: 0 };
    });
    this.label = el('p', { class: 'visually-hidden', 'aria-live': 'polite' });
    tallyEl.replaceChildren(...rows.map((r) => r.row), this.label);
    this.rows = [rows[1], rows[0]];              // by player
    this.draw(narrow.matches);
    narrow.addEventListener('change', (e) => this.draw(e.matches));
  }

  draw(sideways) {
    const T = sideways ? (x, y) => [H - y, x] : (x, y) => [x, y];
    this.T = T;
    const sv = this.svg;
    sv.setAttribute('viewBox', sideways ? `0 0 ${H} ${W}` : `0 0 ${W} ${H}`);
    sv.classList.toggle('sideways', sideways);
    const defs = svg('defs', {},
      svg('linearGradient', { id: 'cb-wood', gradientUnits: 'userSpaceOnUse', x1: 0, y1: 0, x2: W, y2: 0 },
        ...stops(['0', '#3e2415'], ['.28', '#5b3720'], ['.6', '#52311c'], ['1', '#3a2112'])),
      svg('radialGradient', { id: 'cb-hole', cx: '.45', cy: '.4', r: '.6' }, ...stops(['0', '#070302'], ['1', '#1f110a'])),
      svg('radialGradient', { id: 'cb-brass', cx: '.36', cy: '.32', r: '.75' }, ...stops(['0', '#fff6d6'], ['.4', '#e6b552'], ['1', '#8c5e12'])),
      svg('radialGradient', { id: 'cb-steel', cx: '.36', cy: '.32', r: '.75' }, ...stops(['0', '#ffffff'], ['.42', '#b9c0c7'], ['1', '#4d555c'])),
      svg('filter', { id: 'cb-blur', x: '-50%', y: '-50%', width: '200%', height: '200%' }, svg('feGaussianBlur', { stdDeviation: '1.1' })));
    const lane = (o, rt, rb, xr, xm) => svg('path', { class: 'groove',
      d: `M${XL + o} ${YB + 34} L${XL + o} ${YCT} A${rt} ${rt} 0 0 1 ${xr} ${YCT} L${xr} ${YCB} A${rb} ${rb} 0 0 1 ${xm} ${YCB} L${xm} ${YT - 4}` });
    const wood = svg('g', sideways ? { transform: `translate(${H} 0) rotate(90)` } : {},
      svg('rect', { width: W, height: H, rx: 13, fill: 'url(#cb-wood)' }),
      ...grain(),
      lane(-D, RT + D, RB + D, XR + D, XM - D), lane(D, RT - D, RB - D, XR - D, XM + D),
      svg('circle', { class: 'ring', cx: XM, cy: YT - 16, r: 6.2 }),
      svg('rect', { class: 'edge', x: 0.8, y: 0.8, width: W - 1.6, height: H - 1.6, rx: 12.4 }));

    // the holes, lit from above whichever way the board lies
    const holes = [];
    const hole = ([x, y], r = 2.3) => {
      const [X, Y] = T(x, y);
      holes.push(svg('circle', { class: 'rim', cx: X.toFixed(1), cy: (Y + 0.7).toFixed(1), r: r + 0.35 }),
                 svg('circle', { cx: X.toFixed(1), cy: Y.toFixed(1), r, fill: 'url(#cb-hole)' }));
    };
    for (const p of [0, 1]) {
      for (let n = 1; n <= 120; n++) hole(spot(p, n));
      hole(spot(p, 0, false)); hole(spot(p, 0, true));
    }
    hole(spot(0, 121), 2.7);
    for (let r = 0; r < 2; r++) for (let i = 0; i < 9; i++) hole([22 + i * 13.5, H - 27 + r * 11], 1.8);

    // two pegs a player: [front, back]
    this.pegs = [0, 1].map((p) => [0, 1].map(() => svg('g', { class: `peg ${KIND[p]}` },
      svg('circle', { class: 'lit', r: 10 }),
      svg('circle', { class: 'shade', cx: 1.3, cy: 2, r: 5.6, filter: 'url(#cb-blur)' }),
      svg('circle', { class: 'head', r: 5.4, fill: `url(#cb-${KIND[p]})` }))));
    sv.replaceChildren(defs, wood, ...holes, ...this.pegs.flat());
    for (const p of [0, 1]) this.placePair(p, true);
  }

  place(g, xy, instant) {
    const [X, Y] = this.T(...xy);
    g.classList.toggle('instant', instant || calm.matches);
    g.style.transform = `translate(${X.toFixed(1)}px, ${Y.toFixed(1)}px)`;
  }

  placePair(p, instant) {
    const [front, back] = this.pegs[p];
    this.place(front, spot(p, this.at[p][0], false), instant);
    this.place(back, spot(p, this.at[p][1], true), instant);
    front.classList.remove('back');
    back.classList.add('back');
  }

  reset() {
    this.at = [[0, 0], [0, 0]];
    for (const p of [0, 1]) {
      this.placePair(p, true);
      const r = this.rows[p];
      r.shown = 0;
      r.score.textContent = '0';
      r.plus.classList.remove('show');
      this.pegs[p].forEach((g) => g.classList.remove('flash'));
    }
  }

  // scores by player; dealer is whoever deals this round (or null)
  set(scores, dealer) {
    for (const p of [0, 1]) {
      const s = scores[p];
      if (s < this.at[p][0]) this.reset();
      if (s !== this.at[p][0]) {
        const gained = s - this.at[p][0];
        const [front, back] = this.pegs[p];
        this.pegs[p] = [back, front];          // the back peg leaps ahead
        this.at[p] = [s, this.at[p][0]];
        this.placePair(p, false);
        this.count(this.rows[p], s);
        this.bump(p, gained);
      }
      this.rows[p].crib.hidden = dealer !== p;
    }
    const said = `Score: you ${scores[0]}, the computer ${scores[1]}.`;
    if (this.label.textContent !== said) this.label.textContent = said;
  }

  // +n beside the score, and a ring round the peg that moved
  bump(p, gained) {
    const r = this.rows[p], peg = this.pegs[p][0];
    r.plus.textContent = `+${gained}`;
    r.plus.classList.remove('show');
    peg.classList.remove('flash');
    void r.plus.getBoundingClientRect();
    r.plus.classList.add('show');
    peg.classList.add('flash');
    clearTimeout(this.timers[p]);
    this.timers[p] = setTimeout(() => { r.plus.classList.remove('show'); peg.classList.remove('flash'); }, 2200);
  }

  // the number runs up to the new score
  count(row, to) {
    const from = row.shown;
    row.shown = to;
    if (calm.matches || to < from) { row.score.textContent = String(to); return; }
    const start = performance.now(), span = 520;
    const tick = (now) => {
      if (row.shown !== to) return;
      const t = Math.min(1, (now - start) / span);
      row.score.textContent = String(Math.round(from + (to - from) * (1 - (1 - t) ** 3)));
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    // a hidden tab draws no frames: make sure it lands all the same
    setTimeout(() => { if (row.shown === to) row.score.textContent = String(to); }, span + 80);
  }
}
