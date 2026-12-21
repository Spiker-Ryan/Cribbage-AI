// "Inside the machine": the computer's last decision. The net's layers with
// the signal running through them, what the simulation found, and how its
// own estimate of its chances has moved through the game. Everything shown
// is read from the decision itself - the inputs it saw, every unit's value
// and the weights between them.
import { THROW, VALUES } from './cards.js';
import { cardText, cardsText, el, svg } from './dom.js';
import { describeInput } from './features.js';

const W = 700, H = 490, S = 3;   // the picture's own size, and its pixels per unit
const UP = [92, 207, 187], DOWN = [255, 127, 94], BRASS = [220, 174, 88], IVORY = [243, 237, 224];
const RANKS = VALUES.map((v) => (v === '10' ? 'T' : v));
const SUIT = ['♠', '♥', '♦', '♣'];
const MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const signed = (x, d = 2) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(d)}`;
const clamp = (x) => Math.max(0, Math.min(1, x));
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

// which option it chose, and the chance of winning the simulation gave it
function chosenOf(x) {
  const pick = x.kind === 'play' ? x.net.slots.indexOf(x.sim ? x.sim.slot : x.net.best) : (x.sim ? x.sim.split : x.net.choice);
  return Math.max(0, pick);
}

function winOf(x) {
  const s = x.sim;
  if (!s) return null;
  const hit = x.kind === 'play' ? s.options.find((o) => o.slot === s.slot) : s.stats.find((t) => t.split === s.split);
  return hit ? hit.win : null;
}

const lockIcon = () => svg('svg', { class: 'icon lock', 'aria-hidden': 'true' }, svg('use', { href: '#i-lock' }));

// Every decision is kept, by deal. While a deal is in play its decisions are
// sealed: the panel shows the network running, but nothing it read or
// concluded, since that would show you its cards. Once the deal's hands and
// crib have been counted it opens, and when the game ends all of it does.
export class Panel {
  constructor(root) {
    this.root = root;
    this.models = null;
    this.tab = 'net';
    this.decisions = [];    // { explain, round, sealed, p }
    this.at = -1;           // the decision on show
    this.follow = true;     // move to each new decision as it comes
    this.over = false;
    this.headline = el('h2', {}, 'Waking up');
    this.status = el('span', {}, 'Inside the machine');
    this.beliefBox = el('div', { class: 'belief', 'aria-live': 'off' });
    this.nav = el('nav', { class: 'decisions', 'aria-label': 'Its decisions', hidden: true });
    this.nav.addEventListener('keydown', (e) => {
      if (!e.target.closest('.steps')) return;
      const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (d) { e.preventDefault(); this.go(this.at + d); }
    });
    this.body = el('div');
    this.wide = false;
    this.closeBtn = el('button', { class: 'btn small ghost wide-close', type: 'button', hidden: true, onclick: () => this.setWide(false) },
      svg('svg', { class: 'icon', 'aria-hidden': 'true' }, svg('use', { href: '#i-shrink' })), 'Back to the table');
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && this.wide && !document.querySelector('dialog[open]')) this.setWide(false); });
    root.replaceChildren(this.closeBtn,
      el('div', { class: 'mind-head' },
        el('div', { class: 'eyebrow' }, el('span', { class: 'live', 'aria-hidden': 'true' }), this.status),
        this.headline, this.beliefBox),
      this.nav, this.body);
    this.body.replaceChildren(el('div', { class: 'idle' },
      el('p', {}, 'Loading its two neural networks: about 3.5 MB, once.'), el('div', { class: 'skeleton' })));
    this.drawBelief();
  }

  ready(models) { this.models = models; }

  clear() {
    this.decisions = [];
    this.at = -1;
    this.follow = true;
    this.over = false;
    this.explain = null;
    this.sealed = false;
    this.stop();
    this.status.textContent = 'Inside the machine';
    this.headline.textContent = 'Waiting for its first move';
    this.drawBelief();
    this.renderNav();
    this.body.replaceChildren(el('div', { class: 'idle' },
      el('p', {}, 'Each time the computer throws or plays, its network runs here. What it saw and why stay sealed until the deal’s hands ',
        'and crib have been counted, so nothing here gives its cards away.'),
      el('p', {}, 'Then the deal opens: the numbers its network read, the signal through every layer, and what thousands of simulated ',
        'games said about each choice. When the game ends, you can step through every decision it made.'),
      el('div', { class: 'skeleton' })));
  }

  thinking(on) {
    this.root.classList.toggle('thinking', on);
    this.status.textContent = on ? 'Thinking' : this.over ? 'The whole game, decision by decision' : 'Inside the machine';
  }

  // its chance at the last decision you are allowed to see
  lastBelief() {
    for (let i = this.decisions.length - 1; i >= 0; i--) {
      const d = this.decisions[i];
      if (!d.sealed && d.p != null) return d.p;
    }
    return null;
  }

  add(explain, round) {
    this.decisions.push({ explain, round, sealed: !this.over, p: winOf(explain) });
    if (this.follow) { this.at = this.decisions.length - 1; this.update(true); }
    else { this.renderNav(); this.drawBelief(); }
  }

  // the deal's hands and crib have been shown, so its decisions can be too
  open(round) {
    const first = this.decisions.findIndex((d) => d.round === round && d.sealed);
    if (first < 0) return;
    for (const d of this.decisions) if (d.round === round) d.sealed = false;
    if (this.follow || this.decisions[this.at]?.round === round) this.at = first;
    this.update(true);
  }

  // the game is over: everything opens, from its first decision
  review() {
    if (this.over) return;
    this.over = true;
    this.follow = false;
    for (const d of this.decisions) d.sealed = false;
    this.root.classList.remove('thinking');
    this.status.textContent = 'The whole game, decision by decision';
    if (this.decisions.length) this.at = 0;
    this.update(false);
  }

  go(i) {
    if (i < 0 || i >= this.decisions.length) return;
    this.at = i;
    this.follow = !this.over && i === this.decisions.length - 1;
    this.update(true);
    this.nav.querySelector('[aria-current=step]')?.focus({ preventScroll: true });
  }

  focus() {
    this.root.scrollIntoView({ behavior: calm.matches ? 'auto' : 'smooth', block: 'start' });
    this.nav.querySelector('[aria-current=step]')?.focus({ preventScroll: true });
  }

  // "Throw", or "Play 3": its third card of the deal
  label(i) {
    const d = this.decisions[i];
    if (d.explain.kind === 'discard') return 'Throw';
    let n = 0;
    for (let j = 0; j <= i; j++) if (this.decisions[j].round === d.round && this.decisions[j].explain.kind === 'play') n++;
    return `Play ${n}`;
  }

  update(animate) {
    const d = this.decisions[this.at];
    this.stop();
    this.explain = d ? d.explain : null;
    this.sealed = !!d?.sealed;
    if (d) this.pick = this.chosen = chosenOf(d.explain);
    this.drawBelief();
    this.renderNav();
    if (!d) return;
    const what = d.explain.kind === 'discard' ? 'Its throw' : this.label(this.at);
    this.headline.textContent = this.sealed ? `${what}, sealed` : `${what}, deal ${d.round}`;
    this.render();
    if (animate && (this.sealed || this.tab === 'net') && !calm.matches) this.animate(300);
  }

  renderNav() {
    const d = this.decisions;
    this.nav.hidden = !d.length;
    if (!d.length) { this.nav.replaceChildren(); return; }
    const cur = d[this.at];
    const rounds = [...new Set(d.map((x) => x.round))];
    const ri = rounds.indexOf(cur.round);
    const first = (r) => d.findIndex((x) => x.round === r);
    const steps = [];
    d.forEach((x, i) => {
      if (x.round !== cur.round) return;
      steps.push(el('button', {
        type: 'button', class: `step${x.sealed ? ' sealed' : ''}`, 'aria-current': i === this.at ? 'step' : null,
        tabindex: i === this.at ? '0' : '-1', 'aria-label': `${this.label(i)}${x.sealed ? ', sealed until the count' : ''}`,
        onclick: () => this.go(i),
      }, x.sealed ? lockIcon() : null, this.label(i)));
    });
    const sealedDeal = d.some((x) => x.round === cur.round && x.sealed);
    const arrow = (text, label, to) => el('button', { type: 'button', class: 'btn small quiet arrow', 'aria-label': label,
                                                       disabled: to == null, onclick: () => this.go(first(to)) }, text);
    this.nav.replaceChildren(
      el('div', { class: 'deal-step' },
        arrow('‹', 'Previous deal', rounds[ri - 1]),
        el('span', { class: 'deal-name' }, `Deal ${cur.round}`,
          el('small', {}, sealedDeal ? 'sealed till the count' : this.over ? 'the game is over' : 'opened')),
        arrow('›', 'Next deal', rounds[ri + 1]),
        !this.follow && !this.over
          ? el('button', { type: 'button', class: 'btn small latest', onclick: () => this.go(d.length - 1) }, 'Back to now') : null),
      el('div', { class: 'steps', role: 'group', 'aria-label': `Its decisions in deal ${cur.round}` }, steps));
  }

  // its chance of winning, after each simulated decision you may see
  drawBelief() {
    const b = this.decisions.filter((d) => !d.sealed && d.p != null);
    const cur = this.decisions[this.at];
    const shown = cur && !cur.sealed && cur.p != null ? cur : b.at(-1);
    const w = 168, h = 40;
    const parts = [svg('line', { class: 'mid', x1: 0, x2: w, y1: h / 2, y2: h / 2 })];
    if (b.length) {
      const x = (i) => (b.length === 1 ? w : (i * w) / (b.length - 1));
      const y = (p) => h - p * h;
      b.forEach((pt, i) => { if (i && pt.round !== b[i - 1].round) parts.push(svg('line', { class: 'deal', x1: x(i), x2: x(i), y1: 0, y2: h })); });
      const line = b.map((pt, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(pt.p).toFixed(1)}`).join(' ');
      if (b.length > 1) parts.push(svg('path', { class: 'area', d: `${line} L${w} ${h} L0 ${h} Z` }), svg('path', { class: 'line', d: line }));
      parts.push(svg('circle', { class: 'now', cx: x(b.length - 1), cy: y(b.at(-1).p), r: 3 }));
      const ci = b.indexOf(shown);
      if (ci >= 0 && ci < b.length - 1) parts.push(svg('circle', { class: 'at', cx: x(ci), cy: y(shown.p), r: 4.5 }));
    }
    const sealedSince = this.decisions.some((d) => d.sealed);
    const k = shown && shown !== b.at(-1) ? 'Its chance, then' : sealedSince && b.length ? 'Its chance, at the last count' : 'Its chance of winning';
    this.beliefBox.replaceChildren(
      el('span', { class: 'k' }, k),
      el('span', { class: 'v' }, shown ? `${Math.round(100 * shown.p)}` : '—', shown ? el('small', {}, '%') : null),
      svg('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img',
                   'aria-label': shown ? `It gave itself a ${Math.round(100 * shown.p)}% chance of winning.` : 'No estimate to show yet: sealed until the count.' },
        ...parts));
  }

  // the panel opened out over the table, so the network can be drawn big
  setWide(on) {
    if (this.wide === on) return;
    this.wide = on;
    this.root.classList.toggle('wide', on);
    document.body.classList.toggle('mind-wide', on);
    this.closeBtn.hidden = !on;
    if (this.explain) { this.render(); if (on && this.tab === 'net' && !calm.matches) this.animate(300); }
    (on ? this.closeBtn : this.root.querySelector('.enlarge'))?.focus({ preventScroll: true });
    if (on) this.root.scrollTop = 0;
  }

  wideButton() {
    return el('button', { class: 'btn small quiet enlarge', type: 'button', 'aria-pressed': String(this.wide), onclick: () => this.setWide(!this.wide) },
      svg('svg', { class: 'icon', 'aria-hidden': 'true' }, svg('use', { href: this.wide ? '#i-shrink' : '#i-grow' })),
      this.wide ? 'Smaller' : 'Make it big');
  }

  listen() {
    this.canvas.addEventListener('pointermove', (e) => this.hover(e));
    this.canvas.addEventListener('pointerdown', (e) => this.hover(e));
    this.canvas.addEventListener('pointerleave', () => { this.tip.hidden = true; });
  }

  runButton() {
    return el('button', { class: 'btn small', type: 'button', onclick: () => this.animate(650) },
      svg('svg', { class: 'icon', 'aria-hidden': 'true' }, svg('use', { href: '#i-play' })), 'Run the signal');
  }

  render() {
    const x = this.explain;
    if (!x) return;
    this.stop();
    if (this.sealed) { this.renderSealed(x); return; }
    const tabs = [['net', 'Neural network'], ['sim', 'Simulation'], ['findings', 'Findings']];
    const tablist = el('div', { class: 'tabs', role: 'tablist', 'aria-label': 'What to show' }, tabs.map(([key, text]) =>
      el('button', { role: 'tab', type: 'button', 'aria-selected': String(this.tab === key), tabindex: this.tab === key ? '0' : '-1',
                     onclick: () => { this.tab = key; this.render(); if (key === 'net' && !calm.matches) this.animate(300); } }, text)));
    tablist.addEventListener('keydown', (e) => {
      const i = tabs.findIndex(([k]) => k === this.tab), d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (!d) return;
      this.tab = tabs[(i + d + tabs.length) % tabs.length][0];
      this.render();
      this.body.querySelector('[role=tab][aria-selected=true]')?.focus();
    });
    this.body.replaceChildren(
      el('p', { class: 'summary' }, ...this.summary(x)),
      tablist,
      el('div', { role: 'tabpanel' }, this.tab === 'net' ? this.netTab(x) : this.tab === 'sim' ? this.simTab(x) : findings()));
    if (this.tab === 'net') this.draw();
  }

  // the network running on a decision you may not see yet: its hidden
  // layers as they fired, with what it read and what it concluded covered
  renderSealed(x) {
    this.canvas = el('canvas', { width: W * S, height: H * S, role: 'img',
      'aria-label': 'Its network running on this decision. What it read and what it concluded are covered until the count.' });
    this.tip = el('div', { class: 'tip', hidden: true });
    this.listen();
    this.body.replaceChildren(el('div', { class: 'net-view' },
      el('div', { class: 'net-pic' },
        el('div', { class: 'viz sealed o3' }, this.canvas, this.tip),
        el('div', { class: 'viz-bar o4' }, el('div', { class: 'row' }, this.runButton(), this.wideButton()),
          el('div', { class: 'legend' }, el('span', {}, lockIcon(), 'inputs and outputs covered')))),
      el('div', { class: 'net-side' },
        el('p', { class: 'summary o1' }, el('strong', {}, x.kind === 'discard' ? 'It has thrown two cards.' : 'It has played.'),
          ' Why stays sealed until this deal’s hands and crib have been counted: its reasons would show you its cards.'),
        el('p', { class: 'explain o5' }, 'This is its network on this decision, for real: every unit lit here fired. ',
          x.kind === 'discard' ? 'It ran once for each of the 15 ways to throw two cards, then simulated the best of them.'
            : 'It ran once for each card it could play, then simulated the closest calls.',
          ' Hover over a hidden unit to see how hard it fired.'),
        el('details', { class: 'how-wrap o6' }, el('summary', {}, 'My findings so far'), findings(false)))));
    this.draw();
  }

  summary(x) {
    const edge = (e, err) => el('span', { class: 'edge' }, `${signed(100 * e, 1)} points`);
    if (x.kind === 'discard') {
      const thrown = THROW[x.sim.split].map((i) => x.hand[i]);
      const netThrown = THROW[x.net.choice].map((i) => x.hand[i]);
      const out = [el('strong', {}, 'It threw ', ...cardsText(thrown)), ` into ${x.isDealer ? 'its own' : 'your'} crib. `];
      const best = x.sim.stats.find((s) => s.split === x.sim.split);
      if (x.sim.split !== x.net.choice)
        out.push('Its discard net liked ', ...cardsText(netThrown), ` better, but over ${x.sim.deals} imagined deals this throw won `,
                 edge(best.edge), ` of win rate more (± ${(100 * best.error).toFixed(1)}).`);
      else out.push(`Its net and ${x.sim.deals} imagined deals agreed: this throw won ${pct(best.win)} of them.`);
      return out;
    }
    const played = x.sim ? x.kept[x.sim.slot] : x.kept[x.net.best];
    const out = [el('strong', {}, 'It played ', cardText(played)), '. '];
    if (!x.sim) return [...out, 'Every card it could play was the same rank, so there was nothing to weigh.'];
    const chosen = x.sim.options.find((o) => o.slot === x.sim.slot);
    const netCard = x.kept[x.sim.netSlot];
    if (played % 13 !== netCard % 13)
      out.push('Its net preferred ', cardText(netCard), `, but across ${x.sim.hands} hands it imagined you holding, `,
               cardText(played), ' won ', edge(chosen.edge), ` of win rate more (± ${(100 * chosen.error).toFixed(1)}).`);
    else out.push(`Its net and ${x.sim.hands} imagined hands agreed. With this card it won ${pct(chosen.win)} of the simulated games.`);
    return out;
  }

  // ---- the network --------------------------------------------------

  netTab(x) {
    let options;
    const tag = (text) => el('span', { class: 'picked' }, text);
    if (x.kind === 'play') {
      const best = x.net.slots.indexOf(x.net.best);
      options = x.net.slots.map((slot, j) => el('button', {
        type: 'button', 'aria-pressed': String(this.pick === j), onclick: () => { this.pick = j; this.render(); },
      }, cardText(x.kept[slot]), el('span', { class: 'tag' }, `${signed(x.net.values[j])} pts`),
        j === this.chosen ? tag('played') : j === best ? tag('net') : null));
    } else {
      const order = [...x.net.totals.keys()].sort((a, b) => x.net.totals[b] - x.net.totals[a]);
      options = order.map((s) => el('button', {
        type: 'button', 'aria-pressed': String(this.pick === s), onclick: () => { this.pick = s; this.render(); },
        'aria-label': `throw ${THROW[s].map((i) => cardTextPlain(x.hand[i])).join(' and ')}, worth ${x.net.totals[s].toFixed(1)}`,
      }, ...cardsText(THROW[s].map((i) => x.hand[i])), el('span', { class: 'tag' }, signed(x.net.totals[s], 1)),
        s === this.chosen ? tag('thrown') : s === x.net.choice ? tag('net') : null));
    }
    const what = x.kind === 'play'
      ? 'Which card? The net runs once for every card it could play. Pick one to see the signal it made.'
      : 'Which throw? The discard net runs once for each of the 15 ways to throw two cards. Pick one to see it.';
    this.canvas = el('canvas', { width: W * S, height: H * S, role: 'img',
      'aria-label': `The ${x.kind === 'play' ? 'pegging' : 'discard'} network for the option shown: inputs on the left, hidden layers, outputs on the right.` });
    this.tip = el('div', { class: 'tip', hidden: true });
    this.listen();
    const outs = this.outputs(x);
    outs.classList.add('o5');
    return el('div', { class: 'net-view' },
      el('div', { class: 'net-pic' },
        el('div', { class: 'viz o3' }, this.canvas, this.tip),
        el('div', { class: 'viz-bar o4' },
          el('div', { class: 'row' }, this.runButton(), this.wideButton()),
          el('div', { class: 'legend' },
            el('span', {}, el('i', { class: 'up' }), 'pushes up'),
            el('span', {}, el('i', { class: 'down' }), 'pushes down'),
            el('span', {}, el('i', { class: 'unit' }), 'unit firing')))),
      el('div', { class: 'net-side' },
      el('p', { class: 'explain o1' }, what),
      el('div', { class: 'choices o2' }, options),
      outs,
      el('p', { class: 'explain o6' }, x.kind === 'play'
        ? 'Left, the 304 numbers it reads, grouped by meaning; lit squares are on. Then three hidden layers of 256, 256 and 128 units, and two outputs. '
          + 'Lines are the strongest pushes from one layer to the next. Hover over anything to see what it is.'
        : 'Left, the 104 numbers it reads: one square per card kept, one per card thrown. Then two hidden layers of 128 units, '
          + 'and two outputs: what the hand will count, and what the crib will. Hover over anything to see what it is.')));
  }

  outputs(x) {
    let boxes;
    if (x.kind === 'play') {
      const [take, give] = x.net.outs[this.pick];
      boxes = [['points it expects to win from here', take.toFixed(2)], ['points it expects to give up', give.toFixed(2)], ['worth of this card', signed(take - give)]];
    } else {
      const [hand, crib] = x.net.outs[this.pick];
      boxes = [['the hand will count', hand.toFixed(2)], [`the crib will count (${x.isDealer ? 'its' : 'yours'})`, crib.toFixed(2)],
               [`worth: hand ${x.isDealer ? '+' : '−'} crib`, x.net.totals[this.pick].toFixed(2)]];
    }
    return el('div', { class: 'outputs' }, boxes.map(([k, v], i) => el('div', { class: i === 2 ? 'total' : '' }, el('b', {}, v), k)));
  }

  key() { return `${this.explain.kind}:${this.pick}:${this.explain.legal || this.explain.hand}`; }

  // where every input and unit sits, and the values to draw
  layout() {
    const x = this.explain;
    const nodes = [], sections = [];
    let layerValues, net, width, header;
    if (x.kind === 'play') {
      net = this.models.nets[this.models.manifest.pegging];
      width = net.width;
      const cap = x.net.layers[this.pick];
      const inputs = new Map(cap.inputs.map((i, j) => [i, cap.values[j]]));
      layerValues = cap.layers;
      const cell = 15, x0 = 16;
      let y = 36;
      const grid = (title, start, cols, rows, cw = cell, ch = cell) => {
        sections.push({ title, x: x0, y });
        y += 13;
        for (let r = 0; r < rows; r++)
          for (let c = 0; c < cols; c++) {
            const i = start + r * cols + c;
            nodes.push({ layer: 0, i, x: x0 + c * cw + cw / 2, y: y + r * ch + ch / 2, w: cw - 2, h: ch - 2, value: inputs.get(i) || 0 });
          }
        y += rows * ch + 8;
      };
      grid('My hand', 0, 13, 1);
      grid('Card it might play', 13, 13, 1);
      grid('Cards it has seen', 26, 13, 1);
      grid('The pile, oldest first', 39, 13, 8);
      grid('The count, 0–31', 143, 16, 2);
      grid('Your cards left · it deals', 175, 6, 1);
      grid('Points needed: it · you · after its hand', 181, 40, 3, 4.9, 9);
      grid('Shares of 121 · its hand', 301, 3, 1);
      header = { x: x0, y: 30, cell };
    } else {
      net = this.models.nets.discard;
      width = 104;
      const keep = THROW[this.pick];
      const kept = x.hand.filter((_, i) => !keep.includes(i)), thrown = keep.map((i) => x.hand[i]);
      const inputs = new Map([...kept.map((c) => [c, 1]), ...thrown.map((c) => [52 + c, 1])]);
      layerValues = x.net.layers[this.pick];
      const cell = 15, x0 = 34;
      let y = 70;
      for (const [title, base] of [['Cards it keeps', 0], ['Cards it throws', 52]]) {
        sections.push({ title, x: x0, y });
        y += 13;
        for (let s = 0; s < 4; s++)
          for (let r = 0; r < 13; r++) {
            const i = base + s * 13 + r;
            nodes.push({ layer: 0, i, x: x0 + r * cell + cell / 2, y: y + s * cell + cell / 2, w: cell - 2, h: cell - 2,
                         value: inputs.get(i) || 0, suit: s });
          }
        y += 4 * cell + 26;
      }
      header = { x: x0, y: 64, cell, suits: true };
    }
    const columns = layerValues.length;
    const xs = x.kind === 'play' ? [292, 410, 528, 642] : [330, 478, 640];
    layerValues.forEach((vals, l) => {
      const last = l === columns - 1;
      const cols = last ? 1 : 8, rows = Math.ceil(vals.length / cols);
      const gap = last ? 76 : Math.min(12, 400 / rows);
      const top = H / 2 - (rows * gap) / 2 + 8;
      const max = Math.max(...vals.map(Math.abs), 1e-9);
      for (let u = 0; u < vals.length; u++) {
        const c = u % cols, r = Math.floor(u / cols);
        nodes.push({ layer: l + 1, i: u, x: xs[l] - ((cols - 1) * gap) / 2 + c * gap, y: top + r * gap + gap / 2,
                     r: last ? 17 : gap * 0.34, value: vals[u], level: vals[u] / max, out: last });
      }
    });
    const titles = x.kind === 'play' ? ['Layer 1 · 256', 'Layer 2 · 256', 'Layer 3 · 128', 'Out'] : ['Layer 1 · 128', 'Layer 2 · 128', 'Out'];
    const edge = Math.max(...nodes.filter((n) => n.layer === 0).map((n) => n.x + n.w / 2)) + 6;
    return { nodes, sections, net, width, titles, xs, edge, header, layers: columns };
  }

  // the strongest pushes from each layer into the next
  links(L) {
    const byLayer = (l) => L.nodes.filter((n) => n.layer === l);
    const links = [];
    const layers = L.net.layers;
    for (let l = 0; l < layers.length; l++) {
      const from = byLayer(l), to = byLayer(l + 1), { in: n, w } = layers[l];
      const found = [];
      for (const a of from) {
        if (!a.value) continue;
        for (const b of to) {
          if (!b.out && b.value <= 0) continue;
          const c = a.value * w[b.i * n + a.i];
          if (c) found.push({ a, b, c, l });
        }
      }
      found.sort((p, q) => Math.abs(q.c) - Math.abs(p.c));
      const keep = found.slice(0, l === layers.length - 1 ? 24 : 40);
      const max = Math.max(...keep.map((k) => Math.abs(k.c)), 1e-9);
      for (const k of keep) {
        const ax = l === 0 ? L.edge : k.a.x + k.a.r, bx = k.b.x - (k.b.r || 0);
        links.push({ ...k, s: Math.abs(k.c) / max, ax, ay: k.a.y, bx, by: k.b.y, len: Math.hypot(bx - ax, k.b.y - k.a.y) * 1.12 });
      }
    }
    return links;
  }

  // progress runs from 0 (nothing yet) through one unit per layer
  draw(progress = Infinity) {
    if (!this.canvas) return;
    const ctx = this.canvas.getContext('2d');
    const k = this.key();
    if (this.Lkey !== k) { this.L = this.layout(); this.linkList = this.links(this.L); this.Lkey = k; }
    const L = this.L;
    ctx.setTransform(S, 0, 0, S, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.textBaseline = 'alphabetic';

    // titles, ranks and suits
    ctx.font = `600 9.5px ${MONO}`;
    ctx.fillStyle = '#9aa09c';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0.6px';
    for (const s of L.sections) ctx.fillText(s.title.toUpperCase(), s.x - 1, s.y + 9);
    L.titles.forEach((t, j) => { const u = t.toUpperCase(); ctx.fillText(u, L.xs[j] - ctx.measureText(u).width / 2, 24); });
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
    const h = L.header;
    ctx.font = `9px ${MONO}`;
    ctx.fillStyle = '#6f7571';
    RANKS.forEach((r, j) => ctx.fillText(r, h.x + j * h.cell + 4.5, h.y - 2));
    if (h.suits) L.nodes.filter((n) => n.layer === 0 && n.i % 13 === 0).forEach((n) => {
      ctx.fillStyle = n.suit === 1 || n.suit === 2 ? '#ff6b74' : '#b9b4a8';
      ctx.fillText(SUIT[n.suit], n.x - 22, n.y + 3);
    });

    // links, glowing, each layer's drawn out as the signal crosses it
    ctx.globalCompositeOperation = 'lighter';
    for (const k of this.linkList) {
      if (this.sealed && k.l === 0) continue;
      const t = progress === Infinity ? 1 : clamp((progress - k.l - 0.25) / 0.75);
      if (!t) continue;
      const rgb = k.c > 0 ? UP : DOWN;
      const mx = (k.ax + k.bx) / 2;
      ctx.strokeStyle = rgba(rgb, 0.1 + 0.55 * k.s);
      ctx.lineWidth = 0.6 + 1.9 * k.s;
      ctx.setLineDash(t < 1 ? [k.len * t, k.len + 1] : []);
      ctx.beginPath();
      ctx.moveTo(k.ax, k.ay);
      ctx.bezierCurveTo(mx, k.ay, mx, k.by, k.bx, k.by);
      ctx.stroke();
      if (t > 0 && t < 1 && k.s > 0.35) {
        const u = 1 - t, px = u * u * u * k.ax + 3 * u * u * t * mx + 3 * u * t * t * mx + t * t * t * k.bx;
        const py = u * u * u * k.ay + 3 * u * u * t * k.ay + 3 * u * t * t * k.by + t * t * t * k.by;
        ctx.fillStyle = rgba(rgb, 0.9);
        ctx.beginPath();
        ctx.arc(px, py, 1.2 + 1.6 * k.s, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
    ctx.setLineDash([]);
    ctx.globalCompositeOperation = 'source-over';

    for (const n of L.nodes) {
      if (n.layer === 0) {
        const t = progress === Infinity ? 1 : clamp(progress / 0.4);
        const on = this.sealed ? 0 : Math.min(1, Math.abs(n.value)) * t;
        ctx.shadowBlur = on > 0.5 ? 6 : 0;
        ctx.shadowColor = rgba(IVORY, 0.6);
        ctx.fillStyle = on ? rgba(IVORY, 0.3 + 0.7 * on) : '#181c21';
        ctx.fillRect(n.x - n.w / 2, n.y - n.h / 2, n.w, n.h);
        continue;
      }
      const t = progress === Infinity ? 1 : clamp((progress - n.layer + 0.1) / 0.5);
      if (n.out) {
        ctx.shadowBlur = 18 * t;
        ctx.shadowColor = rgba(BRASS, 0.7);
        const g = ctx.createRadialGradient(n.x - 5, n.y - 6, 2, n.x, n.y, n.r);
        g.addColorStop(0, rgba([255, 233, 181], 0.3 + 0.7 * t));
        g.addColorStop(1, rgba([176, 122, 40], 0.3 + 0.7 * t));
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, 2 * Math.PI);
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.fillStyle = '#1b1407';
        ctx.font = `700 11px ${MONO}`;
        const v = t && !this.sealed ? n.value.toFixed(2) : '';
        ctx.fillText(v, n.x - ctx.measureText(v).width / 2, n.y + 4);
        ctx.fillStyle = '#b9b4a8';
        ctx.font = `10px ${MONO}`;
        const name = this.explain.kind === 'play' ? ['takes', 'gives'][n.i] : ['hand', 'crib'][n.i];
        ctx.fillText(name, n.x - ctx.measureText(name).width / 2, n.y + n.r + 14);
        continue;
      }
      const a = n.value > 0 ? Math.min(1, n.level) * t : 0;
      ctx.shadowBlur = a > 0.45 ? 10 * a : 0;
      ctx.shadowColor = rgba(BRASS, 0.85);
      ctx.fillStyle = a ? rgba(BRASS, 0.2 + 0.8 * a) : '#1b1f24';
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.shadowBlur = 0;
  }

  stop() { if (this.anim) cancelAnimationFrame(this.anim); this.anim = null; }

  animate(per = 650) {
    if (!this.canvas || !this.explain) return;
    this.stop();
    const start = performance.now();
    const layers = (this.Lkey === this.key() ? this.L : this.layout()).layers;
    const frame = (now) => {
      const p = (now - start) / per;
      if (p > layers + 0.6) { this.draw(); this.anim = null; return; }
      this.draw(p);
      this.anim = requestAnimationFrame(frame);
    };
    this.anim = requestAnimationFrame(frame);
  }

  hover(e) {
    if (!this.L) return;
    const box = this.canvas.getBoundingClientRect();
    const mx = ((e.clientX - box.left) / box.width) * W, my = ((e.clientY - box.top) / box.height) * H;
    let best = null, dist = 9;
    for (const n of this.L.nodes) {
      if (this.sealed && (n.layer === 0 || n.out)) continue;
      const d = n.layer === 0 ? Math.max(Math.abs(n.x - mx) - n.w / 2, Math.abs(n.y - my) - n.h / 2) : Math.hypot(n.x - mx, n.y - my) - n.r;
      if (d < dist) { dist = d; best = n; }
    }
    if (!best) { this.tip.hidden = true; return; }
    this.tip.hidden = false;
    this.tip.replaceChildren(...(this.sealed ? this.describeSealed(best) : this.describe(best)));
    const left = Math.min(e.clientX - box.left + 14, box.width - 290);
    this.tip.style.left = `${Math.max(4, left)}px`;
    this.tip.style.top = `${Math.min(e.clientY - box.top + 14, box.height - 40)}px`;
  }

  inputName(i) {
    if (this.explain.kind === 'play') return describeInput(this.L.width, i).text;
    const c = i % 52;
    return `${i < 52 ? 'keeps' : 'throws'} ${RANKS[c % 13].replace('T', '10')}${SUIT[Math.floor(c / 13)]}\uFE0E`;
  }

  // while the deal is in play: how hard a hidden unit fired, and nothing it read
  describeSealed(n) {
    return [el('b', {}, `Layer ${n.layer}, unit ${n.i}`), el('br'),
      el('span', { class: 'num' }, n.value > 0 ? `firing ${n.value.toFixed(3)}` : 'silent: the ReLU cut it to 0'), el('br'),
      'What pushed it opens after the count.'];
  }

  describe(n) {
    const x = this.explain;
    if (n.layer === 0) return [el('b', {}, this.inputName(n.i)), el('br'), el('span', { class: 'num' }, `input ${n.i} · ${n.value ? n.value.toFixed(2) : 'off'}`)];
    const layers = this.L.net.layers;
    const head = n.out ? (x.kind === 'play' ? ['Points it expects to win', 'Points it expects to give up'][n.i] : ['Hand points', 'Crib points'][n.i])
      : `Layer ${n.layer}, unit ${n.i}`;
    const lines = [el('b', {}, head), el('br'),
      el('span', { class: 'num' }, `value ${n.value.toFixed(3)}${!n.out && n.value <= 0 ? ' · silent: the ReLU cut it to 0' : ''}`)];
    const { in: inN, w } = layers[n.layer - 1];
    const from = this.L.nodes.filter((m) => m.layer === n.layer - 1 && m.value);
    const pushes = from.map((m) => ({ m, c: m.value * w[n.i * inN + m.i] })).sort((a, b) => Math.abs(b.c) - Math.abs(a.c)).slice(0, 4);
    if (pushes.length) {
      lines.push(el('br'), 'Strongest pushes:');
      for (const { m, c } of pushes)
        lines.push(el('br'), el('span', { class: 'num' }, signed(c)), ` from ${m.layer === 0 ? this.inputName(m.i) : `layer ${m.layer} unit ${m.i}`}`);
    }
    return lines;
  }

  // ---- the simulation -----------------------------------------------

  simTab(x) {
    if (x.kind === 'play') {
      if (!x.sim) return el('p', { class: 'explain' }, 'Every card it could play was the same rank, so it played without simulating.');
      const s = x.sim;
      const bars = s.options.map((o) => {
        const meter = el('div', { class: 'meter' }, el('span'));
        meter.firstChild.style.width = `${Math.max(2, 100 * o.win)}%`;
        const isNet = x.kept[o.slot] % 13 === x.kept[s.netSlot] % 13;
        const chosen = o.slot === s.slot;
        return el('div', { class: `bar${chosen ? ' chosen' : ''}` },
          el('div', {}, cardText(x.kept[o.slot]), el('small', {}, chosen ? 'played' : isNet ? 'net' : '')),
          meter,
          el('div', { class: 'note' }, `wins ${pct(o.win)}`, isNet ? '' : ` · ${signed(100 * o.edge, 1)} ± ${(100 * o.error).toFixed(1)}`));
      });
      return el('div', {},
        el('p', { class: 'explain' }, `It imagined ${s.hands} hands you might be holding. Each fits every card you have played; `,
           `${s.fit} also fit how its nets would have played them, and those count ten times as much. `,
           'It played the rest of the deal out with each card, against every one of those hands, and scored each ending by its chance of winning the game from there.'),
        el('div', { class: 'bars' }, bars),
        el('p', { class: 'explain' }, 'It overrules its net only when another card leads by more than half a standard error: a few dozen hands leave real noise, and the net is right more often than not.'),
        el('p', { class: 'explain' }, el('strong', {}, 'Some hands it thought you likeliest to hold:')),
        el('div', { class: 'imagined' }, s.sample.map((h) => el('span', {}, ...cardsText(h.cards), h.weight < 1 ? el('small', {}, ' less likely') : null))));
    }
    const s = x.sim;
    const finals = new Map(s.stats.map((st) => [st.split, st]));
    const order = [...s.rating.keys()].sort((a, b) => s.rating[b] - s.rating[a]);
    const first = this.models.manifest.settings.FIRST;
    const rows = order.map((sp) => {
      const st = finals.get(sp);
      return el('tr', { class: sp === s.split ? 'chosen' : '' },
        el('td', {}, ...cardsText(THROW[sp].map((i) => x.hand[i])), sp === s.split ? el('small', {}, 'thrown') : sp === x.net.choice ? el('small', {}, 'net') : null),
        el('td', { class: 'num' }, signed(x.net.totals[sp], 1)),
        el('td', { class: 'num' }, pct(s.rating[sp])),
        el('td', { class: 'num' }, st ? (sp === x.net.choice ? '—' : `${signed(100 * st.edge, 1)} ± ${(100 * st.error).toFixed(1)}`) : ''));
    });
    return el('div', {},
      el('p', { class: 'explain' }, `For every way to throw two cards it dealt ${first} imagined deals: a hand for you, the cut, and one of its nets playing you. `,
         `The ${s.stats.length - 1} throws that won most, and its net's own choice, met ${s.deals - first} more. Every throw meets the same deals, so luck cancels when they are compared.`),
      el('div', { class: 'table-scroll' }, el('table', {},
        el('thead', {}, el('tr', {}, el('th', {}, 'Throw'), el('th', {}, 'Net'), el('th', {}, `Won, first ${first}`), el('th', {}, 'vs net, all deals'))),
        el('tbody', {}, rows))));
  }
}

const cardTextPlain = (c) => `${VALUES[c % 13]}${SUIT[Math.floor(c / 13)]}`;

// What building it has found so far, stage by stage. Every number is from
// simulated games against earlier versions of itself, with its error bar.
function findings(head = true) {
  const item = (stat, unit, title, ...text) => el('li', {},
    el('div', { class: 'stat' }, el('b', {}, stat), el('span', {}, unit)),
    el('div', {}, el('h3', {}, title), el('p', {}, ...text)));
  return el('div', { class: 'findings' },
    head ? el('h3', { class: 'findings-title' }, 'My findings so far') : null,
    el('p', { class: 'explain' }, 'What building this has taught me, one stage at a time. Every number comes from simulated games, ',
      'and ± is the error bar.'),
    el('ol', {},
      item('57%', 'of games won', 'Where it stands',
        'The player you are facing wins 55.8% to 57.3% (± 0.5) against earlier versions of itself. Against people it is untested: you are the test.'),
      item('3%', 'of games lost', 'Points are not wins',
        'Every net here was trained to score points, and none could see the score. Playing for points instead of wins gives away about 3% of games ',
        '(± 0.2), nearly 90% of it once someone passes 90. From 115 up, the best throw for winning is a different one 73% of the time.'),
      item('49%', 'for nets trained on wins', 'Simulating beat training',
        'Two nets trained to value wins both lost to the plain points net, 49.0% and 49.5% (± 0.3). Imagining the hands you might hold ',
        'and playing each choice out against them, at the table, worked: the first player here to win more while scoring fewer points.'),
      item('⅔', 'of the gain is defence', 'It wins by giving less away',
        'Since the first pegging net, two thirds of the improvement is fewer runs, pairs and fifteens handed over. ',
        'The simulating player pegs no more points than its net and still wins more: it picks which points to go after.'),
      item('+0.77', 'points a game', 'Telling it suits do not matter',
        'No pegging rule looks at suit, but the net had to learn that once per suit. Describing cards by rank alone, on the same data, ',
        'gained more than a whole generation of self-play did (+0.61).'),
      item('3×', 'in a row', 'Self-play goes in circles',
        'Trained only against its last version, each new version learned to beat that one and gave some of it back elsewhere, three times running. ',
        'Training against a pool of earlier versions fixed it.'),
      item('91.1%', 'best throw found', 'Throwing to the crib is nearly solved',
        'It loses 0.0009 points a hand to the perfect throw. Nobody told it about 5s: it throws one into its own crib 39.1% of the time and into yours 2.6%. ',
        'A linear model manages 15.8%, because every cribbage score comes from cards together.'),
      item('56.0%', 'for the first dealer', 'Dealing first is worth a lot',
        'From 0–0 the first dealer wins 56.0% of games. One point is worth 2% of a game at the start, and 9.4% to the non-dealer at 110–110.')));
}
