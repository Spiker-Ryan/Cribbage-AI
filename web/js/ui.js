// The page: deals, takes your clicks, asks the computer for its moves,
// counts its hands on its own and takes the count you call for yours, says
// at each seat who scored what during pegging, hands each of its decisions
// to the panel (sealed until the deal has been counted), and keeps the
// game's record to save or share once it is over.
import { AI } from './ai.js';
import { isRed, label } from './cards.js';
import { Board } from './board.js';
import { cardEl, cardsText, el, svg, swap } from './dom.js';
import { Game, TARGET } from './game.js';
import { toRecord } from './record.js';
import { freshSeed, makeRng } from './rng.js';
import { Panel } from './viz.js';

const YOU = 0, CPU = 1;
const SHARE_URL = 'api/games';
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

let ai = null, panel = null, board = null, game = null;
let selected = [], thinking = false, step = -1, shown = 0, generation = 0;
let sharing = false, sentAs = null, resultHidden = false;
let sheet = null;          // your count: { step, typed, result, ui }
let sheetDone = null;      // resolves when you close your count
let autoShow = null;       // the count it last made on its own
let showRunning = -1;      // the game (generation) whose show is under way
const view = {};           // the parts of the table that stay put between renders

// ---- the table -----------------------------------------------------------

function buildTable() {
  view.deck = el('div', { class: 'deck' });
  view.deckCap = el('span', { class: 'caption' }, 'Deck');
  view.crib = el('div', { class: 'crib' });
  view.cribCap = el('span', { class: 'caption' }, 'Crib');

  const C = 2 * Math.PI * 34;
  const at = (n, r) => { const a = (2 * Math.PI * n) / 31 - Math.PI / 2; return [42 + r * Math.cos(a), 42 + r * Math.sin(a)]; };
  const tick = (n) => { const [x1, y1] = at(n, 29), [x2, y2] = at(n, 39); return svg('line', { class: 'tick', x1, y1, x2, y2 }); };
  view.dialFill = svg('circle', { class: 'fill', cx: 42, cy: 42, r: 34, 'stroke-dasharray': C, 'stroke-dashoffset': C, transform: 'rotate(-90 42 42)' });
  view.dialNum = el('b', {}, '0');
  view.dial = el('div', { class: 'dial', role: 'img', 'aria-label': 'Count 0' },
    svg('svg', { viewBox: '0 0 84 84', 'aria-hidden': 'true' }, svg('circle', { class: 'track', cx: 42, cy: 42, r: 34 }), view.dialFill, tick(15)),
    el('div', { class: 'read', 'aria-hidden': 'true' }, view.dialNum, el('span', {}, 'count')));
  view.dialC = C;
  view.pile = el('div', { class: 'pile', 'aria-label': 'The pile' });
  view.pileCap = el('p', { class: 'pile-cap' });
  view.peg = el('div', { class: 'middle pegging' }, view.dial, el('div', { class: 'pile-wrap' }, view.pile, view.pileCap));
  view.hint = el('p', { class: 'middle hint' });
  $('center').replaceChildren(el('div', { class: 'slot' }, view.deck, view.deckCap), view.peg, view.hint,
                              el('div', { class: 'slot' }, view.crib, view.cribCap));
}

function render() {
  if (!game) return;
  if (game.over) panel.review();
  board.set(game.scores, game.phase === 'new' ? null : game.dealer);
  renderCpu();
  renderCountCard();
  renderCenter();
  renderMine();
  renderRail();
  $('sheet').hidden = !sheet;
  renderLog();
  renderResult();
  $('share').hidden = !sharing;
  // the record holds both hands, so it waits for the end of the game
  const save = $('download');
  save.disabled = !game.over;
  save.title = game.over ? 'Save this game as a file' : 'You can save the game once it is over: the file holds both hands.';
}

const revealed = () => game.over || ['show', 'done'].includes(game.phase);

// cards spread like a hand held in front of you
function fan(container, spread, drop) {
  const cards = [...container.children];
  const mid = (cards.length - 1) / 2;
  cards.forEach((c, i) => {
    const k = i - mid;
    c.style.setProperty('--r', `${(k * spread).toFixed(2)}deg`);
    c.style.setProperty('--y', `${(k * k * drop).toFixed(1)}px`);
  });
}

function renderCpu() {
  const g = game;
  let cards;
  if (revealed() && g.cut != null) cards = g.hands[CPU].map((c) => cardEl(c, { key: `${g.round}:${c}`, cls: countedNow(CPU, c) ? 'counted' : '' }));
  else {
    const n = g.phase === 'peg' ? g.held[CPU].length : g.thrown[CPU] ? 4 : 6;
    cards = Array.from({ length: n }, (_, i) => cardEl(0, { faceDown: true, key: `${g.round}:b${i}` }));
  }
  const hand = $('cpu-hand');
  swap(hand, cards, { from: 'from-top' });
  hand.classList.toggle('open', revealed() && g.cut != null);
  fan(hand, revealed() ? 3 : 4, 1.5);
  const status = $('cpu-status');
  const busy = thinking || (g.phase === 'discard' && !g.thrown[CPU]);
  status.replaceChildren(...(busy ? ['thinking…'] : []));
  status.classList.toggle('busy', busy);
}

function countedNow(player, card) {
  if (step < 0 || !['show', 'done', 'over'].includes(game.phase) || !game.cut) return false;
  const s = game.shows()[step];
  return s && s.what === 'hand' && s.player === player && s.cards.includes(card);
}

const KIND = { fifteen: 'Fifteen', pair: 'Pair', nobs: 'His nobs' };
const kindOf = (x) => x.kind === 'run' ? `Run of ${x.cards.length}` : x.kind === 'flush' ? `Flush of ${x.cards.length}` : KIND[x.kind];
const mini = (cards) => el('span', { class: 'mini' }, cards.map((c) => el('i', { class: isRed(c) ? 'r' : '' }, `${label(c)}\uFE0E`)));

// a count read the way you say it at the table: fifteen two, fifteen four...
function countList(items) {
  let total = 0;
  return el('ol', { class: 'counted-list' }, items.map((x) => {
    total += x.points;
    return el('li', {}, el('span', { class: 'k' }, kindOf(x)), mini(x.cards), el('b', {}, String(total)));
  }));
}

function renderCountCard() {
  const box = $('count-card');
  const s = autoShow && autoShow.round === game.round && revealed() ? autoShow : null;
  box.hidden = !s;
  if (!s) return;
  box.replaceChildren(
    el('div', { class: 't' }, el('span', {}, `Its ${s.what}`, el('small', {}, 'counted on its own')), el('b', {}, String(s.points))),
    s.items.length ? countList(s.items) : el('p', { class: 'none' }, 'Nothing scores.'));
}

function renderCenter() {
  const g = game;
  // the deck, and the cut on top of it
  swap(view.deck, [el('div', { class: 'card back under', 'data-key': 'under' }),
                   g.cut != null ? cardEl(g.cut, { cls: 'cut', key: `${g.round}:cut` }) : el('div', { class: 'card back', 'data-key': 'top' })]);
  view.deckCap.textContent = g.cut != null ? 'Cut' : 'Deck';

  // the crib fills as each side throws, and opens when it is counted
  const open = step >= 2 && g.crib.length === 4;
  view.crib.classList.toggle('open', open);
  let crib;
  if (open) crib = g.crib.map((c) => cardEl(c, { key: `${g.round}:c${c}`, cls: 'counted' }));
  else {
    const n = (g.thrown?.[0] ? 2 : 0) + (g.thrown?.[1] ? 2 : 0);
    crib = n ? Array.from({ length: n }, (_, i) => cardEl(0, { faceDown: true, key: `${g.round}:k${i}` }))
      : [el('div', { class: 'card ghost', 'data-key': 'ghost' })];
  }
  swap(view.crib, crib);
  view.cribCap.textContent = g.dealer === YOU ? 'Your crib' : 'Its crib';

  // the middle: the count and the pile, or a word on what is happening
  const ended = g.over && g.rounds.at(-1).plays.length > 0 && g.rounds.at(-1).counted === 0;
  const pegging = g.cut != null && g.held && (g.phase === 'peg' || (g.phase === 'show' && step < 0 && !sheet) || ended);
  view.peg.hidden = !pegging;
  view.hint.hidden = pegging;
  if (pegging) renderPegging();
  else view.hint.textContent = g.phase === 'discard'
    ? (g.thrown[YOU] ? 'Your two are in the crib. The computer is weighing its throw.'
      : `Throw two cards into ${g.dealer === YOU ? 'your' : 'its'} crib. The four you keep are the hand you peg and count with.`)
    : g.phase === 'cut' ? 'Cutting the deck.'
    : g.phase === 'show' ? 'The show: each hand counts with the cut, the pone’s first, the crib last.'
    : g.phase === 'done' ? 'That is the deal.' : '';
}

function renderPegging() {
  const g = game;
  const count = g.count;
  view.dialFill.setAttribute('stroke-dashoffset', String(view.dialC * (1 - count / 31)));
  view.dialNum.textContent = String(count);
  view.dial.classList.toggle('at15', count === 15);
  view.dial.classList.toggle('at31', count === 31);
  view.dial.setAttribute('aria-label', `Count ${count}`);

  const who = new Map(g.history.map((h) => [h.card, h.player]));
  const pile = g.pile;
  swap(view.pile, pile.map((c) => {
    const n = cardEl(c, { key: `${g.round}:p${c}`, cls: who.get(c) === CPU ? 'by-cpu' : 'by-you',
                          aria: `${label(c)}, played by ${who.get(c) === CPU ? 'the computer' : 'you'}` });
    n.style.setProperty('--r', `${((c * 7919) % 9) - 4}deg`);
    return n;
  }), { from: who.get(pile.at(-1)) === CPU ? 'from-top' : '' });

  const last = g.history.at(-1);
  if (pile.length && last) {
    const mine = last.player === YOU;
    view.pileCap.replaceChildren(el('i', { class: `pegdot ${mine ? 'steel' : 'brass'}`, 'aria-hidden': 'true' }),
      mine ? 'You played ' : 'Computer played ', ...cardsText([last.card]));
  } else if (g.phase === 'peg') {
    view.pileCap.replaceChildren(g.history.length ? 'The count starts again. ' : '', g.turn === YOU ? 'You lead.' : 'It leads.');
  } else view.pileCap.replaceChildren();
}

function renderMine() {
  const g = game;
  let cards = [];
  const key = (c) => `${g.round}:${c}`;
  if (g.phase === 'discard' && !g.thrown[YOU]) {
    cards = g.hands[YOU].map((c) => cardEl(c, {
      key: key(c), cls: `playable${selected.includes(c) ? ' selected' : ''}`, onclick: () => toggle(c), pressed: selected.includes(c),
    }));
  } else if (g.phase === 'peg') {
    const mine = g.turn === YOU && !thinking;
    const legal = mine ? g.legal(YOU) : [];
    cards = g.held[YOU].map((c) => cardEl(c, {
      key: key(c), cls: legal.includes(c) ? 'playable' : mine ? 'dim' : '', onclick: () => playCard(c), inactive: !legal.includes(c),
    }));
  } else if (g.hands) {
    cards = g.hands[YOU].map((c) => cardEl(c, { key: key(c), cls: countedNow(YOU, c) ? 'counted' : '' }));
  }
  const hand = $('my-hand');
  swap(hand, cards);
  hand.classList.toggle('six', cards.length > 4);
  fan(hand, cards.length > 4 ? 5 : 6.5, 3);
}

function renderRail() {
  const g = game, actions = [];
  let text = '', small = '', busy = false;
  if (g.over) {
    text = g.winner === YOU ? 'You win.' : 'The computer wins.';
    small = `${g.scores[YOU]} to ${g.scores[CPU]}.`;
    if (resultHidden) actions.push(el('button', { class: 'btn primary', type: 'button', onclick: newGame }, 'Play again'));
  } else if (g.phase === 'discard') {
    if (g.thrown[YOU]) { text = 'The computer is choosing its throw'; busy = true; }
    else {
      text = selected.length === 2 ? 'Throw these two?' : 'Your throw';
      small = `Pick two cards for ${g.dealer === YOU ? 'your' : 'its'} crib.`;
      actions.push(el('button', { class: 'btn primary', type: 'button', onclick: throwCards, disabled: selected.length !== 2 },
        selected.length === 2 ? ['Throw ', ...cardsText(selected)] : `Throw ${selected.length}/2`));
    }
  } else if (g.phase === 'cut') { text = 'Cutting the deck'; busy = true; }
  else if (g.phase === 'peg') {
    if (thinking || g.turn === CPU) { text = 'The computer is thinking'; busy = true; }
    else {
      text = 'Your turn';
      const room = 31 - g.count;
      small = g.count ? `The count is ${g.count}. ${room >= 10 ? 'Any card fits.' : `Play a card worth ${room} or less.`}` : 'Lead any card.';
    }
  } else if (g.phase === 'show') {
    const s = step >= 0 ? g.shows()[step] : null;
    if (sheet) { text = sheet.result ? 'Your count is in' : 'Count your cards'; small = 'Call the total and peg it.'; }
    else if (step < 0) { text = 'Pegging is over'; small = 'Now the show.'; }
    else if (s.player === CPU) { text = `It counted ${plural(s.points, 'point')}`; small = `in its ${s.what}.`; }
    else text = 'The show';
  } else if (g.phase === 'done') {
    text = 'That is the deal';
    small = 'Every decision it made this deal is open in the panel.';
    actions.push(el('button', { class: 'btn primary', type: 'button', onclick: nextDeal }, 'Next deal'));
  }
  const p = $('prompt');
  p.replaceChildren(el('b', { class: busy ? 'busy' : '' }, text),
                    small ? el('small', {}, small) : '');
  p.classList.toggle('thinking', busy);
  const had = $('actions').contains(document.activeElement);
  $('actions').replaceChildren(...actions);
  if (had) actions.find((b) => !b.disabled)?.focus({ preventScroll: true });
}

function renderResult() {
  const old = $('table').querySelector('.result');
  if (!game.over || resultHidden) { old?.remove(); return; }
  if (old) return;
  const g = game, won = g.winner === YOU;
  const loser = g.scores[1 - g.winner];
  const belief = panel.lastBelief();
  const aside = [loser < 91 ? `A skunk: ${won ? 'it' : 'you'} never crossed the line at 91.` : null,
                 belief != null ? `At its last decision it gave itself a ${Math.round(100 * belief)}% chance.` : null].filter(Boolean).join(' ');
  const buttons = [el('button', { class: 'btn primary', type: 'button', onclick: newGame }, 'Play again')];
  if (sharing) buttons.push(el('button', { class: 'btn ghost', type: 'button', onclick: openShare }, 'Share this game'));
  buttons.push(el('button', { class: 'btn ghost', type: 'button', onclick: () => { resultHidden = true; render(); panel.focus(); } }, 'Review its decisions'));
  const box = el('div', { class: 'result', role: 'dialog', 'aria-label': 'Game over' },
    el('div', { class: 'glass dark' },
      el('div', { class: 'eyebrow' }, 'Game over'),
      el('h2', {}, won ? 'You win.' : 'It wins.'),
      el('p', { class: 'line' }, `${g.scores[YOU]} – ${g.scores[CPU]}`),
      aside ? el('p', { class: 'aside' }, aside) : null,
      el('div', { class: 'actions' }, buttons)));
  $('table').append(box);
  buttons[0].focus({ preventScroll: true });
}

// ---- who scored what, said where they sit ----------------------------------

const WHY = { pair: 'a pair', 'three of a kind': 'three of a kind', 'four of a kind': 'four of a kind', 'thirty-one': 'thirty-one',
              go: 'the go', 'last card': 'the last card', 'his heels': 'his heels', hand: 'the hand', crib: 'the crib', fifteen: 'fifteen' };
const REASON = { fifteen: 'fifteen', 'thirty-one': 'thirty-one', pair: 'a pair', 'three of a kind': 'three of a kind',
                 'four of a kind': 'four of a kind', go: 'the go', 'last card': 'the last card', 'his heels': 'his heels: a jack cut' };
const reason = (why) => REASON[why] ?? (why.startsWith('run of') ? `a ${why}` : why);
const sentence = (parts) => {
  const s = parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts.at(-1)}` : parts[0];
  return s.charAt(0).toUpperCase() + s.slice(1);
};
const said = (text) => { $('said').textContent = text; };
const callTimers = [null, null];

function callouts(fresh) {
  const by = [[], []];
  for (const e of fresh) {
    if (e.type === 'go') by[e.player].push(e);
    else if (e.type === 'points' && !['hand', 'crib'].includes(e.why)) by[e.player].push(e);
  }
  by.forEach((list, p) => { if (list.length) call(p, list); });
}

function call(p, list) {
  const points = list.filter((e) => e.type === 'points');
  const total = points.reduce((a, e) => a + e.points, 0);
  const cpu = p === CPU, who = cpu ? 'Computer' : 'You';
  let node;
  if (total) {
    const why = sentence(points.map((e) => reason(e.why)));
    node = el('div', { class: `bubble ${cpu ? 'brass' : 'steel'}` },
      el('i', { class: `pegdot ${cpu ? 'brass' : 'steel'}` }), el('b', {}, `+${total}`),
      el('div', {}, el('span', {}, `${who} ${cpu ? 'pegs' : 'peg'} ${total}`), el('small', {}, why)));
    said(`${cpu ? 'The computer pegs' : 'You peg'} ${total}: ${why.toLowerCase()}.`);
  } else {
    node = el('div', { class: 'bubble quiet' }, el('div', {}, el('span', {}, `${who}: go`), el('small', {}, 'no card fits under 31')));
    said(`${cpu ? 'The computer says' : 'You say'} go.`);
  }
  const box = $(cpu ? 'cpu-call' : 'my-call');
  box.replaceChildren(node);
  clearTimeout(callTimers[p]);
  callTimers[p] = setTimeout(() => node.classList.add('out'), calm.matches ? 2200 : 2600);
  node.addEventListener('transitionend', () => node.classList.contains('out') && node.remove());
}

function renderLog() {
  const list = $('log');
  const fresh = [];
  for (; shown < game.events.length; shown++) {
    const e = game.events[shown];
    const who = e.player === CPU ? 'The computer' : 'You';
    let li = null;
    if (e.type === 'deal') li = el('li', { class: 'deal' }, `Deal ${e.round} · ${e.dealer === YOU ? 'you deal' : 'the computer deals'}`);
    else if (e.type === 'cut') li = el('li', {}, 'Cut: ', ...cardsText([e.card]));
    else if (e.type === 'play') li = el('li', {}, `${who} ${e.player === CPU ? 'plays' : 'play'} `, ...cardsText([e.card]), ` · ${e.count}`);
    else if (e.type === 'go') { li = el('li', {}, `${who}: go`); fresh.push(e); }
    else if (e.type === 'points') {
      li = el('li', { class: `points${e.player === CPU ? ' cpu' : ''}` }, el('b', {}, who), ` ${e.player === CPU ? 'scores' : 'score'} ${e.points} for ${WHY[e.why] ?? `a ${e.why}`}`);
      fresh.push(e);
    } else if (e.type === 'show' && e.claimed !== null)
      li = el('li', {}, `You called ${e.claimed} for your ${e.what}; it counts ${e.points}.`);
    else if (e.type === 'win') li = el('li', { class: 'points' }, el('b', {}, who), ` reached ${TARGET}.`);
    if (li) list.prepend(li);
  }
  callouts(fresh);
}

// ---- your count -----------------------------------------------------------

function fiveCards(cards, cut, round, small = false) {
  return el('div', { class: `five${small ? ' small' : ''}` },
    el('div', { class: 'row' }, cards.map((c) => cardEl(c, { key: `${round}:s${c}` }))),
    el('div', { class: 'cutcol' }, cardEl(cut, { key: `${round}:scut` }), el('span', {}, 'Cut')));
}

function openSheet(k) {
  const s = game.shows()[k];
  const num = el('output', { class: 'num', 'aria-live': 'polite', 'aria-label': 'Your count' }, '–');
  const go = el('button', { class: 'btn primary big', type: 'button', disabled: true, onclick: submitCount }, 'Call a number');
  const key = (text, name, fn, cls = '') => el('button', { class: `key ${cls}`, type: 'button', 'aria-label': name, onclick: fn }, text);
  const digits = [1, 2, 3, 4, 5, 6, 7, 8, 9].map((d) => key(String(d), String(d), () => typeDigit(d)));
  sheet = { step: k, typed: '', result: null, ui: { num, go } };
  $('sheet').replaceChildren(
    el('h3', { id: 'sheet-title' }, `Count your ${s.what}`),
    el('p', { class: 'sub' }, s.what === 'crib'
      ? 'Your crib, with the cut. Fifteens, pairs, runs, a flush only if all five match, his nobs. You peg what you call.'
      : 'Fifteens, pairs, runs, a flush, his nobs. Call the total: you peg what you call.'),
    fiveCards(s.cards, game.cut, game.round),
    el('div', { class: 'callrow' },
      el('div', { class: 'said' }, num, el('span', {}, 'Your count')),
      el('div', { class: 'pad', role: 'group', 'aria-label': 'Number pad' },
        ...digits, key('Clear', 'Clear', clearCount, 'dim'), key('0', '0', () => typeDigit(0)), key('⌫', 'Delete a digit', backspace, 'dim')),
      el('div', { class: 'go' }, go, el('small', {}, 'Type it or tap it. Then you see the perfect count.'))));
  render();
  const box = $('sheet');
  box.tabIndex = -1;
  box.focus({ preventScroll: true });
  box.scrollIntoView({ block: 'nearest', behavior: calm.matches ? 'auto' : 'smooth' });
}

function setTyped(t) {
  sheet.typed = t;
  sheet.ui.num.textContent = t || '–';
  sheet.ui.go.disabled = t === '';
  sheet.ui.go.textContent = t === '' ? 'Call a number' : `Peg ${t}`;
}
function typeDigit(d) {
  if (!sheet || sheet.result) return;
  const next = String(Number(sheet.typed + d));
  if (Number(next) <= 29) setTyped(next);
}
function backspace() { if (sheet && !sheet.result) setTyped(sheet.typed.slice(0, -1)); }
function clearCount() { if (sheet && !sheet.result) setTyped(''); }

function submitCount() {
  if (!sheet || sheet.result || sheet.typed === '') return;
  const claimed = Number(sheet.typed);
  step = sheet.step;
  const r = game.count_(step, claimed);
  sheet.result = r;
  const head = r.claimed === r.points ? 'Spot on.' : `You called ${r.claimed}. It counts ${r.points}.`;
  const sub = r.claimed === r.points ? `${plural(r.points, 'point')}, and you found every one.`
    : r.claimed < r.points ? `You peg the ${r.claimed} you called. The other ${r.points - r.claimed} go to nobody.`
    : `You can’t peg more than is there, so you peg ${r.points}.`;
  const go = el('button', { class: 'btn primary big', type: 'button', onclick: closeSheet }, 'Go on');
  const next = step < 2 ? game.shows()[step + 1] : null;
  const after = !next ? 'That was the last count this deal.'
    : next.player === CPU ? `Next, the computer counts its ${next.what}.` : `Next, you count your ${next.what}.`;
  $('sheet').replaceChildren(
    el('div', { class: 'res' }, el('div', { class: 'big2' }, String(r.pegged), el('span', {}, `of ${r.points}`)), el('h3', { id: 'sheet-title' }, head)),
    el('p', { class: 'sub' }, sub),
    fiveCards(r.cards, game.cut, game.round, true),
    el('p', { class: 'perfect' }, `The perfect count of your ${r.what}`),
    r.items.length ? countList(r.items) : el('p', { class: 'none' }, 'Nothing scores in it.'),
    el('div', { class: 'foot-row' }, el('p', {}, after), go));
  said(`${head} ${sub}`);
  render();
  if (!game.over) go.focus({ preventScroll: true });
}

function closeSheet() {
  sheet = null;
  const done = sheetDone;
  sheetDone = null;
  render();
  done?.();
}

document.addEventListener('keydown', (e) => {
  if (!sheet || sheet.result || document.querySelector('dialog[open]') || e.metaKey || e.ctrlKey || e.altKey) return;
  if (/^[0-9]$/.test(e.key)) { typeDigit(Number(e.key)); e.preventDefault(); }
  else if (e.key === 'Backspace') { backspace(); e.preventDefault(); }
  else if (e.key === 'Escape') clearCount();
  else if (e.key === 'Enter' && !e.target.closest?.('button')) { submitCount(); e.preventDefault(); }
});

// ---- moves ---------------------------------------------------------------

function toggle(c) {
  selected = selected.includes(c) ? selected.filter((x) => x !== c) : [...selected.slice(-1), c];
  render();
}

function throwCards() {
  if (selected.length !== 2) return;
  game.discard(YOU, selected);
  selected = [];
  afterDiscard();
}

function playCard(c) {
  if (thinking || game.phase !== 'peg' || game.turn !== YOU || !game.legal(YOU).includes(c)) return;
  game.play(YOU, c);
  advance();
}

async function startRound() {
  const mine = generation;
  step = -1;
  selected = [];
  autoShow = null;
  sheet = null;
  render();
  panel.thinking(true);
  const { thrown, explain } = await ai.discard(game.hands[CPU], game.dealer === CPU, [game.scores[CPU], game.scores[YOU]]);
  if (mine !== generation) return;
  game.discard(CPU, thrown);
  panel.thinking(false);
  panel.add(explain, game.round);
  afterDiscard();
}

async function afterDiscard() {
  render();
  if (game.phase !== 'cut') return;
  const mine = generation;
  await sleep(500);
  if (mine !== generation) return;
  game.cutDeck();
  advance();
}

async function advance() {
  const mine = generation;
  render();
  while (!game.over && game.phase === 'peg' && game.turn === CPU) {
    thinking = true;
    panel.thinking(true);
    render();
    const [{ card, explain }] = await Promise.all([ai.play(game, CPU), sleep(650)]);
    if (mine !== generation) return;
    thinking = false;
    panel.thinking(false);
    game.play(CPU, card);
    panel.add(explain, game.round);
    render();
  }
  if (mine === generation && !game.over && game.phase === 'show') runShow();
}

// The show, in order: the pone's hand, the dealer's, the crib. It counts its
// own without a click; yours wait for the number you call.
async function runShow() {
  const mine = generation, round = game.round;
  if (showRunning === `${mine}:${round}`) return;
  showRunning = `${mine}:${round}`;
  await sleep(calm.matches ? 500 : 1500);
  while (mine === generation && !game.over && game.phase === 'show' && step < 2) {
    const k = step + 1;
    if (game.shows()[k].player === YOU) {
      await new Promise((resolve) => { sheetDone = resolve; openSheet(k); });
      continue;
    }
    step = k;
    autoShow = { ...game.count_(k), round };
    said(`The computer counts ${plural(autoShow.points, 'point')} in its ${autoShow.what}.`);
    render();
    if (k < 2) await sleep(calm.matches ? 1600 : 2800);
  }
  if (mine !== generation) return;
  if (step === 2 && !game.over) panel.open(game.round);
  render();
}

function nextDeal() {
  game.nextRound();
  startRound();
}

function newGame() {
  generation += 1;
  game = new Game(makeRng(freshSeed()));
  shown = 0;
  thinking = false;
  sentAs = null;
  resultHidden = false;
  sheet = null;
  sheetDone = null;
  autoShow = null;
  $('log').replaceChildren();
  $('cpu-call').replaceChildren();
  $('my-call').replaceChildren();
  board.reset();
  game.deal();
  panel.clear();
  startRound();
}

// ---- the record: save it, or share it -------------------------------------

const record = () => toRecord(game, { pegging: ai.models.manifest.pegging, discard: 'discard', search: true });

function download() {
  if (!game || !game.over) return;
  const data = record();
  const blob = new Blob([JSON.stringify(data, null, 1)], { type: 'application/json' });
  const a = el('a', { href: URL.createObjectURL(blob), download: `cribbage-game-${data.date}.json` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function probeSharing() {
  try {
    const r = await fetch(SHARE_URL, { headers: { accept: 'application/json' } });
    sharing = r.ok && (await r.json()).accepting === true;
  } catch { sharing = false; }
  render();
}

function openShare() {
  if (!game || !sharing) return;
  const data = record();
  const body = JSON.stringify(data);
  const d = $('share-dialog');
  const fact = (k, v) => el('div', {}, el('b', {}, v), k);
  const state = el('p', { class: 'state', role: 'status', hidden: true });
  const send = el('button', { class: 'btn primary', type: 'button' }, 'Send this game');
  const close = el('button', { class: 'btn ghost', type: 'button', onclick: () => d.close() }, 'Not now');
  const done = (ok, text) => { state.hidden = false; state.className = `state ${ok ? 'ok' : 'bad'}`; state.textContent = text; };
  if (sentAs === body) { done(true, 'You have already sent this game as it stands. Thank you.'); send.hidden = true; close.textContent = 'Close'; }
  send.addEventListener('click', async () => {
    send.disabled = true;
    send.textContent = 'Sending…';
    try {
      const r = await fetch(SHARE_URL, { method: 'POST', headers: { 'content-type': 'application/json' }, body });
      const reply = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(reply.error || `the server answered ${r.status}`);
      sentAs = body;
      done(true, reply.duplicate ? 'It already had this game. Thank you.' : 'Sent. Thank you: the next version learns from games like yours.');
      send.hidden = true;
      close.textContent = 'Close';
      close.focus();
    } catch (e) {
      done(false, `It could not be sent: ${e.message}. Nothing was stored.`);
      send.disabled = false;
      send.textContent = 'Try again';
    }
  });
  d.replaceChildren(el('div', { class: 'dlg' },
    el('div', { class: 'eyebrow' }, 'Help train it'),
    el('h2', { id: 'share-title' }, 'Share this game'),
    el('p', {}, 'Games against people show it what it has not seen in millions of games against itself. Shared games go into what the next version trains on.'),
    el('div', { class: 'facts' }, fact('deals', String(data.rounds.length)), fact('you – it', `${data.scores[0]}–${data.scores[1]}`),
       fact('state', data.finished ? 'finished' : 'in play')),
    el('ul', {},
      el('li', {}, 'Sent: the cards dealt, every throw and play by both sides, the counts you called, the score, and today’s date.'),
      el('li', {}, 'Not sent, and not stored: your name, account, address, location or device. There are no cookies.'),
      el('li', {}, 'Shared games may be kept, used to train models, and published as training data.')),
    state,
    el('div', { class: 'row' }, close, send)));
  d.showModal();
  (send.hidden ? close : send).focus();
}

// ---- start ---------------------------------------------------------------

function wireDialogs() {
  const log = $('log-dialog');
  $('log-open').addEventListener('click', () => log.showModal());
  $('log-close').addEventListener('click', () => log.close());
  for (const d of [log, $('share-dialog')]) d.addEventListener('click', (e) => { if (e.target === d) d.close(); });
}

// two pages in one: the table, and what the project has found
function showView() {
  const about = location.hash === '#about';
  $('about-page').hidden = !about;
  document.querySelector('main.layout').hidden = about;
  document.querySelector('.tools').hidden = about;
  for (const [id, on] of [['tab-play', !about], ['tab-about', about]]) {
    if (on) $(id).setAttribute('aria-current', 'page'); else $(id).removeAttribute('aria-current');
  }
  if (about) panel?.setWide(false);
  window.scrollTo(0, 0);
  (about ? $('about-page') : $('table')).focus({ preventScroll: true });
}

async function boot() {
  addEventListener('hashchange', showView);
  showView();
  buildTable();
  wireDialogs();
  board = new Board($('pegboard'), $('tally'));
  panel = new Panel($('panel'));
  $('new-game').addEventListener('click', () => ai && newGame());
  $('download').addEventListener('click', download);
  $('share').addEventListener('click', openShare);
  try {
    ai = await AI.create('models/');
  } catch (error) {
    $('prompt').textContent = `Could not start the computer player: ${error.message}`;
    throw error;
  }
  panel.ready(ai.models);
  newGame();
  probeSharing();
}

boot();
