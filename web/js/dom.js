// Small DOM helpers shared by the table and the panel: elements, cards
// drawn from the suit symbols in index.html, and cards as text.
import { VALUES, isRed, label, rank, suit } from './cards.js';

export function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) { if (v) e.addEventListener(k.slice(2), v); }
    else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) e.append(c);
  return e;
}

const NS = 'http://www.w3.org/2000/svg';
export function svg(tag, attrs = {}, ...children) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  for (const c of children.flat()) if (c != null) e.append(c);
  return e;
}

const SUIT_NAMES = ['spades', 'hearts', 'diamonds', 'clubs'];
const WORDS = { A: 'ace', J: 'jack', Q: 'queen', K: 'king' };
export const cardName = (c) => `${WORDS[VALUES[rank(c)]] ?? VALUES[rank(c)]} of ${SUIT_NAMES[suit(c)]}`;
const suitIcon = (s) => svg('svg', { viewBox: '0 0 100 100', 'aria-hidden': 'true' }, svg('use', { href: `#s-${s}` }));

// a card as text; U+FE0E keeps the suit a plain glyph rather than an emoji
export const cardText = (c) => el('span', { class: `cardtxt${isRed(c) ? ' suit-red' : ''}` }, `${label(c)}\uFE0E`);
export const cardsText = (cs) => cs.flatMap((c, i) => (i ? [' ', cardText(c)] : [cardText(c)]));

// A card face, or its back. Clickable cards are buttons.
export function cardEl(c, { onclick = null, cls = '', faceDown = false, pressed = null, key = null, disabled = false, inactive = false, aria = null } = {}) {
  if (faceDown) return el('div', { class: `card back ${cls}`, 'data-key': key, 'aria-hidden': 'true' });
  const r = VALUES[rank(c)], s = suit(c);
  const index = (rot) => el('span', { class: rot ? 'idx rot' : 'idx', 'aria-hidden': 'true' }, el('b', {}, r), suitIcon(s));
  const face = 'JQK'.includes(r) && r.length === 1
    ? el('span', { class: 'face court', 'aria-hidden': 'true' }, r)
    : el('span', { class: r === 'A' ? 'face ace' : 'face', 'aria-hidden': 'true' }, suitIcon(s));
  const attrs = { class: `card${isRed(c) ? ' red' : ''} ${cls}`, 'data-key': key ?? String(c), 'aria-label': aria ?? cardName(c) };
  if (onclick || disabled)
    return el('button', { ...attrs, type: 'button', onclick, disabled, 'aria-disabled': inactive ? 'true' : null,
                          'aria-pressed': pressed == null ? null : String(pressed) },
      index(false), face, index(true));
  return el('div', { ...attrs, role: 'img' }, index(false), face, index(true));
}

// Replaces a container's cards. Cards it did not hold before (by data-key)
// are dealt in; keyboard focus stays on the same card, or the next one.
export function swap(container, nodes, { from = '' } = {}) {
  const before = new Set([...container.children].map((n) => n.dataset.key));
  const active = document.activeElement;
  const focused = container.contains(active) ? active.dataset.key : null;
  let i = 0;
  for (const n of nodes) {
    if (n.dataset.key == null || before.has(n.dataset.key)) continue;
    n.classList.add('enter');
    if (from) n.classList.add(from);
    n.style.setProperty('--i', i++);
  }
  container.replaceChildren(...nodes);
  if (focused != null) {
    const again = nodes.find((n) => n.dataset.key === focused && !n.disabled)
      || nodes.find((n) => n.tagName === 'BUTTON' && !n.disabled);
    again?.focus({ preventScroll: true });
  }
}
