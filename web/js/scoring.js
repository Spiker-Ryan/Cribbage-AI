// The scoring rules: the show (hand and crib) and pegging.
import { JACK, rank, suit, value } from './cards.js';

const SUBSETS = [];
for (let mask = 1; mask < 32; mask++) {
  const idx = [0, 1, 2, 3, 4].filter((i) => mask & (1 << i));
  if (idx.length >= 2) SUBSETS.push(idx);
}

// Every scoring combination in four cards and the cut. Each item is
// { kind, cards, points }; the total is what the hand counts.
export function showBreakdown(hand, cut, isCrib) {
  const five = [...hand, cut];
  const items = [];
  for (const idx of SUBSETS) {
    const cards = idx.map((i) => five[i]);
    if (cards.reduce((s, c) => s + value(c), 0) === 15) items.push({ kind: 'fifteen', cards, points: 2 });
  }
  for (const idx of SUBSETS)
    if (idx.length === 2 && rank(five[idx[0]]) === rank(five[idx[1]]))
      items.push({ kind: 'pair', cards: idx.map((i) => five[i]), points: 2 });
  // runs: the longest length that has any, each way of making it counts
  for (let k = 5; k >= 3; k--) {
    const runs = SUBSETS.filter((idx) => idx.length === k).filter((idx) => {
      const r = idx.map((i) => rank(five[i])).sort((a, b) => a - b);
      return r.every((x, j) => j === 0 || x === r[j - 1] + 1);
    });
    if (runs.length) {
      for (const idx of runs) items.push({ kind: 'run', cards: idx.map((i) => five[i]), points: k });
      break;
    }
  }
  const flush = hand.every((c) => suit(c) === suit(hand[0]));
  if (flush && suit(cut) === suit(hand[0])) items.push({ kind: 'flush', cards: five, points: 5 });
  else if (flush && !isCrib) items.push({ kind: 'flush', cards: [...hand], points: 4 });
  const nobs = hand.find((c) => rank(c) === JACK && suit(c) === suit(cut));
  if (nobs !== undefined) items.push({ kind: 'nobs', cards: [nobs, cut], points: 1 });
  return items;
}

// The same total without building the list: the simulator counts three
// shows a round, thousands of rounds a move.
const MASKS = SUBSETS.map((idx) => idx.reduce((m, i) => m | (1 << i), 0));
const SIZE = SUBSETS.map((idx) => idx.length);
const r5 = new Int32Array(5), v5 = new Int32Array(5);
export function scoreShow(hand, cut, isCrib) {
  for (let i = 0; i < 4; i++) { r5[i] = hand[i] % 13; v5[i] = r5[i] < 10 ? r5[i] + 1 : 10; }
  r5[4] = cut % 13; v5[4] = r5[4] < 10 ? r5[4] + 1 : 10;
  let points = 0;
  const runs = [0, 0, 0, 0, 0, 0];
  for (let s = 0; s < MASKS.length; s++) {
    const m = MASKS[s];
    let sum = 0, bits = 0, lo = 13, hi = -1, distinct = true;
    for (let i = 0; i < 5; i++) if (m & (1 << i)) {
      sum += v5[i];
      const r = r5[i];
      if (bits & (1 << r)) distinct = false;
      bits |= 1 << r;
      if (r < lo) lo = r;
      if (r > hi) hi = r;
    }
    if (sum === 15) points += 2;
    const k = SIZE[s];
    if (k === 2 && !distinct) points += 2;
    if (k >= 3 && distinct && hi - lo === k - 1) runs[k]++;
  }
  for (let k = 5; k >= 3; k--) if (runs[k]) { points += k * runs[k]; break; }
  const st = Math.floor(hand[0] / 13);
  let flush = true;
  for (let i = 1; i < 4; i++) if (Math.floor(hand[i] / 13) !== st) flush = false;
  const cs = Math.floor(cut / 13);
  if (flush && cs === st) points += 5;
  else if (flush && !isCrib) points += 4;
  for (let i = 0; i < 4; i++) if (r5[i] === 10 && Math.floor(hand[i] / 13) === cs) points += 1;
  return points;
}

// Pegging points for the card just played. pile is the current segment in
// the order played, newest last.
export function playBreakdown(pile) {
  const items = [];
  const count = pile.reduce((s, c) => s + value(c), 0);
  if (count === 15) items.push({ kind: 'fifteen', points: 2 });
  if (count === 31) items.push({ kind: 'thirty-one', points: 2 });
  const last = rank(pile[pile.length - 1]);
  let alike = 1;
  while (alike < pile.length && rank(pile[pile.length - 1 - alike]) === last) alike++;
  if (alike > 1) items.push({ kind: ['', '', 'pair', 'three of a kind', 'four of a kind'][alike], points: alike * (alike - 1) });
  // the longest run ending on this card
  for (let k = pile.length; k >= 3; k--) {
    const r = pile.slice(pile.length - k).map(rank).sort((a, b) => a - b);
    if (r.every((x, j) => j === 0 || x === r[j - 1] + 1)) {
      items.push({ kind: `run of ${k}`, points: k });
      break;
    }
  }
  return items;
}

export function scorePlay(pile) {
  return playBreakdown(pile).reduce((s, x) => s + x.points, 0);
}

// Pegging points with the segment newest first, as the simulator keeps it.
export function scoreRecent(recent, length, count) {
  let points = count === 15 || count === 31 ? 2 : 0;
  const top = recent[0] % 13;
  let alike = 1;
  while (alike < length && recent[alike] % 13 === top) alike++;
  points += alike * (alike - 1);
  let bits = 1 << top, lo = top, hi = top, run = 0;
  for (let j = 1; j < length; j++) {
    const r = recent[j] % 13;
    if (bits & (1 << r)) break;
    bits |= 1 << r;
    if (r < lo) lo = r;
    if (r > hi) hi = r;
    if (j >= 2 && hi - lo === j) run = j + 1;
  }
  return points + run;
}
