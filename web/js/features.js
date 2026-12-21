// What a pegging net sees: ml/features.py, three ways. 610 inputs name
// every card; 181 name only ranks; 304 add the score and the hand's count.
import { SUITS, VALUES, rank } from './cards.js';

const MAX_PILE = 8, MAX_COUNT = 32, MAX_OPP = 5, LADDER = 40, TARGET = 121;
export const WIDTHS = { cards: 610, ranks: 181, win: 304 };

function shape(width) {
  const byCard = width === WIDTHS.cards;
  return { byCard, size: byCard ? 52 : 13, unit: byCard ? 1 : 0.25, name: byCard ? (c) => c : rank };
}

// One decision without its candidate card, as a dense vector.
//   held    the four cards kept, -1 for those already played
//   seen    52 flags: my six, the cut, and everything played
//   recent  the current segment, newest first
//   count, oppLeft, isDealer, mine, theirs (scores now), show (my hand's count)
export function encodeState(width, s, x = new Float64Array(width)) {
  const { byCard, size, unit, name } = shape(width);
  x.fill(0);
  for (const c of s.held) if (c >= 0) x[name(c)] += unit;
  for (let c = 0; c < 52; c++) if (s.seen[c]) {
    if (byCard) x[2 * size + c] = 1;
    else x[2 * size + rank(c)] += 0.25;
  }
  let at = 3 * size;
  const L = s.recent.length;
  for (let back = 0; back < L; back++) x[at + (L - 1 - back) * size + name(s.recent[back])] = 1;
  at += size * MAX_PILE;
  x[at + s.count] = 1;
  at += MAX_COUNT;
  x[at + s.oppLeft] = 1;
  at += MAX_OPP;
  x[at] = s.isDealer ? 1 : 0;
  at += 1;
  if (width === WIDTHS.win) {
    const need = TARGET - s.mine, theyNeed = TARGET - s.theirs;
    for (const n of [need, theyNeed, need - s.show]) {
      for (let j = 0; j < Math.min(LADDER, Math.max(0, n)); j++) x[at + j] = 1;
      at += LADDER;
    }
    x[at] = need / TARGET;
    x[at + 1] = theyNeed / TARGET;
    x[at + 2] = s.show / 29;
  }
  return x;
}

// where the candidate card goes
export const candidateIndex = (width, card) => shape(width).size + shape(width).name(card);

// Plain words for one input, for the panel that shows the net at work.
export function describeInput(width, i) {
  const { byCard, size } = shape(width);
  const what = (j) => byCard ? `${VALUES[j % 13]}${'♠♥♦♣'[Math.floor(j / 13)]}` : VALUES[j];
  if (i < size) return { group: 'my hand', text: `holding ${what(i)}` };
  if (i < 2 * size) return { group: 'card to play', text: `playing ${what(i - size)}` };
  if (i < 3 * size) return { group: 'cards seen', text: `seen ${what(i - 2 * size)}` };
  let at = 3 * size;
  if (i < at + size * MAX_PILE) {
    const p = Math.floor((i - at) / size);
    return { group: 'the pile', text: `card ${p + 1} of the pile is ${what((i - at) % size)}` };
  }
  at += size * MAX_PILE;
  if (i < at + MAX_COUNT) return { group: 'count', text: `count is ${i - at}` };
  at += MAX_COUNT;
  if (i < at + MAX_OPP) return { group: 'their cards', text: `they hold ${i - at} cards` };
  at += MAX_OPP;
  if (i === at) return { group: 'dealer', text: 'I deal' };
  at += 1;
  const names = ['I need', 'they need', 'I need after my hand counts'];
  if (i < at + 3 * LADDER) {
    const k = Math.floor((i - at) / LADDER);
    return { group: 'score', text: `${names[k]} more than ${(i - at) % LADDER}` };
  }
  return { group: 'score', text: ['share of 121 I need', 'share of 121 they need', 'my hand will count'][i - at - 3 * LADDER] };
}

export { SUITS };
