// How long the simulation takes per move. Not a test: node web/test/bench.mjs
import { models } from './helpers.mjs';
import { Search } from '../js/search.js';
import { discardSplit } from '../js/players.js';
import { playRound } from '../js/round.js';
import { makeRng, shuffle } from '../js/rng.js';
import { KEEP, THROW } from '../js/cards.js';

const rng = makeRng(42);
const search = new Search(models, rng);
const nets = search.nets;
const deals = Array.from({ length: 400 }, () => {
  const d = shuffle(rng, [...Array(52).keys()]);
  const hands = [d.slice(0, 6), d.slice(6, 12)];
  const split = hands.map((h, s) => discardSplit(models.nets.discard, h, s === 0));
  return { kept: hands.map((h, s) => KEEP[split[s]].map((i) => h[i])),
           thrown: hands.map((h, s) => THROW[split[s]].map((i) => h[i])), cut: d[12] };
});
const time = (f, n = 1) => { const t = performance.now(); for (let i = 0; i < n; i++) f(i); return (performance.now() - t) / n; };

// how sparse the hidden layers are, for the record
let zero = 0, all = 0;
const capture = [];
models.nets.v5_points.forward(new Float64Array(304).map((_, i) => (i % 7 === 0 ? 1 : 0)), capture);
for (const h of capture.slice(0, -1)) { all += h.length; zero += h.filter((x) => x === 0).length; }
console.log(`hidden units at zero in one sample: ${(100 * zero / all).toFixed(0)}%`);

time((i) => playRound(nets, { ...deals[i % 400], who: [i % 4, (i + 1) % 4], scores: [60, 70] }), 300);
console.log(`one round: ${time((i) => playRound(nets, { ...deals[i % 400], who: [i % 4, (i + 1) % 4], scores: [60, 70] }), 1000).toFixed(2)} ms`);
const hand = shuffle(rng, [...Array(52).keys()]).slice(0, 6);
const choice = discardSplit(models.nets.discard, hand, true);
console.log(`one discard: ${time(() => search.thinkDiscard(choice, hand, true, [90, 95]), 2).toFixed(0)} ms`);
// a pegging decision two cards into the round
const d = deals[7];
const pos = { me: 0, kept: d.kept[0], thrown: d.thrown[0], cut: d.cut, start: [80, 85], nowSlot: 0,
              hist: [{ seat: 1, slot: -1, card: d.kept[1][0] }] };
const legal = d.kept[0].map(() => true);
console.log(`one pegging move: ${time(() => search.think(pos, legal), 3).toFixed(0)} ms`);
