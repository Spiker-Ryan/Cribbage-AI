// What the plain nets would do: the discard net's split, and the pegging
// net's card (cribbage/players.py NetPlayer). Ties go to the first.
import { KEEP, THROW, rank, value } from './cards.js';
import { candidateIndex, encodeState } from './features.js';
import { scoreShow } from './scoring.js';

// hand6 -> fifteen [hand points, crib points] and the totals the net ranks
export function discardTotals(net, hand6, isDealer, capture) {
  const idx = new Int32Array(6), val = new Float64Array(6).fill(1);
  const pre = new Float64Array(net.layers[0].out);
  const totals = [], outs = [];
  for (let s = 0; s < 15; s++) {
    KEEP[s].forEach((j, n) => { idx[n] = hand6[j]; });
    THROW[s].forEach((j, n) => { idx[4 + n] = 52 + hand6[j]; });
    net.firstLayer(idx, val, 6, pre);
    const layers = capture ? [] : null;
    const out = net.rest(pre, layers);
    outs.push([out[0], out[1]]);
    if (capture) capture.push(layers);
    totals.push(out[0] + (isDealer ? 1 : -1) * out[1]);
  }
  return { totals, outs };
}

export function argmax(xs) {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i] > xs[best]) best = i;
  return best;
}

export const discardSplit = (net, hand6, isDealer) => argmax(discardTotals(net, hand6, isDealer).totals);

// The net's worth for each legal slot. view is an encodeState input; slots
// index cards. -> { values (aligned with slots), best (a slot) }
export function pegValues(net, view, slots, cards, capture) {
  const x = encodeState(net.width, view, net.x || (net.x = new Float64Array(net.width)));
  const idx = net.idx || (net.idx = new Int32Array(net.width));
  const val = net.val || (net.val = new Float64Array(net.width));
  let n = 0;
  for (let i = 0; i < x.length; i++) if (x[i] !== 0) { idx[n] = i; val[n] = x[i]; n++; }
  const out1 = net.layers[0].out;
  const pre = net.firstLayer(idx, val, n, net.pre || (net.pre = new Float64Array(out1)));
  const with_ = net.pre2 || (net.pre2 = new Float64Array(out1));
  const values = [], outs = [];
  let best = -1, bestValue = -Infinity;
  for (const s of slots) {
    const at = candidateIndex(net.width, cards[s]) * out1;
    for (let o = 0; o < out1; o++) with_[o] = pre[o] + net.firstT[at + o];
    const layers = capture ? [] : null;
    const out = net.rest(with_, layers);
    if (capture) capture.push({ slot: s, layers, inputs: Array.from(idx.subarray(0, n)).concat(at / out1),
                                values: Array.from(val.subarray(0, n)).concat(1) });
    const v = out[0] - out[1];
    outs.push([out[0], out[1]]);
    values.push(v);
    if (v > bestValue) { bestValue = v; best = s; }
  }
  return { values, outs, best };
}

export { rank, value, scoreShow };
