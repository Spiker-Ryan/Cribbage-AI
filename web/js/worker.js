// Runs the simulation off the page's thread. Each worker loads the nets
// once and answers: discardWins over its share of imagined deals, or a
// whole pegging decision.
import { loadModels } from './net.js';
import { makeRng } from './rng.js';
import { Search } from './search.js';

let search = null;

self.onmessage = async ({ data: { id, type, args } }) => {
  try {
    let result;
    if (type === 'init') {
      const models = await loadModels((f) => fetch(new URL(`../models/${f}`, import.meta.url))
        .then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.arrayBuffer(); }));
      search = new Search(models, makeRng(args.seed));
      result = true;
    } else if (type === 'discardWins') {
      const { hand, isDealer, scores, splits, n } = args;
      result = search.discardWins(hand, isDealer, scores, splits, search.dealAround(hand, isDealer, n));
    } else if (type === 'think') {
      const r = search.think(args.pos, args.legal);
      // the panel shows a few of the hands it imagined, likeliest first
      const sample = [...r.imagined].sort((a, b) => b.weight - a.weight).slice(0, 8)
        .map((h) => ({ cards: h.theirs4, weight: h.weight }));
      result = { slot: r.slot, netSlot: r.netSlot, options: r.options, hands: r.hands, fit: r.fit, sample };
    }
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: String(error && error.stack || error) });
  }
};
