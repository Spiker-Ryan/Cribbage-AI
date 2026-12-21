// The computer player in the page: the nets run here, for the panel that
// shows them at work, and the simulation runs in workers, one per spare
// core, so the page never freezes while it thinks.
import { THROW, rank } from './cards.js';
import { loadModels } from './net.js';
import { argmax, discardTotals, pegValues } from './players.js';
import { freshSeed } from './rng.js';
import { finalists, settleDiscard } from './search.js';

export class AI {
  static async create(base = 'models/') {
    const ai = new AI();
    ai.models = await loadModels((f) => fetch(base + f).then((r) => {
      if (!r.ok) throw new Error(`could not load ${f} (${r.status})`);
      return r.arrayBuffer();
    }));
    const cores = Math.max(1, Math.min((navigator.hardwareConcurrency || 2) - 1, 6));
    ai.pending = new Map();
    ai.next = 0;
    ai.workers = Array.from({ length: cores }, () => {
      const w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
      w.onmessage = ({ data }) => {
        const p = ai.pending.get(data.id);
        ai.pending.delete(data.id);
        if (data.error) p.reject(new Error(data.error)); else p.resolve(data.result);
      };
      return w;
    });
    await Promise.all(ai.workers.map((w) => ai.call(w, 'init', { seed: freshSeed() })));
    return ai;
  }

  call(worker, type, args) {
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ id, type, args });
    });
  }

  // n imagined deals, shared out among the workers, every split meeting
  // the same deals -> wins[split][deal]
  async spread(hand, isDealer, scores, splits, n) {
    const k = this.workers.length;
    const parts = await Promise.all(this.workers.map((w, i) => {
      const share = Math.floor(n / k) + (i < n % k ? 1 : 0);
      return share ? this.call(w, 'discardWins', { hand, isDealer, scores, splits, n: share }) : splits.map(() => []);
    }));
    return splits.map((_, s) => parts.flatMap((p) => p[s]));
  }

  // scores: [mine, theirs] -> { thrown, explain }
  async discard(hand, isDealer, scores) {
    const capture = [];
    const net = discardTotals(this.models.nets.discard, hand, isDealer, capture);
    const choice = argmax(net.totals);
    const s = this.models.manifest.settings;
    const start = isDealer ? scores : [scores[1], scores[0]];
    const all = [...Array(15).keys()];
    const early = await this.spread(hand, isDealer, start, all, s.FIRST);
    const final = finalists(choice, early, s.FINALISTS);
    const late = await this.spread(hand, isDealer, start, final, s.SECOND);
    const sim = settleDiscard(choice, early, final, late, s.THROW_CAUTION);
    return {
      thrown: THROW[sim.split].map((i) => hand[i]),
      explain: { kind: 'discard', hand, isDealer, scores, net: { ...net, choice, layers: capture }, sim },
    };
  }

  // game: a Game; player: the computer's index -> { card, explain }
  async play(game, player) {
    const legal = game.legal(player);
    const kept = game.hands[player];
    const view = game.view(player);
    const capture = [];
    const slots = legal.map((c) => kept.indexOf(c));
    const net = pegValues(this.models.nets[this.models.manifest.pegging], view, slots, kept, capture);
    const netCard = kept[net.best];
    const explain = { kind: 'play', legal, kept, view: { ...view, seen: Array.from(view.seen) },
                      net: { ...net, slots, layers: capture }, scores: [...game.scores] };
    if (new Set(legal.map(rank)).size === 1) return { card: netCard, explain: { ...explain, sim: null } };
    const pos = game.position(player, netCard);
    const mask = kept.map((c) => legal.includes(c));
    const sim = await this.call(this.workers[0], 'think', { pos, legal: mask });
    return { card: kept[sim.slot], explain: { ...explain, sim } };
  }
}
