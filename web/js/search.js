// Playing by simulation (cribbage/search.py): imagine what the other player
// could hold, play every option out against all of it, and take the one
// that wins most often, overruling the net only on a clear lead.
import { KEEP, THROW, rank } from './cards.js';
import { discardSplit, pegValues } from './players.js';
import { playRound } from './round.js';
import { randInt, shuffle } from './rng.js';
import { dealerWins } from './winprob.js';

export class Search {
  // models from net.js loadModels. options override manifest.settings.
  constructor(models, rng, options = {}) {
    const s = { ...models.manifest.settings, ...options };
    this.s = s;
    this.rng = rng;
    this.table = models.table;
    this.size = models.size;
    this.discard = models.nets.discard;
    this.net = models.nets[models.manifest.pegging];
    this.nets = [this.net, ...models.manifest.others.map((n) => models.nets[n])];
  }

  winFor(me, awards, start) {
    const d = dealerWins(awards, start, this.table, this.size);
    return me === 0 ? d : 1 - d;
  }

  // ---- discards -------------------------------------------------------

  // n imagined deals: the opponent's six, kept and thrown as their net
  // would, the cut, and which net they are
  dealAround(hand6, isDealer, n) {
    const pool = [];
    for (let c = 0; c < 52; c++) if (!hand6.includes(c)) pool.push(c);
    const worlds = [];
    for (let w = 0; w < n; w++) {
      for (let j = 0; j < 7; j++) {                 // a random seven, in random order
        const r = j + randInt(this.rng, pool.length - j);
        [pool[j], pool[r]] = [pool[r], pool[j]];
      }
      const six = pool.slice(0, 6);
      const s = discardSplit(this.discard, six, !isDealer);
      worlds.push({ theirs4: KEEP[s].map((i) => six[i]), theirs2: THROW[s].map((i) => six[i]),
                    cut: pool[6], net: randInt(this.rng, this.nets.length) });
    }
    return worlds;
  }

  // wins[split][world]: my chance of winning the game after each split
  discardWins(hand6, isDealer, scores, splits, worlds) {
    const me = isDealer ? 0 : 1;
    return splits.map((s) => {
      const kept = KEEP[s].map((i) => hand6[i]), thrown = THROW[s].map((i) => hand6[i]);
      return worlds.map((w) => {
        const both = me === 0 ? [kept, w.theirs4] : [w.theirs4, kept];
        const throws = me === 0 ? [thrown, w.theirs2] : [w.theirs2, thrown];
        const who = me === 0 ? [0, w.net] : [w.net, 0];
        const { awards } = playRound(this.nets, { kept: both, thrown: throws, cut: w.cut, who, scores });
        return this.winFor(me, awards, scores);
      });
    });
  }

  // choice: the net's split. scores: [dealer, pone]. -> the split to make,
  // and how every split fared, for the panel
  thinkDiscard(choice, hand6, isDealer, scores) {
    const { FIRST, FINALISTS, SECOND, THROW_CAUTION } = this.s;
    const all = [...Array(15).keys()];
    const early = this.discardWins(hand6, isDealer, scores, all, this.dealAround(hand6, isDealer, FIRST));
    const final = finalists(choice, early, FINALISTS);
    const late = this.discardWins(hand6, isDealer, scores, final, this.dealAround(hand6, isDealer, SECOND));
    return settleDiscard(choice, early, final, late, THROW_CAUTION);
  }

  // ---- pegging --------------------------------------------------------

  // Opponent hands that fit what I have seen, weighted by how well their
  // player's net explains the plays so far. pos: me (seat, 0 deals), kept,
  // thrown, cut, hist [{seat, slot (mine only, else -1), card}], nowSlot,
  // start [dealer, pone] at the deal.
  imagine(pos) {
    const { HANDS, DRAWS, STRICT, LOOSE, SURPRISE } = this.s;
    const hands = pos.hands ?? HANDS;
    const { me, kept, thrown, cut, hist, nowSlot, start } = pos;
    const opp = 1 - me, k = hist.length;
    const shown = hist.filter((h) => h.seat !== me).map((h) => h.card);
    const known = new Set([...kept, ...thrown, cut, ...shown]);
    const pool = [];
    for (let c = 0; c < 52; c++) if (!known.has(c)) pool.push(c);
    const need = 6 - shown.length;
    const found = [];
    let fit = 0;

    for (let attempt = 0; attempt < STRICT + LOOSE; attempt++) {
      const loose = attempt >= STRICT;
      if (loose ? found.length >= Math.floor(hands / 4) : fit >= hands) {
        if (loose) break;
        continue;
      }
      for (let d = 0; d < DRAWS; d++) {
        for (let j = 0; j < need; j++) {
          const r = j + randInt(this.rng, pool.length - j);
          [pool[j], pool[r]] = [pool[r], pool[j]];
        }
        let theirs4, theirs2;
        if (!loose) {
          // a six their discard net would have kept these from
          const six = shuffle(this.rng, [...shown, ...pool.slice(0, need)]);
          const s = discardSplit(this.discard, six, opp === 0);
          theirs4 = KEEP[s].map((i) => six[i]);
          if (!shown.every((c) => theirs4.includes(c))) continue;
          theirs2 = THROW[s].map((i) => six[i]);
        } else {
          const six = [...shuffle(this.rng, [...shown]), ...pool.slice(0, need)];
          theirs4 = six.slice(0, 4);
          theirs2 = six.slice(4);
        }
        const script = new Array(8).fill(-1);
        hist.forEach((h, j) => { script[j] = h.seat === me ? h.slot : theirs4.indexOf(h.card); });
        script[k] = nowSlot;
        const who = [0, 0];
        who[opp] = randInt(this.rng, this.nets.length);
        let misses = loose ? 2 : 0;
        if (k) {
          const both = me === 0 ? [kept, theirs4] : [theirs4, kept];
          const throws = me === 0 ? [thrown, theirs2] : [theirs2, thrown];
          const r = playRound(this.nets, { kept: both, thrown: throws, cut, who, scores: start,
                                           forced: script, checkSeat: opp, plays: k + 1 });
          // a hand that could have played when they said go is out
          let ok = true;
          for (let j = 0; j <= k && ok; j++)
            ok = r.seat[j] === (j < k ? hist[j].seat : me) && r.legal[j][script[j]];
          if (!ok) continue;
          misses += r.misses;
        }
        found.push({ theirs4, theirs2, script, who, misses });
        if (misses === 0) fit++;
      }
    }
    found.sort((a, b) => a.misses - b.misses);     // stable: first found first
    return found.slice(0, hands).map((f) => ({ ...f, weight: SURPRISE ** f.misses }));
  }

  // How much likelier each option is to win than the net's card, over the
  // same imagined hands. -> { options: [{slot, edge, error, win}], hands }
  compare(pos, legal, imagined = this.imagine(pos)) {
    const { me, kept, thrown, cut, hist, nowSlot, start } = pos;
    const k = hist.length;
    const options = [0, 1, 2, 3].filter((s) =>
      legal[s] && ![0, 1, 2, 3].some((t) => t < s && legal[t] && rank(kept[t]) === rank(kept[s])));
    const base = options.findIndex((s) => rank(kept[s]) === rank(kept[nowSlot]));
    if (!imagined.length) return { options: options.map((slot) => ({ slot })), hands: 0, imagined };
    const wins = imagined.map((h) => {
      const both = me === 0 ? [kept, h.theirs4] : [h.theirs4, kept];
      const throws = me === 0 ? [thrown, h.theirs2] : [h.theirs2, thrown];
      return options.map((o) => {
        const forced = h.script.slice();
        forced[k] = o;
        const { awards } = playRound(this.nets, { kept: both, thrown: throws, cut, who: h.who,
                                                   scores: start, forced });
        return this.winFor(me, awards, start);
      });
    });
    const total = Math.max(imagined.reduce((a, h) => a + h.weight, 0), 1e-9);
    const out = options.map((slot, o) => {
      const edge = wins.map((w) => w[o] - w[base]);
      const mean = edge.reduce((a, e, h) => a + e * imagined[h].weight, 0) / total;
      const error = Math.sqrt(edge.reduce((a, e, h) => a + (imagined[h].weight * (e - mean)) ** 2, 0)) / total;
      const win = wins.reduce((a, w, h) => a + w[o] * imagined[h].weight, 0) / total;
      return { slot, edge: mean, error, win };
    });
    return { options: out, hands: imagined.length, fit: imagined.filter((h) => h.misses === 0).length, imagined };
  }

  // -> the slot to play, and what the simulation found
  think(pos, legal) {
    const result = this.compare(pos, legal);
    let slot = pos.nowSlot, bestScore = -Infinity, best = null;
    if (result.hands) {
      for (const o of result.options) {
        const score = o.edge - this.s.CAUTION * o.error;
        if (score > bestScore) { bestScore = score; best = o.slot; }
      }
      if (bestScore > 1e-6) slot = best;
    }
    return { slot, netSlot: pos.nowSlot, ...result };
  }
}

export { pegValues };

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

// The net's split, then the others that won most often on the first deals.
export function finalists(choice, early, count) {
  const rating = early.map(mean);
  const others = [...rating.keys()].filter((s) => s !== choice).sort((a, b) => rating[b] - rating[a]);
  return [choice, ...others.slice(0, count)];
}

// Every finalist against the net's split on the same deals: the mean edge
// and its standard error. Overrule the net only past caution errors.
export function settleDiscard(choice, early, final, late, caution) {
  const wins = final.map((s, f) => [...early[s], ...late[f]]);
  const n = wins[0].length;
  const stats = final.map((s, f) => {
    const edge = wins[f].map((x, j) => x - wins[0][j]);
    const m = mean(edge);
    const sd = Math.sqrt(edge.reduce((a, e) => a + (e - m) ** 2, 0) / (n - 1));
    return { split: s, win: mean(wins[f]), edge: m, error: sd / Math.sqrt(n) };
  });
  let best = 0;
  const score = (x) => x.edge - caution * x.error;
  stats.forEach((x, f) => { if (score(x) > score(stats[best])) best = f; });
  return { split: score(stats[best]) > 1e-6 ? final[best] : choice, netSplit: choice,
           rating: early.map(mean), stats, deals: n };
}
