// The browser version against cases worked out by the Python one
// (scripts/export_web.py). Run: node --test web/test
import test from 'node:test';
import assert from 'node:assert/strict';
import { fixtures as fx, models, id } from './helpers.mjs';
import { scorePlay, scoreShow, showBreakdown } from '../js/scoring.js';
import { encodeState, candidateIndex } from '../js/features.js';
import { discardTotals, discardSplit, pegValues } from '../js/players.js';
import { playRound } from '../js/round.js';
import { Search } from '../js/search.js';
import { THROW } from '../js/cards.js';
import { makeRng } from '../js/rng.js';

const close = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);
const nets = fx.nets.map((n) => models.nets[n]);

test('hands and cribs count as the engine counts them', () => {
  for (const [hand, cut, crib, want] of fx.shows) {
    assert.equal(scoreShow(hand, cut, crib), want, JSON.stringify([hand, cut, crib]));
    assert.equal(showBreakdown(hand, cut, crib).reduce((s, x) => s + x.points, 0), want);
  }
});

test('pegging points as the engine counts them', () => {
  for (const [pile, want] of fx.pegs) assert.equal(scorePlay(pile), want, JSON.stringify(pile));
});

function view(state) {
  const me = state.player;
  const mine = state.my_hand.map(id);
  const played = state.history.filter(([p]) => p === me).map(([, c]) => id(c));
  const seen = new Uint8Array(52);
  for (const c of [...mine, ...state.my_thrown.map(id), id(state.cut), ...state.history.map(([, c]) => id(c))]) seen[c] = 1;
  return {
    held: mine, seen, recent: state.pile.map(id).reverse(), count: state.count,
    oppLeft: 4 - state.history.filter(([p]) => p !== me).length, isDealer: state.is_dealer,
    mine: state.scores[0], theirs: state.scores[1], show: scoreShow([...mine, ...played], id(state.cut), false),
  };
}

test('every encoding matches ml/features.py', () => {
  for (const d of fx.decisions) {
    const v = view(d.state);
    for (const [width, rows] of Object.entries(d.encodings)) {
      for (const [card, idx, val] of rows) {
        const x = encodeState(+width, v);
        x[candidateIndex(+width, id(card))] = 1;
        const got = [...x.keys()].filter((i) => x[i] !== 0);
        assert.deepEqual(got, idx, `${width} ${card}`);
        got.forEach((i, j) => close(x[i], val[j], 1e-6, `input ${i}`));
      }
    }
  }
});

test('the pegging nets give the same values and pick the same card', () => {
  let picks = 0, ties = 0;
  for (const d of fx.decisions) {
    const v = view(d.state), cards = d.legal.map(id), slots = cards.map((_, j) => j);
    for (const [name, outs] of Object.entries(d.values)) {
      const got = pegValues(models.nets[name], v, slots, cards);
      got.outs.forEach(([a, b], j) => { close(a, outs[j][0], 2e-4, name); close(b, outs[j][1], 2e-4, name); });
      const want = outs.map(([a, b]) => a - b);
      const sorted = [...want].sort((a, b) => b - a);
      // cards of one rank tie exactly under the suit-blind nets, and both
      // sides then take the first; only a gap too small to trust is skipped
      const gap = sorted[0] - sorted[1];
      if (gap > 0 && gap < 1e-4) { ties++; continue; }
      assert.equal(got.best, want.indexOf(sorted[0]), name);
      picks++;
    }
  }
  assert.ok(picks > 500 && ties < picks / 50, `${picks} picks, ${ties} near-ties`);
});

test('the discard net gives the same values and the same throw', () => {
  for (const [hand, dealer, thrown, outs] of fx.discards) {
    const got = discardTotals(models.discard ?? models.nets.discard, hand, dealer);
    got.outs.forEach(([a, b], s) => { close(a, outs[s][0], 2e-4, 'hand'); close(b, outs[s][1], 2e-4, 'crib'); });
    const split = discardSplit(models.nets.discard, hand, dealer);
    assert.deepEqual(THROW[split].map((i) => hand[i]).sort(), [...thrown].sort());
  }
});

test('whole rounds match the batched simulator, card for card', () => {
  for (const r of fx.rounds) {
    const free = playRound(nets, { kept: r.kept, thrown: r.thrown, cut: r.cut, who: r.who, scores: r.scores });
    assert.deepEqual(free.seat, r.seat);
    assert.deepEqual(free.slot, r.slot);
    assert.deepEqual(free.awards, r.awards);
    const forced = playRound(nets, { kept: r.kept, thrown: r.thrown, cut: r.cut, who: r.who, scores: r.scores,
                                     forced: r.forced, checkSeat: r.check });
    assert.deepEqual(forced.slot, r.forced_slot);
    assert.deepEqual(forced.awards, r.forced_awards);
    assert.equal(forced.misses, r.misses);
  }
});

test('discard simulation scores the same deals the same way', () => {
  const d = fx.discard_wins, search = new Search(models, makeRng(1));
  d.hands.forEach((hand, n) => {
    const worlds = d.world[2][n].map((cut, w) => ({
      theirs4: d.world[0][n][w], theirs2: d.world[1][n][w], cut, net: d.world[3][n][w] }));
    const got = search.discardWins(hand, d.is_dealer[n], d.scores[n], [...Array(15).keys()], worlds);
    got.forEach((row, s) => row.forEach((x, w) => close(x, d.wins[n][s][w], 1e-6, `split ${s}`)));
  });
});

test('pegging simulation scores the same imagined hands the same way', () => {
  const search = new Search(models, makeRng(1));
  for (const c of fx.compares) {
    const k = c.hist_seat[0].length;
    const pos = {
      me: c.me[0], kept: c.kept[0], thrown: c.thrown[0], cut: c.cut[0], nowSlot: c.slot[0], start: c.start[0],
      hist: c.hist_seat[0].map((seat, j) => ({ seat, slot: c.hist_slot[0][j], card: c.hist_card[0][j] })),
    };
    const im = c.imagined;
    const imagined = im.i.map((_, h) => ({ theirs4: im.theirs4[h], theirs2: im.theirs2[h], script: im.script[h],
                                            who: im.who[h], weight: im.weight[h], misses: 0 }));
    const got = search.compare(pos, c.legal[0], imagined);
    assert.ok(k >= 0 && got.options.length >= 1);
    for (const o of got.options) {
      close(o.edge, c.edge[0][o.slot], 1e-5, 'edge');
      close(o.error, c.error[0][o.slot], 1e-5, 'error');
    }
    c.edge[0].forEach((e, s) => { if (e === null || e === -Infinity) assert.ok(!got.options.some((o) => o.slot === s)); });
  }
});

test('the fast counts agree with the itemised ones', async () => {
  const { scoreRecent } = await import('../js/scoring.js');
  for (const [pile, want] of fx.pegs) {
    const recent = [...pile].reverse();
    const count = pile.reduce((s, c) => s + Math.min(c % 13 + 1, 10), 0);
    assert.equal(scoreRecent(recent, recent.length, count), want);
  }
});
