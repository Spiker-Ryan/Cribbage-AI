// Whole games on the browser's rules against the Python engine's: the same
// deals and the same nets have to end with the same scores.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fixtures as fx, models } from './helpers.mjs';
import { Game } from '../js/game.js';
import { THROW } from '../js/cards.js';
import { discardSplit, pegValues } from '../js/players.js';
import { makeRng } from '../js/rng.js';
import { Search } from '../js/search.js';

test('whole games end as they did on the engine', () => {
  let ties = 0;
  for (const g of fx.games) {
    const nets = g.nets.map((n) => models.nets[n]);
    const game = new Game(makeRng(1), g.rounds[0].dealer);
    g.rounds.forEach((r, i) => {
      if (i === 0) game.deal(r.hands.map((h) => [...h])); else game.nextRound(r.hands.map((h) => [...h]));
      assert.equal(game.dealer, r.dealer);
      for (const p of [0, 1]) {
        const hand = game.hands[p];
        const split = discardSplit(models.nets.discard, hand, p === game.dealer);
        game.discard(p, THROW[split].map((j) => hand[j]));
      }
      game.cutDeck(r.cut);
      let j = 0;
      while (game.phase === 'peg') {
        const p = game.turn, legal = game.legal(p);
        const { best, values } = pegValues(nets[p], game.view(p), legal.map((_, k) => k), legal);
        const [who, theirs] = r.plays[j++];
        assert.equal(p, who, `round ${i + 1}: whose turn`);
        // a suit-blind net values two cards of one rank exactly alike, and
        // which of them Python took is down to rounding: follow it there
        const at = legal.indexOf(theirs);
        if (at !== best) {
          assert.ok(theirs % 13 === legal[best] % 13 && Math.abs(values[at] - values[best]) < 1e-9,
                    `round ${i + 1}: played ${legal[best]}, Python ${theirs}`);
          ties++;
        }
        game.play(p, theirs);
      }
      if (game.phase === 'show') game.countAll();
      assert.deepEqual(game.scores, r.scores, `round ${i + 1}`);
    });
    assert.equal(game.winner, g.winner);
  }
  assert.ok(ties < 20, `${ties} ties followed`);
});

test('the simulation thinks from what its player can see', () => {
  const rng = makeRng(5), search = new Search(models, rng, { HANDS: 16 });
  const game = new Game(rng, 0);
  game.deal();
  for (const p of [0, 1]) game.discard(p, game.hands[p].slice(0, 2));
  game.cutDeck(game.deck[0]);
  let checked = 0;
  while (game.phase === 'peg' && !game.over) {
    const p = game.turn, legal = game.legal(p), kept = game.hands[p];
    const pos = game.position(p, legal[0]);
    if (new Set(legal.map((c) => c % 13)).size > 1 && pos.hist.length) {
      const opp = game.hands[1 - p];
      const shown = game.history.filter((h) => h.player !== p).map((h) => h.card);
      for (const h of search.imagine(pos)) {
        assert.ok(shown.every((c) => h.theirs4.includes(c)), 'shown cards are in every hand');
        assert.ok(h.theirs4.every((c) => !kept.includes(c) && !game.thrown[p].includes(c) && c !== game.cut));
      }
      const r = search.think(pos, kept.map((c) => legal.includes(c)));
      assert.ok(legal.includes(kept[r.slot]));
      checked++;
      void opp;
    }
    game.play(p, legal[0]);
  }
  assert.ok(checked >= 1);
});
