// A game between two players, by the rules in cribbage/engine.py: deal,
// discard, cut, pegging, the show, first to 121 the moment it happens.
// Players are 0 and 1; whoever plays them drives the game from outside.
import { JACK, rank, value } from './cards.js';
import { playBreakdown, showBreakdown } from './scoring.js';
import { randInt, shuffle } from './rng.js';

export const TARGET = 121;

export class Game {
  constructor(rng, dealer = randInt(rng, 2)) {
    this.rng = rng;
    this.scores = [0, 0];
    this.dealer = dealer;
    this.over = false;
    this.winner = null;
    this.events = [];
    this.round = 0;
    this.phase = 'new';
    this.rounds = [];      // what was dealt and done each round: the game's record
  }

  get pone() { return 1 - this.dealer; }
  seat(player) { return player === this.dealer ? 0 : 1; }    // the simulator's seats: 0 deals

  award(player, points, why) {
    if (this.over || !points) return;
    this.scores[player] += points;
    this.events.push({ type: 'points', player, points, why, scores: [...this.scores] });
    if (this.scores[player] >= TARGET) {
      this.over = true;
      this.winner = player;
      this.phase = 'over';
      this.events.push({ type: 'win', player });
    }
  }

  // hands [[6], [6]] by player, or dealt from a shuffled deck
  deal(hands = null) {
    this.round += 1;
    const deck = shuffle(this.rng, [...Array(52).keys()]);
    if (!hands) {
      hands = [[], []];
      for (let i = 0; i < 12; i += 2) { hands[this.pone].push(deck[i]); hands[this.dealer].push(deck[i + 1]); }
    }
    const used = new Set(hands.flat());
    this.deck = deck.filter((c) => !used.has(c));
    this.dealt = hands.map((h) => [...h]);
    this.hands = hands.map((h) => [...h]);
    this.thrown = [null, null];
    this.crib = [];
    this.cut = null;
    this.phase = 'discard';
    this.events.push({ type: 'deal', round: this.round, dealer: this.dealer });
    this.rounds.push({ dealer: this.dealer, hands: hands.map((h) => [...h]), thrown: [null, null], cut: null, plays: [], counted: 0,
                      claims: [null, null, null] });
  }

  discard(player, cards) {
    const hand = this.hands[player];
    if (this.phase !== 'discard' || this.thrown[player]) throw new Error('not discarding now');
    if (cards.length !== 2 || cards[0] === cards[1] || !cards.every((c) => hand.includes(c)))
      throw new Error('throw two different cards from your hand');
    this.thrown[player] = [...cards];
    this.rounds.at(-1).thrown[player] = [...cards];
    this.hands[player] = hand.filter((c) => !cards.includes(c));
    if (this.thrown[0] && this.thrown[1]) {
      this.crib = [...this.thrown[0], ...this.thrown[1]];
      this.phase = 'cut';
    }
  }

  cutDeck(card = this.deck[randInt(this.rng, this.deck.length)]) {
    if (this.phase !== 'cut') throw new Error('not time to cut');
    this.cut = card;
    this.rounds.at(-1).cut = card;
    this.start = [...this.scores];         // what pegging starts from, for the simulation
    this.events.push({ type: 'cut', card });
    if (rank(card) === JACK) this.award(this.dealer, 2, 'his heels');
    if (this.over) return;
    this.held = this.hands.map((h) => [...h]);
    this.turn = this.pone;
    this.count = 0;
    this.pile = [];
    this.history = [];
    this.last = null;
    this.phase = 'peg';
    this.settle();
  }

  legal(player) { return this.held[player].filter((c) => value(c) + this.count <= 31); }

  // Moves the turn on past anyone who cannot play, paying the go, the last
  // card, and ending pegging when both hands are empty.
  settle() {
    for (;;) {
      if (this.over) return;
      if (!this.held[0].length && !this.held[1].length) {
        if (this.count > 0) this.award(this.last, 1, 'last card');
        if (!this.over) this.phase = 'show';
        return;
      }
      if (this.legal(this.turn).length) return;
      const other = 1 - this.turn;
      if (this.legal(other).length) {
        if (this.held[this.turn].length) this.events.push({ type: 'go', player: this.turn });
        this.turn = other;
        continue;
      }
      this.award(this.last, 1, 'go');
      this.pile = [];
      this.count = 0;
      this.turn = 1 - this.last;
      this.events.push({ type: 'reset' });
    }
  }

  play(player, card) {
    if (this.phase !== 'peg' || player !== this.turn) throw new Error('not your turn');
    if (!this.legal(player).includes(card)) throw new Error('that card would go past 31');
    this.held[player] = this.held[player].filter((c) => c !== card);
    this.history.push({ player, card });
    this.rounds.at(-1).plays.push([player, card]);
    this.pile.push(card);
    this.count += value(card);
    this.last = player;
    this.events.push({ type: 'play', player, card, count: this.count });
    for (const item of playBreakdown(this.pile)) this.award(player, item.points, item.kind);
    if (this.over) return;
    if (this.count === 31) {
      this.pile = [];
      this.count = 0;
      this.turn = 1 - this.last;
      this.events.push({ type: 'reset' });
    } else this.turn = 1 - player;
    this.settle();
  }

  // the counts in order: pone's hand, the dealer's, the crib
  shows() {
    return [
      { player: this.pone, what: 'hand', cards: this.hands[this.pone], isCrib: false },
      { player: this.dealer, what: 'hand', cards: this.hands[this.dealer], isCrib: false },
      { player: this.dealer, what: 'crib', cards: this.crib, isCrib: true },
    ].map((s) => {
      const items = showBreakdown(s.cards, this.cut, s.isCrib);
      return { ...s, items, points: items.reduce((a, x) => a + x.points, 0) };
    });
  }

  // Counts the next show. claimed is what the person called for it, or null
  // to count it in full: you peg what you call, never more than is there,
  // and what you miss goes to nobody.
  count_(step, claimed = null) {
    const r = this.rounds.at(-1);
    if (this.phase !== 'show' || step !== r.counted) throw new Error('not time to count that');
    if (claimed !== null && !(Number.isInteger(claimed) && claimed >= 0 && claimed <= 29)) throw new Error('a count is 0 to 29');
    const s = this.shows()[step];
    const pegged = claimed === null ? s.points : Math.min(claimed, s.points);
    r.counted = step + 1;
    r.claims[step] = claimed;
    this.award(s.player, pegged, s.what === 'crib' ? 'crib' : 'hand');
    this.events.push({ type: 'show', ...s, claimed, pegged });
    if (step === 2 && !this.over) this.phase = 'done';
    return { ...s, claimed, pegged };
  }

  countAll() { for (let i = 0; i < 3 && !this.over; i++) this.count_(i); }

  nextRound(hands = null) {
    this.dealer = this.pone;
    this.deal(hands);
  }

  // what a pegging net sees, for player
  view(player) {
    const seen = new Uint8Array(52);
    for (const c of [...this.hands[player], ...this.thrown[player], this.cut, ...this.history.map((h) => h.card)]) seen[c] = 1;
    return {
      held: this.held[player], seen, recent: [...this.pile].reverse(), count: this.count,
      oppLeft: this.held[1 - player].length, isDealer: player === this.dealer,
      mine: this.scores[player], theirs: this.scores[1 - player], show: this.showOf(player),
    };
  }

  showOf(player) { return showBreakdown(this.hands[player], this.cut, false).reduce((a, x) => a + x.points, 0); }

  // what the simulation needs, for player: slots index their four kept cards
  position(player, nowCard) {
    const kept = this.hands[player];
    return {
      me: this.seat(player), kept, thrown: this.thrown[player], cut: this.cut,
      start: [this.start[this.dealer], this.start[this.pone]], nowSlot: kept.indexOf(nowCard),
      hist: this.history.map((h) => ({ seat: this.seat(h.player), slot: h.player === player ? kept.indexOf(h.card) : -1,
                                        card: h.card })),
    };
  }
}
