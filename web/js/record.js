// A game record: what was dealt each round and everything both sides did,
// enough to replay the game exactly. The page saves and shares these; the
// server and scripts/shared_games.py check one by replaying it, so a record
// that is not a real game by the rules is turned away.
//
// Cards are 0-51: suit is n / 13 in the order spades, hearts, diamonds,
// clubs, and rank is n % 13 from ace to king. Player 0 is the person,
// player 1 the computer.
import { Game } from './game.js';
import { makeRng } from './rng.js';

export const FORMAT = 'cribbage-ai-game';
export const VERSION = 3;          // 3 adds claims: what the person called for each count
const READS = [2, 3];
export const MAX_ROUNDS = 40;      // real games take 7 to 12 deals
export const MAX_BYTES = 64 * 1024;

const date = () => new Date().toISOString().slice(0, 10);

export function toRecord(game, ai = null, day = date()) {
  return {
    format: FORMAT,
    version: VERSION,
    date: day,
    players: ['person', 'computer'],
    ai,
    rounds: game.rounds.map((r) => ({
      dealer: r.dealer,
      hands: r.hands.map((h) => [...h]),
      thrown: r.thrown.map((t) => (t ? [...t] : null)),
      cut: r.cut,
      plays: r.plays.map((p) => [...p]),
      counted: r.counted,
      claims: [...(r.claims ?? [null, null, null])],
    })),
    scores: [...game.scores],
    winner: game.winner,
    finished: game.over,
  };
}

class Invalid extends Error {}
const need = (ok, why) => { if (!ok) throw new Invalid(why); };
const isCard = (c) => Number.isInteger(c) && c >= 0 && c < 52;
const cards = (x, n) => Array.isArray(x) && x.length === n && x.every(isCard);

// -> { record, game }: the record rebuilt from the replay, so it holds only
// the fields above. Throws an Error saying what is wrong.
export function replay(input) {
  need(input && typeof input === 'object' && !Array.isArray(input), 'a record is an object');
  need(input.format === FORMAT && READS.includes(input.version), `format must be ${FORMAT} version ${READS.join(' or ')}`);
  const rounds = input.rounds;
  need(Array.isArray(rounds) && rounds.length >= 1 && rounds.length <= MAX_ROUNDS, `1 to ${MAX_ROUNDS} rounds`);

  const game = new Game(makeRng(1), rounds[0]?.dealer);
  rounds.forEach((r, i) => {
    const at = `round ${i + 1}`;
    need(r && typeof r === 'object', `${at}: not an object`);
    need(r.dealer === 0 || r.dealer === 1, `${at}: dealer is 0 or 1`);
    need(i === 0 || r.dealer === 1 - rounds[i - 1].dealer, `${at}: the deal alternates`);
    need(Array.isArray(r.hands) && r.hands.length === 2 && r.hands.every((h) => cards(h, 6)), `${at}: two hands of six cards`);
    need(Array.isArray(r.thrown) && r.thrown.length === 2 && r.thrown.every((t) => t === null || cards(t, 2)), `${at}: thrown is two pairs or nulls`);
    need(r.cut === null || isCard(r.cut), `${at}: the cut is a card or null`);
    need(Array.isArray(r.plays) && r.plays.length <= 8, `${at}: at most eight plays`);
    need(r.plays.every((p) => Array.isArray(p) && p.length === 2 && (p[0] === 0 || p[0] === 1) && isCard(p[1])), `${at}: a play is [player, card]`);
    need([0, 1, 2, 3].includes(r.counted), `${at}: counted is 0 to 3`);
    const claims = r.claims ?? [null, null, null];
    need(Array.isArray(claims) && claims.length === 3
         && claims.every((x, k) => x === null || (k < r.counted && Number.isInteger(x) && x >= 0 && x <= 29)),
         `${at}: claims are three counts of 0 to 29, or nulls`);
    const dealt = new Set([...r.hands.flat(), ...(r.cut === null ? [] : [r.cut])]);
    need(dealt.size === 12 + (r.cut === null ? 0 : 1), `${at}: a card appears twice`);

    need(!game.over, `${at}: the game was already over`);
    try {
      if (i === 0) game.deal(r.hands.map((h) => [...h]));
      else {
        need(game.phase === 'done', `round ${i}: it never finished`);
        game.nextRound(r.hands.map((h) => [...h]));
      }
      for (const p of [0, 1]) if (r.thrown[p]) game.discard(p, r.thrown[p]);
      if (r.cut !== null) {
        need(game.phase === 'cut', `${at}: cut before both threw`);
        game.cutDeck(r.cut);
      }
      for (const [p, c] of r.plays) {
        need(!game.over, `${at}: a play after the game ended`);
        game.play(p, c);
      }
      for (let k = 0; k < r.counted; k++) {
        need(!game.over, `${at}: a count after the game ended`);
        need(claims[k] === null || game.shows()[k].player === 0, `${at}: only the person calls a count`);
        game.count_(k, claims[k]);
      }
    } catch (e) {
      if (e instanceof Invalid) throw e;
      throw new Invalid(`${at}: ${e.message}`);
    }
  });

  if (input.scores !== undefined)
    need(Array.isArray(input.scores) && input.scores[0] === game.scores[0] && input.scores[1] === game.scores[1],
         `the scores should be ${game.scores.join('-')}`);
  if (input.winner !== undefined) need(input.winner === game.winner, 'the winner does not match');
  if (input.finished !== undefined) need(input.finished === game.over, 'finished does not match');

  const day = typeof input.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(input.date) ? input.date : null;
  return { record: toRecord(game, cleanAi(input.ai), day), game };
}

function cleanAi(ai) {
  if (!ai || typeof ai !== 'object') return null;
  const word = (x) => (typeof x === 'string' && /^[\w.+-]{1,40}$/.test(x) ? x : null);
  return { pegging: word(ai.pegging), discard: word(ai.discard), search: ai.search === true };
}
