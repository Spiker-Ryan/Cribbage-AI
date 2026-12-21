// One round from the cut onward, nets playing both seats: the single-round
// form of play_rounds in cribbage/batch.py, which tests hold it to. Seat 0
// deals. Rounds have no finish line: awards come back signed, positive for
// the dealer, for winprob.js to replay from any score.
import { JACK, rank, value } from './cards.js';
import { scoreRecent, scoreShow } from './scoring.js';
import { pegValues } from './players.js';

// kept [[4], [4]], thrown [[2], [2]], cut; nets indexed by who[seat];
// scores [dealer, pone] at the deal. forced[k] is the slot for the k-th card
// or -1; checkSeat counts how many of that seat's forced plays the net
// would not make. plays < 8 stops early, before the last card and the show.
export function playRound(nets, { kept, thrown, cut, who = [0, 0], scores = [0, 0], forced = null,
                                 checkSeat = -1, plays = 8 }) {
  const awards = [], running = [scores[0], scores[1]];
  const award = (seat, points) => {
    if (!points) return;
    running[seat] += points;
    awards.push(seat === 0 ? points : -points);
  };
  const alive = [[true, true, true, true], [true, true, true, true]];
  const seen = [new Uint8Array(52), new Uint8Array(52)];
  for (const s of [0, 1]) for (const c of [...kept[s], ...thrown[s], cut]) seen[s][c] = 1;
  const show = [scoreShow(kept[0], cut, false), scoreShow(kept[1], cut, false)];
  const recent = new Int32Array(8);
  let length = 0, count = 0, turn = 1, last = 0, misses = 0;
  const log = { seat: [], slot: [], legal: [], choices: [], before: [] };

  if (rank(cut) === JACK) award(0, 2);
  const legalOf = (s) => alive[s].map((a, j) => a && value(kept[s][j]) + count <= 31);
  const reset = () => { count = 0; length = 0; turn = 1 - last; };

  for (let k = 0; k < plays; k++) {
    let mine;
    for (;;) {
      mine = legalOf(turn);
      if (mine.some(Boolean)) break;
      if (legalOf(1 - turn).some(Boolean)) { turn = 1 - turn; continue; }
      award(last, 1);                       // the go
      reset();
    }
    const slots = [0, 1, 2, 3].filter((j) => mine[j]);
    const choices = new Set(slots.map((j) => rank(kept[turn][j]))).size;
    let slot = slots[0];
    log.legal.push(mine);
    log.choices.push(choices);
    log.before.push(awards.length);

    const script = forced ? forced[k] : -1;
    const ask = choices > 1 && (script < 0 || turn === checkSeat);
    if (ask) {
      const view = {
        held: kept[turn].map((c, j) => (alive[turn][j] ? c : -1)), seen: seen[turn],
        recent: recent.subarray(0, length), count,
        oppLeft: alive[1 - turn].filter(Boolean).length, isDealer: turn === 0,
        mine: running[turn], theirs: running[1 - turn], show: show[turn],
      };
      slot = pegValues(nets[who[turn]], view, slots, kept[turn]).best;
    }
    if (script >= 0) {
      if (turn === checkSeat && rank(kept[turn][slot]) !== rank(kept[turn][script])) misses++;
      slot = script;
    }

    const played = kept[turn][slot];
    log.seat.push(turn);
    log.slot.push(slot);
    alive[turn][slot] = false;
    seen[1 - turn][played] = 1;
    recent.copyWithin(1, 0, 7);
    recent[0] = played;
    length++;
    count += value(played);
    last = turn;
    award(turn, scoreRecent(recent, length, count));
    turn = 1 - turn;
    if (count === 31) reset();
  }

  let pegged = awards.length;
  if (plays === 8) {
    if (count > 0) award(last, 1);          // last card
    pegged = awards.length;
    award(1, show[1]);
    award(0, show[0]);
    award(0, scoreShow([...thrown[0], ...thrown[1]], cut, true));
  }
  return { awards, misses, pegged, ...log };
}
