// Chance of winning the game once a round is over, from the score at the
// deal and every award in order (cribbage/batch.py outcomes). If someone
// reaches 121, whoever got there first won; otherwise the win table says.
export const TARGET = 121;

// awards: signed points in the order given, positive for the dealer.
// start: [dealer's score, pone's score] at the deal. -> P(dealer wins)
export function dealerWins(awards, start, table, size = TARGET) {
  let d = start[0], p = start[1], dStep = Infinity, pStep = Infinity;
  for (let j = 0; j < awards.length; j++) {
    const a = awards[j];
    if (a > 0) { d += a; if (d >= TARGET && dStep === Infinity) dStep = j; }
    else { p -= a; if (p >= TARGET && pStep === Infinity) pStep = j; }
  }
  if (d >= TARGET || p >= TARGET) return dStep < pStep ? 1 : 0;
  // the deal passes: the old pone deals next
  return 1 - table[Math.min(p, size - 1) * size + Math.min(d, size - 1)];
}
