// Cards are integers 0-51 in the Python order (ml/features.py DECK): suit
// is card / 13 in S H D C order, rank is card % 13 from ace to king. Every
// exported net reads cards in this order, so it must never change.

export const SUITS = ['S', 'H', 'D', 'C'];
export const VALUES = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];
export const SYMBOL = { S: '♠', H: '♥', D: '♦', C: '♣' };
export const JACK = 10;

export const rank = (c) => c % 13;
export const suit = (c) => Math.floor(c / 13);
export const value = (c) => Math.min(c % 13 + 1, 10);
export const name = (c) => `${VALUES[rank(c)]}_of_${SUITS[suit(c)]}`;
export const label = (c) => VALUES[rank(c)] + SYMBOL[SUITS[suit(c)]];
export const isRed = (c) => suit(c) === 1 || suit(c) === 2;

// the 15 ways to keep 4 of 6, in itertools.combinations order, as Python
// tries them; THROW is what each leaves for the crib
export const KEEP = [];
export const THROW = [];
for (let a = 0; a < 6; a++)
  for (let b = a + 1; b < 6; b++)
    for (let c = b + 1; c < 6; c++)
      for (let d = c + 1; d < 6; d++) {
        KEEP.push([a, b, c, d]);
        THROW.push([0, 1, 2, 3, 4, 5].filter((i) => i !== a && i !== b && i !== c && i !== d));
      }

export function splitOf(thrownIdx) {
  const [x, y] = [...thrownIdx].sort((p, q) => p - q);
  return THROW.findIndex(([p, q]) => p === x && q === y);
}
