# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Three audiences, weighted equally:

- people curious about AI, drawn in by watching a neural network decide;
- cribbage players who want a strong, fair opponent;
- people the author shows the project to: employers, classmates, friends.

A visitor plays alone, one game at a time, in a desktop or phone browser.

## Product Purpose

Play a full two-player game of cribbage against a computer that plays to win games rather than points, then see how it decided.

What success looks like, in order:

1. The visitor plays a good game.
2. Afterwards, they are impressed and understand a little of how the model thinks.
3. If they find it cool, they share the game record, which the author uses to retrain the model.

## Positioning

The opponent is two neural networks (one rates discards, one rates pegging plays) plus a simulation that scores each option by its chance of winning the game from the current score. The site shows the model's actual numbers behind each move: every layer's units firing, the strongest connections, and the hands it imagined.

## Operating Context

- Runs entirely in the visitor's browser from static files, under a strict CSP with no outside requests. There are no accounts, cookies or tracking.
- Sharing a game is opt-in, per game, to the author's own endpoint. It sends only that game's cards and moves.
- Hidden information stays hidden:
  - During a deal, the panel shows the machine working, but never its cards, options, values or chances.
  - Once a deal's hands and crib have been counted, that deal's decisions open.
  - After the game, a review walks back through every decision of the game.
- "Save record" is available once the game is over, because the file holds both hands.

## Capabilities and Constraints

- Rules: standard two-player six-card cribbage to 121, including the go, last card, his heels, his nobs, flushes and the crib. The engine is a port of `cribbage/engine.py` and is tested against it.
- The browser version runs the same nets and simulation as the Python version. Its tests check it against cases the Python code worked out.
- Speed: a discard takes about 1 s, spread across cores in Web Workers. A pegging move takes about 0.2 s.
- Hosting must be free. The planned host is Cloudflare Pages, with a validating endpoint for shared games.
- Plain HTML, CSS and ES modules, with no build step and no dependencies.

## Brand Commitments

- Name: Cribbage AI.
- © 2026 Ryan Williams, under a personal-use license (LICENSE): view and personal changes only, no republishing, no commercial use.
- The existing copy is plain and specific. It shows numbers with their error bars and makes no hype claims.
- Visual world (chosen 2026-12-20 from three mockups): the "Arcade table". The felt fills the whole screen, with frosted-glass panels floating on it, a walnut pegboard, and white cards. The polish bar is NYT Games, Apple's own apps and Monument Valley.
- The board (chosen 2026-12-20): a real continuous cribbage board in clean, plain wood, laid out like a three-leg tournament board with start holes and a games strip, but with two lanes and no coloured tracks. Brass pegs are the computer, steel pegs are you.
- The layout (chosen 2026-12-20, "b-mix"): the board stands upright on the left under the scores, the computer sits across the top, the middle holds the deck, the count dial, the pile and the crib, and your hand fans out at the bottom between the prompt and the main button. The machine's panel is on the right. On a phone the board lies sideways above the table.
- Counting (chosen 2026-12-20): the computer counts its own hand and crib without a click. You call your own count on a keypad and peg what you call, never more than is there; points you miss go to nobody. Afterwards you see the hand's perfect count, item by item, without marking which items you missed.
- Pegging: every score is said at the scorer's seat ("+2 · Computer pegs 2 · Fifteen"), the score shows a +N badge, and the scorer's peg is ringed for a moment.

## Evidence on Hand

- Self-play win rates: 57.3% ± 0.5 against the earlier v3 model, over 2,000 duplicate deals. Comparisons against the other earlier versions are in README.md.
- No results against people exist yet. Never claim any.
- There are no testimonials, user counts or press. Do not invent them.

## Product Principles

1. The game comes first. Explanation never gets in the way of play.
2. Never leak hidden information during a deal.
3. Show the model's real numbers, not illustrations of them.
4. Claim only what has been measured.
5. Private by default. Anything that leaves the device does so only because the visitor chose it.

## Accessibility & Inclusion

No product-specific requirement was set. The default is WCAG 2.2 AA: full keyboard play, visible focus, reduced motion respected, and AA contrast on every text.
