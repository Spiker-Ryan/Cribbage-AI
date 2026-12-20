# Cribbage AI

Learning neural networks by building a cribbage agent. Exhaustive search
provides ground-truth labels and grades the models, so every stage can be
checked against a known-correct answer rather than a loss curve.

## Layout

    cribbage/    rules - cards, scoring, engine, players
    ml/          features, models, training, evaluation
    scripts/     data generation and head-to-head evaluation
    tests/       known-answer tests and engine invariants
    data/        generated datasets (gitignored, regenerate with scripts/)
    checkpoints/ trained weights

`cribbage/scoring.py` is verified exhaustively against an independently
written scorer across all 12,994,800 possible (hand + cut) positions:
mean 4.7692, max 29, and the impossible scores come out as 19/25/26/27.

## Stages

**1a - discard value net.** Input: 6 cards plus which 2 are thrown. Output:
expected hand points, labelled exactly by averaging over all 46 unseen cuts.
No game engine required.

> EV loss 0.0009 points per hand, picks the true best split 91.1% of the
> time. Random gives up 3.78. A linear model on the same features manages
> only 15.8% - every cribbage scoring rule is an interaction between cards,
> which a linear model cannot represent at all.

**1b - add the crib.** Two outputs, hand EV and crib EV, combined afterwards
as `hand ± crib` by who deals. Keeping the sign outside the network means it
cannot be learned backwards. Crib EV is Monte Carlo, since the opponent's two
throws are unknown.

> EV loss 0.0044 as dealer, 0.0085 as pone. Throws a 5 into its own crib
> 39.1% of the time and into the opponent's 2.6% - textbook strategy, never
> encoded anywhere, learned entirely from expected values.

**3 - pegging net.** Value net over (state, candidate card) -> points taken
and points given up. Labels come from real games: the differential over the
rest of the round. There is no formula to enumerate here, which is why the
engine had to exist first.

> 68.3% win rate against random pegging, +10 points per game, with both
> sides discarding identically so pegging is the only variable.

**4 - self-play iteration.** Regenerate the pegging data with trained models
at the table, retrain, repeat. One play in ten is random, so the data holds
the moves the model would not have made, with real outcomes attached.

Graded on duplicate deals: each deal is played twice with the seats swapped,
and both sides discard with the same model, so identical hands and cribs get
counted and only pegging differs. Noise drops from ±0.5 to ±0.1 points a
game - enough to separate neighbouring versions, which random deals are not.

Pegging points per game, row against column (±0.07):

|              | random |    v1 |    v2 |    v3 |
|--------------|-------:|------:|------:|------:|
| v1           |  +9.46 |       |       |       |
| v2           |  +9.28 | +1.69 |       |       |
| v3           |  +9.46 | +1.11 | +1.47 |       |
| v4 self-play |  +9.59 | +1.29 | +0.41 | +1.05 |
| v4 pool      |  +9.92 | +2.16 | +1.33 | +0.61 |

> Pure self-play does not converge cleanly. Each version is labelled by
> games against its predecessor, so it learns to beat that predecessor in
> particular and gives some of it back elsewhere - three times running.
> The self-play v4 beats v3 by 1.05 and v2 by only 0.41.
>
> Drawing each seat's policy from {v1, v2, v3} instead labels decisions by
> what they are worth against the whole population. That model beats every
> earlier version, is the best of all against random and v1, and edges the
> self-play v4 head to head (+0.13 ± 0.06).

Gains are shrinking - v3 over v2 by 1.47, the pool v4 over v3 by 0.61 - and
"consecutive versions draw" is the wrong stopping rule when a version can
beat its predecessor while getting worse against the rest. The test is
whether it beats every earlier version.

**Suit-blind pegging inputs.** No pegging rule looks at suit, but the
610-wide card encoding made the net learn that separately for each suit:
the pool v4 valued two cards of the same rank - identical plays - 0.11
points apart on average and up to 1.95, against 0.67 between different
ranks. Encoding each card by rank alone (181 inputs), on the same data:

| v4 ranks vs  | v4 pool |    v3 |    v1 | random |
|--------------|--------:|------:|------:|-------:|
| win rate     |   51.5% | 53.1% | 55.4% |  70.7% |
| pegging diff |   +0.77 | +1.43 | +2.74 | +10.43 |

> Same data and network, only the encoding changed, and it gained more
> than the whole v3 -> pool v4 generation did (+0.77 against +0.61). It
> stopped overfitting too: validation loss was still falling at epoch 15,
> where the card-encoded nets peaked at 7. The smaller rows also fit the
> whole 10.6M-decision file in memory, and training on all of it adds a
> little more - 52.3% against the pool v4, +0.16 ± 0.05 pegging points
> over the 5M-row version (its win-rate edge, 50.5% ± 0.3, is not yet
> significant). That model, `v4_ranks_all`, is the default now
> (`pegging_net.pt`).
>
> Every gain so far has converted to wins at roughly 2 points of win rate
> per pegging point per game - but all of these models maximise points,
> and none can see the score.

**5 - playing for wins.** The goal is games, but every net above maximises
points and none can see the score. Two questions first: what is a position
worth in wins, and how much does chasing points give away?

*The table.* P(win) for every score, either player dealing. The agent is
blind to the score, so it plays a round the same way from anywhere: simulate
600,000 rounds with no finish line, log every award in order, and work
backwards from 121. Order matters, since pone counts first.

> Against 60,000 whole games it never saw, predicted and observed win rates
> agree within 0.3 points at every stage of the game. The first dealer wins
> 56.0%. One more point is worth 2% of a game at 0-0, 9.4% to pone at
> 110-110, and 0.1% to the dealer at 105-118 - all one to the agent.

*The gap.* For decisions the agent really faces, play every option out and
compare what it picked with the best option for points and the best for
wins. Win rate per game for one player choosing better:

|            | better points | then wins, not points |
|------------|--------------:|----------------------:|
| discards   | +1.2% ± 0.5%  | +1.2% ± 0.2%          |
| pegging    | +6.7% ± 1.1%  | +2.0% ± 0.3%          |
| **total**  | **+7.9% ± 1.2%** | **+3.2% ± 0.3%**   |

> The wrong objective costs about 3 points of win rate, 87% of it
> once someone passes 90. At 115 and up the best discard for wins is a
> different one 72% of the time. But the larger leak is pegging that is
> simply wrong about points, about equally at every score.
>
> These are estimates from simulation, not match results. They add up single
> decisions, and the simulated opponent is the agent itself, so part of the
> pegging figure is knowing exactly who you are playing.

**2 - opponent model** (not built). Predict the opponent's hidden cards.
The pegging net's `give` column is consistently its weaker one, and that is
exactly the quantity that depends on cards it cannot see.

## Running it

Everything runs as a module from the project root:

    python3 -m pytest                           # ~5 s: known-answer scoring, engine invariants

    python3 -m scripts.gen_discard_crib_data    # ~3 hours, 1.5M rows
    python3 -m ml.train discard

    python3 -m scripts.gen_pegging_data         # ~3 min on 10 cores, 10M decisions
    python3 -m ml.train pegging                 # ~15 min
    python3 -m scripts.eval_pegging             # current model vs random pegging

Stage 4 names everything by version, so each generation's data and weights
survive the next:

    python3 -m scripts.gen_pegging_data --pool v1,v2,v3,v4_pool,v4_ranks_all --out data/raw/pegging_pool_v4.jsonl
    python3 -m ml.train pegging --features ranks --max-rows 11000000 \
        --data data/raw/pegging_pool_v4.jsonl --out checkpoints/pegging_net_v5.pt
    python3 -m scripts.eval_pegging v5 v4_ranks_all     # head to head, duplicate deals

Stage 5. The table describes one agent, so rebuild it when the agent changes:

    python3 -m scripts.build_win_table          # ~4 min: table, then checked on real games
    python3 -m scripts.measure_win_gap          # ~4 min: win rate lost by maximising points

Plain `python3 path/to/script.py` will not work - Python puts the script's
own directory on the import path, not the project root.

## Notes to self

- Every model gets compared against a dumb baseline. If it does not clearly
  beat predict-the-mean and a linear fit, something is broken.
- MSE is a proxy. What matters is EV loss for discards and win rate for
  pegging - a model can be accurate on average and still pick wrong.
- Log raw card strings, never feature vectors. Encodings change constantly;
  regenerating data does not.
- Only log what a player can legally see. The engine knows both hands.
