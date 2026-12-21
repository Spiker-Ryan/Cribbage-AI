# Cribbage AI

Learning neural networks by building a cribbage agent. Exhaustive search
provides ground-truth labels and grades the models, so every stage can be
checked against a known-correct answer rather than a loss curve.

## Layout

    cribbage/    rules - cards, scoring, engine, players, simulation
    ml/          features, models, training, evaluation
    scripts/     data generation and head-to-head evaluation
    tests/       known-answer tests and engine invariants
    data/        generated datasets (gitignored, regenerate with scripts/)
    checkpoints/ trained weights
    web/         the browser version: the same nets and simulation in JavaScript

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
> significant). That model is `v4_ranks_all`.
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
| discards   | +1.4% ± 0.3%  | +1.1% ± 0.1%          |
| pegging    | +7.4% ± 0.9%  | +1.9% ± 0.2%          |
| **total**  | **+8.8% ± 1.0%** | **+3.1% ± 0.2%**   |

> The wrong objective costs about 3 points of win rate, nearly 90% of it
> once someone passes 90. At 115 and up the best discard for wins is a
> different one 73% of the time. But the larger leak is pegging that is
> simply wrong about points, about equally at every score.
>
> These are estimates from simulation, not match results. They add up single
> decisions, and the simulated opponent is the agent itself, so part of the
> pegging figure is knowing exactly who you are playing.

*What-if training.* Until here a label was what happened after the card that
was played, so two options were only ever compared across different deals.
Now every option at a decision is played out on the same deal
(`scripts/gen_whatif_data.py`), and the luck they share cancels. 12.4M
decisions, opponents drawn from v1 to v4. The net can also see both scores
and what its own hand will count.

Trained on points, against each version (4,000 duplicate deals each):

| `v5_points` vs | win rate (± 0.3%) | pegging points per game |
|----------------|------------------:|------------------------:|
| v4_ranks_all   | 52.7%             | +1.23 |
| v4_pool        | 54.0%             | +1.89 |
| v3             | 54.9%             | +2.36 |
| v2             | 55.6%             | +2.70 |
| v1             | 56.8%             | +3.25 |

> The biggest gain from one change so far, and the default now
> (`pegging_net.pt`). It still maximises points.

*Training on wins has not worked yet.* Same data, with each award log
replayed from a random score and priced by the table:

| net              | vs v4_ranks_all | vs v5_points |
|------------------|----------------:|-------------:|
| `v5_wins`        | 51.3% ± 0.3%    | 49.0% ± 0.3% |
| `v5_wins_taught` | 52.1% ± 0.3%    | 49.5% ± 0.1% |

> `v5_wins` was trained with a bug: the value of a point ignored reaching
> 121, so at 120-120 it came out at 1% of a game. `v5_wins_taught` has that
> fixed, starts from `v5_points` and takes the points part of its label from
> it. It still gives up 0.8 pegging points a game and wins nothing for them,
> even past 105, where the gap above says the gains are.
>
*A pilot: average, then simulate* (`pilot/`). Was it luck in the labels?
133,000 late decisions, each option played against 64 opponent hands that
fit everything seen, priced at 16 late scores. Picking straight from those
averages is worth +1.50% ± 0.08% a game over `v5_points`. Training a net on
them is not. Each player below against `v5_points` in real games:

| from 90 up, unless noted             | win rate        | pegging points |
|--------------------------------------|----------------:|---------------:|
| net, single-deal labels              | 49.81% ± 0.12%  | -0.56 |
| net, averaged labels                 | 49.90% ± 0.13%  | -0.62 |
| net, averaged labels, trained longer | 49.98% ± 0.09%  | -0.75 |
| **simulating each choice**           | **51.17% ± 0.19%** | -0.72 |
| **simulating each choice, all game** | **51.85% ± 0.42%** | -0.55 |

> Averaging was not the cure. The nets explain only about half of the real
> differences in win chance, even on decisions they trained on. Telling them
> whose cards they had seen changed nothing, and a bigger net did worse.
>
> Running the simulation at the table works. It is the first player here to
> win more by scoring less. Whether simulating early on adds to simulating
> late is not settled: +0.7% ± 0.5%.
>
> It imagines opponents who play like `v4_ranks_all`, not the net it faces.
> When no 64 hands fit, about one choice in six, it falls back on the net.

*The simulating player* (`cribbage/search.py`). The same idea made into a
player, with `v5_points` as its net. An opponent's odd play makes a hand
less likely instead of ruling it out, so it almost always has hands to work
with. It overrules the net only on a lead of half a standard error.

Win rate over 2,000 duplicate deals each, next to what the net does alone
(4,000 deals, ± 0.3%):

| opponent         | `v5_points` alone | imagines only itself | imagines four nets |
|------------------|------------------:|---------------------:|-------------------:|
| v5_points        | 50.0%             | 56.2% ± 0.4%         | **54.2% ± 0.4%**   |
| v4_ranks_all     | 52.7%             | 54.7% ± 0.4%         | **55.0% ± 0.4%**   |
| v3 *             | 54.9%             | 54.6% ± 0.4%         | **56.2% ± 0.5%**   |
| v4_selfplay *    | 54.3%             | -                    | **56.3% ± 0.5%**   |

> Imagining only its own net, it crushed that net and gained nothing on v3:
> a good part of the edge was knowing who it was playing. So each imagined
> hand is now held by one of four nets (v5_points, v4_ranks_all, v2, v1),
> and those that fit the plays so far count for more. That gives up 2 points
> against the net itself and gains everywhere else it was tried.
>
> The starred two are not among the four. Simulating adds 1.3 and 2.0 points
> of win rate against them, about ± 0.6 each. They are still relatives of
> the nets it imagines. How it does against people is not measured.

*Simulated discards.* The discard net is all but perfect at points (above),
but blind to the score and to the pegging to come. Now all 15 splits meet
the same 64 imagined deals - their hand, the cut, one of the four nets - and
the five that win most meet 192 more. Players are shown the score when they
discard, which they were not before. Until here both sides always discarded
alike, so every win rate above is pegging alone.

| opponent       | net alone | + simulated discards | + simulated pegging | **both**         |
|----------------|----------:|---------------------:|--------------------:|-----------------:|
| v5_points      | 50.0%     | 51.6% ± 0.4%         | 54.2% ± 0.4%        | **55.8% ± 0.5%** |
| v3 *           | 54.9%     | 55.9% ± 0.5%         | 56.2% ± 0.5%        | **57.2% ± 0.5%** |
| v4_selfplay *  | 54.3%     | 55.7% ± 0.5%         | 56.3% ± 0.5%        | **57.3% ± 0.5%** |

> Discards add 1.0 to 1.6 points of win rate, alone or on top of simulated
> pegging - about the 1.4% estimated beforehand. Alone they cost hand points
> and win them back pegging: +0.75 pegging points a game against v5_points,
> +0.21 overall. Both halves aim at the same thing, the chance of winning,
> but a discard is judged by playing the round out with the nets, not with
> the simulated pegging that will really follow.
>
> Per 2,000-deal match the simulating player takes about 20 minutes on 3
> cores. Against a person it takes about half a second a pegging move and
> under a tenth of a second a discard.

*How it pegs* (`pilot/style.py`). On the same 3,000 deals and seats against
v4_selfplay, per deal:

|                   | v1   | v5_points | simulating |
|-------------------|-----:|----------:|-----------:|
| points pegged     | 2.67 | 2.82      | 2.79       |
| points given up   | 2.87 | 2.57      | 2.54       |
| leads from a pair, when it can | 41% | 75% | 73% |
| leads a 5, when it can         | 0%  | 0%  | 2%  |

> Two thirds of the gain since v1 is defence: fewer runs, pairs and fifteens
> handed over. The simulating player pegs no more points than v5_points and
> still wins more: its edge is in which points it goes after, not how many.

**The browser version** (`web/`). The simulating player, rewritten in plain
JavaScript with no libraries, so it runs in the visitor's browser and the
site can be static files: nothing to host but the files, and nothing about
a player leaves their machine. Beside the table, a panel shows each of the
computer's decisions: the inputs its net read, every unit in every layer,
the strongest connections between them, and what the simulation found.

`scripts/export_web.py` writes the nets as raw float32 (3.5 MB) and about
2,500 cases worked out by the Python code. `web/test` holds the JavaScript
to them: scores, all three encodings, both nets' values and picks, 200
whole rounds card for card, the simulation's sums on the same imagined
deals, and 12 whole games ending with the same score every round. Python's
picks can differ only where a suit-blind net values two cards of one rank
exactly alike and rounding decides; the game test follows Python there.

> On this Mac a simulated round takes 0.6 ms in JavaScript, after skipping
> the 80-90% of hidden units a ReLU leaves at zero (2.4 ms before). A
> discard is 1.3 s on one core, spread over the spare cores in the page; a
> pegging move is 0.16 s.

Porting it found a bug in the Python: imagined opponents were checked
against the plays so far slot by slot, so a hand with two 5s that had led
the second one counted as a misfit and got a tenth of its weight. Fixed by
comparing ranks. Against v3 it changed nothing measurable: 57.3% ± 0.5%
over the same 2,000 deals, 57.2% before.

**2 - opponent model** (not built). Predict the opponent's hidden cards.
The pegging net's `give` column is consistently its weaker one, and that is
exactly the quantity that depends on cards it cannot see.

## Running it

Everything runs as a module from the project root:

    python3 -m scripts.play                     # play against it in the terminal

    python3 -m pytest                           # ~1 min: scoring, engine, simulator, players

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

Stage 5. The table replays each round from every score, so it needs an agent
that cannot see the score. Both scripts use v4_ranks_all and refuse one that can:

    python3 -m scripts.build_win_table          # ~4 min: table, then checked on real games
    python3 -m scripts.measure_win_gap          # ~4 min: win rate lost by maximising points

    python3 -m scripts.gen_whatif_data --shards 24      # 5-45 min, 12.4M decisions
    python3 -m ml.train_whatif points --epochs 3 --out checkpoints/pegging_net_v5_points.pt
    python3 -m ml.train_whatif wins --start v5_points --epochs 3 --lr 3e-4 \
        --out checkpoints/pegging_net_v5_wins_taught.pt
    python3 -m scripts.eval_pegging v5_wins_taught v5_points

    zsh pilot/run.sh                            # ~12 min, picks up where it stopped
    python3 -m pilot.search_match 90 5000       # ~3 min: simulate from 90 up
    python3 -m pilot.search_match 0 2000        # ~9 min: simulate every choice

    python3 -m scripts.eval_pegging search v3 --deals 2000      # ~20 min: the simulating player
    python3 -m scripts.eval_pegging searchthrow v3              # discards only ('searchpeg': pegging)
    python3 -m pilot.discard_tune 1500          # ~5 min: deals per discard, and caution
    python3 -m pilot.style 3000                 # ~1 min: where pegging points come from

The browser version (Node only for the tests):

    python3 -m scripts.export_web               # nets and test cases into web/
    node --test web/test/                       # ~5 s
    node web/test/bench.mjs                     # ~10 s: speed per move
    python3 -m http.server 8737 --directory web # then open localhost:8737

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
