#!/bin/zsh
# The whole pilot. Safe to stop and rerun: finished pieces are kept.
cd "$(dirname "$0")/.." || exit 1
L=data/raw/late
python3 -m pilot.late_gen $L/check.npz 9000 910000000 6 3 || exit 1
for j in {0..9}; do
    python3 -m pilot.late_gen $L/part_$j.npz 15000 $((920000000 + j * 1000)) 16 3 || exit 1
done
python3 -m pilot.late_train $L/avg_plain.pt avg plain
python3 -m pilot.late_train $L/one_plain.pt one plain
python3 -m pilot.late_train $L/avg_worth.pt avg worth
python3 -m pilot.late_train $L/avg_plain_50k.pt avg plain 50000
python3 -m pilot.late_check v5_points v5_wins_taught $L/avg_plain.pt $L/one_plain.pt $L/avg_worth.pt $L/avg_plain_50k.pt
python3 -m pilot.late_match 10000 $L/avg_plain.pt $L/avg_worth.pt $L/one_plain.pt
