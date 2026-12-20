"""Training loops. Writes checkpoints to checkpoints/.

    python3 -m ml.train discard     # Stage 1b: hand EV + crib EV
    python3 -m ml.train pegging     # Stage 3: points taken + points given up

    python3 -m ml.train pegging --data data/raw/pegging_pool_v3.jsonl \
                                --out checkpoints/pegging_net_v4.pt
    python3 -m ml.train pegging --features ranks ...    # suit-blind inputs
"""
import argparse
import csv
import json

import numpy as np
import torch
import torch.nn as nn

from ml.features import encode_split, PEGGING_ENCODERS, PEGGING_FEATURE_SETS
from ml.models import DiscardCribNet, PeggingNet

ROOT = "/Users/ryanwilliams/Coding/Cribbage AI"

# Card-encoded pegging rows are 610 floats each, so 10M of them would be
# 24 GB. Cap it, and raise the cap only if validation loss is still falling
# when training runs out of data. Suit-blind rows are 181 floats, small
# enough that a whole 10M-decision file fits in 8 GB.
MAX_PEGGING_ROWS = 5_000_000


# ===============================================
# Loading
# ===============================================

def load_discard():
    X, y = [], []
    with open(f"{ROOT}/data/raw/discard_crib_labels.csv", "r") as f:
        reader = csv.reader(f)
        next(reader)    # skip header
        for row in reader:
            X.append(encode_split(row[0:4], row[4:6]))
            y.append([float(row[6]), float(row[7])])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def load_pegging(path=f"{ROOT}/data/raw/pegging_decisions.jsonl",
                 features="cards", max_rows=MAX_PEGGING_ROWS):
    """Preallocated, so peak memory is the array itself and nothing more.

    Appending to a list and calling np.array() at the end holds both at
    once - roughly double the memory, at this size the difference between
    working and thrashing.
    """
    size = PEGGING_FEATURE_SETS[features]
    encode = PEGGING_ENCODERS[size]
    X = np.zeros((max_rows, size), dtype=np.float32)
    y = np.zeros((max_rows, 2), dtype=np.float32)

    n = 0
    with open(path, "r") as f:
        for line in f:
            if n == max_rows:
                break
            record = json.loads(line)
            X[n] = encode(record, record["action"])
            y[n] = (record["gain"], record["give"])
            n += 1

            if n % 250_000 == 0:
                print(f"  loaded {n:,} rows", flush=True)

    # trim if the file ran out first
    return X[:n], y[:n]


def split_indices(n):
    """80/10/10 train/val/test, as shuffled row indices.

    Indices rather than shuffled copies of X: at 5M pegging rows X is 12 GB,
    and X[perm] would hold a second 12 GB copy alongside the first.
    """
    perm = torch.randperm(n)
    n_train = int(n * 0.8)
    n_val = int(n * 0.9)
    return perm[:n_train], perm[n_train:n_val], perm[n_val:]


# ===============================================
# Training
# ===============================================

def run(model, X, y, col_names, checkpoint, num_epochs, lr=1e-3, batch_size=512):
    # from_numpy shares memory with the arrays - no copy
    X = torch.from_numpy(X)
    y = torch.from_numpy(y)
    train_idx, val_idx, test_idx = split_indices(len(X))

    # val is a tenth of the data, small enough to materialise once
    X_val, y_val = X[val_idx], y[val_idx]

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    print(f"train {len(train_idx):,}  val {len(val_idx):,}  test {len(test_idx):,}  "
          f"features {X.shape[1]}")

    best_val = float('inf')
    for epoch in range(num_epochs):
        model.train()
        running = 0.0
        # batches gathered straight from X by index - a DataLoader over a
        # TensorDataset fetches rows one at a time and stacks them, which
        # at millions of rows is most of the epoch
        order = train_idx[torch.randperm(len(train_idx))]
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            xb, yb = X[idx], y[idx]
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
        train_loss = running / len(train_idx)

        model.eval()
        with torch.no_grad():
            pred = model(X_val)
            val_loss = loss_fn(pred, y_val).item()
            per_col = ((pred - y_val) ** 2).mean(dim=0)

        cols = "  ".join(f"{name} {per_col[i].item():.4f}"
                         for i, name in enumerate(col_names))
        marker = ""
        # save on improvement rather than at the end - the last epoch is
        # often not the best one
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), checkpoint)
            marker = "  <- saved"

        print(f"epoch {epoch+1:>2}  train {train_loss:.4f}  val {val_loss:.4f}  {cols}{marker}")

    print(f"best val {best_val:.4f} -> {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("which", nargs="?", default="pegging", choices=("discard", "pegging"))
    parser.add_argument("--data", help="pegging data (default: data/raw/pegging_decisions.jsonl)")
    parser.add_argument("--out", help="checkpoint to write (default: checkpoints/pegging_net.pt)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--features", choices=("cards", "ranks"), default="cards",
                        help="pegging input encoding (default: cards)")
    parser.add_argument("--max-rows", type=int, default=MAX_PEGGING_ROWS,
                        help="pegging rows to load (default: %(default)s)")
    args = parser.parse_args()
    which = args.which

    if which == "discard":
        X, y = load_discard()
        run(DiscardCribNet(), X, y,
            col_names=("hand", "crib"),
            checkpoint=f"{ROOT}/checkpoints/discard_crib_net.pt",
            num_epochs=12)

    elif which == "pegging":
        data = args.data or f"{ROOT}/data/raw/pegging_decisions.jsonl"
        out = args.out or f"{ROOT}/checkpoints/pegging_net.pt"
        print(f"loading pegging decisions from {data}...")
        X, y = load_pegging(data, args.features, args.max_rows)
        print(f"encoded {len(X):,} decisions as {args.features}")
        run(PeggingNet(input_size=X.shape[1]), X, y,
            col_names=("gain", "give"),
            checkpoint=out,
            num_epochs=args.epochs)


if __name__ == '__main__':
    main()
