"""Train and evaluate copy tasks with interventions on carried recurrent memory."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.synthetic import COPY, CopyDataset, collate_batch
from experiments.run_copy_sweep import make_config
from models import RecurrentMemoryTransformer


def batch_accuracy(model, batch, device, chunk_size, intervention, generator):
    input_ids, targets = (value.to(device) for value in batch)
    logits = model(
        input_ids,
        memory_intervention=intervention,
        intervention_generator=generator,
    )["logits"]
    marker_seen = (input_ids == COPY).cumsum(dim=1) > 0
    copy_mask = marker_seen & targets.ne(-100)
    target_positions = torch.arange(input_ids.size(1), device=device).expand_as(input_ids) + 1
    cross_chunk = (target_positions % chunk_size) == 0
    within = copy_mask & ~cross_chunk
    cross = copy_mask & cross_chunk
    correct = logits.argmax(dim=-1).eq(targets)
    return int((correct & within).sum()), int(within.sum()), int((correct & cross).sum()), int(cross.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--num-examples", type=int, default=30000)
    parser.add_argument("--test-examples", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint-dir", default="checkpoints/recurrent_memory_ablation")
    parser.add_argument("--csv-path", default="logs/recurrent_memory_ablation.csv")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    rows = []

    for chunk_size, copy_length in ((32, 16), (64, 32)):
        seed = args.seed + chunk_size * 100 + copy_length
        torch.manual_seed(seed)
        train_ds = CopyDataset(args.num_examples, copy_length=copy_length, seed=seed, supervise_all_tokens=True)
        test_ds = CopyDataset(args.test_examples, copy_length=copy_length, seed=seed + 1_000_000, supervise_all_tokens=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
        cfg = make_config("recurrent", copy_length, train_ds.vocab_size, recurrent_shape=(256, 128))
        cfg.chunk_size = chunk_size
        model = RecurrentMemoryTransformer(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        model.train()
        step = 0
        while step < args.steps:
            for ids, targets in train_loader:
                ids, targets = ids.to(device), targets.to(device)
                loss = model(ids, targets)["loss"]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                step += 1
                if step % 500 == 0 or step == args.steps:
                    print(f"chunk={chunk_size} copy={copy_length} step={step}/{args.steps} loss={loss.item():.4f}", flush=True)
                if step >= args.steps:
                    break

        ckpt_path = Path(args.checkpoint_dir) / f"copy{copy_length}_chunk{chunk_size}_seed{args.seed}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "config": cfg.__dict__, "seed": seed}, ckpt_path)
        model.eval()
        for condition in ("normal", "reset", "shuffle"):
            totals = [0, 0, 0, 0]
            generator = torch.Generator(device=device).manual_seed(seed + 7)
            with torch.no_grad():
                for batch in test_loader:
                    values = batch_accuracy(model, batch, device, chunk_size, condition, generator)
                    totals = [a + b for a, b in zip(totals, values)]
            row = {"chunk_size": chunk_size, "copy_length": copy_length, "seed": args.seed,
                   "condition": condition, "within_correct": totals[0], "within_total": totals[1],
                   "within_accuracy": totals[0] / max(1, totals[1]), "cross_correct": totals[2],
                   "cross_total": totals[3], "cross_accuracy": totals[2] / max(1, totals[3]),
                   "checkpoint": str(ckpt_path)}
            rows.append(row)
            print(row, flush=True)
        Path(args.csv_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.csv_path).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {args.csv_path}", flush=True)


if __name__ == "__main__":
    main()
