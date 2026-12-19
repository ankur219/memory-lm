"""Train one RMT Needle-64 model, save it, and evaluate memory interventions."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.synthetic import ANSWER, NeedleDataset, collate_batch
from experiments.run_needle_sweep import make_config, weighted_loss
from models import RMTMemoryTransformer


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def intervention_logits(model, input_ids, condition, generator=None):
    """Run RMT chunk-by-chunk with a boundary intervention on carried memory."""
    if condition not in {"normal", "reset", "shuffle"}:
        raise ValueError(f"unknown condition: {condition}")

    batch, seq_len = input_ids.shape
    memory = model.memory.unsqueeze(0).expand(batch, -1, -1)
    outputs = []

    for start in range(0, seq_len, model.config.chunk_size):
        end = min(start + model.config.chunk_size, seq_len)

        if start > 0 and condition == "reset":
            memory = torch.zeros_like(memory)
        elif start > 0 and condition == "shuffle":
            if batch < 2:
                raise ValueError("shuffle requires evaluation batches of at least two examples")
            identity = torch.arange(batch, device=input_ids.device)
            order = torch.randperm(batch, device=input_ids.device, generator=generator)
            while torch.any(order == identity):
                order = torch.randperm(batch, device=input_ids.device, generator=generator)
            memory = memory.index_select(0, order)

        token_embeddings = model.embed_tokens(input_ids[:, start:end])
        token_out, memory, _, _ = model._run_chunk(token_embeddings, memory)
        outputs.append(token_out)

    hidden = torch.cat(outputs, dim=1)
    logits = model.lm_head(model.norm(hidden))
    if model.param_padding is not None:
        logits = logits * (1.0 + model.param_padding.mean())
    return logits


@torch.inference_mode()
def evaluate(model, loader, device, condition, shuffle_seed):
    model.eval()
    correct = total = 0
    generator = torch.Generator(device=device).manual_seed(shuffle_seed)
    for input_ids, targets in loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        logits = intervention_logits(model, input_ids, condition, generator)
        answer_positions = input_ids.eq(ANSWER)
        correct += int((logits.argmax(dim=-1)[answer_positions] == targets[answer_positions]).sum())
        total += int(answer_positions.sum())
    return correct / max(1, total), correct, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gap", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--num-examples", type=int, default=30000)
    parser.add_argument("--test-examples", type=int, default=3000)
    # The original three-seed Needle-64 RMT comparison used batch size 128.
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint", default="checkpoints/rmt_needle64_intervention_seed0.pt")
    parser.add_argument("--csv-path", default="logs/rmt_needle64_intervention_seed0.csv")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    device = choose_device(args.device)
    seed = args.seed + args.gap * 100
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_val = NeedleDataset(
        num_examples=args.num_examples,
        prefix_length=8,
        gap_length=args.gap,
        vocab_tokens=64,
        num_values=64,
        seed=seed,
        supervise_all_tokens=True,
    )
    test_ds = NeedleDataset(
        num_examples=args.test_examples,
        prefix_length=8,
        gap_length=args.gap,
        vocab_tokens=64,
        num_values=64,
        seed=seed + 1_000_000,
        supervise_all_tokens=True,
    )

    val_size = max(1, int(0.1 * len(train_val)))
    train_size = len(train_val) - val_size
    train_ds, val_ds = random_split(
        train_val,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch
    )

    sequence_length = train_val[0][0].numel()
    config = make_config(
        "rmt",
        sequence_length,
        train_val.vocab_size,
        recurrent_shape=(256, 128),
    )
    config.chunk_size = 32
    model = RMTMemoryTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    print(
        f"training RMT Needle-{args.gap}: device={device}, steps={args.steps}, "
        f"train_examples={args.num_examples}, batch_size={args.batch_size}, "
        f"state={config.num_memory_tokens}x{config.hidden_size}, chunk={config.chunk_size}",
        flush=True,
    )

    model.train()
    step = 0
    while step < args.steps:
        for input_ids, targets in train_loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)["logits"]
            loss = weighted_loss(logits, input_ids, targets, answer_weight=10.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1

            if step % args.log_every == 0 or step == args.steps:
                val_acc, _, _ = evaluate(model, val_loader, device, "normal", seed + 17)
                print(f"step {step}/{args.steps} | loss {loss.item():.4f} | val_acc {val_acc:.4f}", flush=True)
                model.train()
            if step >= args.steps:
                break

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "seed": seed,
            "base_seed": args.seed,
            "gap": args.gap,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "train_examples": args.num_examples,
            "test_examples": args.test_examples,
            "answer_loss_weight": 10.0,
        },
        checkpoint_path,
    )
    print(f"saved checkpoint: {checkpoint_path}", flush=True)

    # Verify the custom normal path agrees with the model's standard forward.
    model.eval()
    first_batch, _ = next(iter(test_loader))
    first_batch = first_batch.to(device)
    with torch.inference_mode():
        standard = model(first_batch)["logits"]
        custom_normal = intervention_logits(model, first_batch, "normal")
    if not torch.allclose(standard, custom_normal, atol=1e-5, rtol=1e-5):
        raise RuntimeError("normal intervention path does not match standard RMT forward")

    rows = []
    for condition in ("normal", "reset", "shuffle"):
        acc, correct, total = evaluate(model, test_loader, device, condition, seed + 29)
        row = {
            "model": "rmt",
            "gap": args.gap,
            "condition": condition,
            "accuracy": acc,
            "correct": correct,
            "total": total,
            "seed": args.seed,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "memory_tokens": config.num_memory_tokens,
            "memory_dim": config.hidden_size,
            "chunk_size": config.chunk_size,
            "checkpoint": str(checkpoint_path),
        }
        rows.append(row)
        print(row, flush=True)

    csv_path = Path(args.csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
