"""Cross-chunk loss weighting for Copy-32. Outputs go to a new run directory."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.synthetic import COPY, EOS, CopyDataset, collate_batch
from experiments.run_copy_sweep import make_config
from models import RecurrentMemoryTransformer


def target_masks(length, chunk_size, device):
    # Input position p predicts original token p+1. The corresponding
    # source token for a copied target is at position p-length.
    positions = torch.arange(2 * length + 2, device=device)
    copied = (positions >= length + 1) & (positions < 2 * length + 1)
    source = positions - length
    cross = copied & (positions // chunk_size != source // chunk_size)
    within = copied & ~cross
    eos = positions == 2 * length + 1
    return copied, within, cross, eos


def check_mask():
    ds = CopyDataset(3, copy_length=32, seed=0, supervise_all_tokens=True)
    copied, within, cross, eos = target_masks(32, 64, "cpu")
    assert (int(copied.sum()), int(within.sum()), int(cross.sum()), int(eos.sum())) == (32, 31, 1, 1)
    for ids, targets in ds:
        positions = torch.where(copied)[0]
        assert ids[33].item() == COPY
        assert torch.equal(targets[positions], ids[positions - 32])
        assert torch.equal(torch.where(cross)[0], torch.tensor([64]))
        assert targets[eos].item() == EOS
        assert not bool((copied & eos).any())
    print("Mask verified: 32 copied targets = 31 within + 1 cross; EOS separate.", flush=True)


def weighted_loss(logits, targets, cross, weight):
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
        ignore_index=-100, reduction="none",
    ).view_as(targets)
    weights = targets.ne(-100).to(per_token.dtype)
    weights = weights * torch.where(cross, weight, 1.0).to(per_token.dtype)
    return (per_token * weights).sum() / weights.sum().clamp_min(1)


def counts(logits, targets, masks):
    copied, within, cross, eos = masks
    correct = logits.detach().argmax(-1).eq(targets)
    valid = targets.ne(-100)
    result = []
    for mask in (within, cross, copied, eos, copied | eos):
        selected = mask & valid
        result.extend(((correct & selected).sum(), selected.sum()))
    result.extend((((correct | ~(copied | eos) | ~valid).all(dim=1)).sum(),
                   torch.tensor(targets.size(0), device=targets.device)))
    return torch.stack(result)


def metrics(values):
    v = values.tolist()
    names = ("within", "cross", "copy_only", "termination", "copy_plus_termination",
             "copy_plus_termination_sequence")
    result = {}
    for i, name in enumerate(names):
        correct, total = int(v[2*i]), int(v[2*i+1])
        result[name + "_correct"] = correct
        result[name + "_total"] = total
        result[name + "_accuracy"] = correct / total if total else float("nan")
    return result


def append_csv(path, row):
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def eval_loader(dataset, batch_size):
    # Avoid a singleton final batch, since shuffle requires a derangement.
    batches = [list(range(i, min(i + batch_size, len(dataset))))
               for i in range(0, len(dataset), batch_size)]
    if len(batches[-1]) == 1:
        if len(batches) < 2:
            raise ValueError("at least two test examples are required")
        batches[-2].extend(batches.pop())
    return DataLoader(dataset, batch_sampler=batches, collate_fn=collate_batch)


@torch.inference_mode()
def evaluate(model, loader, device, masks, condition, seed):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    total = torch.zeros(12, dtype=torch.long, device=device)
    for ids, targets in loader:
        ids, targets = ids.to(device), targets.to(device)
        logits = model(ids, memory_intervention=condition,
                       intervention_generator=generator)["logits"]
        total += counts(logits, targets, masks)
    return metrics(total.cpu())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--num-examples", type=int, default=30000)
    parser.add_argument("--test-examples", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--check-mask", action="store_true")
    args = parser.parse_args()
    check_mask()
    if args.check_mask:
        return
    if min(args.steps, args.num_examples, args.batch_size) < 1 or args.test_examples < 2:
        parser.error("steps, training examples and batch size must be positive; test examples must be >= 2")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    run_dir = args.run_dir or ROOT / "runs" / f"cross_chunk_loss_weighting_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    length, chunk = 32, 64
    data_seed = args.seed + length * 100
    train_ds = CopyDataset(args.num_examples, copy_length=length, seed=data_seed, supervise_all_tokens=True)
    test_ds = CopyDataset(args.test_examples, copy_length=length, seed=data_seed + 1_000_000, supervise_all_tokens=True)
    test_loader = eval_loader(test_ds, args.batch_size)
    cfg = make_config("recurrent", length, train_ds.vocab_size,
                      recurrent_shape=(256, 128), recurrent_update_style="cross_attention")
    cfg.chunk_size = chunk
    masks = target_masks(length, chunk, device)
    cross = masks[2]
    common = {
        "seed": args.seed, "data_seed": data_seed, "copy_length": length,
        "chunk_size": chunk, "memory_tokens": 256, "memory_dim": 128,
        "hidden_size": cfg.hidden_size, "layers": cfg.num_layers, "heads": cfg.num_heads,
        "updater": cfg.recurrent_update_style, "update_rank": cfg.recurrent_update_rank,
        "steps": args.steps, "batch_size": args.batch_size,
        "train_examples": args.num_examples, "test_examples": args.test_examples,
        "optimizer": "AdamW", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0,
        "loss": "dense_next_token_cross_copy_weighted",
    }
    (run_dir / "model_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    for weight in (1, 10, 50, 100):
        append_csv(run_dir / "configurations.csv", {**common, "cross_weight": weight})
    print(f"Run directory: {run_dir} | device={device}", flush=True)
    for weight in (1, 10, 50, 100):
        torch.manual_seed(data_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(data_seed)
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(data_seed),
                            collate_fn=collate_batch)
        model = RecurrentMemoryTransformer(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        model.train()
        step = 0
        start = time.monotonic()
        print(f"Training cross_weight={weight}", flush=True)
        while step < args.steps:
            for ids, targets in loader:
                ids, targets = ids.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(ids)["logits"]
                loss = weighted_loss(logits, targets, cross, weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                step += 1
                if step % 100 == 0 or step == args.steps:
                    row = {"cross_weight": weight, "step": step, "loss": loss.item(),
                           **metrics(counts(logits, targets, masks).cpu()),
                           "elapsed_sec": round(time.monotonic() - start, 3)}
                    append_csv(run_dir / "training.csv", row)
                    print(f"weight={weight} step={step}/{args.steps} loss={row['loss']:.4f} "
                          f"within={row['within_accuracy']:.4f} cross={row['cross_accuracy']:.4f}", flush=True)
                if step >= args.steps:
                    break
        checkpoint = run_dir / f"weight{weight}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"model_state_dict": model.state_dict(), "config": asdict(cfg),
                    "run_config": {**common, "cross_weight": weight}}, temporary)
        temporary.replace(checkpoint)
        for condition in ("normal", "reset", "shuffle"):
            result = evaluate(model, test_loader, device, masks, condition, data_seed + 29)
            row = {**common, "cross_weight": weight, "condition": condition,
                   **result, "checkpoint": str(checkpoint)}
            append_csv(run_dir / "results.csv", row)
            print(f"weight={weight} condition={condition} within={result['within_accuracy']:.4f} "
                  f"cross={result['cross_accuracy']:.4f} copy={result['copy_only_accuracy']:.4f} "
                  f"copy+EOS={result['copy_plus_termination_accuracy']:.4f}", flush=True)
        del model, optimizer, logits, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Completed: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
