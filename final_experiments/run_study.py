"""Sequential, resumable diagnostics, probes and conditional random-KV study."""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

parser = argparse.ArgumentParser()
parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "outputs")
parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
parser.add_argument("--stage", choices=["all", "diagnostics", "probes", "kv", "report"], default="all")
args = parser.parse_args()
sys.path.insert(0, str(args.repo.resolve()))
from data.synthetic import CopyDataset, KeyValueRetrievalDataset, collate_batch, KEY_OFFSET, ANSWER
from models import RecurrentMemoryTransformer, TransformerConfig
from experiments.run_cross_chunk_loss_weighting import target_masks, weighted_loss
from experiments.run_kv_sweep import make_config, weighted_next_token_loss
from training.trainer import build_model

device = torch.device(("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
                      if args.device == "auto" else args.device)
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
src = args.repo / "runs/cross_chunk_loss_weighting_seed0"
weights = (1, 10, 50, 100)
conditions = ("normal", "reset", "shuffle")
torch.set_num_threads(min(4, torch.get_num_threads()))


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def progress(label, n, total, start):
    elapsed = time.monotonic() - start
    log(f"{label} {n}/{total} elapsed={elapsed:.1f}s ETA={elapsed * (total-n)/max(n,1):.1f}s")


def model_for(weight):
    ck = load(src / f"weight{weight}.pt")
    model = RecurrentMemoryTransformer(TransformerConfig(**ck["config"]))
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval()


def copy_data(n, seed):
    return CopyDataset(n, copy_length=32, seed=seed, supervise_all_tokens=True)


def loader(ds, batch=32):
    return DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate_batch)


def gen(seed):
    return torch.Generator(device=device if device.type != "mps" else "cpu").manual_seed(seed)


def diagnostics():
    folder = out / "diagnostics"
    folder.mkdir(exist_ok=True)
    ds = copy_data(3000, 1003200)
    copied, within, cross, eos = target_masks(32, 64, device)
    assert (int(within.sum()), int(cross.sum()), int(eos.sum())) == (31, 1, 1)
    for ids, target in loader(ds):
        ids, target = ids.to(device), target.to(device)
        p = cross.nonzero().flatten()
        assert p.tolist() == [64]
        assert torch.equal(target[:, p], ids[:, p-32])
        assert torch.all(target[:, eos] == 2)
    summary, frequencies, agreements = [], [], []
    for weight in weights:
        marker = folder / f"weight{weight}.json"
        if marker.exists():
            log(f"diagnostics weight {weight}: already complete")
            item = json.loads(marker.read_text())
            summary.extend(item["summary"])
            frequencies.extend(item["frequencies"])
            agreements.extend(item["agreements"])
            continue
        model = model_for(weight)
        # Differentiate only the boundary loss through the first carried state.
        ids, targets = next(iter(loader(ds, 2)))
        ids, targets = ids.to(device), targets.to(device)
        retained = []
        original = model._update_memory_state
        def capture(*a, **kw):
            memory, diag = original(*a, **kw)
            if not retained:
                memory.retain_grad()
                retained.append(memory)
            return memory, diag
        model._update_memory_state = capture
        with torch.enable_grad():
            logits = model(ids)["logits"]
            ce = F.cross_entropy(logits[:, cross].reshape(-1, logits.size(-1)),
                                 targets[:, cross].reshape(-1))
            ce.backward()
            grad_norm = float(retained[0].grad.norm().cpu())
            updater_grad = sum(float(p.grad.norm().cpu()) for p in
                               (model.value_proj.weight, model.candidate_up.weight)
                               if p.grad is not None)
            raw = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                  targets.reshape(-1), reduction="none").view_as(targets)
            w = torch.ones_like(raw)
            w[:, cross] = weight
            assert torch.allclose(weighted_loss(logits, targets, cross, weight),
                                  (raw*w).sum()/w.sum(), atol=1e-5)
        model._update_memory_state = original
        model.zero_grad(set_to_none=True)
        audit = {"weight": weight, "cross_input_position": 64, "source_position": 32,
                 "target_position": 65, "within_per_example": 31, "cross_per_example": 1,
                 "cross_only_gradient_to_carried_state_l2": grad_norm,
                 "updater_parameter_gradient_norms_sum": updater_grad,
                 "weight_normalization_verified": True}
        preds = {c: [] for c in conditions}
        targets_all = []
        totals = {c: {"within_correct": 0, "cross_correct": 0, "eos_correct": 0,
                      "cross_ce_sum": 0.0} for c in conditions}
        start = time.monotonic()
        with torch.inference_mode():
            generators = {c: gen(3229) for c in conditions}
            seen = 0
            for ids, targets in loader(ds):
                ids, targets = ids.to(device), targets.to(device)
                targets_all.extend(targets[:, cross].flatten().cpu().tolist())
                for c in conditions:
                    # MPS randperm needs a device-compatible generator.
                    g = None if device.type == "mps" else generators[c]
                    logits = model(ids, memory_intervention=c, intervention_generator=g)["logits"]
                    pred = logits.argmax(-1)
                    totals[c]["within_correct"] += int((pred[:, within] == targets[:, within]).sum())
                    totals[c]["cross_correct"] += int((pred[:, cross] == targets[:, cross]).sum())
                    totals[c]["eos_correct"] += int((pred[:, eos] == targets[:, eos]).sum())
                    totals[c]["cross_ce_sum"] += float(F.cross_entropy(
                        logits[:, cross].reshape(-1, logits.size(-1)),
                        targets[:, cross].reshape(-1), reduction="sum"))
                    preds[c].extend(pred[:, cross].flatten().cpu().tolist())
                seen += ids.size(0)
                if seen % 512 == 0 or seen == len(ds):
                    progress(f"diagnostics w={weight}", seen, len(ds), start)
        ss, ff, aa = [], [], []
        for c in conditions:
            p = preds[c]
            ss.append({"weight": weight, "condition": c, "within_targets": 93000,
                       "cross_targets": 3000, "within_accuracy": totals[c]["within_correct"]/93000,
                       "cross_accuracy": totals[c]["cross_correct"]/3000,
                       "cross_ce": totals[c]["cross_ce_sum"]/3000,
                       "eos_accuracy": totals[c]["eos_correct"]/3000,
                       "valid_prediction_fraction": sum(KEY_OFFSET <= x < KEY_OFFSET+64 for x in p)/3000})
            hist = Counter(p)
            for token in range(74):
                ff.append({"weight": weight, "condition": c, "token_id": token,
                           "count": hist[token], "fraction": hist[token]/3000})
        for i, a in enumerate(conditions):
            for b in conditions[i+1:]:
                aa.append({"weight": weight, "condition_a": a, "condition_b": b,
                           "prediction_agreement": sum(x==y for x,y in zip(preds[a], preds[b]))/3000,
                           "correctness_agreement": sum((x==t)==(y==t) for x,y,t in
                               zip(preds[a], preds[b], targets_all))/3000,
                           "both_correct": sum(x==t and y==t for x,y,t in
                               zip(preds[a], preds[b], targets_all))})
        write_csv(folder / f"weight{weight}_examples.csv", [
            {"example": i, "target": t, **{c+"_prediction": preds[c][i] for c in conditions},
             **{c+"_correct": int(preds[c][i] == t) for c in conditions}}
            for i,t in enumerate(targets_all)])
        write_json(marker, {"summary": ss, "frequencies": ff, "agreements": aa, "audit": audit})
        summary.extend(ss); frequencies.extend(ff); agreements.extend(aa)
        log(f"diagnostics weight {weight}: {ss}")
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "frequencies.csv", frequencies)
    write_csv(folder / "agreements.csv", agreements)


def feature_cache(label):
    folder = out / "probes" / label
    folder.mkdir(parents=True, exist_ok=True)
    if label == "random":
        ck = load(src / "weight1.pt")
        torch.manual_seed(3200)
        model = RecurrentMemoryTransformer(TransformerConfig(**ck["config"])).to(device).eval()
    else:
        model = model_for(int(label))
    model.requires_grad_(False)
    for split, n, seed in (("train", 30000, 7000000), ("validation", 3000, 8000000),
                           ("test", 3000, 9000000)):
        path = folder / (split + ".pt")
        if path.exists():
            continue
        ds = copy_data(n, seed)
        features, labels = [], []
        start = time.monotonic()
        seen = 0
        with torch.inference_mode():
            for ids, targets in loader(ds, 16):
                ids = ids.to(device)
                initial = model.initial_memory.unsqueeze(0).expand(ids.size(0), -1, -1)
                _, mem, _, _ = model._run_chunk(model.embed_tokens(ids[:, :64]), initial)
                # Exact reduction for L2-regularized linear classification:
                # identical slots imply flattened features equal sqrt(N) times one slot.
                if not torch.equal(mem, mem[:, :1].expand_as(mem)):
                    raise RuntimeError("Slots differ; cannot use exact tied-slot compression")
                features.append(mem[:, 0].cpu().clone())
                labels.append((ids[:, 32] - KEY_OFFSET).cpu())
                seen += ids.size(0)
                if seen % 512 == 0 or seen == n:
                    progress(f"features {label}/{split}", seen, n, start)
        save({"features": torch.cat(features), "labels": torch.cat(labels),
              "slots": 256, "identical_slots_verified": True}, path)
    return folder


def probe_one(label):
    folder = feature_cache(label)
    result_path = folder / "results.json"
    if result_path.exists():
        log(f"probe {label}: already complete")
        return json.loads(result_path.read_text())
    splits = [load(folder / (s + ".pt")) for s in ("train", "validation", "test")]
    # Scaled representative slot is exactly equivalent to flattened identical slots
    # for an L2 penalty at the minimum-norm solution.
    x = [s["features"].to(device) * math.sqrt(256) for s in splits]
    y = [s["labels"].to(device) for s in splits]
    torch.manual_seed(0)
    classifier = torch.nn.Linear(128, 64).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
    checkpoint = folder / "probe_resume.pt"
    best, best_state, bad, first = float("inf"), None, 0, 0
    if checkpoint.exists():
        state = load(checkpoint)
        classifier.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best, best_state, bad, first = state["best"], state["best_state"], state["bad"], state["epoch"]
    def score(a, b):
        with torch.no_grad():
            logits = classifier(a)
            return {"accuracy": float((logits.argmax(-1)==b).float().mean()),
                    "cross_entropy": float(F.cross_entropy(logits, b))}
    start = time.monotonic()
    history = []
    for epoch in range(first, 60):
        if bad >= 8:
            break
        perm = torch.randperm(len(y[0]), generator=torch.Generator().manual_seed(epoch))
        for ix in perm.split(512):
            ix = ix.to(device)
            loss = F.cross_entropy(classifier(x[0][ix]), y[0][ix])
            loss = loss + 0.0001 * classifier.weight.square().sum()/2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val = score(x[1], y[1])["cross_entropy"]
        if val < best:
            best, bad = val, 0
            best_state = {k: v.detach().cpu().clone() for k,v in classifier.state_dict().items()}
        else:
            bad += 1
        save({"model": classifier.state_dict(), "optimizer": optimizer.state_dict(),
              "best": best, "best_state": best_state, "bad": bad, "epoch": epoch+1}, checkpoint)
        history.append({"epoch": epoch+1, "validation_ce": val})
        progress(f"probe {label} best_val_ce={best:.4f}", epoch+1, 60, start)
    classifier.load_state_dict(best_state)
    rows = []
    for split, xx, yy in zip(("train", "validation", "test"), x, y):
        rows.append({"model": label, "split": split, "condition": "normal", **score(xx, yy)})
    # A cyclic shift has no fixed points and preserves the held-out feature distribution.
    for condition, xx in (("shuffle", x[2].roll(1, dims=0)), ("zero", torch.zeros_like(x[2]))):
        rows.append({"model": label, "split": "test", "condition": condition, **score(xx, y[2])})
    save({"model": best_state, "regularization": 0.0001, "feature_scale": 16}, folder / "probe_best.pt")
    write_json(result_path, {"rows": rows, "best_validation_ce": best,
                             "epochs": first if not history else history[-1]["epoch"],
                             "guessing_accuracy": 1/64, "guessing_ce": math.log(64),
                             "identical_slots_verified": True})
    if history:
        write_csv(folder / "history.csv", history)
    return json.loads(result_path.read_text())


def probes():
    folder = out / "probes"
    folder.mkdir(exist_ok=True)
    audit_path = folder / "split_audit.json"
    if not audit_path.exists():
        # Compare full original payloads, not only RNG seed ranges.
        seen = set()
        audit = []
        for label, n, seed in (("original_train", 30000, 3200),
                               ("original_test", 3000, 1003200),
                               ("train", 30000, 7000000),
                               ("validation", 3000, 8000000),
                               ("test", 3000, 9000000)):
            ds = copy_data(n, seed)
            payloads = {tuple(ids[1:33]) for ids in ds.examples}
            overlap = len(payloads & seen)
            assert overlap == 0, f"Payload overlap in {label}"
            audit.append({"split": label, "examples": n, "unique_payloads": len(payloads),
                          "overlap_with_previous_splits": overlap})
            seen.update(payloads)
        write_json(audit_path, audit)
    else:
        audit = json.loads(audit_path.read_text())
    rows = []
    for label in ("1", "10", "50", "100", "random"):
        rows.extend(probe_one(label)["rows"])
        write_csv(folder / "summary.csv", rows)


if __name__ == "__main__":
    log(f"device={device} output={out}")
    if args.stage in ("all", "diagnostics"):
        diagnostics()
    if args.stage in ("all", "probes"):
        probes()
    from kv_stage import run_kv, report
    if args.stage in ("all", "kv"):
        run_kv(sys.modules[__name__])
    if args.stage in ("all", "report"):
        report(sys.modules[__name__])
