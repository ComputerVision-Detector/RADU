"""Compare six real Qwen LoRA updates uninterrupted versus checkpoint resume."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .prepare import read_jsonl, sha256
from .schema import require


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def small_rows(path, count):
    # Sorted public records put FC-A early in the file. Stop as soon as the pool is filled.
    choices = []
    for row in read_jsonl(path):
        if row["dataset"] == "fc_a" and len(row["completion"]) <= 2800:
            choices.append(row)
            if len(choices) == 16:
                break
    require(len(choices) >= count, f"too few small FC-A rows in {path}")
    return sorted(choices, key=lambda r: (len(r["completion"]), r["id"]))[:count]


def fixture(root, data, base_config):
    config = json.loads(base_config.read_text())
    rows = {}
    for split, n in (("train", 4), ("validation", 1)):
        rows[split] = small_rows(data / (split + ".jsonl"), n)
        require(all(r["split"] == split for r in rows[split]), "wrong source split")
        (root / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows[split]))
    order = [[0, 1, 2, 3], [2, 0, 3, 1], [1, 3, 0, 2]]
    write(root / "order.json", order)
    write(root / "manifest.json", {"partial": True, "mode": "public", "order_sha256": sha256(root / "order.json"),
          "parents": {"public_manifest": sha256(data / "manifest.json")},
          "split_sha256": {s: sha256(root / (s + ".jsonl")) for s in rows},
          "epochs": [{"examples": 4, "unique_ids": 4, "sources": {"fc_a": 4}} for _ in order]})
    for key in ("initial_adapter", "sampling_shares", "sample_without_repeats", "eval_samples_per_dataset"):
        config.pop(key, None)
    config.update(train_file=str(root / "train.jsonl"), validation_file=str(root / "validation.jsonl"),
                  output_dir=str(root / "full"), samples_per_epoch=4, epochs=3,
                  epoch_order=str(root / "order.json"), batch_size=1, gradient_accumulation_steps=2,
                  save_steps=2, eval_steps=2, logging_steps=1, require_token_scan=False,
                  balance_sources=False, save_total_limit=None, dataloader_num_workers=0)
    write(root / "config.json", config)
    return [rows["train"][i]["id"] for indices in order for i in indices]


def traced(args):
    """Observe IDs only at true training forward passes, excluding prefetch and evaluation."""
    import torch
    from transformers import Trainer
    # CUDA SDPA backward can use nondeterministic reductions by default, even with fixed RNG.
    # Strict kernels isolate checkpoint resume from variance between independent baselines.
    torch.use_deterministic_algorithms(True)
    from . import train
    collate = train.StructureCollator.__call__
    compute = Trainer.compute_loss

    def observed_collate(self, rows):
        batch = collate(self, rows)
        batch["_smoke_ids"] = [r["id"] for r in rows]
        return batch

    trace = Path(args.trace)
    def observed_loss(self, model, inputs, *rest, **kwargs):
        ids = inputs.pop("_smoke_ids")
        if model.training:
            with trace.open("a", encoding="utf-8") as handle:
                for uid in ids:
                    handle.write(json.dumps(uid) + "\n")
        return compute(self, model, inputs, *rest, **kwargs)

    train.StructureCollator.__call__ = observed_collate
    Trainer.compute_loss = observed_loss
    # Use the public CLI, including allocator setup and the production resume behavior.
    sys.argv = ["train", "--config", args.config, "--output-dir", args.run_dir]
    if args.pause:
        sys.argv += ["--interrupt-after-step", "2"]
    if args.resume:
        sys.argv += ["--resume", str(Path(args.run_dir) / "checkpoint-2")]
    train.main()


def run_part(root, name, folder, extra=()):
    command = [sys.executable, "-m", __name__ if __name__ != "__main__" else "src.training.retrain_smoke",
               "_train", "--config", str(root / "config.json"), "--run-dir", str(root / folder),
               "--trace", str(root / (name + "-ids.jsonl")), *extra]
    print(f"Starting smoke phase {name}", flush=True)
    with (root / (name + ".log")).open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return [json.loads(line) for line in (root / (name + "-ids.jsonl")).read_text().splitlines()]


def history(checkpoint):
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    return [{"step": h["step"], "loss": h["loss"], "learning_rate": h["learning_rate"]} for h in
            state["log_history"] if "learning_rate" in h and "loss" in h]


def compare_weights(left, right):
    from safetensors.torch import load_file
    a = load_file(str(left / "adapter_model.safetensors"))
    b = load_file(str(right / "adapter_model.safetensors"))
    require(set(a) == set(b) and a, "adapter key mismatch")
    sq = diff_sq = lora_b_sq = 0
    max_diff = 0
    for k, w in a.items():
        source, other = w.double(), b[k].double()
        d = source - other
        sq += source.square().sum().item()
        diff_sq += d.square().sum().item()
        max_diff = max(max_diff, d.abs().max().item())
        if "lora_B" in k:
            lora_b_sq += source.square().sum().item()
    require(math.isfinite(sq) and math.isfinite(diff_sq) and lora_b_sq > 0, "non-finite or unchanged adapter")
    return {"relative_l2_difference": math.sqrt(diff_sq / sq), "max_abs_difference": max_diff,
            "adapter_l2_norm": math.sqrt(sq), "lora_b_l2_norm": math.sqrt(lora_b_sq),
            "lora_tensors": len(a)}


def verify_reload(root):
    """Load both final adapters through PEFT on the pinned base and verify every saved tensor."""
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    import torch
    from .train import load_base_model

    cfg = json.loads((root / "config.json").read_text())
    _, base = load_base_model(cfg)
    result = {}
    model = None
    for name in ("full", "resume"):
        final = root / name / "final"
        if model is None:
            model = PeftModel.from_pretrained(base, str(final), adapter_name=name)
        else:
            model.load_adapter(str(final), adapter_name=name)
        model.set_adapter(name)
        actual = get_peft_model_state_dict(model, adapter_name=name)
        disk = load_file(str(final / "adapter_model.safetensors"))
        require(actual.keys() == disk.keys() and bool(actual), "missing PEFT adapter keys")
        require(all(torch.equal(actual[k].detach().cpu(), disk[k]) for k in disk), "PEFT tensor reload differs")
        result[name] = {"tensors_verified": len(disk), "adapter_model_sha256": sha256(final / "adapter_model.safetensors")}
    write(root / "reload-check.json", result)
    return result


def smoke(args):
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    expected = fixture(root, Path(args.public_data).resolve(), Path(args.base_config))
    full = run_part(root, "full", "full")
    first = run_part(root, "interrupted", "resume", ["--pause"])
    checkpoint = root / "resume" / "checkpoint-2"
    paused_receipt = "paused_checkpoint" in (root / "interrupted.log").read_text()
    with_states = all((checkpoint / f).is_file() for f in
                      ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors"))
    require(paused_receipt and with_states and not (root / "resume/final").exists(), "checkpointed interruption failed")
    rest = run_part(root, "continued", "resume", ["--resume"])
    full_ckpt = root / "full/checkpoint-6"
    resume_ckpt = root / "resume/checkpoint-6"
    a, b = history(full_ckpt), history(resume_ckpt)
    require(len(a) == len(b) == 6, "expected six optimizer updates")
    weights = compare_weights(root / "full/final", root / "resume/final")
    movement = compare_weights(checkpoint, root / "resume/final")
    validation = {"full_order": full, "before_pause_order": first, "after_resume_order": rest,
                  "expected_order": expected, "history_full": a, "history_resumed": b,
                  "same_forward_ids": full == expected and full == first + rest and len(first) == 4,
                  "same_optimizer_steps": [x["step"] for x in a] == [x["step"] for x in b] == list(range(1, 7)),
                  "same_lr": all(x["learning_rate"] == y["learning_rate"] for x, y in zip(a, b)),
                  "max_logged_loss_difference": max(abs(x["loss"] - y["loss"]) for x, y in zip(a, b)),
                  "optimizer_scheduler_rng_saved": with_states, "paused_at_step": 2,
                  "weights": weights, "weight_change_step2_to_final": movement,
                  "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"), "config_sha256": sha256(root / "config.json")}
    validation["reloaded_adapters"] = verify_reload(root)
    validation["strict_numeric_match"] = (validation["max_logged_loss_difference"] <= 1e-4
                                          and weights["relative_l2_difference"] <= 1e-5)
    validation["passed"] = (validation["same_forward_ids"] and validation["same_lr"] and validation["same_optimizer_steps"]
                            and all(math.isfinite(h["loss"]) for h in a + b) and movement["relative_l2_difference"] > 0)
    write(root / "resume-check.json", validation)
    require(validation["passed"], f"training/resume mismatch: {root / 'resume-check.json'}")
    print(json.dumps(validation, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("--base-config", required=True)
    run.add_argument("--public-data", required=True)
    run.add_argument("--output", required=True)
    verify = sub.add_parser("verify-reload")
    verify.add_argument("--output", required=True)
    internal = sub.add_parser("_train")
    for name in ("config", "run-dir", "trace"):
        internal.add_argument("--" + name, required=True)
    internal.add_argument("--pause", action="store_true")
    internal.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "run":
        smoke(args)
    elif args.mode == "verify-reload":
        print(json.dumps(verify_reload(Path(args.output).resolve()), indent=2))
    else:
        traced(args)


if __name__ == "__main__":
    main()
