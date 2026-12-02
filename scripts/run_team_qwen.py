"""Run or resume a prepared RADU stage, then score its three complete epochs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def resume_checkpoint(training):
    for checkpoint in sorted(training.glob("checkpoint-[0-9]*"),
                             key=lambda p: int(p.name.removeprefix("checkpoint-")), reverse=True):
        files = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")
        if all((checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0 for name in files):
            try:
                expected = int(checkpoint.name.removeprefix("checkpoint-"))
                if read(checkpoint / "trainer_state.json")["global_step"] == expected:
                    return checkpoint
            except (ValueError, KeyError):
                continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("public", "team"))
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--team-data", type=Path, help="Full reviewed split directory for team validation and test")
    parser.add_argument("--legacy-diagram", type=Path)
    args = parser.parse_args()
    root = args.prepared.resolve()
    config_file = root / "config.json"
    config = read(config_file)
    manifest = read(root / "manifest.json")
    if manifest["mode"] != args.stage:
        parser.error("prepared data belongs to another stage")
    if args.stage == "team" and (not args.team_data or not args.legacy_diagram):
        parser.error("team evaluation requires --team-data and --legacy-diagram")
    if args.stage == "team":
        actual = hashlib.sha256((args.team_data / "manifest.json").read_bytes()).hexdigest()
        if actual != manifest["parents"]["team_manifest"]:
            parser.error("evaluation and training use different team labels or split assignments")
    training = Path(config["output_dir"])
    if training.resolve() != (root / "training").resolve():
        parser.error("training output must belong to this prepared run")
    with (root / ".training.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (training / "completion.json").is_file():
            ckpt = resume_checkpoint(training)
            if ckpt is None and training.is_dir() and any(training.iterdir()):
                # Preserve a pre-checkpoint failure for inspection. Only move a directory
                # owned by this job; never replace someone else's training results.
                receipt = training / "run_metadata.json"
                if not receipt.exists() or read(receipt).get("config") != config:
                    raise ValueError("cannot identify previous attempt as this run")
                training.rename(root / f"interrupted-before-checkpoint-{time.time_ns()}")
            options = ["--resume", ckpt] if ckpt else []
            run("src.training.train", "--config", config_file, *options)
        receipt = read(training / "completion.json")
        if receipt["epoch"] != 3 or receipt["global_step"] % 3:
            raise ValueError("incomplete three-epoch run")
        epoch_steps = receipt["global_step"] // 3
        candidates = []
        for epoch in range(1, 4):
            checkpoint = training / f"checkpoint-{epoch * epoch_steps}"
            if read(checkpoint / "trainer_state.json")["epoch"] != epoch:
                raise ValueError(f"invalid epoch-end checkpoint {checkpoint}")
            candidates.extend(["--candidate", checkpoint])
        data = root if args.stage == "public" else args.team_data
        options = ["--legacy-diagram", args.legacy_diagram] if args.stage == "team" else []
        run("src.training.team_evaluation", args.stage, "--config", config_file,
            f"--{args.stage}-data", data, "--output", args.evaluation, *candidates, *options)


if __name__ == "__main__":
    main()
