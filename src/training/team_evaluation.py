"""Select Qwen adapters on validation and compare frozen adapters once on the team test."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .evaluate import aggregate, load_predictor, score_record
from .prepare import read_jsonl, sha256
from .schema import require

MAX_TOKENS = 6000
PROTOCOL = 1


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    """Atomically commit a result. A crash can only leave an uncommitted temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".pending-", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def bind(path, value):
    if path.exists():
        require(read(path) == value, f"frozen identity changed: {path}")
    else:
        save(path, value)


def file_identity(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path)}


def adapter_identity(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "weights_sha256": sha256(path / "adapter_model.safetensors"),
            "config_sha256": sha256(path / "adapter_config.json")}


def data_identity(directory):
    directory = Path(directory).resolve(strict=True)
    manifest = read(directory / "manifest.json")
    return {"path": str(directory), "manifest_sha256": sha256(directory / "manifest.json"),
            "split_sha256": {s: digest for s, digest in manifest["split_sha256"].items() if s in ("validation", "test")}}


def checked_split(identity, split):
    require(identity == data_identity(identity["path"]), "prepared split manifest changed")
    path = Path(identity["path"]) / f"{split}.jsonl"
    require(sha256(path) == identity["split_sha256"][split], f"{split} split changed")
    rows = list(read_jsonl(path))
    require(bool(rows) and all(r["split"] == split for r in rows), f"wrong or empty {split} split")
    require(len({r["id"] for r in rows}) == len(rows), "duplicate evaluation id")
    for r in rows:
        require(sha256(r["image"]) == r["image_sha256"], f"evaluation image changed: {r['id']}")
    return rows


def config_identity(cfg):
    identity = file_identity(cfg)
    config = read(cfg)
    require(bool(config.get("model_revision")) and config["model_revision"] != "main",
            "base model revision must be pinned")
    # Training-only settings differ between stages; the underlying inference must match.
    identity["inference"] = {k: config.get(k) for k in ("model_id", "model_revision", "max_pixels",
        "attn_implementation", "load_in_4bit", "quantization_skip_modules")}
    identity["inference"]["load_in_4bit"] = bool(config.get("load_in_4bit"))
    return identity


def scoring_identity():
    from . import evaluate
    return {"protocol": PROTOCOL, "evaluator_sha256": sha256(__file__),
            "matching_sha256": sha256(evaluate.__file__), "max_new_tokens": MAX_TOKENS, "do_sample": False}


@contextmanager
def exclusive_run(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".evaluation.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another evaluation is already using this output") from exc
        yield


def validate_epochs(candidates, public_adapter):
    require(len(candidates) == 3, "three team epoch-end checkpoints required")
    states = []
    for expected, candidate in enumerate(candidates, 1):
        state = read(Path(candidate["path"]) / "trainer_state.json")
        require(math.isclose(state["epoch"], expected, rel_tol=0, abs_tol=1e-5),
                f"candidate {expected} is not its epoch-end checkpoint")
        require(state["global_step"] > (states[-1]["global_step"] if states else 0),
                "epoch global_step must increase")
        states.append({"epoch": state["epoch"], "global_step": state["global_step"],
                       "trainer_state_sha256": sha256(Path(candidate["path"]) / "trainer_state.json")})
    require(len({Path(c["path"]).parent for c in candidates}) == 1, "epoch checkpoints must share one run")
    metadata_file = Path(candidates[0]["path"]).parent / "run_metadata.json"
    metadata = read(metadata_file)
    parent_path = metadata["config"].get("initial_adapter")
    require(parent_path and Path(parent_path).is_absolute() and str(Path(parent_path).resolve()) == public_adapter["path"]
            and metadata.get("initial_adapter_sha256") == public_adapter["weights_sha256"],
            "team training parent differs from selected public adapter")
    return {"epochs": states, "run_metadata": file_identity(metadata_file)}


def records_for(root, config, candidate, rows, predictor_factory):
    """Resume row by row. A completed page is never generated a second time in this arm."""
    predict = None
    records = []
    for index, row in enumerate(rows, 1):
        path = root / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if path.is_file():
            result = read(path)
            require(result["id"] == row["id"], "cached prediction ID mismatch")
        else:
            if predict is None:
                predict = predictor_factory(config, candidate["path"], MAX_TOKENS)
            text, width, height, length = predict(row)
            gold = json.loads(row["completion"])
            score = score_record(text, gold, width, height, directed_only=True)
            prediction = json.loads(text) if score["parsed"] else {}
            expected_lists = all(isinstance(prediction.get(task), list) for task in gold)
            result = {"id": row["id"], "dataset": row["dataset"], "image": row["image"],
                      "tasks": sorted(gold), "prediction": text, "gold": gold,
                      "score": score, "expected_lists": expected_lists, "generated_tokens": length, "at_token_limit": length >= MAX_TOKENS,
                      "negative": bool(row.get("confirmed_empty", False)),
                      "emitted_nodes": len(prediction["nodes"]) if isinstance(prediction.get("nodes"), list) else 0,
                      "emitted_arrows": len(prediction["arrows"]) if isinstance(prediction.get("arrows"), list) else 0}
            save(path, result)
        records.append(result)
        if index % 100 == 0 or index == len(rows):
            print(f"{root.parent.name}/{root.name}: {index}/{len(rows)}", flush=True)
    return records


def summary(records):
    all_scores = aggregate([r["score"] for r in records])
    # Respect per-source supervision. hdFlowmind and FA can lack directed-pair annotations.
    for task in ("nodes", "arrows", "relations", "formulas", "tables"):
        applicable = [r["score"] for r in records if task in r["tasks"]]
        all_scores[task] = aggregate(applicable)[task]
        all_scores[task]["scored_pages"] = len(applicable)
    negatives = [r for r in records if r["negative"]]
    return {**all_scores, "parse_failures": len(records) - all_scores["parsed"],
            "missing_or_invalid_task_arrays": sum(not r["expected_lists"] for r in records),
            "token_limit_hits": sum(r["at_token_limit"] for r in records),
            "negative_pages": len(negatives),
            "negative_pages_with_spurious_structure": sum(bool(r["emitted_nodes"] or r["emitted_arrows"]) for r in negatives),
            "spurious_nodes_on_negatives": sum(r["emitted_nodes"] for r in negatives),
            "spurious_arrows_on_negatives": sum(r["emitted_arrows"] for r in negatives)}


def summarize_by_source(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["dataset"]].append(r)
    return {"overall": summary(records), "by_source": {k: summary(v) for k, v in sorted(groups.items())}}


def f1(report, task):
    counts = report["overall"][task]
    require(counts["gold"] > 0, f"missing {task} supervision for checkpoint selection")
    return 2 * counts["true_positive"] / (counts["gold"] + counts["predicted"])


def best(candidates, reports, role):
    def rank(i):
        if role == "aux":
            return (f1(reports[i], "formulas") + f1(reports[i], "tables")) / 2
        return tuple(f1(reports[i], t) for t in ("relations", "arrows", "nodes"))
    return candidates[max(range(len(candidates)), key=rank)]


def compare_examples(arms):
    """Save deterministic paired gains, regressions and remaining failures with raw output."""
    by_arm = {k: {r["id"]: r for r in rows} for k, rows in arms.items()}
    pairs = {}
    def errors(record):
        return sum(pred + gold - 2 * tp for tp, pred, gold in
                   (record["score"][t] for t in ("nodes", "arrows", "relations")))
    for earlier, later in (("legacy", "public"), ("public", "team"), ("legacy", "team")):
        deltas = [(errors(a) - errors(by_arm[later][key]), key) for key, a in by_arm[earlier].items()]
        gains = sorted((d for d in deltas if d[0] > 0), key=lambda d: (-d[0], d[1]))
        regressions = sorted(d for d in deltas if d[0] < 0)
        remaining = sorted(((errors(r), key) for key, r in by_arm[later].items() if errors(r) or not r["expected_lists"] or r["at_token_limit"]),
                           key=lambda d: (-d[0], d[1]))
        groups = {}
        for label, chosen in (("improved", gains), ("regressed", regressions), ("remaining_errors", remaining)):
            groups[label] = []
            for _, key in chosen[:3]:
                a, b = by_arm[earlier][key], by_arm[later][key]
                groups[label].append({"id": key, "image": b["image"], "gold": b["gold"],
                                      "before": a["prediction"], "after": b["prediction"],
                                      "before_errors": errors(a), "after_errors": errors(b)})
        pairs[f"{earlier}_to_{later}"] = groups
    return pairs


def run(args, predictor_factory=load_predictor):
    root = Path(args.output).resolve()
    with exclusive_run(root):
        if args.phase == "test":
            return run_test(root, predictor_factory, args.internal)
        team = args.phase == "team"
        path = root / f"{args.phase}-selection.json"
        data = data_identity(args.team_data if team else args.public_data)
        require("validation" in data["split_sha256"] and (not team or "test" in data["split_sha256"]),
                "missing required evaluation splits in data manifest")
        cfg = config_identity(args.config)
        candidates = [adapter_identity(p) for p in args.candidate]
        require(len({c["path"] for c in candidates}) == len(candidates), "duplicate candidate path")
        identity = {"scoring": scoring_identity(), "config": cfg, "data": data, "candidates": candidates}
        if team:
            public = read(root / "public-selection.json")
            require(public["config"]["inference"] == cfg["inference"], "public/team inference settings differ")
            identity.update(epoch_states=validate_epochs(candidates, public["selected"]["diagram"]), legacy=adapter_identity(args.legacy_diagram),
                            public_selection=file_identity(root / "public-selection.json"))
        bind(root / f"{args.phase}-protocol.json", identity)
        if path.exists():
            existing = read(path)
            require(existing["protocol"] == file_identity(root / f"{args.phase}-protocol.json"),
                    "selection/protocol mismatch")
            return existing
        require(not (root / "test-protocol.json").exists(), "selection is closed after opening test")
        rows = checked_split(data, "validation")
        config = read(cfg["path"])
        all_arms = [(f"candidate-{i}", c) for i, c in enumerate(candidates, 1)]
        if team:
            all_arms += [("legacy", identity["legacy"]), ("public", public["selected"]["diagram"])]
        reports, team_arms = {}, {}
        for name, c in all_arms:
            require(adapter_identity(c["path"]) == c, "adapter changed after selection")
            records = records_for(root / args.phase / name, config, c, rows, predictor_factory)
            reports[name] = summarize_by_source(records)
            if team:
                team_arms[name] = records
        candidate_reports = [reports[name] for name, _ in all_arms[:len(candidates)]]
        selected = {role: best(candidates, candidate_reports, role) for role in (("team",) if team else ("diagram", "aux"))}
        result = {"selected": selected, "config": cfg, "data": data, "protocol": file_identity(root / f"{args.phase}-protocol.json"),
                  "validation": reports}
        if team:
            idx = candidates.index(selected["team"]) + 1
            result["legacy"] = identity["legacy"]
            result["public_selection"] = identity["public_selection"]
            result["examples"] = compare_examples({k: team_arms[v] for k, v in
                                             (("team", f"candidate-{idx}"), ("public", "public"), ("legacy", "legacy"))})
        save(path, result)
        return result


def run_test(root, predictor_factory, internal):
    public_file, team_file = root / "public-selection.json", root / "team-selection.json"
    public, team = read(public_file), read(team_file)
    for phase, selection in (("public", public), ("team", team)):
        protocol_file = root / f"{phase}-protocol.json"
        require(selection["protocol"] == file_identity(protocol_file), "selection protocol changed")
        require(read(protocol_file)["scoring"] == scoring_identity(), "evaluation implementation changed")
    require(team["public_selection"] == file_identity(public_file), "public selection changed after team validation")
    require(data_identity(team["data"]["path"]) == team["data"], "team data manifest changed")
    scope = read(Path(team["data"]["path"]) / "manifest.json").get("evaluation_scope")
    requested = "reused_internal" if internal else "verified_independent"
    require(scope == requested, f"manifest evaluation scope {scope!r} differs from requested {requested!r}")
    cfg = team["config"]
    require(config_identity(cfg["path"]) == cfg, "inference config changed")
    models = {"legacy": team["legacy"], "public": public["selected"]["diagram"], "team": team["selected"]["team"]}
    for model in models.values():
        require(adapter_identity(model["path"]) == model, "final adapter changed")
    identity = {"scoring": scoring_identity(), "evaluation_scope": scope, "public_selection": file_identity(public_file),
                "team_selection": file_identity(team_file), "data": team["data"], "adapters": models}
    bind(root / "test-protocol.json", identity)  # Freeze all arms before reading any test images or labels.
    path = root / ("team-internal-report.json" if internal else "team-test-report.json")
    if path.is_file():
        data = team["data"]
        require(data_identity(data["path"]) == data and sha256(Path(data["path"]) / "test.jsonl") == data["split_sha256"]["test"],
                "locked team test split changed")
        report = read(path)
        require(report["protocol"] == file_identity(root / "test-protocol.json"), "test report/protocol mismatch")
        return report
    rows = checked_split(team["data"], "test")
    require(all(r.get("evaluation_scope") == scope and r.get("independent_test_eligible") is (not internal)
                for r in rows), "test row scope or independent eligibility mismatch")
    config = read(cfg["path"])
    arms = {k: records_for(root / "test" / k, config, c, rows, predictor_factory) for k, c in models.items()}
    report = {"protocol": file_identity(root / "test-protocol.json"), "evaluation_scope": scope,
              "independent_team_test": not internal,
              "interpretation": ("Previously reviewed internal pages; independent team test pending." if internal else
                                 "Held-out team pages verified independent in the source manifest."),
              "models": {k: summarize_by_source(v) for k, v in arms.items()}, "examples": compare_examples(arms)}
    save(path, report)
    return report


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name in ("public", "team", "test"):
        sub = phases.add_parser(name)
        sub.add_argument("--output", required=True, help="One evaluation directory shared by all three stages")
        if name == "test":
            sub.add_argument("--internal", action="store_true",
                             help="Explicitly report a previously reviewed internal split; no independent test claim")
            continue
        sub.add_argument("--config", required=True)
        sub.add_argument(f"--{name}-data", required=True, help="Prepared split directory containing manifest.json")
        sub.add_argument("--candidate", action="append", required=True, help="Repeat in training order; earlier wins exact ties")
        if name == "team":
            sub.add_argument("--legacy-diagram", required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    arguments = parse()
    results = run(arguments)
    if "evaluation_scope" in results:
        print(results["interpretation"])
    print(json.dumps(results.get("selected", {k: r["overall"] for k, r in results.get("models", {}).items()}), indent=2))
