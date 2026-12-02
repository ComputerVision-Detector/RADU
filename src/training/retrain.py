"""Freeze exact multi-epoch inputs for the public and team Qwen LoRA runs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import tempfile

from .prepare import read_jsonl, sha256
from .schema import require

DIAGRAMS = ("hdbpmn", "fc_a", "fc_b", "fc_b_scan", "fa", "hdflowmind")
FORMULAS = ("crohme_2023", "mathwriting", "unimer", "hme100k", "ibem")
TABLES = ("pubtabnet", "fintabnet_c", "tabrecset", "ctdar_2019", "read_abp")


class EpochOrder:
    """Accelerate calls set_epoch both on a normal pass and after checkpoint restore."""
    def __init__(self, epochs):
        require(bool(epochs) and len({len(e) for e in epochs}) == 1 and bool(epochs[0]),
                "each epoch must have the same nonzero sample budget")
        self.epochs = epochs
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        return iter(self.epochs[self.epoch])

    def __len__(self):
        return len(self.epochs[0])


def cycles(items, rng):
    require(bool(items), "source pool is empty")
    items = list(items)
    rng.shuffle(items)
    while True:
        yield from items


def capped_quotas(names, counts, budget):
    """Equal shares; return unused allocation from short sources to longer ones."""
    require(sum(counts[name] for name in names) >= budget, "insufficient distinct pages for domain budget")
    quotas = dict.fromkeys(names, 0)
    remaining = budget
    while remaining:
        active = [n for n in names if quotas[n] < counts[n]]
        share, extra = divmod(remaining, len(active))
        for i, name in enumerate(active):
            draw = min(share + (i < extra), counts[name] - quotas[name])
            quotas[name] += draw
            remaining -= draw
    return quotas


def public_order(pools, epochs=3, budgets=(12800, 9600, 9600), seed=42):
    names = DIAGRAMS + FORMULAS + TABLES
    require(all(pools.get(name) for name in names), "all 16 public training sources must be present")
    counts = {name: len(pools[name]) for name in names}
    # Every diagram gets one turn before a source starts another pass. Proportional
    # quotas avoid drawing a tiny source hundreds of times per epoch.
    total = sum(counts[n] for n in DIAGRAMS)
    quotas = {n: budgets[0] * counts[n] // total for n in DIAGRAMS}
    by_remainder = sorted(DIAGRAMS, key=lambda n: -(budgets[0] * counts[n] % total))
    for n in by_remainder[:budgets[0] - sum(quotas.values())]:
        quotas[n] += 1
    for group, budget in ((FORMULAS, budgets[1]), (TABLES, budgets[2])):
        quotas.update(capped_quotas(group, counts, budget))
    streams = {n: cycles(pools[n], random.Random(f"{seed}:source:{n}")) for n in names}
    result = []
    for epoch in range(epochs):
        order = [next(streams[n]) for n in names for _ in range(quotas[n])]
        random.Random(f"{seed}:epoch:{epoch}").shuffle(order)
        result.append(order)
    return result


def team_order(team, public, epochs=3, seed=42):
    require(bool(team) and bool(public), "team training and public diagram replay require nonempty pools")
    replay = cycles(public, random.Random(f"{seed}:replay"))
    result = []
    for epoch in range(epochs):
        order = list(team) + [next(replay) for _ in range(math.ceil(len(team) / 2))]
        random.Random(f"{seed}:team:{epoch}").shuffle(order)
        result.append(order)
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def existing_sha(directory, name, manifest):
    path = directory / (name + ".jsonl")
    require(sha256(path) == manifest["split_sha256"][name], f"{path} does not match its manifest")
    return path


def prepare_run(mode, public_data, team_reservation, output, base_config, team_data=None, selection=None):
    public_data, output = Path(public_data).resolve(), Path(output).resolve()
    require(not output.exists(), f"output exists: {output}")
    config = read(base_config)
    public_manifest = read(public_data / "manifest.json")
    train_path = existing_sha(public_data, "train", public_manifest)
    public_val = existing_sha(public_data, "validation", public_manifest)
    scan = read(public_data / f"token_scan_{config['max_pixels']}_{config['max_sequence_tokens']}.json")
    require(scan["split_sha256"] == public_manifest["split_sha256"] and
            scan["model_revision"] == config["model_revision"] and scan["max_pixels"] == config["max_pixels"]
            and scan["budget"] == config["max_sequence_tokens"], "public token scan has a different source or budget")
    exclude = {i for v in scan["excluded"].values() for i in v}
    reservation_sha = sha256(team_reservation)
    require(Path(team_reservation).with_suffix(".sha256").read_text().strip() == reservation_sha,
            "team reservation digest changed")
    reservation = read(team_reservation)
    pages = reservation["pages"]
    require(pages and all(p.get("image_sha256") and p.get("id") for p in pages) and
            {p["split"] for p in pages} == {"train", "validation", "test"}, "freeze team page assignments first")
    # Public fitting must not see ANY team page, even those ultimately used for adaptation.
    hashes = {p["image_sha256"] for p in pages}
    groups = {g for p in pages for g in p.get("groups", [])}
    pools = {s: [] for s in DIAGRAMS + FORMULAS + TABLES}
    for idx, row in enumerate(read_jsonl(train_path)):
        require(row["split"] == "train", f"non-training row {row['id']} in public train file")
        if row["id"] not in exclude and row["image_sha256"] not in hashes and not groups.intersection(row["groups"]):
            pools[row["dataset"]].append(idx)
    seed = config["seed"]
    parents = {"public_manifest": sha256(public_data / "manifest.json"), "reservation": sha256(team_reservation)}
    team_rows = []
    if mode == "public":
        epochs = public_order(pools, seed=seed)
        validation = [r for r in read_jsonl(public_val) if r["id"] not in exclude]
        require(all(r["image_sha256"] not in hashes and not groups.intersection(r["groups"]) for r in validation),
                "public validation overlaps the team reservation")
    else:
        require(team_data and selection, "team adaptation requires final reviewed splits and public selection")
        team_data = Path(team_data)
        team_manifest = read(team_data / "manifest.json")
        require(team_manifest["reservation_sha256"] == reservation_sha, "team data and reservations differ")
        team_rows = list(read_jsonl(existing_sha(team_data, "train", team_manifest)))
        validation = list(read_jsonl(existing_sha(team_data, "validation", team_manifest)))
        reserve = {p["image_sha256"]: p["split"] for p in pages}
        require(all(reserve.get(r["image_sha256"]) == name for name, rows in
                    (("train", team_rows), ("validation", validation)) for r in rows), "reviewed split differs from reservation")
        public_result = read(selection)
        public_inputs = Path(public_result["data"]["path"])
        require(sha256(public_inputs / "manifest.json") == public_result["data"]["manifest_sha256"],
                "selected public dataset manifest changed")
        public_binding = read(public_inputs / "manifest.json")
        # A later independent cohort may add new team pages. Check the pages actually
        # fitted or scored in stage one before trusting its adapter on that cohort.
        if public_binding.get("parents", {}).get("reservation") != reservation_sha:
            for name in ("train", "validation"):
                for row in read_jsonl(existing_sha(public_inputs, name, public_binding)):
                    require(row["image_sha256"] not in hashes and not groups.intersection(row["groups"]),
                            "new team reservation overlaps the selected public run")
        selected = public_result["selected"]["diagram"]
        adapter = Path(selected["path"]).resolve()
        weights = sha256(adapter / "adapter_model.safetensors")
        require(weights == selected["weights_sha256"], "selected public adapter changed")
        parents.update(team_manifest=sha256(team_data / "manifest.json"), public_selection=sha256(selection))
        config.update(initial_adapter=str(adapter), initial_adapter_sha256=weights,
                      initial_adapter_config_sha256=selected["config_sha256"], learning_rate=2e-5, gradient_accumulation_steps=4)
        # Negative indices are local markers for team rows, never public row numbers.
        epochs = team_order(list(range(-len(team_rows), 0)), [i for s in DIAGRAMS for i in pools[s]], seed=seed)
    selected_ids = {i for epoch in epochs for i in epoch if i >= 0}
    selected_rows = [(i, r) for i, r in enumerate(read_jsonl(train_path)) if i in selected_ids]
    selected_rows.extend((i - len(team_rows), r) for i, r in enumerate(team_rows))
    remap = {old: new for new, (old, _) in enumerate(selected_rows)}
    rows = [row for _, row in selected_rows]
    order = [[remap[i] for i in e] for e in epochs]
    require(all(r["split"] == "validation" for r in validation) and bool(validation), "invalid validation split")
    if mode == "public":
        from concurrent.futures import ThreadPoolExecutor

        def verify_image(row):
            require(sha256(row["image"]) == row["image_sha256"], f"public image changed: {row['id']}")

        with ThreadPoolExecutor(max_workers=4) as workers:
            for _ in workers.map(verify_image, rows + validation):
                pass
    all_ids = [r["id"] for r in rows]
    require(len(all_ids) == len(set(all_ids)), "duplicate training IDs across inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "prepared"
        path.mkdir()
        for name, source in (("train", rows), ("validation", validation)):
            with (path / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                for r in source:
                    handle.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        write(path / "order.json", order)
        manifest = {"partial": False, "split_sha256": {s: sha256(path / f"{s}.jsonl") for s in ("train","validation")},
                    "parents": parents, "order_sha256": sha256(path / "order.json"), "mode": mode,
                    "epochs": [{"examples": len(e), "unique_ids": len(set(e)),
                                "sources": dict(Counter(rows[i]["dataset"] for i in e))} for e in order]}
        write(path / "manifest.json", manifest)
        for k in ("samples_per_epoch", "balance_sources", "sampling_shares", "sample_without_repeats"):
            config.pop(k, None)
        # Public rows were checked by the pinned source scan. Validate team inputs with
        # the actual collator at run time; never open test JSONL to determine token limits.
        if mode == "public":
            scan = {k: scan[k] for k in ("model_revision", "max_pixels", "budget", "max_tokens")}
            scan.update(split_sha256=manifest["split_sha256"], excluded={"over_budget": [], "failed": []},
                        inherited_from=sha256(public_data / f"token_scan_{config['max_pixels']}_{config['max_sequence_tokens']}.json"))
            write(path / f"token_scan_{config['max_pixels']}_{config['max_sequence_tokens']}.json", scan)
        config.update(epochs=3, samples_per_epoch=len(order[0]), epoch_order=str(output / "order.json"),
                      train_file=str(output / "train.jsonl"), validation_file=str(output / "validation.jsonl"),
                      output_dir=str(output / "training"), require_token_scan=(mode == "public"),
                      eval_steps=500 if mode == "public" else math.ceil(len(order[0]) / 4),
                      save_steps=500 if mode == "public" else math.ceil(len(order[0]) / 4),
                      save_total_limit=None)
        write(path / "config.json", config)
        path.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("public", "team"))
    parser.add_argument("--public-data", required=True)
    parser.add_argument("--reservation", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-config", default="configs/qwen3_vl_4b_lora_final.json")
    parser.add_argument("--team-data")
    parser.add_argument("--public-selection")
    args = parser.parse_args()
    print(json.dumps(prepare_run(args.mode, args.public_data, args.reservation, args.output,
                                args.base_config, args.team_data, args.public_selection), indent=2))


if __name__ == "__main__":
    main()
