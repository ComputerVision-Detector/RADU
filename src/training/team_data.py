"""Reserve held-out groups before annotation, then freeze manually reviewed team diagrams."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

from PIL import Image

from .prepare import build_prompt, read_jsonl, sha256
from .schema import require, validate_record

DATASET = "team_structure"
SPLITS = ("train", "validation", "test")
TASKS = ("nodes", "arrows", "relations")
EXPOSURES = {"clear", "exposed", "unknown"}
SCOPES = ("verified_independent", "reused_internal")


def text_field(row, name):
    value = row.get(name)
    require(isinstance(value, str) and bool(value.strip()), f"missing {name}")
    return value.strip()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def publish(output, writer):
    """Validate before publishing. mkdir takes exclusive ownership. Manifest is moved last."""
    output = Path(output)
    require(not output.exists(), f"output already exists: {output}; use a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)
        result = writer(staging)
        try:
            output.mkdir()
        except FileExistsError as exc:
            raise ValueError(f"output already exists: {output}") from exc
        moved = []
        try:
            for path in sorted(staging.iterdir(), key=lambda p: p.name in {"manifest.json", "reservation.sha256"}):
                final = output / path.name
                path.rename(final)
                moved.append(final)
        except BaseException:
            for path in moved:
                path.unlink()
            output.rmdir()
            raise
    return result


def image_fields(row, catalog):
    sample = text_field(row, "id")
    path = (catalog.parent / text_field(row, "image")).resolve()
    require(path.is_file(), f"{sample}: missing image {path}")
    digest = sha256(path)
    require(digest == row.get("image_sha256"), f"{sample}: image hash mismatch")
    with Image.open(path) as im:
        require(im.getexif().get(274, 1) == 1, f"{sample}: normalize EXIF orientation before labelling")
        rgb = im.convert("RGB")
        width, height = rgb.size
        pixels = hashlib.sha256(rgb.tobytes()).hexdigest()
        thumb = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = sum((thumb[r * 9 + c] > thumb[r * 9 + c + 1]) << (r * 8 + c) for r in range(8) for c in range(8))
    return {"id": sample, "image": str(path), "image_sha256": digest, "pixel_sha256": pixels,
            "near_dhash": f"{bits:016x}", "width": width, "height": height}


def load_catalog(catalog):
    pages, ids, pixels = [], set(), set()
    for row in read_jsonl(catalog):
        require(isinstance(row, dict), "catalog rows must be objects")
        page = image_fields(row, catalog)
        sample = page["id"]
        require(sample not in ids, f"duplicate page id: {sample}")
        ids.add(sample)
        identity = (page["width"], page["height"], page["pixel_sha256"])
        require(identity not in pixels, f"{sample}: exact duplicate image; keep one original")
        pixels.add(identity)
        for field in ("original_id", "source_revision", "exposure"):
            page[field] = text_field(row, field)
        require(page["exposure"] in EXPOSURES, f"{sample}: invalid exposure")
        if page["exposure"] == "clear":
            page["exposure_evidence"] = text_field(row, "exposure_evidence")
        else:
            page["exposure_evidence"] = row.get("exposure_evidence", "")
        group_keys = row.get("groups")
        require(isinstance(group_keys, list) and group_keys and all(isinstance(g, str) and g.strip() for g in group_keys),
                f"{sample}: groups must list the known shared original, writer, note or template families")
        page["groups"] = sorted({g.strip() for g in group_keys})
        if "independent_test_eligible" in row:
            require(type(row["independent_test_eligible"]) is bool, f"{sample}: expected boolean independent_test_eligible")
            page["independent_test_eligible"] = row["independent_test_eligible"]
        if row.get("ocr_reference") is not None:
            page["ocr_reference"] = row["ocr_reference"]
        pages.append(page)
    require(pages, "empty team catalog")
    return sorted(pages, key=lambda p: p["id"])


def grouped_pages(pages):
    """Transitive grouping catches a photograph linked through both an original and its writer."""
    parent = list(range(len(pages)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    keys = {}
    history = []
    for i, p in enumerate(pages):
        for key in [("original", p["original_id"])] + [("group", g) for g in p["groups"]]:
            j = keys.setdefault(key, i)
            parent[root(i)] = root(j)
        signature = int(p["near_dhash"], 16)
        aspect = p["width"] / p["height"]
        for j, (prior, ratio) in enumerate(history):
            if max(ratio, aspect) <= min(ratio, aspect) * 1.03 and (signature ^ prior).bit_count() <= 4:
                parent[root(i)] = root(j)
        history.append((signature, aspect))
    grouped = defaultdict(list)
    for i, page in enumerate(pages):
        grouped[root(i)].append(page)
    return list(grouped.values())


def choose_groups(groups, target, leave, seed, split):
    """Pick complete groups nearest to a target page count without starving the other splits."""
    def tie(group):
        identity = json.dumps([seed, split, [p["id"] for p in group]], ensure_ascii=False)
        return hashlib.sha256(identity.encode()).digest()

    candidates = [g for g in groups if split != "test" or
                  all(p["exposure"] == "clear" and p.get("independent_test_eligible", True) for p in g)]
    require(candidates and len(groups) > leave,
            f"cannot reserve {split}: need enough independent original groups and documented unexposed test pages")
    chosen, size = [], 0
    while candidates and len(groups) - len(chosen) > leave:
        best = min(candidates, key=lambda g: (abs(target - size - len(g)), tie(g)))
        if chosen and abs(target - size - len(best)) >= abs(target - size):
            break
        chosen.append(best)
        size += len(best)
        candidates.remove(best)
    return chosen


def apply_internal_assignments(pages, groups, path):
    """Import once, binding every reused internal assignment to the original image digest."""
    proposed = {}
    pages_by_id = {p["id"]: p for p in pages}
    for row in read_jsonl(path):
        sample = text_field(row, "id")
        require(sample in pages_by_id and sample not in proposed, f"{sample}: unknown or duplicate provisional page")
        page = pages_by_id[sample]
        require(row.get("original_sha256") == page["image_sha256"], f"{sample}: provisional assignment image hash mismatch")
        require(row.get("split") in SPLITS, f"{sample}: invalid provisional split")
        require(row.get("independent_test_eligible") is False, f"{sample}: provisional rows must declare independent_test_eligible=false")
        if "group" in row:
            key = text_field(row, "group")
            require(key in page["groups"] or f"provisional-notebook:{key}" in page["groups"], f"{sample}: provisional group mismatch")
        proposed[sample] = row["split"]
    require(proposed.keys() == pages_by_id.keys(), "provisional assignment must cover every original in the catalog")
    require(set(proposed.values()) == set(SPLITS), "provisional assignment must include all three splits")
    for group in groups:
        require(len({proposed[p["id"]] for p in group}) == 1,
                f"original or near-derivative group crosses provisional splits: {[p['id'] for p in group]}")
    for page in pages:
        page["split"] = proposed[page["id"]]


def reserve(catalog, output_dir, seed=42, *, scope="verified_independent", provisional_split=None, evaluation_cohort=None):
    require(scope in SCOPES, "unknown evaluation scope")
    require((scope == "reused_internal") == (provisional_split is not None),
            "use --scope reused_internal with --provisional-split for a previously inspected allocation")
    catalog = Path(catalog)
    catalog_hash = sha256(catalog)
    pages = load_catalog(catalog)
    require(sha256(catalog) == catalog_hash, "catalog changed during reservation")
    groups = grouped_pages(pages)
    if provisional_split is not None:
        allocation_digest = sha256(provisional_split)
        apply_internal_assignments(pages, groups, provisional_split)
        require(sha256(provisional_split) == allocation_digest, "provisional split changed during import")
    else:
        goal = max(1, int(len(pages) * .15 + .5))
        for split, leave in (("test", 2), ("validation", 1)):
            selected = choose_groups(groups, goal, leave, seed, split)
            for group in selected:
                for page in group:
                    page["split"] = split
                groups.remove(group)
        for group in groups:
            for page in group:
                page["split"] = "train"
    for page in pages:
        page["independent_test_eligible"] = scope == "verified_independent" and page["split"] == "test"
    result = {"schema_version": 1, "seed": seed, "evaluation_scope": scope, "catalog_sha256": catalog_hash,
              "counts": dict(Counter(p["split"] for p in pages)), "pages": pages}
    if provisional_split:
        result["provisional_split_sha256"] = allocation_digest

    held_out = {page["id"]: page["split"] for page in pages if page["split"] != "train"}
    cohort = set(held_out)
    if evaluation_cohort is not None:
        data = Path(evaluation_cohort).read_bytes()
        supplied = json.loads(data)
        require(isinstance(supplied, list) and all(isinstance(item, str) for item in supplied),
                "evaluation cohort must be a JSON array of held-out page IDs")
        cohort = set(supplied)
        require(len(cohort) == len(supplied) and cohort <= set(held_out), "evaluation cohort contains duplicate or non-held-out IDs")
        require({held_out[sample] for sample in cohort} == {"validation", "test"}, "evaluation cohort requires validation and test pages")
        result["evaluation_cohort_sha256"] = hashlib.sha256(data).hexdigest()
    result["evaluation_cohort"] = sorted(cohort)

    def save(directory):
        path = directory / "reservation.json"
        write_json(path, result)
        (directory / "reservation.sha256").write_text(sha256(path) + "\n", encoding="ascii")
        return result

    return publish(output_dir, save)


def reviewed_example(page, review):
    sample = page["id"]
    reviewer = text_field(review, "reviewer")
    require(not review.get("unresolved_items"), f"{sample}: resolve the remaining review issues before marking complete")
    target = review.get("target")
    coverage = review.get("coverage")
    require(isinstance(target, dict) and set(target) == set(TASKS), f"{sample}: complete diagram targets required")
    require(coverage == dict.fromkeys(TASKS, "complete"), f"{sample}: all diagram tasks require complete review")
    record = {"id": sample, "dataset": DATASET, "annotation_origin": "human", "source_revision": page["source_revision"],
              "groups": page["groups"], "image": page["image"], "split": page["split"], "width": page["width"],
              "height": page["height"], "tasks": list(TASKS), "coverage": coverage, "target": target}
    try:
        validate_record(record)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"{sample}: invalid reviewed graph: {exc}") from exc
    empty = not any(target.values())
    require(review.get("confirmed_empty") is empty, f"{sample}: confirmed_empty must explicitly match a reviewed empty graph")
    node_ids = {n["id"] for n in target["nodes"]}
    element_ids = node_ids | {a["id"] for a in target["arrows"]}
    pairs = set()
    for edge in target["relations"]:
        require(edge["id"] not in element_ids, f"{sample}: relation id conflicts with an element")
        require(edge["source"] in node_ids and edge["target"] in node_ids, f"{sample}: reviewed edges must reference two nodes")
        key = (edge["source"], edge["target"], edge["directed"], edge["arrow_id"])
        require(key not in pairs, f"{sample}: duplicate relation")
        pairs.add(key)
    example = {k: page[k] for k in ("image", "image_sha256", "source_revision", "groups", "original_id", "split")}
    if "ocr_reference" in page:
        example["ocr_reference"] = page["ocr_reference"]
    # Match the existing preparer's top-level task order, preserving the item layout supplied by reviewers.
    completion = {task: target[task] for task in sorted(TASKS)}
    example.update(id=f"{DATASET}:{sample}", dataset=DATASET, annotation_origin="human", reviewer=reviewer,
                   confirmed_empty=empty, prompt=build_prompt(record),
                   completion=json.dumps(completion, ensure_ascii=False, separators=(",", ":")))
    return example


def build(reservation_dir, reviews, output_dir):
    directory = Path(reservation_dir)
    path = directory / "reservation.json"
    reservation_sha = sha256(path)
    require(reservation_sha == (directory / "reservation.sha256").read_text().strip(), "reservation checksum mismatch")
    reservation = json.loads(path.read_text(encoding="utf-8"))
    scope = reservation.get("evaluation_scope")
    require(scope in SCOPES, "reservation lacks an explicit evaluation scope; regenerate the reservation")
    pages = {p["id"]: p for p in reservation["pages"]}
    all_held_out = [sample for sample, p in pages.items() if p["split"] != "train"]
    cohort = set(reservation.get("evaluation_cohort", all_held_out))
    outside = sorted(sample for sample, page in pages.items() if page["split"] != "train" and sample not in cohort)
    labels = {}
    review_sha = sha256(reviews)
    for r in read_jsonl(reviews):
        require(isinstance(r, dict), "review rows must be objects")
        sample = text_field(r, "id")
        require(sample in pages, f"{sample}: review lacks reserved page")
        require(sample not in labels, f"{sample}: duplicate review")
        require(r.get("image_sha256") == pages[sample]["image_sha256"], f"{sample}: review image hash mismatch")
        require(r.get("status") in ("draft", "reviewed"), f"{sample}: review status must be draft or reviewed")
        labels[sample] = r
    require(sha256(reviews) == review_sha, "reviews changed during build")
    missing = Counter(p["split"] for sample, p in pages.items()
                      if sample in cohort and labels.get(sample, {}).get("status") != "reviewed")
    if missing:
        reviewed = sum(r["status"] == "reviewed" for r in labels.values())
        missing_summary = ", ".join(f"{split} {missing[split]}" for split in ("validation", "test") if missing[split])
        raise ValueError(f"held-out review pending ({missing_summary} pages); {reviewed}/{len(pages)} pages reviewed overall")
    rows = {split: [] for split in SPLITS}
    coverage = {split: {"directed_positive_pages": 0, "confirmed_empty_pages": 0,
                        "nodes": 0, "arrows": 0, "relations": 0} for split in SPLITS}
    pending = []
    for sample, p in sorted(pages.items()):
        require(sha256(p["image"]) == p["image_sha256"], f"{sample}: reserved image hash mismatch")
        split = p["split"]
        if split != "train" and sample not in cohort:
            continue
        r = labels.get(sample)
        if not r or r["status"] != "reviewed":
            pending.append(sample)
            continue
        row = reviewed_example(p, r)
        row["evaluation_scope"] = scope
        row["independent_test_eligible"] = p["independent_test_eligible"]
        rows[split].append(row)
        counts = coverage[split]
        counts["confirmed_empty_pages"] += int(row["confirmed_empty"])
        counts["directed_positive_pages"] += int(any(edge["directed"] for edge in r["target"]["relations"]))
        for task in TASKS:
            counts[task] += len(r["target"][task])
    for split, counts in coverage.items():
        require(counts["directed_positive_pages"] > 0, f"{split}: no reviewed positive directed graph in the frozen group split")

    def save(directory):
        report = {"schema_version": 1, "dataset": DATASET, "evaluation_scope": scope, "reservation_sha256": reservation_sha,
                  "review_file_sha256": review_sha, "counts": {s: len(v) for s, v in rows.items()},
                  "coverage": coverage, "reserved_counts": reservation["counts"], "evaluation_cohort": sorted(cohort),
                  "outside_evaluation_cohort": outside, "pending_train_pages": pending,
                  "unreviewed_reserved_pages": sorted(set(pages) - {s for s, r in labels.items() if r["status"] == "reviewed"}),
                  "split_sha256": {}}
        for split, examples in rows.items():
            path = directory / f"{split}.jsonl"
            with path.open("w", encoding="utf-8") as file:
                for row in examples:
                    file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            report["split_sha256"][split] = sha256(path)
        write_json(directory / "manifest.json", report)
        return report

    return publish(output_dir, save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reservation = commands.add_parser("reserve", help="freeze whole original/derivative groups without reading labels")
    reservation.add_argument("--catalog", required=True, type=Path)
    reservation.add_argument("--evaluation-cohort", type=Path, help="JSON array of held-out page IDs to score, frozen before training; all other held-out pages still excluded from training")
    reservation.add_argument("--scope", choices=SCOPES, default="verified_independent")
    reservation.add_argument("--provisional-split", type=Path, help="previously inspected review allocation, for reused_internal only")
    reservation.add_argument("--seed", type=int, default=42)
    dataset = commands.add_parser("build", help="assemble complete manually reviewed diagram targets")
    dataset.add_argument("--reviews", required=True, type=Path)
    dataset.add_argument("--reservation", required=True, type=Path)
    for command in (reservation, dataset):
        command.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "reserve":
            result = reserve(args.catalog, args.output_dir, args.seed, scope=args.scope, provisional_split=args.provisional_split, evaluation_cohort=args.evaluation_cohort)
        else:
            result = build(args.reservation, args.reviews, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({k: v for k, v in result.items() if k != "pages"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
