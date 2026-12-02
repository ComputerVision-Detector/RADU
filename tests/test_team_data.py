import json
from pathlib import Path
import random
import tempfile
import unittest

from PIL import Image

from src.training.prepare import read_jsonl, sha256
from src.training.team_data import build, grouped_pages, load_catalog, reserve


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def graph():
    return {"nodes": [{"id": "n1", "kind": "process", "bbox": [0, 0, 8, 8]},
                      {"id": "n2", "kind": "decision", "bbox": [20, 0, 30, 8]}],
            "arrows": [{"id": "a1", "bbox": [8, 2, 21, 5], "start": [8, 3], "end": [20, 3]}],
            "relations": [{"id": "r1", "source": "n1", "target": "n2", "directed": True, "arrow_id": "a1"}]}


class TeamDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.catalog = self.root / "pages.jsonl"
        self.reviews = self.root / "reviews.jsonl"
        self.reservation = self.root / "reservation"
        self.output = self.root / "prepared"
        self.pages = []
        self.labels = []
        for i in range(20):
            image = self.root / f"{i}.png"
            rng = random.Random(i)
            pixels = bytes(rng.randrange(256) for _ in range(32 * 32))
            Image.frombytes("L", (32, 32), pixels).save(image)
            digest = sha256(image)
            page = {"id": str(i), "image": image.name, "image_sha256": digest,
                    "original_id": f"original-{i}", "groups": [f"writer-{i}"], "source_revision": "v1",
                    "exposure": "clear", "exposure_evidence": "acquisition-ledger-12", "ocr_reference": {"line": "OCR ONLY"}}
            self.pages.append(page)
            self.labels.append({"id": str(i), "image_sha256": digest, "status": "reviewed", "reviewer": "r",
                                "target": graph(), "coverage": dict.fromkeys(graph(), "complete"), "confirmed_empty": False})
        write_rows(self.catalog, self.pages)
        write_rows(self.reviews, self.labels)

    def test_frozen_split_and_compatible_examples(self):
        reserved = reserve(self.catalog, self.reservation)
        self.assertEqual(reserved["counts"], {"train": 14, "validation": 3, "test": 3})
        write_rows(self.catalog, self.pages[::-1])
        again = reserve(self.catalog, self.root / "second")
        self.assertEqual(reserved["pages"], again["pages"])
        report = build(self.reservation, self.reviews, self.output)
        self.assertEqual(report["counts"], reserved["counts"])
        for split in report["counts"]:
            path = self.output / f"{split}.jsonl"
            self.assertEqual(report["split_sha256"][split], sha256(path))
            for row in read_jsonl(path):
                self.assertEqual(row["dataset"], "team_structure")
                self.assertEqual(json.loads(row["completion"]), graph())
                self.assertNotIn("OCR ONLY", row["completion"] + row["prompt"])
                self.assertEqual(row["ocr_reference"], {"line": "OCR ONLY"})
        with self.assertRaisesRegex(ValueError, "exists"):
            build(self.reservation, self.reviews, self.output)

    def test_grouped_derivatives_and_exposure_propagate(self):
        self.pages[1]["groups"] = self.pages[0]["groups"]
        self.pages[2]["original_id"] = self.pages[1]["original_id"]
        self.pages[1]["exposure"] = "exposed"
        write_rows(self.catalog, self.pages)
        rows = {p["id"]: p for p in reserve(self.catalog, self.reservation)["pages"]}
        self.assertEqual(len({rows[str(i)]["split"] for i in range(3)}), 1)
        self.assertNotEqual(rows["0"]["split"], "test")

    def test_unknown_history_cannot_make_blind_test(self):
        for p in self.pages:
            p["exposure"] = "unknown"
        write_rows(self.catalog, self.pages)
        with self.assertRaisesRegex(ValueError, "test"):
            reserve(self.catalog, self.reservation)
        self.assertFalse(self.reservation.exists())

    def test_graph_integrity_and_drafts(self):
        splits = {p["id"]: p["split"] for p in reserve(self.catalog, self.reservation)["pages"]}
        test_row = next(r for r in self.labels if splits[r["id"]] == "test")
        test_row["status"] = "draft"
        write_rows(self.reviews, self.labels)
        with self.assertRaisesRegex(ValueError, "test.*review|review.*test"):
            build(self.reservation, self.reviews, self.output)
        test_row["status"] = "reviewed"
        test_row["target"]["relations"][0]["target"] = "a1"
        write_rows(self.reviews, self.labels)
        with self.assertRaisesRegex(ValueError, "node"):
            build(self.reservation, self.reviews, self.output)
        self.assertFalse(self.output.exists())

    def test_empty_confirmation_and_each_split_requires_positive(self):
        reserved = reserve(self.catalog, self.reservation)
        test_ids = {p["id"] for p in reserved["pages"] if p["split"] == "test"}
        for r in self.labels:
            if r["id"] in test_ids:
                r["target"] = dict((key, []) for key in graph())
        write_rows(self.reviews, self.labels)
        with self.assertRaisesRegex(ValueError, "confirmed_empty"):
            build(self.reservation, self.reviews, self.output)
        for r in self.labels:
            if r["id"] in test_ids:
                r["confirmed_empty"] = True
        write_rows(self.reviews, self.labels)
        with self.assertRaisesRegex(ValueError, "test.*directed|directed.*test"):
            build(self.reservation, self.reviews, self.output)

    def test_image_mismatch_fails_before_publish(self):
        reserve(self.catalog, self.reservation)
        (self.root / "0.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "image.*hash|hash.*image"):
            build(self.reservation, self.reviews, self.output)
        self.assertFalse(self.output.exists())

    def test_derivative_with_different_file_and_original_ids_stays_in_group(self):
        derived = self.root / self.pages[0]["image"]
        with Image.open(derived) as source:
            image = source.copy()
        image.putpixel((0, 0), 255 - image.getpixel((0, 0)))
        target = self.root / self.pages[1]["image"]
        image.save(target)
        self.pages[1]["image_sha256"] = sha256(target)
        write_rows(self.catalog, self.pages)
        groups = [[p["id"] for p in group] for group in grouped_pages(load_catalog(self.catalog))]
        self.assertTrue(any("0" in group and "1" in group for group in groups))

    def test_content_duplicate_and_missing_exposure_proof(self):
        self.pages[1]["image"] = self.pages[0]["image"]
        self.pages[1]["image_sha256"] = self.pages[0]["image_sha256"]
        write_rows(self.catalog, self.pages)
        with self.assertRaisesRegex(ValueError, "duplicate image"):
            reserve(self.catalog, self.reservation)
        self.pages[0]["exposure_evidence"] = ""
        write_rows(self.catalog, self.pages[:1])
        with self.assertRaisesRegex(ValueError, "exposure_evidence"):
            reserve(self.catalog, self.reservation)

    def test_reservation_tamper_and_duplicate_reviews_fail(self):
        reserve(self.catalog, self.reservation)
        write_rows(self.reviews, self.labels + self.labels[:1])
        with self.assertRaisesRegex(ValueError, "duplicate review"):
            build(self.reservation, self.reviews, self.output)
        path = self.reservation / "reservation.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "reservation checksum"):
            build(self.reservation, self.reviews, self.output)

    def test_reused_internal_import_keeps_fixed_splits_and_scope(self):
        for p in self.pages:
            p["exposure"] = "unknown"
        write_rows(self.catalog, self.pages)
        splitfile = self.root / "provisional.jsonl"
        assignments = [{"id": p["id"], "original_sha256": p["image_sha256"],
                        "split": ["test", "validation"][i] if i < 2 else "train",
                        "independent_test_eligible": False} for i, p in enumerate(self.pages)]
        write_rows(splitfile, assignments)
        with self.assertRaisesRegex(ValueError, "reused_internal"):
            reserve(self.catalog, self.reservation, provisional_split=splitfile)
        reserved = reserve(self.catalog, self.reservation, scope="reused_internal", provisional_split=splitfile)
        self.assertEqual(reserved["counts"], {"train": 18, "validation": 1, "test": 1})
        report = build(self.reservation, self.reviews, self.output)
        self.assertEqual(report["evaluation_scope"], "reused_internal")
        row = next(read_jsonl(self.output / "test.jsonl"))
        self.assertFalse(row["independent_test_eligible"])
        self.assertEqual(row["evaluation_scope"], "reused_internal")

    def test_import_detects_group_crossing_and_changed_content(self):
        self.pages[0]["groups"] = self.pages[1]["groups"]
        write_rows(self.catalog, self.pages)
        splitfile = self.root / "assignments.jsonl"
        rows = [{"id": p["id"], "original_sha256": p["image_sha256"],
                 "split": ("test" if i == 0 else "train" if i > 1 else "validation"),
                 "independent_test_eligible": False} for i, p in enumerate(self.pages)]
        write_rows(splitfile, rows)
        with self.assertRaisesRegex(ValueError, "group crosses"):
            reserve(self.catalog, self.reservation, scope="reused_internal", provisional_split=splitfile)
        rows[0]["original_sha256"] = "wrong"
        write_rows(splitfile, rows)
        with self.assertRaisesRegex(ValueError, "hash"):
            reserve(self.catalog, self.reservation, scope="reused_internal", provisional_split=splitfile)

    def test_frozen_cohort_reduces_review_scope_without_reusing_held_out_rows(self):
        full = reserve(self.catalog, self.root / "reference")
        selected = [next(p["id"] for p in full["pages"] if p["split"] == split) for split in ("validation", "test")]
        path = self.root / "cohort.json"
        path.write_text(json.dumps(selected))
        frozen = reserve(self.catalog, self.reservation, evaluation_cohort=path)
        self.assertEqual(frozen["counts"], full["counts"])
        self.assertEqual(set(frozen["evaluation_cohort"]), set(selected))
        train_ids = {p["id"] for p in frozen["pages"] if p["split"] == "train"}
        write_rows(self.reviews, [r for r in self.labels if r["id"] in train_ids | set(selected)])
        report = build(self.reservation, self.reviews, self.output)
        self.assertEqual(report["counts"], {"train": 14, "validation": 1, "test": 1})
        self.assertEqual(report["reserved_counts"], {"train": 14, "validation": 3, "test": 3})
        self.assertEqual(len(report["outside_evaluation_cohort"]), 4)
        self.assertEqual(train_ids, {r["id"].split(":")[-1] for r in read_jsonl(self.output/"train.jsonl")})

    def test_cohort_must_cover_both_held_out_splits(self):
        full = reserve(self.catalog, self.root / "reference")
        p = self.root / "cohort.json"
        p.write_text(json.dumps([next(r["id"] for r in full["pages"] if r["split"] == "validation")]))
        with self.assertRaisesRegex(ValueError, "validation and test"):
            reserve(self.catalog, self.reservation, evaluation_cohort=p)
