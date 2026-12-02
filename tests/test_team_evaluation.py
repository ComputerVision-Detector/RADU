import json
from pathlib import Path
import tempfile
import unittest

from src.training import team_evaluation as evaluation
from src.training.prepare import sha256


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class TeamEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "evaluations"
        self.config = self.root / "config.json"
        write_json(self.config, {"model_id": "example", "model_revision": "frozen", "max_pixels": 1000})
        self.gold = {
            "nodes": [{"id": "a", "kind": "box", "bbox": [0, 0, 10, 10]},
                      {"id": "b", "kind": "box", "bbox": [40, 40, 50, 50]}],
            "arrows": [{"id": "f", "start": [10, 10], "end": [40, 40]}],
            "relations": [{"id":"r1", "source":"a", "target":"b", "directed":True, "arrow_id":"f"}]}
        self.neg = {"nodes": [], "arrows": [], "relations": []}
        self.public = self.dataset("public", {"diagram": self.gold, "formula": {"formulas": [{"latex": "x+y"}]},
                                              "table": {"tables": [{"cells": [[0, 0, 1, 1]]}]}})
        self.team = self.dataset("team", {"flow": self.gold, "neg": self.neg})
        for folder, names in (("pub", ("pub1", "pub2")), ("team_ckpts", ("e1", "e2", "e3")),
                              ("prior", ("legacy",))):
            for i, name in enumerate(names, 1):
                path = self.root / folder / name
                path.mkdir(parents=True)
                (path / "adapter_model.safetensors").write_bytes(name.encode())
                write_json(path / "adapter_config.json", {"r": 16})
                write_json(path / "trainer_state.json", {"epoch": i, "global_step": 20 * i})
        selected_public = self.root / "pub/pub1"
        write_json(self.root / "team_ckpts/run_metadata.json",
                   {"config": {"initial_adapter": str(selected_public)},
                    "initial_adapter_sha256": sha256(selected_public / "adapter_model.safetensors")})
        self.calls = []
        self.fail_on = None

    def dataset(self, name, examples):
        path = self.root / name
        path.mkdir()
        split_hashes = {}
        for split in ("validation", "test"):
            rows = []
            for kind, gold in examples.items():
                uid = f"{name}-{split}-{kind}"
                image = path / (uid + ".png")
                image.write_bytes(uid.encode())
                rows.append({"id": uid, "dataset": name, "split": split, "prompt": kind,
                             "image": str(image), "image_sha256": sha256(image), "evaluation_scope": "verified_independent",
                             "independent_test_eligible": split == "test",
                             "completion": json.dumps(gold), "confirmed_empty": kind == "neg"})
            dest = path / (split + ".jsonl")
            dest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            split_hashes[split] = sha256(dest)
        write_json(path / "manifest.json", {"split_sha256": split_hashes, "evaluation_scope": "verified_independent"})
        return path

    def args(self, phase):
        opts = [phase, "--output", str(self.out)]
        if phase != "test":
            opts.extend(["--config", str(self.config), f"--{phase}-data", str(getattr(self, phase))])
            paths = sorted(p for p in (self.root / ("pub" if phase == "public" else "team_ckpts")).iterdir() if p.is_dir())
            for path in paths:
                opts.extend(["--candidate", str(path)])
        if phase == "team":
            opts.extend(["--legacy-diagram", str(self.root / "prior" / "legacy")])
        return evaluation.parse(opts)

    def factory(self, config, path, limit):
        model = Path(path).name
        def predict(row):
            key = (model, row["id"])
            if key == self.fail_on:
                raise RuntimeError("stopped")
            self.calls.append(key)
            gold = json.loads(row["completion"])
            prompt = row["prompt"]
            if model == "e1" and prompt == "flow":
                gold["relations"] = [{"source": "b", "target": "a"}]
            if model == "pub1" and prompt in ("formula", "table"):
                gold = {}
            if model in ("legacy", "pub2") and prompt in ("flow", "diagram", "neg"):
                gold = self.gold if prompt == "neg" else {}
            if model == "legacy" and prompt == "flow":
                return "[", 100, 100, limit
            return json.dumps(gold), 100, 100, 20
        return predict

    def run_stage(self, stage):
        return evaluation.run(self.args(stage), self.factory)

    def test_full_validation_selection_frozen_test_and_comparisons(self):
        public = self.run_stage("public")
        self.assertTrue(public["selected"]["diagram"]["path"].endswith("pub1"))
        self.assertTrue(public["selected"]["aux"]["path"].endswith("pub2"))
        team = self.run_stage("team")
        self.assertTrue(team["selected"]["team"]["path"].endswith("e2"))
        self.assertEqual(team["validation"]["legacy"]["overall"]["spurious_nodes_on_negatives"], 2)
        self.assertFalse(any("-test-" in uid for _, uid in self.calls))
        report = self.run_stage("test")
        self.assertEqual(report["models"]["legacy"]["overall"]["token_limit_hits"], 1)
        self.assertEqual(report["models"]["legacy"]["overall"]["parse_failures"], 1)
        self.assertEqual(report["models"]["team"]["overall"]["relations"]["true_positive"], 1)
        self.assertEqual(report["models"]["legacy"]["overall"]["relations"]["gold"], 1)
        self.assertTrue(report["examples"]["legacy_to_team"]["improved"])
        self.assertEqual(len([uid for _, uid in self.calls if "-test-" in uid]), 6)
        before = list(self.calls)
        self.assertEqual(self.run_stage("test"), report)
        self.assertEqual(before, self.calls)
        self.assertFalse(any(uid.startswith("public-test-") for _, uid in self.calls))
        (self.root / "team_ckpts/e2/adapter_model.safetensors").write_text("replacement")
        with self.assertRaisesRegex(ValueError, "final adapter changed"):
            self.run_stage("test")

    def test_internal_evaluation_needs_explicit_flag_and_separate_report(self):
        manifest_path = self.team / "manifest.json"
        manifest = evaluation.read(manifest_path)
        manifest["evaluation_scope"] = "reused_internal"
        for split in ("validation", "test"):
            path = self.team / (split + ".jsonl")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text("".join(json.dumps({**r, "evaluation_scope": "reused_internal",
                                                "independent_test_eligible": False}) + "\n" for r in rows))
            manifest["split_sha256"][split] = sha256(path)
        write_json(manifest_path, manifest)
        self.run_stage("public")
        self.run_stage("team")
        with self.assertRaisesRegex(ValueError, "evaluation scope"):
            self.run_stage("test")
        self.assertFalse((self.out / "test-protocol.json").exists())
        args = self.args("test")
        args.internal = True
        report = evaluation.run(args, self.factory)
        self.assertFalse(report["independent_team_test"])
        self.assertTrue((self.out / "team-internal-report.json").is_file())
        self.assertFalse((self.out / "team-test-report.json").exists())

    def test_test_resume_skips_already_generated_pages(self):
        self.run_stage("public")
        self.run_stage("team")
        self.fail_on = ("legacy", "team-test-neg")
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            self.run_stage("test")
        self.assertTrue((self.out / "test-protocol.json").exists())
        self.assertFalse((self.out / "team-test-report.json").exists())
        self.fail_on = None
        self.run_stage("test")
        self.assertEqual(self.calls.count(("legacy", "team-test-flow")), 1)
        self.assertEqual(self.calls.count(("e2", "team-test-flow")), 1)

    def test_wont_select_from_test_or_mutated_epoch_or_test_labels(self):
        self.run_stage("public")
        args = self.args("public")
        args.candidate.reverse()
        with self.assertRaisesRegex(ValueError, "frozen identity changed"):
            evaluation.run(args, self.factory)
        state = self.root / "team_ckpts/e2/trainer_state.json"
        write_json(state, {"epoch": 1.9, "global_step": 37})
        with self.assertRaisesRegex(ValueError, "epoch-end"):
            self.run_stage("team")
        write_json(state, {"epoch": 2.0, "global_step": 40})
        metadata_path = self.root / "team_ckpts/run_metadata.json"
        metadata = evaluation.read(metadata_path)
        write_json(metadata_path, {**metadata, "initial_adapter_sha256": "wrong"})
        with self.assertRaisesRegex(ValueError, "training parent differs"):
            self.run_stage("team")
        write_json(metadata_path, metadata)
        self.run_stage("team")
        (self.team / "test.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "test split changed"):
            self.run_stage("test")


if __name__ == "__main__":
    unittest.main()
