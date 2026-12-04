import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from src.cv import structure_qwen_compare as compare


def generated(graph):
    return {"text": json.dumps(graph), "seconds": 1.5, "generated_tokens": 12, "truncated": False}


GRAPH = {
    "nodes": [{"id": "n9", "bbox": [0, 1, 30, 40], "kind": "decision"}],
    "arrows": [{"id": "a1", "bbox": [5, 5, 20, 30], "start": None, "end": None}],
    "relations": [],
}


class ComparisonTests(unittest.TestCase):
    def test_worker_exit_or_malformed_arm_preserves_completed_counterpart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            picture = root / "input.png"
            Image.new("RGBA", (30, 40)).save(picture)
            for interrupted in (True, False):
                def worker(argv, **kwargs):
                    self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
                    job = Path(argv[-1])
                    (job / "legacy.json").write_text(json.dumps(generated(GRAPH)))
                    if interrupted:
                        raise subprocess.TimeoutExpired(argv, 1)
                    raw = generated(GRAPH)
                    raw.update(text='{"arrows":[', truncated=True)
                    (job / "team.json").write_text(json.dumps(raw))
                    return subprocess.CompletedProcess(argv, 0)
                with patch.dict("os.environ", {"RADU_STRUCTURE_PYTHON": sys.executable}), patch.object(subprocess, "run", side_effect=worker):
                    response = compare.compare_diagram_adapters(picture, root)
                self.assertEqual((response["width"], response["height"]), (30, 40))
                legacy, team = (response["arms"][key] for key in ("legacy", "team"))
                self.assertEqual(legacy["status"], "ok")
                self.assertEqual({key: legacy[key] for key in GRAPH}, GRAPH)
                self.assertEqual(team["status"], "error")
                self.assertTrue(team["error"])
                if not interrupted:
                    self.assertTrue(team["truncated"])

    def test_invalid_or_dangling_prediction_is_never_reported_as_valid(self):
        for graph in (
            {"arrows": [], "nodes": []},
            dict(GRAPH, formula="extra task"),
            dict(GRAPH, nodes=[dict(GRAPH["nodes"][0], bbox=[0, 0, 31, 40])]),
            dict(GRAPH, nodes=GRAPH["nodes"] * 2),
            dict(GRAPH, relations=[{"id": "r", "source": "n9", "target": "missing", "arrow_id": "a1", "directed": True}]),
        ):
            with self.subTest(graph=graph):
                parsed, issues = compare.parse_graph(json.dumps(graph), 30, 40)
                self.assertTrue(issues)
                self.assertEqual(parsed["relations"], [])
        empty = dict(nodes=[], arrows=[], relations=[])
        self.assertEqual(compare.parse_graph(json.dumps(empty), 30, 40), (empty, []))

    def test_partial_graph_retains_complete_items_and_flat_arrow_geometry(self):
        arrow = dict(GRAPH["arrows"][0], bbox=[10, 5, 10, 30])
        graph = dict(GRAPH, arrows=[arrow], nodes=[*GRAPH["nodes"], {"id": []}])
        parsed, issues = compare.parse_graph(json.dumps(graph), 30, 40)
        self.assertTrue(issues)
        self.assertEqual(parsed["nodes"], GRAPH["nodes"])
        self.assertEqual(parsed["arrows"], [arrow])
        fragment = json.dumps(GRAPH).split('"relations"')[0]
        partial, issues = compare.parse_graph(fragment, 30, 40)
        self.assertTrue(issues)
        self.assertEqual(partial["nodes"], GRAPH["nodes"])

    def test_both_adapters_generate_with_one_base_and_identical_encoded_rgb(self):
        inputs = MagicMock()
        inputs.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 2))}
        processor = MagicMock(return_value=inputs)
        processor.tokenizer.decode.return_value = json.dumps(GRAPH)
        model = MagicMock()
        model.generate.return_value = [[1, 2, 12, 99]]
        model.generation_config.eos_token_id = 99

        class FakePeft:
            @classmethod
            def from_pretrained(cls, base, path, **kwargs):
                wrapped = cls()
                wrapped.load_adapter = base.load_adapter
                wrapped.set_adapter = base.set_adapter
                wrapped.eval = base.eval
                wrapped.generate = base.generate
                wrapped.generation_config = base.generation_config
                return wrapped

        # Real pins and prompt, with two small local adapter files instead of GPU model weights.
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            image = directory / "input.png"
            Image.new("L", (30, 40)).save(image)
            binding = json.loads(compare.LOCK.read_text())
            for name, spec in binding["arms"].items():
                path = directory / name
                path.mkdir()
                spec["path"] = str(path)
                for file, field in (("adapter_model.safetensors", "weights_sha256"), ("adapter_config.json", "config_sha256")):
                    (path / file).write_bytes(name.encode())
                    spec[field] = hashlib.sha256(name.encode()).hexdigest()
            with patch.dict(sys.modules, {"torch": MagicMock(), "peft": SimpleNamespace(PeftModel=FakePeft)}), patch(
                "src.training.train.load_base_model", return_value=(processor, model)
            ) as load:
                compare.run_comparison(image, directory, binding)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(processor.call_count, 1)
            self.assertEqual(processor.call_args.kwargs["images"][0].mode, "RGB")
            self.assertEqual([call.args[0] for call in model.set_adapter.call_args_list], ["legacy", "team"])
            first, second = model.generate.call_args_list
            self.assertEqual(first, second)
            self.assertFalse(first.kwargs["do_sample"])
            self.assertEqual(first.kwargs["max_new_tokens"], 6000)
            for name in ("legacy", "team"):
                result = json.loads((directory / (name + ".json")).read_text())
                self.assertEqual(json.loads(result["text"]), GRAPH)
                self.assertFalse(result["truncated"])

    def test_refuses_mismatched_adapter_bytes_before_use(self):
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = {"path": directory}
            for filename, field in (("adapter_model.safetensors", "weights_sha256"), ("adapter_config.json", "config_sha256")):
                (root / filename).write_bytes(b"original")
                spec[field] = sha256(b"original").hexdigest()
            compare.verify_adapter(spec)
            (root / "adapter_config.json").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                compare.verify_adapter(spec)
