"""Compare pinned diagram LoRAs with one RGB image, prompt, processor and base model."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .structure_qwen import ROOT, TIMEOUT_SECONDS, _sha256, salvage

LOCK = ROOT / "configs/structure_qwen_compare.lock.json"
TASKS = ("nodes", "arrows", "relations")
FIELDS = {
    "nodes": {"id", "kind", "bbox"},
    "arrows": {"id", "bbox", "start", "end"},
    "relations": {"id", "source", "target", "arrow_id", "directed"},
}


def verify_adapter(spec):
    for filename, key in (("adapter_model.safetensors", "weights_sha256"), ("adapter_config.json", "config_sha256")):
        path = Path(spec["path"]) / filename
        if _sha256(path) != spec[key]:
            raise ValueError(f"SHA-256 불일치: {path}")


def valid_point(point, width, height):
    return (isinstance(point, list) and len(point) == 2 and all(type(v) in (int, float) for v in point)
            and 0 <= point[0] <= width and 0 <= point[1] <= height)


def valid_geometry(item, task, width, height):
    box = item["bbox"]
    if not (isinstance(box, list) and len(box) == 4 and valid_point(box[:2], width, height)
            and valid_point(box[2:], width, height)):
        return False
    x1, y1, x2, y2 = box
    if task == "nodes":
        return x1 < x2 and y1 < y2 and isinstance(item["kind"], str) and bool(item["kind"].strip())
    # A visible horizontal/vertical line may have one flat dimension.
    return (x1 <= x2 and y1 <= y2 and (x1 < x2 or y1 < y2) and
            all(item[k] is None or valid_point(item[k], width, height) for k in ("start", "end")))


def parse_graph(text, width, height):
    """Return only well-formed generated items. Record every omission or incomplete answer."""
    graph = {key: [] for key in TASKS}
    issues = []
    try:
        answer = json.loads(text)
    except ValueError:
        answer, _ = salvage(text, list(TASKS))
        issues.append("JSON이 완성되지 않았거나 형식이 올바르지 않습니다.")
    if not isinstance(answer, dict):
        return graph, ["JSON 객체가 필요합니다."]
    if set(answer) != set(TASKS):
        issues.append("요청한 구조 배열과 응답 필드가 다릅니다.")
    elements, arrows, relations = set(), set(), set()
    for task in TASKS:
        items = answer.get(task)
        if not isinstance(items, list):
            issues.append(f"{task} 배열 누락 또는 형식 오류")
            continue
        seen = relations if task == "relations" else elements
        for index, item in enumerate(items):
            valid = isinstance(item, dict) and set(item) == FIELDS[task]
            if valid:
                ident = item["id"]
                valid = isinstance(ident, str) and bool(ident.strip()) and ident not in seen
            if valid and task == "relations":
                valid = (type(item["directed"]) is bool and
                         all(item[k] is None or isinstance(item[k], str) and item[k] in refs
                             for k, refs in (("source", elements), ("target", elements), ("arrow_id", arrows))))
            elif valid:
                valid = valid_geometry(item, task, width, height)
            if not valid:
                issues.append(f"{task}[{index}] 필드, 좌표 또는 참조 오류")
                continue
            seen.add(ident)
            if task == "arrows":
                arrows.add(ident)
            graph[task].append(item)
    return graph, issues


def write_result(directory, name, result):
    # Save each arm immediately so an interrupted second generation cannot erase the first.
    tmp = directory / (name + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    tmp.replace(directory / (name + ".json"))


def run_comparison(image_path, directory, binding):
    from peft import PeftModel
    from PIL import Image
    import torch
    from src.training.prepare import build_prompt
    from src.training.train import load_base_model

    config_path = ROOT / binding["config"]
    if _sha256(config_path) != binding["config_sha256"]:
        raise ValueError("공통 Qwen 기본 모델 설정 SHA-256 불일치")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    probe = build_prompt({"tasks": TASKS, "width": 1, "height": 1})
    if hashlib.sha256(probe.encode()).hexdigest() != binding["prompt_1x1_sha256"]:
        raise ValueError("평가에 사용한 구조 추출 프롬프트와 다릅니다.")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    prompt = build_prompt({"tasks": TASKS, "width": image.width, "height": image.height})
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    processor, model = load_base_model(config)
    device = "cuda:0"
    model.to(device)
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat], images=[image], return_tensors="pt").to(device)
    limit = binding["max_new_tokens"]
    for arm, spec in binding["arms"].items():
        tick = None
        try:
            verify_adapter(spec)
            if isinstance(model, PeftModel):
                model.load_adapter(spec["path"], adapter_name=arm, is_trainable=False)
            else:
                model = PeftModel.from_pretrained(model, spec["path"], adapter_name=arm, is_trainable=False)
            model.set_adapter(arm)
            model.eval()
            tick = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
            tokens = generated[0][inputs["input_ids"].shape[1]:]
            text = processor.tokenizer.decode(tokens, skip_special_tokens=True)
            eos = model.generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, (tuple, list)) else [eos]
            truncated = len(tokens) >= limit and int(tokens[-1]) not in eos_ids
            result = {"text": text, "generated_tokens": len(tokens), "truncated": truncated}
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
        result["seconds"] = time.perf_counter() - tick if tick is not None else None
        write_result(directory, arm, result)


def read_arm(directory, name, spec, width, height, worker_error):
    result = {"adapter": spec["path"], "adapter_sha256": spec["weights_sha256"],
              "adapter_config_sha256": spec["config_sha256"], "status": "error", "seconds": None,
              "truncated": False, "partial": False, **{key: [] for key in TASKS}}
    path = directory / (name + ".json")
    if not path.is_file():
        result["error"] = worker_error or "워커가 어댑터 결과를 반환하지 않았습니다."
        return result
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        result["seconds"] = raw.get("seconds")
        if raw.get("error"):
            result["error"] = raw["error"]
            return result
        result.update(truncated=raw["truncated"], generated_tokens=raw["generated_tokens"])
        graph, issues = parse_graph(raw["text"], width, height)
        result.update(graph)
        if raw["truncated"]:
            issues.insert(0, "생성 토큰 한도에 도달했습니다.")
        if issues:
            result.update(error=" / ".join(issues[:3]), issue_count=len(issues), partial=any(graph.values()))
        else:
            result["status"] = "ok"
    except (AttributeError, KeyError, OSError, TypeError, ValueError, RecursionError) as exc:
        result["error"] = f"어댑터 결과를 읽을 수 없습니다: {exc}"
    return result


def compare_diagram_adapters(image_path: Path, workdir: Path) -> dict:
    """Run isolated offline inference; preserve raw pixel coordinates and generated IDs."""
    from PIL import Image

    image_path = Path(image_path).resolve()
    with Image.open(image_path) as image:
        width, height = image.size
    binding = json.loads(LOCK.read_text(encoding="utf-8"))
    python = os.environ.get("RADU_STRUCTURE_PYTHON", str(ROOT / ".cache/venvs/train/bin/python"))
    env = dict(os.environ, HF_HOME=os.environ.get("RADU_STRUCTURE_HF_HOME", str(ROOT / ".cache/huggingface")),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    workdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen-compare-", dir=workdir) as temp:
        directory = Path(temp).resolve()
        log = directory / "worker.log"
        worker_error = None
        with log.open("w") as stream:
            try:
                argv = [python, "-m", "src.cv.structure_qwen_compare", str(image_path), str(directory)]
                completed = subprocess.run(argv, env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                           timeout=2 * TIMEOUT_SECONDS)
                if completed.returncode:
                    worker_error = f"Qwen 비교 워커 종료 (code {completed.returncode})"
            except subprocess.TimeoutExpired:
                worker_error = "Qwen 비교 생성 시간이 초과됐습니다."
            except OSError as exc:
                worker_error = f"Qwen 비교 워커를 시작할 수 없습니다: {exc}"
        failure = directory / "error.json"
        if failure.is_file():
            worker_error = json.loads(failure.read_text(encoding="utf-8"))["error"]
        arms = {name: read_arm(directory, name, spec, width, height, worker_error)
                for name, spec in binding["arms"].items()}
    return {"width": width, "height": height, "arms": arms, "model_revision": binding["model_revision"],
            "max_new_tokens": binding["max_new_tokens"], "do_sample": False}


if __name__ == "__main__":
    _, image_arg, output_arg = sys.argv
    output_dir = Path(output_arg)
    try:
        run_comparison(Path(image_arg), output_dir, json.loads(LOCK.read_text(encoding="utf-8")))
    except Exception as exc:
        write_result(output_dir, "error", {"error": f"{type(exc).__name__}: {exc}"})
        raise SystemExit(1)
