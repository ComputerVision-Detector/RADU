"""Run OCR/VLM candidates on the same full source image, IMG_2734.JPG."""
import argparse
import base64
import gc
import json
import os
import errno
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
INPUT_IMAGE = ROOT / "IMG_2734.JPG"
OUTPUT_DIR = ROOT / "data/ocr_candidate_benchmark"
ENGINES = ("ppocrv6", "paddleocr_vl_1_6", "clova", "qwen")
DEFAULT_ENGINES = ("ppocrv6", "paddleocr_vl_1_6", "qwen")


def jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if hasattr(value, "json"):
        data = value.json
        return jsonable(data() if callable(data) else data)
    return str(value)


def _unwrap(value):
    # PaddleX result objects retain full-resolution input and intermediate
    # image arrays. Their .json view omits those arrays; jsonable(value) would
    # recursively turn millions of pixels into Python integers on every read.
    if isinstance(value, list):
        return [_unwrap(item) for item in value]
    if hasattr(value, "json"):
        data = value.json
        value = data() if callable(data) else data
    if isinstance(value, dict) and isinstance(value.get("res"), dict):
        return value["res"]
    return value


def require_device(device):
    if not device.startswith("gpu"):
        return
    import paddle

    if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
        raise RuntimeError(
            f"요청한 Paddle 장치 {device}를 사용할 수 없습니다. CPU로 자동 대체하지 않도록 중단합니다. "
            "GPU가 필요하면 CUDA/Paddle 설치와 GPU 접근 권한을 확인하거나 --device cpu를 명시하세요."
        )


def _first_prediction_text(value):
    value = _unwrap(value)
    if isinstance(value, list):
        return " ".join(filter(None, (_first_prediction_text(item) for item in value)))
    if not isinstance(value, dict):
        return ""
    if value.get("spotting_res"):
        text = _first_prediction_text(value["spotting_res"])
        if text:
            return text
    for key in ("rec_text", "text", "block_content", "markdown_text", "markdown"):
        candidate = value.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    for key in ("rec_texts", "texts"):
        candidate = value.get(key)
        if isinstance(candidate, list):
            if key == "texts" and any(isinstance(item, dict) for item in candidate):
                texts = [str(item.get("text", item.get("content", ""))).strip()
                         for item in candidate if isinstance(item, dict)]
            else:
                texts = [str(item).strip() for item in candidate]
            return " ".join(text for text in texts if text)
    # PaddleOCR-VL returns nested layout/recognition result objects. Collect
    # text-like values in output order while skipping paths and model metadata.
    parts = []
    for key, child in value.items():
        if key in {"input_path", "model_settings", "page_index"}:
            continue
        if isinstance(child, (dict, list)):
            text = _first_prediction_text(child)
            if text:
                parts.append(text)
    return "\n".join(parts)


def _annotations(engine, raw, image_size):
    """Return text and polygon pairs from common OCR/VLM response formats."""
    raw = _unwrap(raw)
    found = []

    def visit(node):
        node = _unwrap(node)
        if isinstance(node, list):
            for item in node:
                visit(item)
            return
        if not isinstance(node, dict):
            return
        if engine == "paddleocr_vl_1_6" and node.get("spotting_res"):
            before = len(found)
            visit(node["spotting_res"])
            if len(found) > before:
                return  # Avoid drawing the duplicate whole-page parsing block.
        if engine == "clova" and isinstance(node.get("fields"), list):
            for field in node["fields"]:
                vertices = field.get("boundingPoly", {}).get("vertices", [])
                points = [(v.get("x", 0), v.get("y", 0)) for v in vertices]
                if field.get("inferText") and len(points) >= 4:
                    found.append((field["inferText"], points))
        texts = node.get("rec_texts")
        polygons = node.get("rec_polys", node.get("dt_polys", []))
        if isinstance(texts, list) and isinstance(polygons, list):
            for text, polygon in zip(texts, polygons):
                if hasattr(polygon, "tolist"):
                    polygon = polygon.tolist()
                if text and isinstance(polygon, (list, tuple)):
                    found.append((str(text), polygon))
        if isinstance(node.get("texts"), list):
            for item in node["texts"]:
                if not isinstance(item, dict):
                    continue
                box = item.get("bbox", item.get("box"))
                text = item.get("text", item.get("content"))
                if text and isinstance(box, (list, tuple)) and len(box) >= 4:
                    if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                        x1, y1, x2, y2 = box
                        found.append((str(text), [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]))
                    elif all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in box):
                        found.append((str(text), box))
        box = node.get("block_bbox", node.get("bbox"))
        text = node.get("block_content", node.get("text", node.get("content")))
        if text and isinstance(box, (list, tuple)) and len(box) >= 4:
            if all(isinstance(v, (int, float)) for v in box):
                x1, y1, x2, y2 = box[:4]
                found.append((str(text), [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]))
        for key, child in node.items():
            if key not in {"rec_texts", "rec_polys", "dt_polys", "texts"}:
                visit(child)

    visit(raw)
    # Qwen boxes use normalized [0, 1000] coordinates in the prompt.
    if engine == "qwen":
        for index, (text, points) in enumerate(found):
            if max((abs(float(v)) for point in points for v in point), default=0) <= 1000:
                found[index] = (text, [(float(x) * image_size[0] / 1000,
                                        float(y) * image_size[1] / 1000) for x, y in points])
    return found


def save_result_image(source_path, output_path, annotations, prediction, image_size):
    image = ImageOps.exif_transpose(Image.open(source_path)).convert("RGB")
    sx, sy = image.width / image_size[0], image.height / image_size[1]
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", max(16, image.width // 90))
    except (OSError, ImportError):
        font = ImageFont.load_default()
    colors = [(255, 64, 64), (0, 120, 255), (0, 160, 80), (200, 0, 180)]
    for index, (text, points) in enumerate(annotations):
        color = colors[index % len(colors)]
        scaled = [(int(float(x) * sx), int(float(y) * sy)) for x, y in points]
        if len(scaled) >= 3:
            draw.polygon(scaled, outline=color, width=max(3, image.width // 1200))
        label = str(text).replace("\n", " ")[:80]
        x, y = scaled[0]
        bounds = draw.textbbox((x, y), label, font=font)
        draw.rectangle(bounds, fill=color)
        draw.text((x, y), label, fill="white", font=font)
    if not annotations:
        line = prediction.replace("\n", " ")[:1000] or "검출된 텍스트/박스 없음"
        draw.rectangle((0, 0, image.width, min(image.height, max(44, image.height // 8))), fill=(0, 0, 0))
        draw.multiline_text((12, 8), line, fill="white", font=font, spacing=4)
    image.save(output_path, quality=92)


def prepare_ppocrv6(device):
    require_device(device)
    from paddleocr import PaddleOCR

    # Full-page input needs text detection as well as recognition.
    model = PaddleOCR(
        text_detection_model_name="PP-OCRv6_medium_det",
        text_recognition_model_name="PP-OCRv6_medium_rec",
        text_recognition_batch_size=32,
        text_det_limit_side_len=2560, text_det_limit_type="max",
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device=device,
    )

    def run(image_path):
        raw = model.predict(input=str(image_path))
        return _first_prediction_text(raw), raw, {
            "model": "PP-OCRv6_medium_det + PP-OCRv6_medium_rec", "device": device,
            "language_coverage": "50 languages; Korean not supported",
        }

    def close():
        model.close()
    return run, close


def _prepare_paddleocr_vl_in_process(device, prompt_label="spotting"):
    # Prevent PaddleX's hoster health checks before importing PaddleX. The
    # cache preflight below also prevents a missing model from being downloaded.
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    require_device(device)
    # PaddleX 3.7 may report CUDA as available because the installed Paddle
    # wheel has CUDA support even when this process has no visible GPU. Keep
    # CPU inference on CPU instead of querying a nonexistent CUDA device.
    import paddle
    from packaging.version import Version
    if Version(paddle.__version__) < Version("3.2.1"):
        raise RuntimeError(
            f"PaddleOCR-VL-1.6 requires PaddlePaddle >= 3.2.1; "
            f"installed version is {paddle.__version__}. Install the matching "
            "GPU wheel from the official PaddlePaddle index before retrying."
        )
    paddle.set_device(device)
    if device.startswith("gpu"):
        gpu_index = device.partition(":")[2] or "0"
        try:
            memory = subprocess.run(
                ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            )
            free_vram_mb = int(memory.stdout.strip().splitlines()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
            raise RuntimeError(
                "GPU 여유 메모리를 확인할 수 없어 PaddleOCR-VL을 시작하지 않았습니다. "
                "nvidia-smi가 정상 동작하는지 확인하세요."
            ) from error
        min_free_vram_mb = 10_000
        if free_vram_mb < min_free_vram_mb:
            raise RuntimeError(
                f"PaddleOCR-VL 시작 중단: GPU {gpu_index} 여유 VRAM이 "
                f"{free_vram_mb} MiB뿐입니다 (권장 최소 {min_free_vram_mb} MiB). "
                "다른 추론/학습 프로세스를 종료하거나 GPU 메모리를 확보한 뒤 재시도하세요."
            )
    from paddlex.utils.cache import CACHE_DIR
    model_root = Path(CACHE_DIR) / "official_models"
    required_cached_files = {
        "PaddleOCR-VL-1.6": (
            "config.json", "generation_config.json", "model.safetensors",
            "processor_config.json", "tokenizer.json",
        ),
        "PP-DocLayoutV3": ("inference.yml", "inference.json", "inference.pdiparams"),
    }
    missing_cached_files = [
        str(model_root / model_name / filename)
        for model_name, filenames in required_cached_files.items()
        for filename in filenames
        if not (model_root / model_name / filename).is_file()
    ]
    if missing_cached_files:
        raise RuntimeError(
            "PaddleOCR-VL-1.6 추론에 필요한 로컬 모델 캐시가 불완전합니다. "
            "대용량 자동 다운로드는 하지 않습니다. 누락 파일: "
            + ", ".join(missing_cached_files)
        )
    import paddlex.utils.env as paddlex_env
    if device == "cpu":
        original_cuda_check = paddlex_env.is_cuda_available

        def visible_cuda_available():
            return original_cuda_check() and paddle.device.cuda.device_count() > 0

        paddlex_env.is_cuda_available = visible_cuda_available

    # NumPy 1.x cannot represent Paddle's bfloat16 dtype. PaddleOCR-VL's
    # safetensors reader needs ml_dtypes to register that dtype with NumPy.
    try:
        import ml_dtypes  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "PaddleOCR-VL BF16 체크포인트를 읽으려면 ml-dtypes가 필요합니다. "
            "python -m pip install -r requirements.txt 를 실행하세요."
        ) from error

    # NumPy's BF16 bridge is unavailable in this environment. Keep PaddleX's
    # hardware-based precision selection on GPU, but use FP32 on CPU.
    import numpy as np
    import paddlex.inference.models.doc_vlm.predictor as doc_vlm_predictor
    if device == "cpu":
        doc_vlm_predictor.is_bfloat16_available = lambda _device: False

    # Convert one BF16 slice at a time through FP32. The former Torch/DLPack
    # bridge shared CPU buffers across runtimes during GPU weight loading;
    # keep allocation/copy ownership within Paddle instead.
    import safetensors
    original_safe_open = safetensors.safe_open

    class _PaddleSlice:
        def __init__(self, view):
            self.view = view
            self.shape = view.get_shape()

        def get_shape(self):
            return self.shape

        def __getitem__(self, selector):
            array = self.view[selector]
            if str(array.dtype) == "bfloat16":
                return paddle.to_tensor(array.astype(np.float32), dtype="bfloat16")
            return paddle.to_tensor(array)

    class _NumpySafeOpen:
        def __init__(self, filename, **kwargs):
            kwargs.pop("framework", None)
            kwargs.pop("device", None)
            self.file = original_safe_open(filename, framework="numpy", **kwargs)

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.file, name)

        def get_slice(self, name):
            return _PaddleSlice(self.file.get_slice(name))

    safetensors.safe_open = _NumpySafeOpen

    try:
        if prompt_label == "spotting":
            from paddlex import create_model
            # The layout pipeline hard-codes 1.6 MP for spotting and upscales
            # small images, ignoring its public max_pixels argument. Invoke
            # the same recognizer directly so our pixel budget is respected.
            model = create_model(
                "PaddleOCR-VL-1.6-0.9B",
                model_dir=str(model_root / "PaddleOCR-VL-1.6"), device=device,
            )
        else:
            from paddleocr import PaddleOCRVL
            model = PaddleOCRVL(
                pipeline_version="v1.6", device=device,
                use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_layout_detection=False,
            )
    except RuntimeError as error:
        if "dependency error" in str(error).lower():
            from importlib.metadata import version
            paddlex_version = version("paddlex")
            raise RuntimeError(
                "PaddleOCR-VL-1.6 의존성이 없습니다. 현재 설치 버전에 맞춰 먼저 설치하세요: "
                f'python -m pip install "paddlex[ocr]=={paddlex_version}"'
            ) from error
        raise
    finally:
        safetensors.safe_open = original_safe_open
    def run(image_path):
        if prompt_label == "spotting":
            from paddlex.inference.pipelines.paddleocr_vl.uilts import post_process_for_spotting
            raw = _predict_vl_spotting(model, image_path, post_process_for_spotting)
        else:
            predict = getattr(model, "predict_iter", None) or model.predict
            predictions = predict(
                input=str(image_path), use_layout_detection=False,
                prompt_label=prompt_label, use_queues=False, max_new_tokens=256,
                max_pixels=602_112,
            )
            raw = next(iter(predictions), None)
            if raw is None:
                raise RuntimeError("PaddleOCR-VL이 결과를 반환하지 않았습니다.")
        return _first_prediction_text(raw), raw, {
            "model": "PaddleOCR-VL-1.6", "device": device,
            "mode": "local direct page parsing without layout subdivision",
            "prompt_label": prompt_label,
            "max_pixels": 602_112,
            "max_new_tokens": 2048 if prompt_label == "spotting" else 256,
        }

    def close():
        close = getattr(model, "close", None)
        if callable(close):
            close()
    return run, close


def _predict_vl_spotting(model, image_path, postprocess):
    """Bound visual tokens and decode coordinates against the actual input size."""
    predictions = model.predict(
        [{"image": str(image_path), "query": "Spotting:"}],
        min_pixels=112_896, max_pixels=602_112, max_new_tokens=2048,
        use_cache=True, skip_special_tokens=False,
    )
    result = next(iter(predictions), None)
    if result is None:
        raise RuntimeError("PaddleOCR-VL이 결과를 반환하지 않았습니다.")
    result = _unwrap(result)
    with Image.open(image_path) as source:
        width, height = source.size
    text, spotting = postprocess(result["result"], width, height)
    return {"spotting_res": spotting, "parsing_res_list": [
        {"block_content": text, "block_bbox": [0, 0, width, height],
         "block_label": "spotting"}
    ]}


def prepare_paddleocr_vl(device, prompt_label="spotting"):
    """Run PaddleOCR-VL in a killable worker so a stuck CUDA call cannot pin VRAM."""
    def run(image_path):
        with tempfile.TemporaryDirectory(prefix="hybridocr-vl-") as workdir:
            result_path = Path(workdir) / "result.json"
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--_paddleocr_vl_worker", str(image_path), str(result_path),
                "--device", device, "--vl-prompt", prompt_label,
            ]
            def stop_on_suspend(_signum, _frame):
                raise KeyboardInterrupt("Ctrl+Z로 인한 PaddleOCR-VL 추론 작업 종료")

            previous_tstp_handler = signal.signal(signal.SIGTSTP, stop_on_suspend)
            try:
                completed = subprocess.run(command, timeout=60, check=False)
            except subprocess.TimeoutExpired as error:
                raise TimeoutError(
                    "PaddleOCR-VL이 60초 안에 결과를 내지 않아 격리된 추론 프로세스를 종료했습니다. "
                    "해당 프로세스의 CUDA 컨텍스트도 함께 정리됩니다."
                ) from error
            finally:
                signal.signal(signal.SIGTSTP, previous_tstp_handler)
            if result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result["prediction"], result["raw"], result["metadata"]
            if completed.returncode:
                raise RuntimeError(
                    f"격리된 PaddleOCR-VL 프로세스가 종료 코드 {completed.returncode}로 끝났습니다."
                )
            raise RuntimeError("PaddleOCR-VL 작업 프로세스가 결과 파일을 만들지 않았습니다.")

    return run, lambda: None


def _run_paddleocr_vl_worker(image_path, result_path, device, prompt_label="spotting"):
    runner = cleanup = None
    try:
        print("[VL] 로컬 모델 로딩 시작", flush=True)
        initialization_started = time.perf_counter()
        runner, cleanup = _prepare_paddleocr_vl_in_process(device, prompt_label)
        initialization_seconds = time.perf_counter() - initialization_started
        print(f"[VL] 로딩 완료 ({initialization_seconds:.2f}s), {prompt_label} 추론 시작", flush=True)
        inference_started = time.perf_counter()
        import faulthandler
        faulthandler.dump_traceback_later(20, repeat=True)
        try:
            prediction, raw, metadata = runner(Path(image_path))
        finally:
            faulthandler.cancel_dump_traceback_later()
        metadata["model_initialization_seconds"] = round(initialization_seconds, 4)
        metadata["inference_seconds"] = round(time.perf_counter() - inference_started, 4)
        print(f"[VL] 추론 완료 ({metadata['inference_seconds']:.2f}s), 결과 저장", flush=True)
        payload = {
            "prediction": prediction,
            "raw": jsonable(_unwrap(raw)),
            "metadata": metadata,
        }
        Path(result_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception as error:
        Path(result_path).write_text(
            json.dumps({"error": str(error)}, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        if cleanup:
            cleanup()
        runner = None
        cleanup = None
        gc.collect()
        if device.startswith("gpu"):
            try:
                import paddle
                paddle.device.cuda.empty_cache()
            except Exception as error:
                print(f"GPU 캐시 정리 경고: {error}", flush=True)


def run_clova(image_path):
    invoke_url = os.environ.get("CLOVA_OCR_INVOKE_URL", "").strip()
    secret = os.environ.get("CLOVA_OCR_SECRET", "").strip()
    if not invoke_url or not secret:
        raise RuntimeError("CLOVA_OCR_INVOKE_URL과 CLOVA_OCR_SECRET 환경변수가 필요합니다.")
    suffix = image_path.suffix.lower().lstrip(".")
    if suffix not in {"jpg", "jpeg", "png", "bmp", "tiff", "tif", "pdf"}:
        raise ValueError(f"CLOVA OCR에서 지원하지 않는 확장자입니다: .{suffix}")
    request_body = {
        "images": [{
            "format": "jpg" if suffix == "jpeg" else suffix,
            "name": image_path.stem,
            "data": base64.b64encode(image_path.read_bytes()).decode("ascii"),
        }],
        "lang": "ko", "requestId": f"hybridocr-{time.time_ns()}",
        "resultType": "string", "timestamp": int(time.time() * 1000), "version": "V2",
    }
    request = urllib.request.Request(
        invoke_url,
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-OCR-SECRET": secret},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"CLOVA OCR HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"CLOVA OCR 연결 오류: {error.reason}") from error
    texts = []
    for image in raw.get("images", []):
        if image.get("inferResult") != "SUCCESS":
            raise RuntimeError(f"CLOVA OCR 응답 오류: {image.get('message', image.get('inferResult'))}")
        texts.extend(field.get("inferText", "") for field in image.get("fields", []))
    return " ".join(text for text in texts if text), raw, {
        "model": "NAVER CLOVA OCR General OCR", "language": "ko", "mode": "remote API",
    }


def _cached_qwen_model(model_id, cache_dir=None):
    cache_dir = Path(cache_dir or Path.home() / ".cache/huggingface/hub")
    repo_dir = cache_dir / f"models--{model_id.replace('/', '--')}"
    for snapshot in (repo_dir / "snapshots").glob("*"):
        if (snapshot / "config.json").is_file() and list(snapshot.glob("*.safetensors")):
            return model_id, cache_dir
    return None


def prepare_qwen(device, requested_model="auto"):
    from nlp.qwen import CACHE_DIR, MODEL_ID, QwenModel

    candidates = [MODEL_ID, "Qwen/Qwen3.5-9B"] if requested_model == "auto" else [requested_model]
    cached = next((result for model_id in candidates
                   if (result := _cached_qwen_model(model_id, CACHE_DIR))), None)
    if cached is None:
        available = [model_id for model_id in (MODEL_ID, "Qwen/Qwen3.5-9B")
                     if _cached_qwen_model(model_id, CACHE_DIR)]
        raise RuntimeError(
            f"요청한 Qwen 가중치({', '.join(candidates)})를 {CACHE_DIR}에서 찾지 못했습니다. "
            f"현재 확인된 Qwen 후보: {available or '없음'}. 모델을 먼저 다운로드한 뒤 다시 실행하세요."
        )
    model_id, cache_dir = cached
    if model_id != MODEL_ID:
        print(f"요청 모델 {MODEL_ID}가 캐시에 없어 설치된 {model_id}를 사용합니다.", flush=True)

    # An image at initialization selects AutoProcessor (with image support).
    active = {"model": QwenModel(image=Image.new("RGB", (64, 64), "white"), max_new_tokens=512,
                                  model_id=model_id, cache_dir=cache_dir, device=device)}

    def run(image_path):
        with Image.open(image_path) as source:
            active["model"].image = ImageOps.exif_transpose(source).convert("RGB")
        raw = active["model"].generate_json(
            "Read all visible text in this full image. Preserve Korean and Latin text exactly; do not translate. "
            "Return JSON with `texts`, an array of objects containing `text` and `bbox` "
            "([left, top, right, bottom] coordinates normalized to 0..1000). Include every readable text region.",
            {"task": "full_image_ocr", "image_width": active["model"].image.width,
             "image_height": active["model"].image.height},
        )
        items = raw.get("texts", [])
        if not isinstance(items, list):
            raise ValueError("Qwen 응답의 texts 필드는 배열이어야 합니다.")
        text = "\n".join(str(item.get("text", "")) for item in items if isinstance(item, dict))
        return text.strip(), raw, {
            "model": model_id, "mode": "local VLM", "device": device,
            "gpu": active["model"].torch.cuda.get_device_name(
                int(device.partition(":")[2] or "0")) if device.startswith("gpu") else None,
        }

    def close():
        model = active.pop("model", None)
        if model is not None:
            model.model.to("cpu")
            del model

    return run, close


def prepare_clova(_device):
    if not os.environ.get("CLOVA_OCR_INVOKE_URL", "").strip():
        raise RuntimeError("CLOVA_OCR_INVOKE_URL 환경변수가 필요합니다.")
    if not os.environ.get("CLOVA_OCR_SECRET", "").strip():
        raise RuntimeError("CLOVA_OCR_SECRET 환경변수가 필요합니다.")
    return run_clova, lambda: None


PREPARERS = {
    "ppocrv6": prepare_ppocrv6,
    "paddleocr_vl_1_6": prepare_paddleocr_vl,
    "clova": prepare_clova,
    "qwen": prepare_qwen,
}


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for row_index, left_char in enumerate(left, 1):
        current = [row_index]
        for col_index, right_char in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[col_index] + 1,
                previous[col_index - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def score(rows):
    if not rows:
        return {"samples": 0, "exact_accuracy": None, "cer": None}
    chars = sum(len(row["target"]) for row in rows)
    errors = sum(edit_distance(row["target"], row["prediction"]) for row in rows)
    korean_rows = [row for row in rows if any("\uac00" <= char <= "\ud7a3" for char in row["target"])]
    latin_rows = [row for row in rows if row["target"] and all(ord(char) < 128 for char in row["target"])]
    return {
        "samples": len(rows),
        "exact_accuracy": sum(row["target"] == row["prediction"] for row in rows) / len(rows),
        "cer": errors / chars if chars else 0.0,
        "exact_accuracy_ignore_spaces": sum(
            row["target"].replace(" ", "") == row["prediction"].replace(" ", "") for row in rows
        ) / len(rows),
        "hangul_or_mixed": _basic_metrics(korean_rows),
        "latin_only": _basic_metrics(latin_rows),
    }


def _basic_metrics(rows):
    if not rows:
        return {"samples": 0, "exact_accuracy": None, "cer": None}
    total_chars = sum(len(row["target"]) for row in rows)
    return {
        "samples": len(rows),
        "exact_accuracy": sum(row["target"] == row["prediction"] for row in rows) / len(rows),
        "cer": sum(edit_distance(row["target"], row["prediction"]) for row in rows) / total_chars if total_chars else 0.0,
    }


def write_json_atomic(path, value):
    """Write reports atomically; use /tmp if the chosen output volume is full."""
    path = Path(path)
    temp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
        return path
    except OSError as error:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        if error.errno != errno.ENOSPC:
            raise
        fallback_dir = Path(tempfile.gettempdir()) / "hybridocr_ocr_candidate_benchmark"
        fallback_path = fallback_dir / path.name
        if path.parent == fallback_dir:
            raise
        print(f"결과 저장 공간 부족: {path.parent}; 임시 경로에 저장합니다: {fallback_dir}", flush=True)
        return write_json_atomic(fallback_path, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engines", nargs="+", choices=ENGINES, default=list(DEFAULT_ENGINES),
        help="후보 엔진 (CLOVA는 유료 API 설정이 있을 때 --engines clova로 별도 지정)",
    )
    parser.add_argument("--device", default="gpu:0", help="PaddleOCR device, e.g. gpu:0 or cpu")
    parser.add_argument("--qwen-model", default="auto",
                        choices=("auto", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"),
                        help="Qwen candidate; auto prefers 4B and uses cached 9B when 4B is absent")
    parser.add_argument("--vl-prompt", choices=("spotting", "ocr"), default="spotting",
                        help="VL 박스+텍스트 인식(기본: spotting), 기존 페이지 인식: ocr")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    if not INPUT_IMAGE.is_file():
        raise FileNotFoundError(f"분석 이미지가 없습니다: {INPUT_IMAGE}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(INPUT_IMAGE) as source:
        oriented_image = ImageOps.exif_transpose(source).convert("RGB")
    image_size = oriented_image.size
    normalized_image = args.output_dir / ".IMG_2734_normalized.png"
    oriented_image.save(normalized_image)
    max_image_side = 1024
    inference_image = oriented_image.copy()
    inference_image.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
    inference_size = inference_image.size
    inference_image_path = args.output_dir / ".IMG_2734_inference.png"
    inference_image.save(inference_image_path)
    del oriented_image
    report = {
        "benchmark": "full-image OCR/VLM comparison",
        "ground_truth_available": False,
        "sample_count": 1,
        "input_images": [str(INPUT_IMAGE.relative_to(ROOT))],
        "image_size_after_exif_rotation": list(image_size),
        "inference_image_size": list(inference_size),
        "inference_max_side": max_image_side,
        "engines": {},
    }
    print(f"분석 이미지: {INPUT_IMAGE.relative_to(ROOT)} (전체 원본 1장)", flush=True)
    for engine in args.engines:
        init_started = time.perf_counter()
        clova_missing = engine == "clova" and not (
            os.environ.get("CLOVA_OCR_INVOKE_URL", "").strip()
            and os.environ.get("CLOVA_OCR_SECRET", "").strip()
        )
        if clova_missing:
            runner, cleanup, init_error = None, lambda: None, None
            engine_meta = {"status": "not_configured", "reason": "CLOVA OCR API credentials are not set"}
            init_seconds = time.perf_counter() - init_started
        else:
            try:
                runner, cleanup = (prepare_qwen(args.device, args.qwen_model) if engine == "qwen"
                                   else prepare_paddleocr_vl(args.device, args.vl_prompt)
                                   if engine == "paddleocr_vl_1_6"
                                   else PREPARERS[engine](args.device))
                init_seconds = time.perf_counter() - init_started
                init_error, engine_meta = None, None
            except Exception as error:
                runner, cleanup = None, lambda: None
                init_seconds = time.perf_counter() - init_started
                init_error = f"{type(error).__name__}: {error}"
        rows, engine_meta = [], None
        if clova_missing:
            engine_meta = {"status": "not_configured", "reason": "CLOVA OCR API credentials are not set"}
        print(f"\n=== {engine} ===", flush=True)
        if clova_missing:
            print("API 미설정으로 정상 제외", flush=True)
        if init_error:
            print(f"초기화 실패: {init_error}", flush=True)
        for index in range(1, 2):
            if clova_missing:
                continue
            if init_error:
                rows.append({"image": str(INPUT_IMAGE.relative_to(ROOT)),
                             "error": f"model initialization failed: {init_error}"})
                continue
            started = time.perf_counter()
            try:
                print(f"[{index}/1] 추론 시작: {INPUT_IMAGE.name} (GPU 요청: {args.device})", flush=True)
                prediction, raw, meta = runner(inference_image_path)
                elapsed = time.perf_counter() - started
                engine_meta = meta
                init_seconds = meta.get("model_initialization_seconds", init_seconds)
                annotations = _annotations(engine, raw, inference_size)
                result_path = args.output_dir / f"result_{engine}.jpg"
                save_result_image(normalized_image, result_path, annotations, prediction, inference_size)
                rows.append({
                    "image": str(INPUT_IMAGE.relative_to(ROOT)),
                    "prediction": prediction,
                    "annotations": [{"text": text, "polygon": jsonable(points)}
                                    for text, points in annotations],
                    "result_image": str(result_path),
                    "latency_seconds": round(elapsed, 4),
                    "inference_seconds": meta.get("inference_seconds", round(elapsed, 4)),
                })
                print(f"[{index}/1] 추론 완료 ({elapsed:.2f}s), 박스 {len(annotations)}개", flush=True)
                print(f"모델/장치: {meta}", flush=True)
                print(prediction, flush=True)
                print(f"결과 이미지: {result_path}", flush=True)
            except Exception as error:
                rows.append({"image": str(INPUT_IMAGE.relative_to(ROOT)),
                             "error": f"{type(error).__name__}: {error}"})
                print(f"[{index}/1] ERROR: {error}", flush=True)
        try:
            cleanup()
        finally:
            runner = None
            cleanup = None
            gc.collect()
            if args.device.startswith("gpu"):
                try:
                    import paddle
                    paddle.device.cuda.empty_cache()
                except Exception as error:
                    print(f"GPU 캐시 정리 경고: {error}", flush=True)
        successful = [row for row in rows if "prediction" in row]
        report["engines"][engine] = {
            "status": "not_configured" if clova_missing else (
                "failed" if init_error or not successful else "completed"
            ),
            "metadata": engine_meta or {}, "model_initialization_seconds": round(init_seconds, 3),
            "initialization_error": init_error, "metrics": None,
            "mean_latency_seconds": (
                sum(row["latency_seconds"] for row in successful) / len(successful) if successful else None
            ),
            "predictions": rows,
        }
        engine_path = write_json_atomic(args.output_dir / f"{engine}.json", report["engines"][engine])
        args.output_dir = engine_path.parent
    normalized_image.unlink(missing_ok=True)
    inference_image_path.unlink(missing_ok=True)
    output = write_json_atomic(args.output_dir / "summary.json", report)
    print(f"\nSummary: {output}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_paddleocr_vl_worker":
        worker_parser = argparse.ArgumentParser(add_help=False)
        worker_parser.add_argument("--_paddleocr_vl_worker", action="store_true")
        worker_parser.add_argument("image")
        worker_parser.add_argument("result")
        worker_parser.add_argument("--device", default="gpu:0")
        worker_parser.add_argument("--vl-prompt", choices=("spotting", "ocr"), default="spotting")
        worker_args = worker_parser.parse_args()
        _run_paddleocr_vl_worker(worker_args.image, worker_args.result, worker_args.device, worker_args.vl_prompt)
    else:
        main()
