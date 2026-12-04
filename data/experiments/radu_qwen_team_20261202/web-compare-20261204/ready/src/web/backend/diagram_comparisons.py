"""Run both diagram adapters on one oriented image and reopen their results by ID."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import unquote
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from src.cv.structure_qwen_compare import compare_diagram_adapters

router = APIRouter(prefix="/api/diagram-comparisons")
STORE = Path(__file__).resolve().parents[3] / "data/processed/diagram_comparisons"
MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 40_000_000
RASTER_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF", "AVIF", "HEIF")
COMPARE_LOCK = Lock()


def _save_image(payload: bytearray, target: Path) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(payload)) as source:
            if source.format not in RASTER_FORMATS:
                raise HTTPException(415, "PNG, JPEG 등 래스터 이미지를 선택해 주세요.")
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(413, "이미지 크기는 4,000만 픽셀 이하여야 합니다.")
            oriented = ImageOps.exif_transpose(source)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = oriented.convert("RGB")
            rgb.save(target, format="PNG")
            return rgb.size
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "이미지를 읽을 수 없습니다. PNG 또는 JPEG 이미지로 다시 시도해 주세요.") from exc


def _compare(payload: bytearray, filename: str) -> dict:
    STORE.mkdir(parents=True, exist_ok=True)
    comparison_id = uuid4().hex
    with TemporaryDirectory(prefix=".pending-", dir=STORE) as staging:
        # Publish the image and both outcomes together. Worker logs are temporary.
        result_dir = Path(staging) / "result"
        result_dir.mkdir()
        image_path = result_dir / "image.png"
        width, height = _save_image(payload, image_path)
        with COMPARE_LOCK:
            data = compare_diagram_adapters(image_path, Path(staging))
        if (data["width"], data["height"]) != (width, height):
            raise RuntimeError("추론 결과의 좌표와 원본 이미지의 크기가 일치하지 않습니다.")
        data.update(id=comparison_id, filename=filename,
                    image_url=f"/api/diagram-comparisons/{comparison_id}/image")
        (result_dir / "result.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        result_dir.rename(STORE / comparison_id)
        return data


@router.post("")
async def create_comparison(request: Request) -> dict:
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "64MB 이하의 이미지를 선택해 주세요.")
        payload.extend(chunk)
    if not payload:
        raise HTTPException(400, "비교할 이미지가 비어 있습니다.")
    filename = Path(unquote(request.headers.get("x-file-name", ""))).name or "문서 이미지"
    try:
        return await asyncio.to_thread(_compare, payload, filename)
    except TimeoutError as exc:
        raise HTTPException(504, "도식 비교의 추론 시간이 초과됐습니다.") from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/{comparison_id}")
def get_comparison(comparison_id: UUID) -> FileResponse:
    path = STORE / comparison_id.hex / "result.json"
    if not path.is_file():
        raise HTTPException(404, "저장된 도식 비교 결과를 찾을 수 없습니다.")
    return FileResponse(path, media_type="application/json")


@router.get("/{comparison_id}/image")
def get_comparison_image(comparison_id: UUID) -> FileResponse:
    path = STORE / comparison_id.hex / "image.png"
    if not path.is_file():
        raise HTTPException(404, "비교에 사용한 원본 이미지를 찾을 수 없습니다.")
    return FileResponse(path, media_type="image/png")
