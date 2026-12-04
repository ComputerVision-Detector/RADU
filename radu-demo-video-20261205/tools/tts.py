"""Generate the narration clips with OpenAI TTS and check each one by transcribing it back.

usage: tts.py [--model MODEL] [--voice VOICE] [--only ID,ID] [--force]
Key: env OPENAI_API_KEY, else the file ~/.config/radu-demo/openai_key (OPENAI_API_KEY_FILE).
Clips: $RADU_DEMO_WORK/tts/<id>.wav (24 kHz mono 16-bit) with <id>.json (text, model, voice, transcript).
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import wave
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("RADU_DEMO_WORK", "/home/data/claude-demo-work"))
OUT = WORK / "tts"
VOICES = ("marin", "coral", "nova")   # first one the account accepts wins
RATE = 24000                          # OpenAI "pcm": 24 kHz, 16-bit little-endian, mono
ATTEMPTS = 4                          # regenerate until the transcript matches the script
GOOD = 0.93


def api_key() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"].strip()
    path = Path(os.environ.get("OPENAI_API_KEY_FILE", "~/.config/radu-demo/openai_key")).expanduser()
    if not path.is_file():
        sys.exit(f"OpenAI API key not found: set OPENAI_API_KEY or write it to {path}")
    return path.read_text(encoding="utf-8").strip()


def pick_model(client: OpenAI, wanted: str | None) -> str:
    ids = sorted(m.id for m in client.models.list())
    tts = [i for i in ids if "tts" in i]
    print("TTS models on this account:", ", ".join(tts) or "(none)")
    if wanted:
        return wanted

    def score(name: str):
        version = re.match(r"gpt-(\d+(?:\.\d+)?)", name)
        dated = bool(re.search(r"\d{4}-\d{2}-\d{2}$", name))
        return (name.startswith("gpt-"), float(version.group(1)) if version else 0.0, "mini" not in name,
                not dated, name)

    instructable = [i for i in tts if i.startswith("gpt-")]
    return max(instructable, key=score) if instructable else ("tts-1-hd" if "tts-1-hd" in tts else tts[-1])


def synth(client: OpenAI, model: str, voice: str, text: str, instructions: str) -> bytes:
    kwargs = dict(model=model, voice=voice, input=text, response_format="pcm")
    if model.startswith("gpt-"):
        kwargs["instructions"] = instructions
    return client.audio.speech.create(**kwargs).content


def voiced_seconds(pcm: bytes) -> float:
    """Length without the leading/trailing silence (same rule as narrate.py's trimming)."""
    import array
    samples = array.array("h", pcm)
    loud = [i for i, v in enumerate(samples) if abs(v) > 300]
    if not loud:
        return 0.0
    return (min(len(samples), loud[-1] + int(0.12 * RATE)) - max(0, loud[0] - int(0.06 * RATE))) / RATE


def write_wav(path: Path, pcm: bytes):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def transcribe(client: OpenAI, path: Path) -> str:
    last = None
    for model in ("gpt-4o-transcribe", "whisper-1"):
        try:
            with path.open("rb") as audio:
                return client.audio.transcriptions.create(model=model, file=audio, language="ko").text
        except Exception as error:  # older accounts may lack the newer model
            last = error
    raise last


ALIASES = {"paddleocrvl": "패들오씨알브이엘", "qwen3vl": "큐웬쓰리브이엘", "lora": "로라", "ocr": "오씨알",
           "json": "제이슨", "svg": "에스브이지", "png": "피엔지", "pdf": "피디에프", "gpu": "지피유", "id": "아이디",
           "24": "이십사"}


def similarity(a: str, b: str) -> float:
    def norm(s):
        s = re.sub(r"[\s.,!?·'\"‘’“”~\-]", "", s.lower())
        for latin, hangul in ALIASES.items():
            s = s.replace(latin, hangul)
        return s
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--voice")
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    script = json.loads((HERE / "narration.json").read_text(encoding="utf-8"))
    instructions = script["voice_instructions"]
    only = set(args.only.split(",")) if args.only else None
    client = OpenAI(api_key=api_key())
    model = pick_model(client, args.model)
    voices = [args.voice] if args.voice else list(VOICES)
    print("model:", model)
    OUT.mkdir(parents=True, exist_ok=True)
    voice = None
    for line in script["lines"]:
        if only and line["id"] not in only:
            continue
        wav, meta_path = OUT / f"{line['id']}.wav", OUT / f"{line['id']}.json"
        meta = {"text": line["text"], "model": model, "instructions": instructions}
        if not args.force and wav.is_file() and meta_path.is_file():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if all(old.get(k) == v for k, v in meta.items()) and (voice is None or old.get("voice") == voice):
                voice = voice or old.get("voice")
                print(f"{line['id']}: cached ({old['seconds']:.2f}s)")
                continue
        best = None
        must = line.get("must_hear", [])
        for attempt in range(1, (8 if must or "max_seconds" in line else ATTEMPTS) + 1):
            pcm = None
            for candidate in ([voice] if voice else voices):
                try:
                    pcm = synth(client, model, candidate, line["text"], instructions)
                    voice = candidate
                    break
                except Exception as error:
                    print(f"  voice {candidate} failed: {error}")
            if pcm is None:
                sys.exit("no voice worked")
            write_wav(wav, pcm)
            heard = transcribe(client, wav)
            score = similarity(line["text"], heard)
            heard_all = all(word in heard for word in must)
            fits = voiced_seconds(pcm) <= line.get("max_seconds", 1e9)
            rank = (heard_all, fits, score)
            if best is None or rank > best[0]:
                best = (rank, pcm, heard, attempt)
            if score >= GOOD and heard_all and fits:
                break
            print(f"  {line['id']} attempt {attempt}: sim {score:.2f} heard: {heard}")
        (_, _, score), pcm, heard, attempt = best
        write_wav(wav, pcm)
        seconds = len(pcm) / 2 / RATE
        meta.update(voice=voice, seconds=round(seconds, 3), transcript=heard, similarity=round(score, 3),
                    attempt=attempt)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{line['id']}: {seconds:5.2f}s  sim {meta['similarity']:.2f}  heard: {heard}")
    print("voice:", voice)


if __name__ == "__main__":
    main()
