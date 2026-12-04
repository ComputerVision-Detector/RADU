"""Put the narration clips on the finished video's timeline, mix them and mux the track with the untouched video.

usage: narrate.py [--plan-only]
Reads narration.json and $RADU_DEMO_WORK/tts/<id>.wav. The video stream of ../RADU_시연영상.mp4 is copied as is;
each clip starts when its caption (or card) appears and never overlaps the previous one.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import compose

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("RADU_DEMO_WORK", "/home/data/claude-demo-work"))
TTS = WORK / "tts"
VIDEO_IN = HERE.parent / "RADU_시연영상.mp4"
VIDEO_OUT = HERE.parent / "RADU_시연영상_TTS.mp4"
SCRIPT_MD = HERE.parent / "내레이션_대본.md"
LEAD = 0.35        # after the caption fades in
GAP = 0.25         # minimum silence between two clips
OVERRUN = 1.5      # a clip may run this far into the next scene
MAX_TEMPO = 1.12   # gentle speed-up allowed when a clip is slightly too long


def part_windows(plan: dict):
    """Absolute [start, end] per part name and per (clip, caption index)."""
    parts = compose.build_parts(plan)
    spans, total = compose.timeline(parts)
    win = {}
    for entry, (t0, t1, part) in zip(plan["parts"], spans):
        name = Path(entry.get("card") or entry.get("clip")).stem
        win[name] = (t0, t1)
        caps = getattr(part, "captions", [])
        for k, (c0, _, _) in enumerate(caps):
            end = caps[k + 1][0] if k + 1 < len(caps) else part.duration
            win[(name, k)] = (t0 + c0, t0 + end)
    return win, total


TRIM = WORK / "tts_trim"


def trimmed(clip_id: str) -> Path:
    """Copy of the clip without the leading/trailing silence the TTS adds (keeps short margins)."""
    import array
    src, dst = TTS / f"{clip_id}.wav", TRIM / f"{clip_id}.wav"
    with wave.open(str(src)) as w:
        rate, params = w.getframerate(), w.getparams()
        samples = array.array("h", w.readframes(w.getnframes()))
    loud = [i for i, v in enumerate(samples) if abs(v) > 300]
    a = max(0, loud[0] - int(0.06 * rate)) if loud else 0
    b = min(len(samples), loud[-1] + int(0.12 * rate)) if loud else len(samples)
    TRIM.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as o:
        o.setparams(params)
        o.writeframes(samples[a:b].tobytes())
    return dst


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def schedule(lines, win, total):
    rows, prev_end = [], 0.0
    for i, line in enumerate(lines):
        key = (line["part"], line["caption"]) if "caption" in line else line["part"]
        w0, w1 = win[key]
        dur = wav_seconds(trimmed(line["id"]))
        start = max(w0 + LEAD, prev_end + GAP)
        if i + 1 < len(lines):
            nxt = lines[i + 1]
            n0 = win[(nxt["part"], nxt["caption"]) if "caption" in nxt else nxt["part"]][0]
            limit = min(w1, n0) + OVERRUN
        else:
            limit = total - 0.5
        tempo = 1.0
        if start + dur > limit:
            tempo = min(MAX_TEMPO, dur / max(0.1, limit - start))
        end = start + dur / tempo
        rows.append(dict(id=line["id"], text=line["text"], window=(w0, w1), start=start, seconds=dur,
                         tempo=tempo, end=end, ok=end <= limit + 1e-6, limit=limit))
        prev_end = end
    return rows


def mix(rows, total: float, out: Path):
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    chains = []
    for i, r in enumerate(rows):
        cmd += ["-i", str(TRIM / f"{r['id']}.wav")]
        tempo = f",atempo={r['tempo']:.4f}" if r["tempo"] > 1.0005 else ""
        ms = int(round(r["start"] * 1000))
        chains.append(f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo{tempo},"
                      f"adelay={ms}|{ms}[a{i}]")
    inputs = "".join(f"[a{i}]" for i in range(len(rows)))
    chains.append(f"{inputs}amix=inputs={len(rows)}:normalize=0:dropout_transition=0,"
                  f"apad=whole_dur={total:.3f},atrim=0:{total:.3f},"
                  f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[out]")
    cmd += ["-filter_complex", ";".join(chains), "-map", "[out]", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out)]
    subprocess.run(cmd, check=True)


def mux(track: Path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(VIDEO_IN), "-i", str(track),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", str(VIDEO_OUT)], check=True)


def write_script(rows):
    def ts(x):
        return f"{int(x // 60)}:{x % 60:04.1f}"
    lines = ["# RADU 시연 영상 내레이션 대본", "",
             "`RADU_시연영상_TTS.mp4`에 들어간 음성입니다. 시간은 영상 기준 시작 시각입니다. "
             "영어 용어는 발음을 위해 한글로 적었습니다.", "",
             "| 시작 | 대본 |", "|---|---|"]
    lines += [f"| {ts(r['start'])} | {r['text']} |" for r in rows]
    SCRIPT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    plan = json.loads((HERE / "plan_final.json").read_text(encoding="utf-8"))
    script = json.loads((HERE / "narration.json").read_text(encoding="utf-8"))
    win, total = part_windows(plan)
    rows = schedule(script["lines"], win, total)
    for r in rows:
        flag = "" if r["ok"] else "  <-- too long, shorten the text"
        print(f"{r['id']:12s} window {r['window'][0]:6.1f}-{r['window'][1]:6.1f}  start {r['start']:6.1f}  "
              f"{r['seconds']:5.2f}s x{r['tempo']:.2f}  end {r['end']:6.1f} (limit {r['limit']:6.1f}){flag}")
    if "--plan-only" in sys.argv:
        return
    if not all(r["ok"] for r in rows):
        sys.exit("some clips do not fit; shorten them in narration.json and run tts.py again")
    track = WORK / "narration.wav"
    mix(rows, total, track)
    mux(track)
    write_script(rows)
    print("wrote", VIDEO_OUT, "and", SCRIPT_MD)


if __name__ == "__main__":
    main()
