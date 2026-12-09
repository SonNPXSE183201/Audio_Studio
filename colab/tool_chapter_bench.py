"""Đo tool Audio_Studio đọc 1 chương trên GPU Colab: CÓ nghe lại (PhoWhisper) và KHÔNG nghe lại.

Chạy trong phiên của voice_gallery_test.ipynb (dùng lại run, PROJECT_DIR, CHAPTER, VN_PY = venv VieNeu
torch 2.8 + transformers 4.57.6 như pod):
    import requests; exec(requests.get(URL_RAW_CUA_FILE_NAY).text)

Giọng: giọng có sẵn BENCH_VOICE của model VieNeu gốc (tts.voice, không clone).
Kết quả: <bộ>/test_colab/tool_<GPU>/<giọng>_{co,khong}_nghe_lai_Chuong_XXXX.mp3 + timeline + bao_cao.md
"""
import json
import os
import re
import shutil
import subprocess
import time

import yaml

BENCH_VOICE = globals().get("BENCH_VOICE", "Ngọc Huyền")
BENCH_CHAPTER = int(globals().get("BENCH_CHAPTER", CHAPTER))  # noqa: F821
TOOL = "/content/Audio_Studio"
GPU = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
gpu_tag = re.sub(r"\W+", "", GPU.replace("Tesla", "")) or "GPU"
voice_tag = re.sub(r"[^\w]+", "_", BENCH_VOICE).strip("_")
OUT = os.path.join(PROJECT_DIR, "test_colab", f"tool_{gpu_tag}")  # noqa: F821
os.makedirs(OUT, exist_ok=True)

if os.path.isdir(os.path.join(TOOL, ".git")):
    run(["git", "-C", TOOL, "fetch", "-q", "origin", "voicestudio"])  # noqa: F821
    run(["git", "-C", TOOL, "checkout", "-q", "-B", "voicestudio", "origin/voicestudio"])  # noqa: F821
else:
    run(["git", "clone", "-q", "-b", "voicestudio", "https://github.com/SonNPXSE183201/Audio_Studio", TOOL])  # noqa: F821
print("Tool:", run(["git", "-C", TOOL, "log", "-1", "--format=%h %s"]).strip())  # noqa: F821
run(["uv", "pip", "install", "-q", "--python", VN_PY, "pyyaml", "scipy", "numpy", "soundfile"])  # noqa: F821

src_txt = os.path.join(PROJECT_DIR, "chuong", f"Chuong_{BENCH_CHAPTER:04d}.txt")  # noqa: F821
report = {"gpu": GPU, "voice": BENCH_VOICE, "chapter": BENCH_CHAPTER, "runs": {}}
for tag, asr in (("khong_nghe_lai", False), ("co_nghe_lai", True)):
    data = f"/content/as_{tag}"
    shutil.rmtree(data, ignore_errors=True)
    os.makedirs(os.path.join(data, "input"))
    shutil.copy(src_txt, os.path.join(data, "input", os.path.basename(src_txt)))
    for extra in ("glossary.json", "names.txt"):
        p = os.path.join(PROJECT_DIR, "chuong", extra)  # noqa: F821
        if os.path.exists(p):
            shutil.copy(p, os.path.join(data, "input", extra))
    cfg = {"tts": {"engine": "vieneu", "backbone_repo": None, "model_remote": None, "voice": BENCH_VOICE},
           "asr": {"enabled": asr}, "sync": {"enabled": False}, "upload": {"enabled": False}}
    with open(os.path.join(data, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    print(f"\n===== {BENCH_VOICE} · chương {BENCH_CHAPTER} · {'CÓ' if asr else 'KHÔNG'} nghe lại · {GPU} =====")
    env = dict(os.environ, AUDIO_STUDIO_DATA=data, PYTHONUNBUFFERED="1")
    t0 = time.time()
    proc = subprocess.Popen([VN_PY, os.path.join(TOOL, "studio.py"), "audio", "--range",  # noqa: F821
                             f"{BENCH_CHAPTER}-{BENCH_CHAPTER}", "--force"],
                            cwd=TOOL, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        line = line.rstrip()
        if "it/s]" in line or "s/it]" in line or "Warning" in line:
            continue
        print(line)
    proc.wait()
    wall = time.time() - t0

    wav = os.path.join(data, "output", "audio", f"Chuong_{BENCH_CHAPTER:04d}.wav")
    tl_path = os.path.join(data, "work", f"ch{BENCH_CHAPTER:04d}", "timeline.json")
    if proc.returncode != 0 or not os.path.exists(wav):
        print(f"!!! {tag}: lỗi (mã thoát {proc.returncode})")
        report["runs"][tag] = {"error": proc.returncode}
        continue
    name = f"{voice_tag}_{tag}_Chuong_{BENCH_CHAPTER:04d}"
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k", os.path.join(OUT, name + ".mp3")])  # noqa: F821
    tl = json.load(open(tl_path, encoding="utf-8")) if os.path.exists(tl_path) else {}
    if tl:
        shutil.copy(tl_path, os.path.join(OUT, name + "_timeline.json"))
    dur = tl.get("total_duration_sec") or audio_seconds(wav)  # noqa: F821
    report["runs"][tag] = {"wall_s": round(wall, 1), "audio_s": round(dur, 1),
                           "speed_x": round(dur / wall, 2), "chunks": tl.get("chunks"),
                           "stats": tl.get("stats", {}), "cer_mean": tl.get("cer_mean"),
                           "flagged": len(tl.get("warnings", [])), "mp3": name + ".mp3"}
    print(f"-> {tag}: {dur/60:.1f} phút audio trong {wall/60:.1f} phút (x{dur/wall:.2f})")

fmt = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"  # noqa: E731
rows = ["| Chế độ | Audio | Thời gian | Nhanh × thực | Chunk | Đọc lại | CER TB | Còn nghi lỗi | File |",
        "|---|---|---|---|---|---|---|---|---|"]
for tag, r in report["runs"].items():
    if "error" in r:
        rows.append(f"| {tag} | LỖI | | | | | | | |")
        continue
    cer = f"{r['cer_mean']:.2%}" if r.get("cer_mean") is not None else "—"
    rows.append(f"| {tag.replace('_', ' ')} | {fmt(r['audio_s'])} | {fmt(r['wall_s'])} | x{r['speed_x']} | "
                f"{r['chunks']} | {r['stats'].get('regenerated', 0)} | {cer} | {r['flagged']} | {r['mp3']} |")
md_text = (f"Tool Audio_Studio · VieNeu gốc giọng '{BENCH_VOICE}' · chương {BENCH_CHAPTER} · {GPU}\n"
           "(thời gian gồm cả nạp model, chuẩn hóa chữ, hậu kỳ -14 LUFS)\n\n" + "\n".join(rows))
stamp = time.strftime("%Y%m%d_%H%M")
open(os.path.join(OUT, f"bao_cao_{stamp}.md"), "w", encoding="utf-8").write(md_text + "\n")
json.dump(report, open(os.path.join(OUT, f"bao_cao_{stamp}.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(md_text)
print("\nĐã lưu vào", OUT)
