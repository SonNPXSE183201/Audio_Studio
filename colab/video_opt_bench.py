"""Đo các cách ghép video tập (video chỉ là nền, người dùng nghe audio) trên runtime Colab đang có audio.

Chạy trong ô mới của notebook episode_video_bench (dùng lại /content/as_ep đã đọc audio):
    import requests; exec(requests.get("https://raw.githubusercontent.com/SonNPXSE183201/Audio_Studio/colab/colab/video_opt_bench.py").text)

Lấy ~60 phút audio đầu (có file chèn như tool) rồi thử từng phương án, đo thời gian + dung lượng,
quy ra mỗi giờ video và tập 40 chương. Lưu đoạn 3 phút của mỗi phương án có hình + báo cáo lên Drive.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

DATA = "/content/as_ep"
TOOL = "/content/Audio_Studio"
OUT = "/content/vopt"
SAMPLE_MIN = 60
sys.path.insert(0, TOOL)
import yaml  # noqa: E402
from core.video_maker import VideoMaker, _concat_line, media_duration  # noqa: E402

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
base = yaml.safe_load(open(os.path.join(TOOL, "config.yaml"), encoding="utf-8"))
user = yaml.safe_load(open(os.path.join(DATA, "config.yaml"), encoding="utf-8"))
vcfg = dict(base["video"], resolution=[1280, 720], crf=23)
bg = glob.glob(os.path.join(DATA, "assets", "background", "*.mp4"))[0]
cpu = os.cpu_count()
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                     text=True).stdout.strip()
print(f"GPU {gpu} | {cpu} luồng CPU | nền {bg}")


def ff(args):
    t0 = time.time()
    p = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args, text=True,
                       capture_output=True)
    if p.returncode:
        print(p.stderr[-3000:])
        raise RuntimeError("ffmpeg lỗi")
    return time.time() - t0


# ── audio mẫu ~60 phút (đúng thứ tự + file chèn như tool) ──
wavs = sorted(glob.glob(os.path.join(DATA, "output", "audio", "Chuong_*.wav")))
maker = VideoMaker(vcfg, os.path.join(OUT, "cache"), base.get("master", {}))
inserts = [dict(i, file=os.path.join(DATA, i["file"])) for i in user.get("episode", {}).get("inserts", [])]
picked, total = [], 0.0
for w in wavs:
    picked.append(w)
    total += media_duration(w)
    if total >= SAMPLE_MIN * 60:
        break
parts = maker.episode_audio_parts(picked, inserts)
total = sum(media_duration(p) for p in parts)
alist = os.path.join(OUT, "audio.txt")
open(alist, "w", encoding="utf-8").writelines(_concat_line(p) for p in parts)
print(f"Mẫu: {len(picked)} chương, {total / 60:.1f} phút audio")

# ── đơn vị lặp nền: bản hiện tại (dùng lại cache của tool nếu có) + bản fps thấp ──
units = {}


def unit(tag, **over):
    cfg = dict(vcfg, **over)
    m = VideoMaker(cfg, os.path.join(OUT, f"unit_{tag}"), {})
    t0 = time.time()
    path, dur = m.loop_unit(bg)
    units[tag] = {"path": path, "dur": dur, "build_s": round(time.time() - t0),
                  "mbps": os.path.getsize(path) * 8 / dur / 1e6, "cfg": over}
    print(f"Đơn vị lặp {tag}: dựng {units[tag]['build_s']}s, {units[tag]['mbps']:.2f} Mbps")


cached = glob.glob(os.path.join(DATA, "**", "loop_unit_*.mp4"), recursive=True)
if cached:
    units["30fps_crf23"] = {"path": cached[0], "dur": media_duration(cached[0]), "build_s": 527,
                            "mbps": os.path.getsize(cached[0]) * 8 / media_duration(cached[0]) / 1e6,
                            "cfg": {"fps": 30, "crf": 23}}
    print(f"Dùng lại đơn vị lặp của tool: {cached[0]} ({units['30fps_crf23']['mbps']:.2f} Mbps, dựng ~527s đo trước)")
else:
    unit("30fps_crf23", fps=30, crf=23)
unit("10fps_crf28_fast", fps=10, crf=28, x264_preset="veryfast")
unit("5fps_crf30_fast", fps=5, crf=30, x264_preset="veryfast")


def vlist(tag):
    u = units[tag]
    path = os.path.join(OUT, f"video_{tag}.txt")
    open(path, "w", encoding="utf-8").writelines(_concat_line(u["path"]) for _ in range(int(total / u["dur"]) + 2))
    return path


AAC = {
    "stereo192_twoloop": ["-af", "aresample=48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k"],
    "stereo192_fast": ["-af", "aresample=48000", "-ac", "2", "-c:a", "aac", "-aac_coder", "fast", "-b:a", "192k"],
    "mono128_fast": ["-af", "aresample=48000", "-ac", "1", "-c:a", "aac", "-aac_coder", "fast", "-b:a", "128k"],
    "mono128_twoloop": ["-af", "aresample=48000", "-ac", "1", "-c:a", "aac", "-b:a", "128k"],
}
rows = []


def case(name, video, audio, faststart=True, pre_m4a=None):
    out = os.path.join(OUT, f"{name}.{'mp4' if video else 'm4a'}")
    args = []
    if video:
        args += ["-f", "concat", "-safe", "0", "-i", vlist(video)]
    if pre_m4a:
        args += ["-i", pre_m4a]
    else:
        args += ["-f", "concat", "-safe", "0", "-i", alist]
    if video:
        args += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"]
    else:
        args += ["-vn"]
    args += ["-c:a", "copy"] if pre_m4a else AAC[audio]
    args += ["-t", f"{total:.3f}"] + (["-movflags", "+faststart"] if faststart else []) + [out]
    sec = ff(args)
    size = os.path.getsize(out)
    hours = total / 3600
    row = {"phuong_an": name, "video": video or "-", "audio": audio if not pre_m4a else "copy m4a",
           "faststart": faststart, "giay": round(sec, 1), "phut_moi_gio_video": round(sec / 60 / hours, 2),
           "x_thoi_gian_thuc": round(total / sec, 1), "GB_moi_gio": round(size / 1024 ** 3 / hours, 3),
           "file": out}
    rows.append(row)
    print(f"{name:28s} {sec:7.1f}s  {row['phut_moi_gio_video']:5.2f} phút/giờ video  "
          f"x{row['x_thoi_gian_thuc']:6.1f}  {row['GB_moi_gio']:.3f} GB/giờ", flush=True)
    return out


print("\n── Chỉ audio (tách riêng chi phí nén AAC) ──")
case("A_stereo192_twoloop", None, "stereo192_twoloop", faststart=False)
case("A_stereo192_fast", None, "stereo192_fast", faststart=False)
case("A_mono128_twoloop", None, "mono128_twoloop", faststart=False)
m4a = case("A_mono128_fast", None, "mono128_fast", faststart=False)
print("\n── Video + audio ──")
case("V0_hien_tai", "30fps_crf23", "stereo192_twoloop", faststart=True)
case("V1_bo_faststart", "30fps_crf23", "stereo192_twoloop", faststart=False)
case("V2_30fps_mono_fast", "30fps_crf23", "mono128_fast", faststart=False)
case("V3_10fps_mono_fast", "10fps_crf28_fast", "mono128_fast", faststart=False)
case("V4_5fps_mono_fast", "5fps_crf30_fast", "mono128_fast", faststart=False)
case("V5_10fps_copy_m4a", "10fps_crf28_fast", None, faststart=False, pre_m4a=m4a)

# ── lưu đoạn 3 phút mỗi phương án có hình + báo cáo lên Drive ──
proj = [p for p in glob.glob("/content/drive/MyDrive/**/Bí Thư Trùng Sinh", recursive=True)
        if os.path.isdir(os.path.join(p, "chuong"))][0]
dst = os.path.join(proj, "test_colab", "video_toi_uu")
os.makedirs(dst, exist_ok=True)
for r in rows:
    if r["file"].endswith(".mp4"):
        ff(["-ss", "1200", "-i", r["file"], "-t", "180", "-c", "copy", os.path.join(dst, f"{r['phuong_an']}_3phut.mp4")])
ep_h = 14.5   # tập 40 chương ~14,5 giờ video (đo: 20 chương = 7,26 giờ)
lines = [f"# Tối ưu ghép video — {gpu}, {cpu} luồng CPU", "",
         f"Mẫu {total / 60:.1f} phút audio ({len(picked)} chương 341+). Tập 40 chương ≈ {ep_h} giờ video.", "",
         "## Đơn vị lặp nền (dựng 1 lần mỗi phiên)", "", "| Bản | Dựng | Bitrate |", "|---|---|---|"]
lines += [f"| {k} | {u['build_s']} s | {u['mbps']:.2f} Mbps |" for k, u in units.items()]
lines += ["", "## Ghép", "", "| Phương án | Video | Audio | faststart | phút / giờ video | ×thời gian thực | GB / giờ | "
          "Tập 40 chương: phút / GB |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['phuong_an']} | {r['video']} | {r['audio']} | {'có' if r['faststart'] else 'không'} | "
                 f"{r['phut_moi_gio_video']} | {r['x_thoi_gian_thuc']} | {r['GB_moi_gio']} | "
                 f"{r['phut_moi_gio_video'] * ep_h:.0f} / {r['GB_moi_gio'] * ep_h:.1f} |")
open(os.path.join(dst, "bao_cao.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump({"units": units, "rows": rows, "sample_s": total, "gpu": gpu, "cpu": cpu},
          open(os.path.join(dst, "bao_cao.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n" + "\n".join(lines))
print(f"\nĐã lưu vào {dst}")
