"""Audio Studio trên Colab: làm video NHIỀU bộ truyện luân phiên, bật là chạy, tắt bật lại là làm tiếp.

Dùng qua notebook colab/AudioStudio_Colab.ipynb:
  * settings_ui()  : cài đặt từng bộ (lưu ở "Dự án truyện/_ke_hoach.json" trên Drive).
  * progress_html(): tiến độ từng bộ + CU đã dùng trong tháng.
  * run(...)       : làm tập kế tiếp của các bộ đang bật (xen kẽ A1 B1 C1 A2...), hẹn giờ dừng,
                     dừng gọn rồi tự tắt runtime.

Tiến độ suy ra từ Drive (video đã có trong thư mục lưu + audio chương đã cache), không phụ thuộc
phiên Colab: mất phiên giữa chừng thì lần sau làm tiếp đúng chỗ.

Chạy như script trong venv VieNeu (`python colab_studio.py --make-episode job.json`) để ghép video
bằng core.video_maker của tool.
"""
import datetime as dt
import glob
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

DRIVE = "/content/drive/MyDrive"
TOOL = "/content/Audio_Studio"
BRANCH = "colab"
VN_VENV = "/content/vn_venv"
VN_PY = f"{VN_VENV}/bin/python"
WORK = "/content/as_work"
MODELS = "/content/models"
PLAN_FILE = "_ke_hoach.json"
LOG_FILE = "_nhat_ky_chay.json"
LOCK_FILE = "_dang_chay.json"
STOP_FILE = "DUNG"
CACHE_DIR = "_cache_audio"
# CU/giờ theo bảng Resources của Colab (đo 12/2026); GPU khác: sửa "cu_rates" trong _ke_hoach.json.
CU_RATES = {"T4": 1.2, "L4": 2.73}
# Giây/chương ước lượng ban đầu (giọng có sẵn, không nghe lại); tool tự học lại sau mỗi lượt.
SEC_PER_CHAPTER = {"T4": 160.0, "L4": 100.0}
RESOLUTIONS = {"720p": [1280, 720], "1080p": [1920, 1080], "Giữ nguyên": None}
EP_RE = re.compile(r"Chuong_(\d+)-(\d+)_Tap(\d+)\.mp4(\.done)?$")   # .done: pod đã upload rồi xóa mp4
CH_RE = re.compile(r"Chuong_(\d+)\.txt$")
DONE_RE = re.compile(r"\]\[Studio\] Chương (\d+): .+ audio trong")
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".flac", ".ogg")
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm")


# ───────────────────────────────────────────────────────────── tiện ích
def now() -> dt.datetime:
    from zoneinfo import ZoneInfo

    return dt.datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))


def say(msg: str) -> None:
    print(f"[{now():%H:%M:%S}] {msg}", flush=True)


def sh(cmd, cwd: Optional[str] = None) -> str:
    p = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(p.stdout[-6000:])
        raise RuntimeError(f"Lệnh lỗi: {cmd}")
    return p.stdout


def read_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path: str, data) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def nfc(name: str) -> str:
    """Tên thư mục trên Drive có thể là Unicode tổ hợp (NFD) còn tên gõ tay là dựng sẵn (NFC): so bằng NFC."""
    return unicodedata.normalize("NFC", name)


def safe(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", name).strip("_")


def fmt_h(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip().splitlines()[0]
    except (OSError, IndexError):
        return "CPU"


def gpu_key(name: str) -> str:
    for key in ("T4", "L4", "A100", "H100", "V100"):
        if key in name:
            return key
    return name or "CPU"


# ───────────────────────────────────────────────────────────── Drive + bộ truyện
def projects_root() -> str:
    for pat in ("Dự án truyện", "*/Dự án truyện"):
        hits = [p for p in glob.glob(os.path.join(DRIVE, pat)) if os.path.isdir(p)]
        if hits:
            return hits[0]
    raise SystemExit("Không thấy thư mục 'Dự án truyện' trên Drive (MyDrive/Dự án truyện).")


def list_series(root: str) -> List[str]:
    return sorted(n for n in os.listdir(root)
                  if not n.startswith(("_", ".")) and os.path.isdir(os.path.join(root, n, "chuong")))


def chapter_numbers(series_dir: str) -> List[int]:
    out = []
    for name in os.listdir(os.path.join(series_dir, "chuong")):
        m = CH_RE.match(name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def files_in(folder: str, exts: Tuple[str, ...]) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(exts) and not f.startswith("."))


def done_episodes(out_dir: str) -> List[Tuple[int, int, int]]:
    eps = []
    for name in (os.listdir(out_dir) if os.path.isdir(out_dir) else []):
        m = EP_RE.match(name)
        if m:
            eps.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return sorted(eps)


def list_models(root: str) -> List[str]:
    base = os.path.join(root, "Train", "models")
    return sorted(n for n in (os.listdir(base) if os.path.isdir(base) else [])
                  if os.path.isfile(os.path.join(base, n, "merged", "config.json")))


def voices_for(root: str, model: str) -> List[str]:
    """Giọng có sẵn: VieNeu gốc (file trong gói vieneu) + giọng đóng gói kèm model fine-tune."""
    names: List[str] = []
    paths = glob.glob(f"{VN_VENV}/lib/python3*/site-packages/vieneu/assets/voices_v3_turbo.json")
    if model != "goc":
        paths.append(os.path.join(root, "Train", "models", model, "merged", "voices_v3_turbo.json"))
    for path in paths:
        presets = (read_json(path, {}) or {}).get("presets", {})
        names += [n for n in presets if n not in names]
    return names or ["Ngọc Huyền"]


def tool_defaults() -> Dict[str, Any]:
    import yaml

    with open(os.path.join(TOOL, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ───────────────────────────────────────────────────────────── kế hoạch
def default_series(root: str, name: str) -> Dict[str, Any]:
    sd = os.path.join(root, name)
    kenh = files_in(os.path.join(sd, "Kenh"), AUDIO_EXT)
    inserts = []
    for item in tool_defaults().get("episode", {}).get("inserts", []):
        base = os.path.basename(str(item.get("file", "")))
        if base in kenh:
            inserts.append({"file": base, "after": item.get("after", 0)})
    voices = voices_for(root, "goc")
    return {"name": name, "enabled": False, "chapters_per_episode": 40, "episodes_per_run": 1,
            "until_episode": 0, "priority": 2, "model": "goc",
            "voice": "Ngọc Huyền" if "Ngọc Huyền" in voices else (voices[0] if voices else ""),
            "background": (files_in(os.path.join(sd, "background"), VIDEO_EXT) or [""])[0],
            "inserts": inserts, "asr": False, "resolution": "720p", "crf": 23, "fps": 30,
            "output_dir": "video", "finish_partial": False}


def load_plan(root: str) -> Dict[str, Any]:
    plan = read_json(os.path.join(root, PLAN_FILE), {}) or {}
    plan.setdefault("version", 1)
    plan.setdefault("cu_month", 0)
    plan.setdefault("cu_rates", dict(CU_RATES))
    plan.setdefault("sec_per_chapter", dict(SEC_PER_CHAPTER))
    plan["series"] = {nfc(k): v for k, v in (plan.get("series") or {}).items()}
    return plan


def save_plan(root: str, plan: Dict[str, Any]) -> None:
    write_json(os.path.join(root, PLAN_FILE), plan)


def series_cfg(root: str, plan: Dict[str, Any], name: str) -> Dict[str, Any]:
    s = default_series(root, name)
    s.update(plan["series"].get(nfc(name), {}))
    s["name"] = name            # tên thật của thư mục (dùng để ghép đường dẫn)
    return s


def next_episodes(root: str, s: Dict[str, Any], count: int) -> Tuple[List[Dict[str, Any]], str]:
    """Các tập kế tiếp cần làm (tối đa count) + trạng thái khi không còn tập nào."""
    sd = os.path.join(root, s["name"])
    chapters = chapter_numbers(sd)
    if not chapters:
        return [], "chưa có chương"
    have = set(chapters)
    per = max(1, int(s["chapters_per_episode"]))
    eps = done_episodes(os.path.join(sd, s["output_dir"]))
    start = max(e[1] for e in eps) + 1 if eps else chapters[0]
    tap = max(e[2] for e in eps) + 1 if eps else (start - 1) // per + 1
    out: List[Dict[str, Any]] = []
    status = ""
    while len(out) < count:
        until = int(s.get("until_episode") or 0)
        if until and tap > until:
            status = f"đã đủ {until} tập"
            break
        numbers = [n for n in range(start, start + per) if n in have]
        if len(numbers) < per:
            last = numbers and numbers[-1] == chapters[-1]
            if not numbers:
                status = "hết chương"
                break
            if not (s.get("finish_partial") and last):
                status = f"chờ thêm chương (có {len(numbers)}/{per} chương cho tập {tap})"
                break
        out.append({"series": s["name"], "tap": tap, "chapters": numbers})
        start, tap = start + per, tap + 1
    return out, status


def month_usage(root: str) -> float:
    key = f"{now():%Y-%m}"
    return sum(r.get("cu", 0) for r in read_json(os.path.join(root, LOG_FILE), []) or []
               if str(r.get("start", "")).startswith(key))


# ───────────────────────────────────────────────────────────── cài đặt môi trường
def setup() -> None:
    """Tool (nhánh colab) + venv VieNeu (torch 2.8 CUDA 12.8 + transformers 4.57.6 như pod)."""
    t0 = time.time()
    if os.path.isdir(os.path.join(TOOL, ".git")):
        sh(["git", "-C", TOOL, "fetch", "-q", "origin", BRANCH])
        sh(["git", "-C", TOOL, "checkout", "-q", "-B", BRANCH, f"origin/{BRANCH}"])
    else:
        sh(["git", "clone", "-q", "-b", BRANCH, "https://github.com/SonNPXSE183201/Audio_Studio", TOOL])
    if not shutil.which("ffmpeg"):
        sh("apt-get -qq update && apt-get -qq install -y ffmpeg")
    if not shutil.which("uv"):
        sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    if not os.path.exists(VN_PY):
        say("Cài VieNeu (lần đầu mỗi phiên, ~3-4 phút)...")
        sh(["uv", "venv", "-q", VN_VENV, "--python", "3.12"])
        sh(["uv", "pip", "install", "-q", "--python", VN_PY, "torch==2.8.0", "torchaudio==2.8.0",
            "--index-url", "https://download.pytorch.org/whl/cu128"])
        sh(["uv", "pip", "install", "-q", "--python", VN_PY, "vieneu==3.8.5", "transformers==4.57.6",
            "safetensors", "accelerate", "sentencepiece", "huggingface_hub", "soundfile", "pyyaml", "scipy",
            "numpy"])
    say(f"Sẵn sàng: tool {sh(['git', '-C', TOOL, 'log', '-1', '--format=%h']).strip()}, "
        f"GPU {gpu_name()}, {os.cpu_count()} luồng CPU ({time.time() - t0:.0f}s)")


# ───────────────────────────────────────────────────────────── giao diện cài đặt
def settings_ui() -> None:
    import ipywidgets as W
    from IPython.display import HTML, display

    root = projects_root()
    plan = load_plan(root)
    models = list_models(root)
    model_opts = [("VieNeu gốc (giọng có sẵn)", "goc")] + [(f"Fine-tune: {m}", m) for m in models]
    forms: Dict[str, Dict[str, Any]] = {}
    boxes = []
    names = list_series(root)
    lay = W.Layout(width="420px")
    st = {"description_width": "170px"}
    for name in names:
        s = series_cfg(root, plan, name)
        sd = os.path.join(root, name)
        f: Dict[str, Any] = {}
        f["enabled"] = W.Checkbox(value=bool(s["enabled"]), description="Bật bộ này", style=st)
        f["chapters_per_episode"] = W.BoundedIntText(value=s["chapters_per_episode"], min=1, max=300,
                                                     description="Số chương mỗi tập", style=st, layout=lay)
        f["episodes_per_run"] = W.BoundedIntText(value=s["episodes_per_run"], min=0, max=50,
                                                 description="Số tập mỗi lượt chạy", style=st, layout=lay)
        f["until_episode"] = W.BoundedIntText(value=s["until_episode"], min=0, max=99999,
                                              description="Làm đến tập (0 = hết)", style=st, layout=lay)
        f["priority"] = W.Dropdown(options=[("Cao", 1), ("Thường", 2), ("Thấp", 3)], value=s["priority"],
                                   description="Ưu tiên", style=st, layout=lay)
        model_val = s["model"] if s["model"] in [v for _, v in model_opts] else "goc"
        f["model"] = W.Dropdown(options=model_opts, value=model_val, description="Model giọng", style=st,
                                layout=lay)
        voices = voices_for(root, model_val)
        f["voice"] = W.Dropdown(options=voices, value=s["voice"] if s["voice"] in voices else
                                (voices[0] if voices else None), description="Giọng đọc", style=st, layout=lay)

        def _model_changed(change, v=f["voice"]):
            opts = voices_for(root, change["new"])
            v.options = opts
            v.value = opts[0] if opts else None

        f["model"].observe(_model_changed, names="value")
        bgs = files_in(os.path.join(sd, "background"), VIDEO_EXT)
        f["background"] = W.Dropdown(options=bgs, value=s["background"] if s["background"] in bgs else
                                     (bgs[0] if bgs else None), description="Video nền", style=st, layout=lay)
        ins_rows, f["inserts"] = [], []
        chosen = {i["file"]: i.get("after", 0) for i in s["inserts"]}
        for fname in files_in(os.path.join(sd, "Kenh"), AUDIO_EXT):
            cb = W.Checkbox(value=fname in chosen, description=fname, indent=False,
                            layout=W.Layout(width="260px"))
            pos = W.Text(value=str(chosen.get(fname, "end")), placeholder="0 / 16 / end",
                         description="trước chương thứ", style={"description_width": "110px"},
                         layout=W.Layout(width="200px"))
            f["inserts"].append((fname, cb, pos))
            ins_rows.append(W.HBox([cb, pos]))
        f["asr"] = W.Checkbox(value=bool(s["asr"]), description="Nghe lại bằng PhoWhisper (chậm ~7 lần)",
                              style=st)
        f["resolution"] = W.Dropdown(options=list(RESOLUTIONS), value=s["resolution"]
                                     if s["resolution"] in RESOLUTIONS else "720p",
                                     description="Độ phân giải", style=st, layout=lay)
        f["crf"] = W.BoundedIntText(value=s["crf"], min=14, max=40, description="Chất lượng nền (crf)",
                                    style=st, layout=lay)
        f["fps"] = W.Dropdown(options=[5, 10, 15, 30], value=int(s.get("fps", 30)), description="Khung hình/giây nền",
                              style=st, layout=lay)
        f["output_dir"] = W.Text(value=s["output_dir"], description="Lưu video vào (thư mục con)",
                                 style=st, layout=lay)
        f["finish_partial"] = W.Checkbox(value=bool(s["finish_partial"]),
                                         description="Gom tập lẻ cuối (khi truyện đã hết)", style=st)
        forms[name] = f
        n_ch = chapter_numbers(sd)
        info = W.HTML(f"<i>{len(n_ch)} chương ({n_ch[0] if n_ch else '-'}–{n_ch[-1] if n_ch else '-'}), "
                      f"{len(done_episodes(os.path.join(sd, s['output_dir'])))} tập đã có trong "
                      f"'{s['output_dir']}'</i>")
        boxes.append(W.VBox([info, f["enabled"], f["chapters_per_episode"], f["episodes_per_run"],
                             f["until_episode"], f["priority"], f["model"], f["voice"], f["background"],
                             W.HTML("<b>Script chèn</b> (0 = đầu tập, 16 = trước chương thứ 17, end = cuối tập)"),
                             *ins_rows, f["asr"], f["resolution"], f["crf"], f["fps"], f["output_dir"],
                             f["finish_partial"]]))
    acc = W.Accordion(children=boxes)
    for i, name in enumerate(names):
        acc.set_title(i, ("✅ " if plan["series"].get(nfc(name), {}).get("enabled") else "⬜ ") + name)
    budget = W.BoundedIntText(value=int(plan.get("cu_month", 0)), min=0, max=100000,
                              description="CU tối đa mỗi tháng (0 = không giới hạn)",
                              style={"description_width": "280px"}, layout=W.Layout(width="420px"))
    save = W.Button(description="Lưu cài đặt", button_style="success", icon="save")
    status = W.HTML()
    prog = W.HTML(progress_html(root, plan))

    def on_save(_):
        plan2 = load_plan(root)
        plan2["cu_month"] = int(budget.value)
        for name, f in forms.items():
            plan2["series"][nfc(name)] = {
                "name": name, "enabled": f["enabled"].value,
                "chapters_per_episode": int(f["chapters_per_episode"].value),
                "episodes_per_run": int(f["episodes_per_run"].value),
                "until_episode": int(f["until_episode"].value), "priority": int(f["priority"].value),
                "model": f["model"].value, "voice": f["voice"].value or "",
                "background": f["background"].value or "",
                "inserts": [{"file": fn, "after": (p.value.strip().lower() if p.value.strip().lower() == "end"
                                                   else int(p.value or 0))}
                            for fn, cb, p in f["inserts"] if cb.value],
                "asr": f["asr"].value, "resolution": f["resolution"].value, "crf": int(f["crf"].value), "fps": int(f["fps"].value),
                "output_dir": f["output_dir"].value.strip() or "video",
                "finish_partial": f["finish_partial"].value}
        save_plan(root, plan2)
        for i, name in enumerate(names):
            acc.set_title(i, ("✅ " if forms[name]["enabled"].value else "⬜ ") + name)
        prog.value = progress_html(root, plan2)
        status.value = f"<b style='color:green'>Đã lưu lúc {now():%H:%M:%S} vào {PLAN_FILE}</b>"

    save.on_click(on_save)
    display(HTML("<h3>Cài đặt các bộ truyện</h3>"), budget, acc, W.HBox([save, status]), prog)


def progress_html(root: str, plan: Optional[Dict[str, Any]] = None) -> str:
    plan = plan or load_plan(root)
    key = gpu_key(gpu_name())
    rate = float(plan["cu_rates"].get(key, CU_RATES.get(key, 1.2)))
    spc = float(plan["sec_per_chapter"].get(key, SEC_PER_CHAPTER.get(key, 160.0)))
    rows = []
    tot_h = 0.0
    for name in list_series(root):
        s = series_cfg(root, plan, name)
        sd = os.path.join(root, name)
        eps = done_episodes(os.path.join(sd, s["output_dir"]))
        nxt, status = next_episodes(root, s, max(1, int(s["episodes_per_run"])))
        run_eps = nxt[: int(s["episodes_per_run"])] if s["enabled"] else []
        hours = sum(len(e["chapters"]) for e in run_eps) * spc * (7.5 if s["asr"] else 1) / 3600
        tot_h += hours
        cached = len(glob.glob(os.path.join(sd, CACHE_DIR, "*", "*.flac")))
        nxt_txt = (f"Tập {nxt[0]['tap']}: chương {nxt[0]['chapters'][0]}–{nxt[0]['chapters'][-1]}"
                   if nxt else status)
        rows.append(f"<tr><td>{'✅' if s['enabled'] else '⬜'} {name}</td><td>{len(eps)}"
                    f"{(' (đến Tap' + str(eps[-1][2]) + ')') if eps else ''}</td><td>{nxt_txt}</td>"
                    f"<td>{s['episodes_per_run'] if s['enabled'] else 0}</td><td>{cached}</td>"
                    f"<td>{hours:.1f} giờ / {hours * rate:.1f} CU</td></tr>")
    used = month_usage(root)
    budget = plan.get("cu_month", 0)
    return ("<h3>Tiến độ</h3><table border=1 cellpadding=4 style='border-collapse:collapse'>"
            "<tr><th>Bộ</th><th>Tập đã làm</th><th>Tập kế tiếp</th><th>Tập/lượt</th>"
            "<th>Chương đã đọc sẵn</th><th>Ước tính 1 lượt</th></tr>" + "".join(rows) + "</table>"
            f"<p>1 lượt chạy (GPU {key}, ~{spc:.0f} s/chương, {rate} CU/giờ): <b>~{tot_h:.1f} giờ, "
            f"~{tot_h * rate:.1f} CU</b>. Tháng {now():%m/%Y} đã dùng <b>{used:.1f} CU</b>"
            + (f" / {budget} CU" if budget else "") + ".</p>")


# ───────────────────────────────────────────────────────────── chạy
class Runner:
    def __init__(self, stop_mode: str, stop_after_hours: float, stop_at: str, cu_limit: float):
        self.root = projects_root()
        self.plan = load_plan(self.root)
        self.gpu = gpu_name()
        self.key = gpu_key(self.gpu)
        self.rate = float(self.plan["cu_rates"].get(self.key, CU_RATES.get(self.key, 1.2)))
        self.spc = float(self.plan["sec_per_chapter"].get(self.key, SEC_PER_CHAPTER.get(self.key, 160.0)))
        self.after_episode = stop_mode.startswith("Làm xong")
        self.t0 = time.time()
        self.started = now()
        limits = []
        if stop_after_hours and stop_after_hours > 0:
            limits.append(self.t0 + stop_after_hours * 3600)
        if stop_at and stop_at.strip():
            hh, mm = (int(x) for x in stop_at.strip().split(":"))
            target = self.started.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if target <= self.started:
                target += dt.timedelta(days=1)
            limits.append(self.t0 + (target - self.started).total_seconds())
        cu_left = []
        if cu_limit and cu_limit > 0:
            cu_left.append(cu_limit)
        if self.plan.get("cu_month"):
            cu_left.append(float(self.plan["cu_month"]) - month_usage(self.root))
        if cu_left:
            limits.append(self.t0 + max(0.0, min(cu_left)) / self.rate * 3600)
        self.deadline = min(limits) if limits else None
        self.interrupted = False
        self.proc: Optional[subprocess.Popen] = None
        self.done: List[Dict[str, Any]] = []
        self.failed: set = set()
        self.video_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self.reason = ""

    # ---------------- dừng
    def stop_reason(self) -> str:
        if self.interrupted:
            return "bấm dừng"
        if os.path.exists(os.path.join(self.root, STOP_FILE)):
            return f"có file {STOP_FILE} trên Drive"
        if self.deadline and time.time() >= self.deadline:
            return "hết giờ / hết CU hẹn"
        return ""

    def heartbeat(self) -> None:
        write_json(os.path.join(self.root, LOCK_FILE), {"started": self.started.isoformat(),
                                                        "heartbeat": now().isoformat(), "gpu": self.gpu})

    def claim_lock(self, force: bool) -> None:
        lock = read_json(os.path.join(self.root, LOCK_FILE))
        if lock and not force:
            beat = dt.datetime.fromisoformat(lock["heartbeat"])
            if (now() - beat).total_seconds() < 20 * 60:
                raise SystemExit(f"Đang có phiên khác chạy (nhịp cuối {beat:%H:%M}, GPU {lock.get('gpu')}). "
                                 "Nếu chắc chắn không có, chạy lại với BO_QUA_KHOA = True.")
        self.heartbeat()

    # ---------------- lịch
    def schedule(self) -> List[Dict[str, Any]]:
        per_series = []
        for name in list_series(self.root):
            s = series_cfg(self.root, self.plan, name)
            if not s["enabled"] or int(s["episodes_per_run"]) <= 0:
                continue
            eps, status = next_episodes(self.root, s, int(s["episodes_per_run"]))
            say(f"{name}: " + (", ".join(f"Tap{e['tap']:03d} (ch {e['chapters'][0]}-{e['chapters'][-1]})"
                                         for e in eps) or "không có tập nào") + (f" [{status}]" if status else ""))
            if eps:
                per_series.append((int(s["priority"]), name, eps))
        per_series.sort()
        order = []
        for k in range(max((len(e) for _, _, e in per_series), default=0)):   # xen kẽ A1 B1 C1 A2 ...
            order += [eps[k] for _, _, eps in per_series if k < len(eps)]
        return order

    # ---------------- chuẩn bị dữ liệu 1 bộ
    def model_path(self, model: str) -> Optional[str]:
        if model == "goc":
            return None
        dst = os.path.join(MODELS, model)
        if not os.path.isfile(os.path.join(dst, "config.json")):
            say(f"Chép model fine-tune {model} từ Drive...")
            shutil.copytree(os.path.join(self.root, "Train", "models", model, "merged"), dst, dirs_exist_ok=True)
        return dst

    def prepare(self, s: Dict[str, Any], chapters: List[int]) -> str:
        import yaml

        sd = os.path.join(self.root, s["name"])
        data = os.path.join(WORK, safe(s["name"]))
        os.makedirs(os.path.join(data, "input"), exist_ok=True)
        for f in glob.glob(os.path.join(data, "input", "*")):
            os.remove(f)
        for n in chapters:
            shutil.copy(os.path.join(sd, "chuong", f"Chuong_{n:04d}.txt"), os.path.join(data, "input"))
        for extra in ("glossary.json", "names.txt"):
            if os.path.exists(os.path.join(sd, "chuong", extra)):
                shutil.copy(os.path.join(sd, "chuong", extra), os.path.join(data, "input", extra))
        cfg = {"tts": {"engine": "vieneu", "backbone_repo": self.model_path(s["model"]), "model_remote": None,
                       "voice": s["voice"]},
               "asr": {"enabled": bool(s["asr"])}, "sync": {"enabled": False}, "upload": {"enabled": False}}
        with open(os.path.join(data, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        return data

    def cache_dir(self, s: Dict[str, Any]) -> str:
        d = os.path.join(self.root, s["name"], CACHE_DIR, safe(f"{s['model']}__{s['voice']}"))
        os.makedirs(d, exist_ok=True)
        return d

    # ---------------- audio
    def make_audio(self, item: Dict[str, Any]) -> bool:
        s = series_cfg(self.root, self.plan, item["series"])
        chapters = item["chapters"]
        data = self.prepare(s, chapters)
        audio_dir = os.path.join(data, "output", "audio")
        os.makedirs(audio_dir, exist_ok=True)
        cache = self.cache_dir(s)
        for n in chapters:      # lấy lại các chương đã đọc ở lượt trước
            wav, flac = os.path.join(audio_dir, f"Chuong_{n:04d}.wav"), os.path.join(cache, f"Chuong_{n:04d}.flac")
            if not os.path.exists(wav) and os.path.exists(flac):
                sh(["ffmpeg", "-y", "-loglevel", "error", "-i", flac, wav])
        missing = [n for n in chapters if not os.path.exists(os.path.join(audio_dir, f"Chuong_{n:04d}.wav"))]
        say(f"▶ {s['name']} Tap{item['tap']:03d}: {len(chapters)} chương, đã có {len(chapters) - len(missing)}, "
            f"cần đọc {len(missing)} (giọng {s['voice']})")
        if not missing:
            return True
        if (self.after_episode and self.deadline
                and time.time() + len(missing) * self.spc > self.deadline):
            self.reason = (f"không đủ giờ làm trọn Tap{item['tap']:03d} của {s['name']} "
                           f"(cần ~{len(missing) * self.spc / 60:.0f} phút)")
            return False
        env = dict(os.environ, AUDIO_STUDIO_DATA=data, PYTHONUNBUFFERED="1")
        last = time.time()
        killed = False
        self.proc = subprocess.Popen([VN_PY, os.path.join(TOOL, "studio.py"), "audio", "--range",
                                      f"{missing[0]}-{missing[-1]}"], cwd=TOOL, env=env, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    line = self.proc.stdout.readline()
                except KeyboardInterrupt:      # nút dừng của Colab: lần 1 dừng gọn, lần 2 dừng ngay
                    if self.interrupted:
                        self.reason = "bấm dừng 2 lần"
                        self.proc.terminate()
                        killed = True
                        break
                    self.interrupted = True
                    say("Sẽ dừng sau chương đang đọc (bấm dừng lần nữa để dừng ngay, mất chương đang đọc).")
                    continue
                if not line:
                    break
                line = line.rstrip()
                if "it/s]" in line or "s/it]" in line or "Warning" in line:
                    continue
                print("   " + line, flush=True)
                m = DONE_RE.search(line)
                if not m:
                    continue
                n = int(m.group(1))
                wav = os.path.join(audio_dir, f"Chuong_{n:04d}.wav")
                if os.path.exists(wav):      # lưu ngay lên Drive: mất phiên vẫn giữ chương đã đọc
                    tmp = os.path.join(cache, f"Chuong_{n:04d}.part.flac")
                    sh(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "flac", tmp])
                    os.replace(tmp, os.path.join(cache, f"Chuong_{n:04d}.flac"))
                took = time.time() - last
                last = time.time()
                if not s["asr"]:
                    self.spc = 0.8 * self.spc + 0.2 * took
                self.heartbeat()
                reason = self.stop_reason()
                if reason and (not self.after_episode or reason != "hết giờ / hết CU hẹn"):
                    self.reason = reason
                    say(f"Dừng sau chương {n}: {reason}")
                    self.proc.terminate()
                    killed = True
                    break
        finally:
            self.proc.wait()
            self.proc = None
        if killed:
            return False
        ok = all(os.path.exists(os.path.join(audio_dir, f"Chuong_{n:04d}.wav")) for n in chapters)
        if not ok:
            say(f"!!! {s['name']} Tap{item['tap']:03d}: thiếu audio chương sau khi đọc, bỏ qua bộ này lượt này")
            self.failed.add(s["name"])
        return ok

    # ---------------- video (luồng riêng, CPU, chạy song song lúc GPU đọc tập sau)
    def video_worker(self) -> None:
        while True:
            item = self.video_q.get()
            if item is None:
                return
            try:
                self.make_video(item)
            except Exception as exc:    # noqa: BLE001 - lỗi 1 tập không làm dừng cả lượt
                say(f"!!! Ghép {item['series']} Tap{item['tap']:03d} lỗi: {exc}")

    def make_video(self, item: Dict[str, Any]) -> None:
        s = series_cfg(self.root, self.plan, item["series"])
        sd = os.path.join(self.root, s["name"])
        data = os.path.join(WORK, safe(s["name"]))
        chapters = item["chapters"]
        wavs = [os.path.join(data, "output", "audio", f"Chuong_{n:04d}.wav") for n in chapters]
        name = f"Chuong_{chapters[0]:04d}-{chapters[-1]:04d}_Tap{item['tap']:03d}.mp4"
        local = os.path.join(data, "output", "video", name)
        base = tool_defaults()
        # Người xem nghe audio, video chỉ là nền. Mặc định = phương án V2 (đo T4): nền 30 fps crf 23 như pod
        # + AAC mono 128k "fast" -> ghép 6,5 -> 1,25 phút mỗi giờ video. Giọng đọc vốn mono 24 kHz nên
        # mono 128k không mất gì. Muốn file nhẹ hơn: fps 10 + crf 28 (0,35 GB/giờ thay vì 0,78).
        video_cfg = dict(base.get("video", {}), resolution=RESOLUTIONS.get(s["resolution"]), crf=int(s["crf"]),
                         fps=int(s.get("fps", 30)), audio_channels=1, audio_bitrate="128k",
                         aac_coder="fast", faststart=False)
        job = {"tool": TOOL, "wavs": wavs, "background": os.path.join(sd, "background", s["background"]),
               "out": local, "video_cfg": video_cfg, "master_cfg": base.get("master", {}),
               "work_dir": os.path.join(WORK, "_video_cache"),
               "inserts": [{"after": i["after"], "file": os.path.join(sd, "Kenh", i["file"])} for i in s["inserts"]]}
        job_path = os.path.join(data, f"job_tap{item['tap']}.json")
        write_json(job_path, job)
        t0 = time.time()
        say(f"🎬 Ghép video {s['name']} Tap{item['tap']:03d} ({len(chapters)} chương)...")
        sh([VN_PY, os.path.abspath(__file__), "--make-episode", job_path])
        t_video = time.time() - t0
        out_dir = os.path.join(sd, s["output_dir"])
        os.makedirs(out_dir, exist_ok=True)
        t1 = time.time()
        part = os.path.join(out_dir, name + ".partial")
        shutil.copy(local, part)
        os.replace(part, os.path.join(out_dir, name))
        size = os.path.getsize(local) / 1024 ** 3
        os.remove(local)
        cache = self.cache_dir(s)
        for n, wav in zip(chapters, wavs):
            for p in (wav, os.path.join(cache, f"Chuong_{n:04d}.flac")):
                if os.path.exists(p):
                    os.remove(p)
        rec = {"series": s["name"], "tap": item["tap"], "chapters": [chapters[0], chapters[-1]],
               "file": name, "size_gb": round(size, 2), "video_s": round(t_video), "copy_s": round(time.time() - t1)}
        self.done.append(rec)
        self.heartbeat()
        say(f"✅ {s['name']} Tap{item['tap']:03d} đã lưu Drive ({size:.1f} GB; ghép {t_video / 60:.1f} phút, "
            f"chép {rec['copy_s'] / 60:.1f} phút)")

    # ---------------- lượt chạy
    def run(self, force_lock: bool = False) -> None:
        if os.path.exists(os.path.join(self.root, STOP_FILE)):
            os.remove(os.path.join(self.root, STOP_FILE))
            say(f"Đã xóa file {STOP_FILE} cũ trên Drive.")
        self.claim_lock(force_lock)
        if self.deadline:
            say(f"Hẹn dừng lúc {dt.datetime.fromtimestamp(self.deadline, now().tzinfo):%H:%M} "
                f"({'làm xong tập đang dở' if self.after_episode else 'sau chương đang đọc'})")
        say(f"GPU {self.gpu}: {self.rate} CU/giờ, ước ~{self.spc:.0f} s/chương")
        order = self.schedule()
        if not order:
            say("Không có tập nào cần làm (chưa bật bộ nào, hoặc các bộ đã xong / chờ chương).")
        worker = threading.Thread(target=self.video_worker, daemon=True)
        worker.start()
        try:
            for item in order:
                if item["series"] in self.failed:
                    continue
                reason = self.stop_reason()
                if reason:
                    self.reason = self.reason or reason
                    break
                if not self.make_audio(item):
                    if self.reason:
                        break
                    continue
                self.video_q.put(item)
            else:
                self.reason = self.reason or "xong các tập của lượt này"
        except KeyboardInterrupt:
            self.interrupted = True
            self.reason = "bấm dừng"
            if self.proc:
                self.proc.terminate()
            say("Đang dừng: chờ ghép xong video đang dở (bấm dừng lần nữa để bỏ luôn)...")
        try:
            self.video_q.put(None)
            worker.join()
        except KeyboardInterrupt:
            say("Bỏ video đang ghép; các chương đã đọc vẫn ở Drive, lần sau làm tiếp.")
        self.finish()

    def finish(self) -> None:
        hours = (time.time() - self.t0) / 3600
        cu = hours * self.rate
        self.plan = load_plan(self.root)
        self.plan["sec_per_chapter"][self.key] = round(self.spc, 1)
        save_plan(self.root, self.plan)
        log = read_json(os.path.join(self.root, LOG_FILE), []) or []
        log.append({"start": self.started.isoformat(), "end": now().isoformat(), "gpu": self.gpu,
                    "hours": round(hours, 2), "cu": round(cu, 2), "reason": self.reason, "episodes": self.done})
        write_json(os.path.join(self.root, LOG_FILE), log)
        try:
            os.remove(os.path.join(self.root, LOCK_FILE))
        except OSError:
            pass
        say(f"KẾT THÚC ({self.reason}): {len(self.done)} tập, {fmt_h(hours * 3600)}, ~{cu:.1f} CU")
        for r in self.done:
            say(f"   {r['series']}: {r['file']} ({r['size_gb']} GB)")


def run(stop_mode: str = "Sau chương đang đọc", stop_after_hours: float = 0, stop_at: str = "",
        cu_limit: float = 0, auto_off: bool = True, force_lock: bool = False) -> None:
    runner = Runner(stop_mode, stop_after_hours, stop_at, cu_limit)
    try:
        runner.run(force_lock=force_lock)
    finally:
        if auto_off:
            say("Tắt runtime để dừng tiêu CU...")
            time.sleep(5)
            from google.colab import runtime

            runtime.unassign()


# ───────────────────────────────────────────────────────────── ghép video (chạy trong venv VieNeu)
def _make_episode_main(job_path: str) -> None:
    job = read_json(job_path)
    sys.path.insert(0, job["tool"])
    from core.video_maker import VideoMaker  # noqa: E402

    maker = VideoMaker(job["video_cfg"], job["work_dir"], job["master_cfg"])
    total = maker.make_episode(job["wavs"], job["background"], job["out"], job["inserts"])
    print(f"Video {total / 3600:.2f} giờ -> {job['out']}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--make-episode":
        _make_episode_main(sys.argv[2])
