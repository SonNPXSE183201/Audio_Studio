"""Phần cuối của voice_gallery_test.ipynb, chạy trong CÙNG phiên Colab (dùng lại RESULTS, vs_voice...).

Trong ô mới:  import requests; exec(requests.get(URL_RAW_CUA_FILE_NAY).text)

1. Supertonic-3: 7 giọng mẫu (người dùng đã đồng ý giấy phép OpenRAIL-M ngày 09/12/2026).
2. faster-whisper (CTranslate2) cần thư viện CUDA 12 (libcublas.so.12, cuDNN 9) mà Colab torch CUDA 13
   không có -> cài gói pip nvidia-*-cu12 rồi nạp sẵn bằng ctypes trước khi gọi Whisper.
3. Chấm sai chữ (CER) + ghi bao_cao.md.
"""
import ctypes
import glob
import os
import re
import subprocess
import sys

# ── 1. Supertonic-3 ───────────────────────────────────────────────────────────
start_backend("supertonic3")  # noqa: F821 - định nghĩa ở ô 4 của notebook
r = requests.post(f"{BASE}/settings/license", json={"engine_id": "supertonic3", "accepted": True}, timeout=30)  # noqa: F821
print("Xác nhận giấy phép Supertonic-3 (OpenRAIL-M):", r.status_code, r.text[:200])
const = open(os.path.join(REPO_DIR, "backend/engines/supertonic3/constants.py"), encoding="utf-8").read()  # noqa: F821
presets = re.findall(r'"([MF]\d)"', re.search(r"VOICE_PRESETS[^=]*=\s*\[([^\]]*)\]", const).group(1))
for i, p in enumerate(presets, 1):
    print(f"[{i}/{len(presets)}] Supertonic-3 {p}")
    vs_voice(f"supertonic3__{p}", "VoiceStudio Supertonic-3", p, preset_voice=p)  # noqa: F821
stop_backend()  # noqa: F821

# ── 2. Thư viện CUDA 12 cho faster-whisper ────────────────────────────────────
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"],
               check=True)
loaded = []
for base in sys.path:
    for pat in ("nvidia/cublas/lib/libcublasLt.so.12", "nvidia/cublas/lib/libcublas.so.12",
                "nvidia/cudnn/lib/libcudnn*.so.9"):
        for lib in sorted(glob.glob(os.path.join(base, pat))):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                loaded.append(os.path.basename(lib))
            except OSError as e:
                print("Không nạp được", lib, e)
print("Đã nạp:", ", ".join(dict.fromkeys(loaded)))

# ── 3. Chấm sai chữ + báo cáo ─────────────────────────────────────────────────
try:
    asr_check()  # noqa: F821 - định nghĩa ở ô 6
except Exception as e:  # noqa: BLE001 - vẫn ghi báo cáo dù không chấm được
    print("!!! Không chấm được sai chữ:", repr(e)[:500])
write_report()  # noqa: F821
