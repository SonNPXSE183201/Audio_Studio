"""Nghe lại audio TTS bằng ASR (PhoWhisper) để phát hiện vấp, nuốt chữ, đọc sượt."""
import re
import time
import unicodedata
from typing import Any, Dict, Iterable, Optional

import numpy as np

from core.audio_utils import resample
from core.utils import log


def normalize_compare(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", "", text)


def _drop_terms(text: str, terms: Iterable[str]) -> str:
    """Bỏ tên riêng khỏi chuỗi so sánh: ASR hay viết sai tên Hán Việt dù giọng đọc đúng."""
    text = unicodedata.normalize("NFC", text or "").lower()
    for term in sorted({t.strip().lower() for t in terms if t and t.strip()}, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(unicodedata.normalize('NFC', term))}(?!\w)", " ", text)
    return text


def repeated_words(hypothesis: str, reference: str, n: int = 3) -> bool:
    """ASR nghe ra cụm n từ lặp liền nhau mà văn bản gốc không có -> giọng bị vấp/lặp."""
    def grams(text: str):
        words = re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", text or "").lower()).split()
        return words

    hyp, ref = grams(hypothesis), " ".join(grams(reference))
    for size in range(1, n + 1):
        for i in range(len(hyp) - 2 * size + 1):
            a, b = hyp[i:i + size], hyp[i + size:i + 2 * size]
            if a == b and len("".join(a)) >= 2 and " ".join(a + b) not in ref:
                return True
    return False


def char_error_rate(reference: str, hypothesis: str, ignore: Iterable[str] = ()) -> float:
    if ignore:
        reference, hypothesis = _drop_terms(reference, ignore), _drop_terms(hypothesis, ignore)
    ref = normalize_compare(reference)
    hyp = normalize_compare(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, start=1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (rc != hc),
            )
        previous = current
    return previous[-1] / float(len(ref))


class ASRChecker:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.enabled = bool(cfg.get("enabled", True))
        self.model_id = cfg.get("model_id", "vinai/PhoWhisper-large")
        self.pipe = None
        self._failed = False

    def load(self) -> bool:
        if not self.enabled or self._failed:
            return False
        if self.pipe is not None:
            return True
        try:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            # GTX 16xx tính fp16 sai: Whisper fp16 chỉ nghe ra "-" (đo trên GTX 1650 Ti) -> mọi câu bị báo lỗi.
            fp16 = device == 0 and "GTX 16" not in torch.cuda.get_device_name(0)
            dtype = torch.float16 if fp16 else torch.float32
            log(f"Nạp ASR '{self.model_id}' để kiểm tra giọng đọc...", "ASR")
            try:   # transformers >= 4.56 (OmniVoice cần >= 5.3): `dtype`; bản cũ hơn: `torch_dtype`
                self.pipe = pipeline("automatic-speech-recognition", model=self.model_id,
                                     device=device, dtype=dtype)
            except TypeError:
                self.pipe = pipeline("automatic-speech-recognition", model=self.model_id,
                                     device=device, torch_dtype=dtype)
            return True
        except Exception as exc:
            self._failed = True
            log(f"Không nạp được ASR ({exc}). Bỏ qua bước kiểm tra giọng.", "Cảnh báo")
            return False

    @staticmethod
    def _free_vram() -> None:
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def transcribe(self, samples: np.ndarray, sr: int) -> Optional[str]:
        if not self.load():
            return None
        audio = resample(samples, sr, 16000)
        for attempt in range(4):
            try:
                result = self.pipe({"raw": audio, "sampling_rate": 16000})
                return str(result.get("text", "")).strip()
            except Exception as exc:
                if "out of memory" not in str(exc).lower() or attempt == 3:
                    log(f"ASR lỗi: {str(exc)[:200]}", "Cảnh báo")
                    return None
                # Hết VRAM (nhiều job chung GPU): giải phóng rồi chờ job khác nhả bộ nhớ, KHÔNG bỏ qua kiểm tra.
                self._free_vram()
                time.sleep(5 * (attempt + 1))
        return None

    def transcribe_batch(self, items, batch_size: int = 8):
        """Nghe lại nhiều đoạn một lượt; hết VRAM thì chia nhỏ lô thay vì bỏ qua kiểm tra."""
        if not items or not self.load():
            return [None] * len(items)
        self._free_vram()
        audios = [resample(s, sr, 16000) for s, sr in items]
        size = max(1, int(self.cfg.get("batch_size", batch_size)))
        while size > 1:
            try:
                # Tạo dict mới mỗi lần: pipeline xóa khóa "raw" khỏi dict đã dùng -> thử lại sẽ lỗi.
                inputs = [{"raw": a, "sampling_rate": 16000} for a in audios]
                results = self.pipe(inputs, batch_size=size)
                return [str(r.get("text", "")).strip() for r in results]
            except Exception as exc:
                if "out of memory" not in str(exc).lower():
                    log(f"ASR batch lỗi ({str(exc)[:200]}); nghe từng đoạn.", "Cảnh báo")
                    break
                self._free_vram()
                size //= 2
                log(f"ASR hết VRAM, giảm lô còn {max(size, 1)} đoạn.", "ASR")
        return [self.transcribe(s, sr) for s, sr in items]

    def unload(self) -> None:
        if self.pipe is None:
            return
        import torch

        del self.pipe
        self.pipe = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
