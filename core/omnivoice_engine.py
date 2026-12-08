"""OmniVoice (k2-fsa, pip ``omnivoice``): clone giọng zero-shot từ giọng mẫu + lời mẫu, đọc cả chương.

Cùng giao diện với ``VieneuEngine`` để ``ChapterBuilder`` dùng chung (nghe lại ASR, hậu kỳ LUFS).
Ba lỗi khi đọc qua VoiceStudio (đoạn 350 ký tự, chữ thô) và cách sửa ở đây:

* **Đọc sai từ** (số, ngày tháng, viết tắt, đơn vị): chữ được chuẩn hóa bằng bộ chuẩn hóa tiếng Việt
  của VieNeu (sea-g2p) trước khi đọc: "15/8/2023" -> "ngày mười lăm tháng tám năm ...", "UBND" -> ...
* **Mất từ / vấp**: chunk ngắn (``tts.omnivoice.max_chars``, mặc định 160 ký tự ~ 10 s): OmniVoice ước
  lượng độ dài audio theo số ký tự, chunk dài dễ bị nén mất chữ. Chunk lỗi được ASR bắt và đọc lại
  (mỗi lượt một hạt giống ngẫu nhiên khác) trong ``ChapterBuilder.render``.
* **Lúc to lúc nhỏ**: mỗi chunk được cân lại độ to theo phần có tiếng nói (RMS các khung có tiếng),
  về cùng một mức, trước khi ghép; cả chương vẫn qua hậu kỳ LUFS + limiter như cũ.

Giấy phép: mã ``omnivoice`` Apache-2.0, nhưng trọng số ``k2-fsa/OmniVoice`` là CC-BY-NC (không thương mại).
"""
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.utils import log

SAMPLE_RATE = 24_000
VOICE_NAME = "omnivoice_clone"


def chunk_text(text: str, max_chars: int = 160) -> Tuple[List[str], List[str]]:
    """Chuẩn hóa tiếng Việt + tách câu của VieNeu (không cần model VieNeu, chỉ cần gói ``vieneu``)."""
    from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps

    return normalize_to_chunks_v3_with_gaps(text, max_chars=int(max_chars))


def join_chunks(wavs: List[np.ndarray], gaps: List[str]) -> np.ndarray:
    """Ghép chunk với khoảng nghỉ theo loại ranh giới (đoạn / câu / trong câu) như VieNeu."""
    from vieneu_utils.core_utils import gaps_to_silence, join_audio_chunks

    if not wavs:
        return np.zeros(1, dtype=np.float32)
    return join_audio_chunks(wavs, SAMPLE_RATE, silence_ps=gaps_to_silence(gaps)).astype(np.float32)


def speech_rms_db(samples: np.ndarray, sr: int = SAMPLE_RATE, frame_ms: int = 20) -> Optional[float]:
    """Độ to (dBFS) của PHẦN CÓ TIẾNG NÓI: RMS các khung 20 ms không quá 30 dB dưới khung to nhất.

    Không tính khoảng lặng nên câu ngắn / câu nhiều chỗ ngừng không bị đo nhỏ hơn thực tế.
    """
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    n = max(1, int(sr * frame_ms / 1000))
    frames = x[: x.size // n * n].reshape(-1, n)
    if frames.size == 0:
        return None
    energy = np.mean(frames ** 2, axis=1)
    if not np.any(energy > 1e-10):
        return None
    loud = energy[energy >= energy.max() * 1e-3]   # trong vòng 30 dB của khung to nhất
    return float(10 * np.log10(np.mean(loud) + 1e-12))


def level_chunk(samples: np.ndarray, target_db: float, max_gain_db: float) -> np.ndarray:
    """Đưa độ to phần có tiếng nói về ``target_db``; đổi tối đa ``max_gain_db``; không để vượt -1 dBFS."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    level = speech_rms_db(x)
    if level is None:
        return x
    gain_db = float(np.clip(target_db - level, -max_gain_db, max_gain_db))
    y = x * np.float32(10 ** (gain_db / 20))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    ceiling = 10 ** (-1.0 / 20)
    if peak > ceiling:   # chỉ hạ cả chunk, không nén: limiter của hậu kỳ lo phần đỉnh còn lại
        y *= np.float32(ceiling / peak)
    return y


class OmniVoiceEngine:
    sample_rate = SAMPLE_RATE

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.ov = dict(cfg.get("omnivoice") or {})
        self.model = None
        self.prompt = None
        self.voice_ready = False
        self.voice_name = VOICE_NAME

    # ------------------------------------------------------------ text (ChapterBuilder dùng)
    def max_chars(self) -> int:
        return int(self.ov.get("max_chars", 160))

    def chunk_text(self, text: str, max_chars: Optional[int] = None) -> Tuple[List[str], List[str]]:
        return chunk_text(text, max_chars or self.max_chars())

    def join(self, wavs: List[np.ndarray], gaps: List[str]) -> np.ndarray:
        return join_chunks(wavs, gaps)

    # ------------------------------------------------------------ model
    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from omnivoice import OmniVoice

        if torch.cuda.is_available():
            device = "cuda:0"
            # GTX 16xx tính fp16 sai (xem asr_checker): dùng fp32 cho chắc.
            fp16 = "GTX 16" not in torch.cuda.get_device_name(0)
            dtype = torch.float16 if fp16 else torch.float32
        else:
            device, dtype = "cpu", torch.float32
        repo = str(self.ov.get("model", "k2-fsa/OmniVoice"))
        started = time.time()
        log(f"Nạp OmniVoice ({repo}, {device}, {str(dtype).replace('torch.', '')})...", "TTS")
        self.model = OmniVoice.from_pretrained(repo, device_map=device, dtype=dtype)
        log(f"OmniVoice sẵn sàng sau {time.time() - started:.0f}s", "TTS")
        self.voice_ready = False

    def unload(self) -> None:
        if self.model is None:
            return
        self.model, self.prompt, self.voice_ready = None, None, False
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        log("Đã giải phóng OmniVoice.", "TTS")

    @property
    def backend(self) -> str:
        if self.model is None:
            return "?"
        return str(getattr(self.model, "device", "?"))

    # ------------------------------------------------------------ voice
    def set_voice(self, ref_wav: str, ref_text: Optional[str] = None) -> None:
        """Mã hóa giọng mẫu MỘT lần (tối đa 20 s khi có lời mẫu, 15 s khi không)."""
        self.load()
        if ref_text is None:
            txt = os.path.splitext(ref_wav)[0] + ".txt"
            if os.path.exists(txt):
                with open(txt, "r", encoding="utf-8") as handle:
                    ref_text = handle.read().strip() or None
        self.prompt = self.model.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_text)
        self.voice_ready = True
        log(f"Giọng mẫu OmniVoice: {os.path.basename(ref_wav)} "
            f"({'có' if ref_text else 'không có'} lời mẫu)", "Giọng")

    def use_preset(self, name: str) -> None:
        raise RuntimeError("OmniVoice không có giọng dựng sẵn: đặt tts.voice = null và dùng voice.ref_audio.")

    # ------------------------------------------------------------ synthesis
    def sampling(self) -> Dict[str, Any]:
        """Tham số ảnh hưởng tới audio (đưa vào dấu vân tay cache chương)."""
        o = self.ov
        return {
            "engine": "omnivoice",
            "model": str(o.get("model", "k2-fsa/OmniVoice")),
            "max_chars": self.max_chars(),
            "num_step": int(o.get("num_step", 32)),
            "guidance_scale": float(o.get("guidance_scale", 2.0)),
            "speed": float(o.get("speed", 1.0)),
            "denoise": bool(o.get("denoise", True)),
            "level_db": o.get("level_db", -20.0),
            "max_gain_db": float(o.get("max_gain_db", 9.0)),
        }

    def synthesize_chunks(self, chunks: List[str]) -> Tuple[List[np.ndarray], float]:
        """Sinh từng chunk ĐÃ chuẩn hóa (theo lô ``batch_size``), cân lại độ to. Trả (audio 24 kHz, giây chạy)."""
        if not self.voice_ready or self.prompt is None:
            raise RuntimeError("Chưa đăng ký giọng mẫu (set_voice).")
        if not chunks:
            return [], 0.0
        s = self.sampling()
        batch = max(1, int(self.ov.get("batch_size", 16)))
        language = str(self.ov.get("language", "vi"))
        speed = s["speed"] if abs(s["speed"] - 1.0) > 1e-6 else None
        started = time.time()
        out: List[np.ndarray] = []
        texts = list(chunks)
        i = 0
        while i < len(texts):
            part = texts[i:i + batch]
            try:
                audios = self.model.generate(
                    text=part, language=language, voice_clone_prompt=self.prompt, speed=speed,
                    num_step=s["num_step"], guidance_scale=s["guidance_scale"], denoise=s["denoise"],
                )   # không cố định seed: lượt đọc lại (ASR báo lỗi) ra bản khác
            except RuntimeError as exc:   # hết VRAM: chia đôi lô rồi thử lại
                if "out of memory" not in str(exc).lower() or batch == 1:
                    raise
                import torch

                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                log(f"Hết VRAM, giảm lô OmniVoice còn {batch}", "TTS")
                continue
            for a in audios:
                wav = a.detach().float().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
                wav = np.asarray(wav, dtype=np.float32).reshape(-1)
                if s["level_db"] is not None:
                    wav = level_chunk(wav, float(s["level_db"]), s["max_gain_db"])
                out.append(wav)
            i += len(part)
        return out, time.time() - started
