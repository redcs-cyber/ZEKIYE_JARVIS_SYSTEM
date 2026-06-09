"""
ZEKIYE JARVIS - HuggingFace Transformers Entegrasyonu
======================================================
Kaynak: https://deepwiki.com/huggingface/transformers

Transformers kütüphanesinin 3 ana bileşenini JARVIS'e entegre eder:

1. Pipeline API      → text-generation, summarization, qa, translation, zero-shot
2. AutoModel/Tokenizer → Hub'dan veya lokalden model yükle
3. DARWIN Strateji #15 → "hf_pipeline" artık bir ES stratejisi

Mimari (DeepWiki'den):
  Hub → AutoConfig → AutoModel → Pipeline → JARVIS yanıtı
                   ↑
              AutoTokenizer
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("HF_BRIDGE")

# ─────────────────────────────────────────────────────────────
#  GÖREV → PIPELINE EŞLEŞMESİ
#  DeepWiki: "Pipeline API provides task-oriented inference
#             without requiring manual preprocessing"
# ─────────────────────────────────────────────────────────────
TASK_MAP = {
    # Dil görevleri
    "text-generation":          "Serbest metin üretimi",
    "text2text-generation":     "Metin-to-metin dönüşüm",
    "summarization":            "Metin özetleme",
    "translation":              "Çeviri",
    "question-answering":       "Soru cevaplama (context gerekli)",
    "fill-mask":                "Eksik kelime tahmini",
    "text-classification":      "Metin sınıflandırma/duygu analizi",
    "token-classification":     "NER (isim varlık tanıma)",
    "zero-shot-classification": "Sıfır-atış sınıflandırma",
    "conversational":           "Sohbet modeli",
    # Ses
    "automatic-speech-recognition": "Konuşma → metin (Whisper)",
    "audio-classification":         "Ses sınıflandırma",
    # Görsel
    "image-classification":    "Görsel sınıflandırma",
    "image-to-text":           "Görüntü açıklama",
    "visual-question-answering": "Görsel soru cevaplama",
}

# JARVIS için varsayılan hafif modeller (CPU'da çalışır)
DEFAULT_MODELS = {
    "text-generation":          "microsoft/phi-2",           # 2.7B, hızlı
    "summarization":            "facebook/bart-large-cnn",   # özetleme
    "question-answering":       "deepset/roberta-base-squad2",
    "text-classification":      "distilbert-base-uncased-finetuned-sst-2-english",
    "zero-shot-classification": "facebook/bart-large-mnli",
    "translation":              "Helsinki-NLP/opus-mt-tr-en",  # TR→EN
    "automatic-speech-recognition": "openai/whisper-small",   # Whisper
    "fill-mask":                "bert-base-multilingual-cased",
}

# Türkçe için özel modeller
TURKISH_MODELS = {
    "text-generation":      "ytu-ce-cosmos/turkish-gpt2-large",
    "text-classification":  "savasy/bert-base-turkish-sentiment-cased",
    "fill-mask":            "dbmdz/bert-base-turkish-uncased",
    "translation":          "Helsinki-NLP/opus-mt-tr-en",
    "token-classification": "savasy/bert-turkish-text-classification",
}


@dataclass
class PipelineResult:
    task: str
    model_name: str
    output: Any
    elapsed_ms: float
    success: bool
    error: Optional[str] = None


# ─────────────────────────────────────────────────────────────
#  ANA KÖPRÜ SINIFI
# ─────────────────────────────────────────────────────────────

class HFTransformersBridge:
    """
    HuggingFace Transformers Pipeline API köprüsü.

    DeepWiki mimarisine göre:
      AutoConfig → AutoModel → Pipeline → çıktı

    Lazy loading: Pipeline ilk kullanımda yüklenir.
    Cache: Yüklenen pipeline'lar bellekte tutulur.
    Async: CPU-bound işlemi thread pool'da çalıştırır.
    """

    def __init__(
        self,
        cache_dir: str = "models/hf_cache",
        prefer_turkish: bool = True,
        device: str = "auto",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prefer_turkish = prefer_turkish
        self.device = self._resolve_device(device)

        # Yüklü pipeline cache
        self._pipeline_cache: Dict[str, Any] = {}
        self._load_times: Dict[str, float] = {}
        self._available = self._check_availability()

        if self._available:
            logger.info(f"[HF] HuggingFace Transformers hazır. Device: {self.device}")
        else:
            logger.warning("[HF] transformers kurulu değil. `pip install transformers` çalıştırın.")

    def _check_availability(self) -> bool:
        try:
            import transformers
            logger.debug(f"[HF] transformers {transformers.__version__}")
            return True
        except ImportError:
            return False

    def _resolve_device(self, device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            if torch.cuda.is_available():
                logger.info("[HF] CUDA bulundu, GPU kullanılacak.")
                return "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                logger.info("[HF] Apple MPS bulundu.")
                return "mps"
        except ImportError:
            pass
        return "cpu"

    # ──────── PIPELINE YÜKLEME ───────────────────────────────

    def _get_model_name(self, task: str) -> str:
        """Göreve göre uygun modeli seç"""
        if self.prefer_turkish and task in TURKISH_MODELS:
            return TURKISH_MODELS[task]
        return DEFAULT_MODELS.get(task, "distilgpt2")

    def _load_pipeline(self, task: str, model_name: Optional[str] = None) -> Any:
        """
        Pipeline yükle (DeepWiki: AutoModel + AutoTokenizer chain).
        İlk yüklemede HuggingFace Hub'dan indirir, sonraki çağrılarda cache'den gelir.
        """
        if not self._available:
            raise RuntimeError("transformers kurulu değil")

        cache_key = f"{task}::{model_name or 'default'}"
        if cache_key in self._pipeline_cache:
            return self._pipeline_cache[cache_key]

        from transformers import pipeline as hf_pipeline

        resolved_model = model_name or self._get_model_name(task)
        logger.info(f"[HF] Pipeline yükleniyor: task={task}, model={resolved_model}")
        t0 = time.time()

        device_arg = 0 if self.device == "cuda" else -1  # -1 = CPU

        pipe = hf_pipeline(
            task=task,
            model=resolved_model,
            device=device_arg,
            cache_dir=str(self.cache_dir),
            trust_remote_code=False,  # Güvenlik: remote code çalıştırma
        )

        elapsed = time.time() - t0
        self._pipeline_cache[cache_key] = pipe
        self._load_times[cache_key] = elapsed
        logger.info(f"[HF] Pipeline yüklendi ({elapsed:.1f}s): {resolved_model}")
        return pipe

    # ──────── GÖREV ÇALIŞTIRICILARI ──────────────────────────

    async def run_task(
        self,
        task: str,
        input_text: str,
        model_name: Optional[str] = None,
        extra_kwargs: Optional[Dict] = None,
    ) -> PipelineResult:
        """
        Herhangi bir HF görevini async çalıştır.
        CPU-bound işlemi thread pool'da izole eder.
        """
        if not self._available:
            return PipelineResult(
                task=task, model_name="N/A", output=None,
                elapsed_ms=0, success=False,
                error="transformers kurulu değil. pip install transformers torch"
            )

        t0 = time.time()
        resolved_model = model_name or self._get_model_name(task)
        kwargs = extra_kwargs or {}

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,  # varsayılan thread pool
                lambda: self._sync_run(task, input_text, resolved_model, kwargs)
            )
            elapsed = (time.time() - t0) * 1000
            return PipelineResult(
                task=task, model_name=resolved_model,
                output=result, elapsed_ms=round(elapsed, 1), success=True
            )
        except Exception as e:
            elapsed = (time.time() - t0) * 1000
            logger.error(f"[HF] Görev hatası ({task}): {e}")
            return PipelineResult(
                task=task, model_name=resolved_model, output=None,
                elapsed_ms=round(elapsed, 1), success=False, error=str(e)
            )

    def _sync_run(self, task: str, text: str, model: str, kwargs: dict) -> Any:
        """Senkron pipeline çalıştır (thread'de)"""
        pipe = self._load_pipeline(task, model)

        # Göreve özel parametre ayarları
        if task == "text-generation":
            kwargs.setdefault("max_new_tokens", 200)
            kwargs.setdefault("do_sample", True)
            kwargs.setdefault("temperature", 0.7)
            kwargs.setdefault("repetition_penalty", 1.1)
            result = pipe(text, **kwargs)
            return result[0]["generated_text"]

        elif task == "summarization":
            kwargs.setdefault("max_length", 150)
            kwargs.setdefault("min_length", 30)
            result = pipe(text, **kwargs)
            return result[0]["summary_text"]

        elif task == "question-answering":
            # text formatı: "soru|||bağlam"
            if "|||" in text:
                question, context = text.split("|||", 1)
            else:
                question, context = text, text
            result = pipe(question=question.strip(), context=context.strip(), **kwargs)
            return f"{result['answer']} (skor: {result['score']:.2f})"

        elif task == "text-classification":
            result = pipe(text, **kwargs)
            label = result[0]["label"]
            score = result[0]["score"]
            return f"{label} ({score:.0%})"

        elif task == "zero-shot-classification":
            # Varsayılan kategoriler
            labels = kwargs.pop("candidate_labels", [
                "teknik", "sohbet", "sistem", "bilgi", "yardım", "diğer"
            ])
            result = pipe(text, candidate_labels=labels, **kwargs)
            return f"{result['labels'][0]} ({result['scores'][0]:.0%})"

        elif task == "translation":
            result = pipe(text, **kwargs)
            return result[0]["translation_text"]

        elif task == "fill-mask":
            result = pipe(text, **kwargs)
            return " | ".join([r["token_str"] + f"({r['score']:.2f})" for r in result[:3]])

        elif task == "automatic-speech-recognition":
            # text burada dosya yolu veya URL olabilir
            result = pipe(text, **kwargs)
            return result["text"]

        else:
            result = pipe(text, **kwargs)
            return str(result)

    # ──────── JARVIS STRATEJİ KAYNAKLI SORGU ─────────────────

    async def smart_query(self, user_input: str) -> Optional[str]:
        """
        Kullanıcı girdisine bakarak otomatik HF görevi seç ve çalıştır.
        DARWIN strateji #15 (hf_pipeline) bu metodu çağırır.
        """
        if not self._available:
            return None

        task, extra = self._detect_task(user_input)
        if not task:
            return None

        logger.debug(f"[HF] Otomatik görev: {task}")
        result = await self.run_task(task, user_input, extra_kwargs=extra)

        if result.success:
            model_short = result.model_name.split("/")[-1]
            return f"{result.output}\n\n_[HF:{model_short} | {result.elapsed_ms:.0f}ms]_"
        return None

    def _detect_task(self, text: str) -> tuple:
        """Metinden HF görevini çıkar"""
        t = text.lower()
        extra = {}

        # Özetleme
        if any(w in t for w in ["özetle", "özet", "kısalt", "summarize"]):
            return "summarization", extra

        # Çeviri
        if any(w in t for w in ["çevir", "translate", "ingilizce yaz", "translate to english"]):
            return "translation", extra

        # Duygu analizi
        if any(w in t for w in ["duygu", "pozitif mi", "negatif mi", "sentiment"]):
            return "text-classification", extra

        # Soru cevaplama
        if "|||" in text:
            return "question-answering", extra

        # Sınıflandırma
        if any(w in t for w in ["kategori", "sınıflandır", "classify", "ne tür"]):
            return "zero-shot-classification", extra

        return None, extra

    # ──────── DURUM VE YÖNETİM ───────────────────────────────

    def list_loaded_pipelines(self) -> List[Dict]:
        return [
            {
                "key": k,
                "task": k.split("::")[0],
                "model": k.split("::")[-1],
                "load_time_s": round(self._load_times.get(k, 0), 1),
            }
            for k in self._pipeline_cache
        ]

    def unload_pipeline(self, task: str):
        """Belleği boşalt"""
        keys = [k for k in self._pipeline_cache if k.startswith(task)]
        for k in keys:
            del self._pipeline_cache[k]
            logger.info(f"[HF] Unloaded: {k}")

    def get_status(self) -> Dict:
        return {
            "available": self._available,
            "device": self.device,
            "loaded_pipelines": len(self._pipeline_cache),
            "cache_dir": str(self.cache_dir),
            "prefer_turkish": self.prefer_turkish,
            "supported_tasks": list(TASK_MAP.keys()),
            "loaded_details": self.list_loaded_pipelines(),
        }

    @staticmethod
    def list_supported_tasks() -> Dict[str, str]:
        return TASK_MAP


# ─────────────────────────────────────────────────────────────
#  SINGLETON — API ve Engine paylaşır
# ─────────────────────────────────────────────────────────────
_bridge_instance: Optional[HFTransformersBridge] = None

def get_hf_bridge(
    cache_dir: str = "models/hf_cache",
    prefer_turkish: bool = True,
) -> HFTransformersBridge:
    global _bridge_instance
    if _bridge_instance is None:
        _bridge_instance = HFTransformersBridge(
            cache_dir=cache_dir,
            prefer_turkish=prefer_turkish,
        )
    return _bridge_instance
