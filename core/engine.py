"""
ZEKIYE JARVIS - Komut Motoru
DARWIN-ES entegreli akıllı strateji seçici
"""

import asyncio
import json
import logging
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

import httpx

from darwin_engine.darwin_es import DarwinES, JARVIS_STRATEGIES
from core.hf_bridge import get_hf_bridge

logger = logging.getLogger("ZEKIYE_CORE")


class JarvisCommandEngine:
    """
    DARWIN-ES destekli JARVIS komut motoru.
    Her komutu işlerken hangi stratejiyi kullanacağını
    Evolution Strategy ile öğrenir ve optimize eder.
    """

    OLLAMA_URL = "http://localhost:11434"
    MODEL = os.getenv("JARVIS_MODEL", "mistral")

    def __init__(self):
        self.darwin = DarwinES(save_path="config/darwin_state.json")
        self.hf = get_hf_bridge(prefer_turkish=True)   # HuggingFace köprüsü
        self.session_start = time.time()
        self.command_count = 0
        self.context_memory: list = []
        self.MAX_CONTEXT = 10
        self._command_map = self._build_command_map()
        self._avg_response_ms: float = 0.0
        self._error_patterns: set = set()
        logger.info("[JARVIS] Motor başlatıldı. DARWIN-ES + HF Transformers aktif.")

    # ──────────────────── KOMUT HARİTASI ────────────────────

    def _build_command_map(self) -> Dict[str, Any]:
        """Sistem komutları için statik harita"""
        return {
            "saat": self._cmd_time,
            "tarih": self._cmd_date,
            "cpu": self._cmd_cpu,
            "ram": self._cmd_ram,
            "sistem": self._cmd_system,
            "ip": self._cmd_ip,
            "ping": self._cmd_ping,
            "dizin": self._cmd_listdir,
            "temizle": self._cmd_clear_context,
            "istatistik": self._cmd_darwin_stats,
            "reset": self._cmd_darwin_reset,
            "yardım": self._cmd_help,
            # ── HuggingFace komutları ──
            "özetle": self._cmd_hf_summarize,
            "çevir":  self._cmd_hf_translate,
            "duygu":  self._cmd_hf_sentiment,
            "sınıflandır": self._cmd_hf_classify,
            "hf durum": self._cmd_hf_status,
            "hf görevler": self._cmd_hf_tasks,
        }

    # ──────────────────── ANA İŞLEM ────────────────────

    async def process(self, user_input: str) -> Dict[str, Any]:
        """
        Kullanıcı girdisini işle.
        DARWIN-ES hangi stratejiyi kullanacağını seçer.
        """
        start_time = time.time()
        self.command_count += 1

        # DARWIN'dan strateji seç (Makale Figure 1, Adım 1)
        strategy_id, parent_idx = self.darwin.select_strategy()
        strategy_name = JARVIS_STRATEGIES[strategy_id]

        logger.debug(f"[DARWIN] Strateji seçildi: {strategy_id} ({strategy_name})")

        # Stratejiyi uygula (Makale Figure 1, Adım 2)
        response_text, success, quality = await self._apply_strategy(
            strategy_id, user_input
        )

        # Feedback gönder (Makale Figure 1, Adım 3)
        self.darwin.report_feedback(
            parent_idx=parent_idx,
            strategy_id=strategy_id,
            success=success,
            response_quality=quality,
        )

        # Bağlam güncelle
        self._update_context(user_input, response_text)

        elapsed = time.time() - start_time

        # Ortalama yanıt süresini güncelle (öz-gelişim için)
        self._avg_response_ms = (self._avg_response_ms * 0.9 + elapsed * 1000 * 0.1)

        return {
            "response": response_text,
            "strategy": {"id": strategy_id, "name": strategy_name},
            "success": success,
            "elapsed_ms": round(elapsed * 1000, 2),
            "generation": self.darwin.generation,
            "timestamp": datetime.now().isoformat(),
        }

    # ──────────────────── STRATEJİ UYGULAYICI ────────────────────

    async def _apply_strategy(self, strategy_id: int, user_input: str):
        """
        DARWIN'ın seçtiği stratejiyi uygula.
        Returns: (response_text, success, quality_score)
        """
        input_lower = user_input.strip().lower()

        # Önce statik komut kontrolü (hızlı yol)
        for keyword, handler in self._command_map.items():
            if input_lower.startswith(keyword):
                try:
                    result = await handler(user_input)
                    return result, True, 1.0
                except Exception as e:
                    logger.error(f"Komut hatası ({keyword}): {e}")
                    return f"Hata: {e}", False, 0.0

        # DARWIN strateji rotası
        try:
            if strategy_id == 0:   # direct_command
                return await self._strategy_direct(input_lower)

            elif strategy_id == 2:  # llm_inference
                return await self._strategy_llm(user_input)

            elif strategy_id == 3:  # cached_response
                cached = self._check_cache(input_lower)
                if cached:
                    return cached, True, 0.9
                return await self._strategy_llm(user_input)

            elif strategy_id == 4:  # pattern_match
                result = self._pattern_match(input_lower)
                if result:
                    return result, True, 0.85
                return await self._strategy_llm(user_input)

            elif strategy_id == 5:  # semantic_search
                context_result = self._search_context(input_lower)
                if context_result:
                    return context_result, True, 0.8
                return await self._strategy_llm(user_input)

            elif strategy_id == 12:  # memory_retrieve
                memory = self._get_relevant_memory(input_lower)
                prompt = f"Önceki bağlam: {memory}\n\nSoru: {user_input}"
                return await self._strategy_llm(prompt)

            # ── HuggingFace Transformers stratejileri ──────────────────────
            elif strategy_id == 15:  # hf_pipeline — otomatik görev seçimi
                result = await self.hf.smart_query(user_input)
                if result:
                    return result, True, 0.92
                return await self._strategy_llm(user_input)

            elif strategy_id == 16:  # hf_text_generation
                r = await self.hf.run_task("text-generation", user_input)
                if r.success:
                    return str(r.output), True, 0.88
                return await self._strategy_llm(user_input)

            elif strategy_id == 17:  # hf_zero_shot
                r = await self.hf.run_task("zero-shot-classification", user_input)
                if r.success:
                    return f"Kategori: {r.output}", True, 0.85
                return await self._strategy_llm(user_input)

            elif strategy_id == 18:  # hf_sentiment
                r = await self.hf.run_task("text-classification", user_input)
                if r.success:
                    return f"Duygu analizi: {r.output}", True, 0.85
                return await self._strategy_llm(user_input)

            elif strategy_id == 19:  # hf_summarize
                r = await self.hf.run_task("summarization", user_input)
                if r.success:
                    return f"Özet: {r.output}", True, 0.90
                return await self._strategy_llm(user_input)
            # ──────────────────────────────────────────────────────────────

            else:
                return await self._strategy_llm(user_input)

        except Exception as e:
            logger.error(f"Strateji {strategy_id} hatası: {e}")
            # Fallback
            try:
                return await self._strategy_llm(user_input)
            except Exception:
                return "Bağlantı hatası. Ollama çalışıyor mu?", False, 0.0

    # ──────────────────── STRATEJİLER ────────────────────

    async def _strategy_direct(self, cmd: str):
        """Doğrudan sistem komutu"""
        if "ping" in cmd:
            return await self._cmd_ping(cmd)
        return await self._strategy_llm(cmd)

    async def _strategy_llm(self, user_input: str):
        """Ollama LLM inference"""
        system_prompt = (
            "Sen ZEKIYE adında Türkçe konuşan bir AI asistansın. "
            "Kısa, net ve yararlı yanıtlar ver. "
            "Teknik sorularda doğrudan cevap ver."
        )

        messages = [{"role": "system", "content": system_prompt}]

        # Bağlam ekle
        for ctx in self.context_memory[-4:]:
            messages.append({"role": "user", "content": ctx["user"]})
            messages.append({"role": "assistant", "content": ctx["assistant"]})

        messages.append({"role": "user", "content": user_input})

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.OLLAMA_URL}/api/chat",
                json={"model": self.MODEL, "messages": messages, "stream": False},
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["message"]["content"]
            return text, True, 0.9

    def _check_cache(self, query: str) -> Optional[str]:
        """Basit string eşleşme önbelleği"""
        for ctx in self.context_memory:
            if query in ctx["user"].lower():
                return f"[Önbellekten] {ctx['assistant']}"
        return None

    def _pattern_match(self, query: str) -> Optional[str]:
        """Basit pattern eşleştirme"""
        patterns = {
            "merhaba": "Merhaba! Ben ZEKIYE. Nasıl yardımcı olabilirim?",
            "nasılsın": "İyiyim, teşekkürler! DARWIN-ES ile kendimi sürekli optimize ediyorum.",
            "adın ne": "Benim adım ZEKİYE. DARWIN Evolution Strategy ile güçlendirilmiş JARVIS sistemi.",
            "ne yapabilirsin": (
                "Sistem bilgisi, saat/tarih, network komutları, "
                "LLM tabanlı konuşma ve DARWIN-ES optimizasyonu yapabilirim."
            ),
        }
        for key, val in patterns.items():
            if key in query:
                return val
        return None

    def _search_context(self, query: str) -> Optional[str]:
        """Son bağlamda ilgili yanıt ara"""
        for ctx in reversed(self.context_memory):
            if any(word in ctx["user"].lower() for word in query.split() if len(word) > 3):
                return f"Önceki konuşmadan: {ctx['assistant']}"
        return None

    def _get_relevant_memory(self, query: str) -> str:
        if not self.context_memory:
            return "Bağlam yok."
        last = self.context_memory[-3:]
        return " | ".join([f"{c['user']}: {c['assistant'][:50]}" for c in last])

    def _update_context(self, user: str, assistant: str):
        self.context_memory.append({"user": user, "assistant": assistant})
        if len(self.context_memory) > self.MAX_CONTEXT:
            self.context_memory.pop(0)

    # ──────────────────── SİSTEM KOMUTLARI ────────────────────

    async def _cmd_time(self, _):
        now = datetime.now()
        return f"🕐 {now.strftime('%H:%M:%S')}", True, 1.0

    async def _cmd_date(self, _):
        now = datetime.now()
        return f"📅 {now.strftime('%d %B %Y, %A')}", True, 1.0

    async def _cmd_cpu(self, _):
        try:
            import psutil
            pct = psutil.cpu_percent(interval=0.5)
            freq = psutil.cpu_freq()
            cores = psutil.cpu_count()
            freq_str = f"{freq.current:.0f} MHz" if freq else "N/A"
            return f"🖥️  CPU: {pct}% | {cores} çekirdek | {freq_str}", True, 1.0
        except ImportError:
            return "psutil kurulu değil. `pip install psutil` çalıştırın.", False, 0.2

    async def _cmd_ram(self, _):
        try:
            import psutil
            mem = psutil.virtual_memory()
            used_gb = mem.used / 1e9
            total_gb = mem.total / 1e9
            return f"🧠 RAM: {mem.percent}% | {used_gb:.1f}/{total_gb:.1f} GB", True, 1.0
        except ImportError:
            return "psutil kurulu değil.", False, 0.2

    async def _cmd_system(self, _):
        try:
            import psutil
            cpu = psutil.cpu_percent(interval=0.3)
            mem = psutil.virtual_memory()
            uptime = time.time() - psutil.boot_time()
            hours = int(uptime // 3600)
            minutes = int((uptime % 3600) // 60)
            return (
                f"⚙️  Sistem Durumu\n"
                f"OS: {platform.system()} {platform.release()}\n"
                f"CPU: {cpu}% | RAM: {mem.percent}%\n"
                f"Uptime: {hours}s {minutes}dk\n"
                f"DARWIN Nesil: {self.darwin.generation}"
            ), True, 1.0
        except ImportError:
            return (
                f"OS: {platform.system()} {platform.release()}\n"
                f"DARWIN Nesil: {self.darwin.generation}"
            ), True, 0.7

    async def _cmd_ip(self, _):
        try:
            import socket
            hostname = socket.gethostname()
            local_ip = socket.gethostbyname(hostname)
            return f"🌐 Hostname: {hostname}\nYerel IP: {local_ip}", True, 1.0
        except Exception as e:
            return f"IP alınamadı: {e}", False, 0.3

    async def _cmd_ping(self, cmd: str):
        parts = cmd.split()
        host = parts[1] if len(parts) > 1 else "8.8.8.8"
        param = "-n" if platform.system().lower() == "windows" else "-c"
        try:
            result = subprocess.run(
                ["ping", param, "3", host],
                capture_output=True, text=True, timeout=10
            )
            out = result.stdout.strip()[-300:]
            return f"📡 Ping {host}:\n{out}", True, 1.0
        except Exception as e:
            return f"Ping hatası: {e}", False, 0.2

    async def _cmd_listdir(self, cmd: str):
        parts = cmd.split()
        path = parts[1] if len(parts) > 1 else "."
        try:
            items = list(Path(path).iterdir())
            files = [f.name for f in items if f.is_file()][:15]
            dirs = [f"📁 {d.name}" for d in items if d.is_dir()][:10]
            result = "\n".join(dirs + files)
            return f"📂 {path}:\n{result}", True, 1.0
        except Exception as e:
            return f"Dizin hatası: {e}", False, 0.2

    async def _cmd_clear_context(self, _):
        self.context_memory.clear()
        return "🗑️  Bağlam belleği temizlendi.", True, 1.0

    async def _cmd_darwin_stats(self, _):
        stats = self.darwin.get_stats()
        lines = [
            f"🧬 DARWIN-ES İstatistikleri",
            f"Nesil: {stats['generation']} | Toplam değerlendirme: {stats['total_evaluations']}",
            f"Parametreler: µ={stats['mu']}, λ={stats['lambda']}",
            "",
            "🏆 En iyi stratejiler:",
        ]
        for s in stats["top_strategies"][:5]:
            lines.append(f"  [{s['id']}] {s['name']}: kullanım={s['usage_share']}, başarı={s['success_rate']}")
        return "\n".join(lines), True, 1.0

    async def _cmd_darwin_reset(self, _):
        self.darwin.reset()
        return "🔄 DARWIN-ES sıfırlandı. Yeni evrim başladı.", True, 1.0

    async def _cmd_hf_summarize(self, cmd: str):
        """Metin özetleme — BART/T5"""
        text = cmd.replace("özetle", "").strip()
        if len(text) < 30:
            return "⚠️  Özetlenecek metin çok kısa (en az 30 karakter).", False, 0.3
        r = await self.hf.run_task("summarization", text)
        if r.success:
            model_short = r.model_name.split("/")[-1]
            return f"📝 Özet ({model_short}):\n{r.output}\n[{r.elapsed_ms:.0f}ms]", True, 1.0
        return f"HF özetleme hatası: {r.error}", False, 0.2

    async def _cmd_hf_translate(self, cmd: str):
        """Türkçe → İngilizce çeviri"""
        text = cmd.replace("çevir", "").strip()
        if not text:
            return "⚠️  Çevrilecek metin girin. Örnek: çevir Merhaba dünya", False, 0.3
        r = await self.hf.run_task("translation", text)
        if r.success:
            return f"🌐 Çeviri (TR→EN):\n{r.output}\n[{r.elapsed_ms:.0f}ms]", True, 1.0
        return f"HF çeviri hatası: {r.error}", False, 0.2

    async def _cmd_hf_sentiment(self, cmd: str):
        """Duygu analizi"""
        text = cmd.replace("duygu", "").strip()
        if not text:
            return "⚠️  Analiz edilecek metin girin. Örnek: duygu Bu ürün harika!", False, 0.3
        r = await self.hf.run_task("text-classification", text)
        if r.success:
            return f"💬 Duygu Analizi:\n{r.output}\n[{r.elapsed_ms:.0f}ms]", True, 1.0
        return f"HF duygu hatası: {r.error}", False, 0.2

    async def _cmd_hf_classify(self, cmd: str):
        """Sıfır-atış metin sınıflandırma"""
        text = cmd.replace("sınıflandır", "").strip()
        if not text:
            return "⚠️  Sınıflandırılacak metin girin.", False, 0.3
        r = await self.hf.run_task("zero-shot-classification", text)
        if r.success:
            return f"🏷️  Sınıf:\n{r.output}\n[{r.elapsed_ms:.0f}ms]", True, 1.0
        return f"HF sınıflandırma hatası: {r.error}", False, 0.2

    async def _cmd_hf_status(self, _):
        """HuggingFace bridge durum raporu"""
        status = self.hf.get_status()
        lines = [
            "🤗 HuggingFace Transformers Durumu",
            f"Kullanılabilir: {'✓' if status['available'] else '✗ (pip install transformers)'}",
            f"Device: {status['device']}",
            f"Yüklü pipeline: {status['loaded_pipelines']}",
            f"Cache: {status['cache_dir']}",
            f"Türkçe öncelik: {'Evet' if status['prefer_turkish'] else 'Hayır'}",
        ]
        if status['loaded_details']:
            lines.append("\nYüklü pipeline'lar:")
            for p in status['loaded_details']:
                lines.append(f"  • {p['task']}: {p['model']} ({p['load_time_s']}s)")
        return "\n".join(lines), True, 1.0

    async def _cmd_hf_tasks(self, _):
        """Desteklenen HF görevleri listesi"""
        tasks = self.hf.list_supported_tasks()
        lines = ["🤗 Desteklenen HuggingFace Görevleri:\n"]
        for task, desc in tasks.items():
            lines.append(f"  {task:<35} → {desc}")
        lines.append("\nKullanım: özetle <metin> | çevir <metin> | duygu <metin>")
        return "\n".join(lines), True, 1.0

    async def _cmd_help(self, _):
        return (
            "📖 ZEKİYE Komutları:\n"
            "  saat / tarih    - Sistem zamanı\n"
            "  cpu / ram       - Sistem kaynakları\n"
            "  sistem          - Genel durum\n"
            "  ip              - Ağ bilgisi\n"
            "  ping <host>     - Ağ testi\n"
            "  dizin <yol>     - Dizin listesi\n"
            "  temizle         - Bağlam sıfırla\n"
            "  istatistik      - DARWIN-ES raporu\n"
            "  reset           - DARWIN sıfırla\n"
            "  ── HuggingFace ──────────────────\n"
            "  özetle <metin>  - BART özetleme\n"
            "  çevir <metin>   - TR→EN çeviri\n"
            "  duygu <metin>   - Duygu analizi\n"
            "  sınıflandır <metin> - Kategori\n"
            "  hf durum        - HF bridge durumu\n"
            "  hf görevler     - HF görev listesi\n"
            "  ────────────────────────────────\n"
            "  <herhangi bir şey> - LLM yanıtı"
        ), True, 1.0
