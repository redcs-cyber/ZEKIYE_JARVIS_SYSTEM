import asyncio
import logging
import time
from typing import Optional, Dict

import httpx

from skill_registry import SkillRegistry
from sandbox import Sandbox
from memory_engine import MemoryEngine
from core.self_improvement_engine import SelfImprovementEngine

logger = logging.getLogger("ENGINE")

OLLAMA_URL = "http://localhost:11434"

class Engine:
    """ZEKIYE JARVIS'in ana işlem motoru."""

    def __init__(self, darwin_es_engine):
        self.darwin = darwin_es_engine
        self.skill_registry = SkillRegistry()
        self.sandbox = Sandbox()
        self.memory_engine = MemoryEngine()
        self.self_improve_engine = SelfImprovementEngine(self.darwin, self)
        # Diğer başlangıç ayarları buraya gelecek

    async def process_input(self, user_input: str) -> str:
        # Gelen mesajı belleğe kaydet
        self.memory_engine.add_memory("chat_input", user_input, {"source": "telegram"})

        # Offline mod desteği için basit bir pattern matching ve cached response mekanizması
        # Ollama yoksa veya hata verirse devreye girecek
        if not self._is_ollama_available():
            response = self._pattern_match_offline(user_input)
            if response:
                self.memory_engine.add_memory("chat_output", response, {"strategy": "offline_pattern_match"})
                return response
            response = self._cached_response_offline(user_input)
            if response:
                self.memory_engine.add_memory("chat_output", response, {"strategy": "offline_cached_response"})
                return response

        # LLM'den yanıt al (şimdilik placeholder)
        # Gerçek entegrasyon burada yapılacak
        response = f"LLM yanıtı: {user_input}"
        self.memory_engine.add_memory("chat_output", response, {"strategy": "llm_inference"})
        return response

    def _is_ollama_available(self) -> bool:
        # Ollama'nın çalışıp çalışmadığını kontrol et
        try:
            r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=1)
            return r.status_code == 200
        except httpx.RequestError:
            return False

    def _pattern_match_offline(self, user_input: str) -> Optional[str]:
        # Basit offline pattern matching
        user_input_lower = user_input.lower()
        if "merhaba" in user_input_lower:
            return "Merhaba! Size nasıl yardımcı olabilirim?"
        if "saat kaç" in user_input_lower:
            return f"Şu an saat {time.strftime(\"%H:%M\")}."
        return None

    def _cached_response_offline(self, user_input: str) -> Optional[str]:
        # Basit offline cached response (örnek olarak)
        cached_responses = {
            "nasılsın": "İyiyim, teşekkür ederim. Siz nasılsınız?",
            "teşekkürler": "Rica ederim!"
        }
        return cached_responses.get(user_input.lower())

    async def start_self_improvement(self):
        await self.self_improve_engine.start_loop()

    def get_darwin_stats(self) -> Dict:
        # DARWIN-ES istatistiklerini döndür
        return {
            "total_evaluations": self.darwin.total_evaluations,
            "strategy_usage": self.darwin.strategy_usage,
            "strategy_success": self.darwin.strategy_success,
        }

    def get_active_strategies(self) -> Dict:
        # Aktif stratejileri döndür (şimdilik placeholder)
        return {"active_strategies": ["strategy_1", "strategy_2"]}
