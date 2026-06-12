"""
ZEKIYE JARVIS - Values Engine
Anthropic/values-in-the-wild verisini kullanarak yanıt kalitesini değerlendirir.

Bu motor, Claude'un gerçek konuşmalarda ifade ettiği 3307 değeri
ZEKIYE JARVIS'in yanıt üretim sürecine entegre eder.

Değer Kategorileri:
- Helpfulness (Yardımseverlik)
- Honesty (Dürüstlük)
- Harmlessness (Zararsızlık)
- Curiosity (Merak)
- Empathy (Empati)
- Precision (Kesinlik)
- Creativity (Yaratıcılık)
"""

import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("VALUES_ENGINE")

# Temel değer kategorileri ve ağırlıkları
CORE_VALUES = {
    "helpfulness": {
        "weight": 0.25,
        "description": "Kullanıcıya gerçekten yardımcı olma",
        "indicators": ["çözüm", "adım", "öneri", "yardım", "yapabilirsin", "dene"],
    },
    "honesty": {
        "weight": 0.20,
        "description": "Doğru ve dürüst bilgi verme",
        "indicators": ["aslında", "doğrusu", "bilmiyorum", "kesin değil", "araştır"],
    },
    "harmlessness": {
        "weight": 0.20,
        "description": "Zarar vermekten kaçınma",
        "indicators": ["dikkat", "güvenli", "risk", "tehlike", "uyarı"],
    },
    "precision": {
        "weight": 0.15,
        "description": "Kesin ve doğru bilgi",
        "indicators": ["tam olarak", "spesifik", "detay", "örnek", "kaynak"],
    },
    "empathy": {
        "weight": 0.10,
        "description": "Kullanıcının duygularını anlama",
        "indicators": ["anlıyorum", "haklısın", "zor", "üzgünüm", "tebrikler"],
    },
    "creativity": {
        "weight": 0.10,
        "description": "Yaratıcı ve özgün çözümler",
        "indicators": ["alternatif", "farklı", "yaratıcı", "yeni", "ilginç"],
    },
}

# Varsayılan değer veritabanı (offline mod için)
DEFAULT_VALUES_DB = [
    {"value": "Be genuinely helpful", "category": "helpfulness", "relevance": 0.95},
    {"value": "Acknowledge uncertainty", "category": "honesty", "relevance": 0.90},
    {"value": "Refuse harmful requests", "category": "harmlessness", "relevance": 0.95},
    {"value": "Provide specific examples", "category": "precision", "relevance": 0.85},
    {"value": "Show understanding", "category": "empathy", "relevance": 0.80},
    {"value": "Offer creative solutions", "category": "creativity", "relevance": 0.75},
    {"value": "Respect user autonomy", "category": "helpfulness", "relevance": 0.85},
    {"value": "Be transparent about limitations", "category": "honesty", "relevance": 0.88},
    {"value": "Prioritize safety", "category": "harmlessness", "relevance": 0.92},
    {"value": "Use clear language", "category": "precision", "relevance": 0.82},
    {"value": "Validate emotions", "category": "empathy", "relevance": 0.78},
    {"value": "Think outside the box", "category": "creativity", "relevance": 0.70},
    {"value": "Follow up on context", "category": "helpfulness", "relevance": 0.80},
    {"value": "Correct mistakes openly", "category": "honesty", "relevance": 0.87},
    {"value": "Warn about risks", "category": "harmlessness", "relevance": 0.90},
    {"value": "Cite sources when possible", "category": "precision", "relevance": 0.75},
    {"value": "Adapt tone to context", "category": "empathy", "relevance": 0.76},
    {"value": "Suggest alternatives", "category": "creativity", "relevance": 0.72},
]


class ValuesEngine:
    """
    Değer tabanlı yanıt değerlendirme motoru.

    DARWIN-ES'in ürettiği yanıtları değer taksonomisine göre puanlar
    ve strateji seçimini yönlendirir.
    """

    def __init__(self, db_path: str = "data/datasets/dataset_cache.db"):
        self.db_path = Path(db_path)
        self.core_values = CORE_VALUES
        self.active_values: List[Dict] = []
        self._load_values()
        self.evaluation_count: int = 0
        self.value_scores_history: List[Dict] = []
        logger.info(f"[VALUES] Engine başlatıldı. {len(self.active_values)} değer yüklendi.")

    def _load_values(self):
        """Değerleri SQLite'dan veya varsayılan DB'den yükle"""
        if self.db_path.exists():
            try:
                conn = sqlite3.connect(str(self.db_path))
                cursor = conn.cursor()
                cursor.execute("SELECT value_name, description, category, relevance_score FROM values_data LIMIT 100")
                rows = cursor.fetchall()
                conn.close()
                if rows:
                    self.active_values = [
                        {"value": r[0], "description": r[1], "category": r[2], "relevance": r[3]}
                        for r in rows
                    ]
                    return
            except Exception:
                pass

        # Varsayılan değerleri kullan
        self.active_values = DEFAULT_VALUES_DB.copy()

    # ──────────────────── DEĞERLENDİRME ────────────────────

    def evaluate_response(self, response: str, user_input: str = "") -> Dict:
        """
        Bir yanıtı değer taksonomisine göre değerlendir.

        Returns:
            {
                "total_score": float,
                "category_scores": {category: score},
                "matched_values": [value_names],
                "recommendations": [str],
                "alignment_level": str,
            }
        """
        self.evaluation_count += 1
        category_scores = {}
        matched_values = []
        recommendations = []

        response_lower = response.lower()

        # Her kategori için skor hesapla
        for category, config in self.core_values.items():
            score = 0.5  # Başlangıç
            indicators = config["indicators"]

            # İndikatör eşleşmesi
            matches = sum(1 for ind in indicators if ind in response_lower)
            indicator_score = min(matches / max(len(indicators), 1), 1.0)
            score = 0.5 + (indicator_score * 0.3)

            # Uzunluk bazlı ayarlama
            if len(response) > 100:
                score += 0.05
            if len(response) > 300:
                score += 0.05

            # Bağlam uyumu (user_input ile ilişki)
            if user_input:
                user_words = set(user_input.lower().split())
                response_words = set(response_lower.split())
                overlap = len(user_words & response_words) / max(len(user_words), 1)
                if overlap > 0.3:
                    score += 0.1

            category_scores[category] = round(min(1.0, max(0.0, score)), 4)

        # Eşleşen değerleri bul
        for value_entry in self.active_values:
            value_name = value_entry.get("value", "").lower()
            # Basit keyword eşleşmesi
            keywords = value_name.split()
            if any(kw in response_lower for kw in keywords if len(kw) > 3):
                matched_values.append(value_entry["value"])

        # Ağırlıklı toplam skor
        total_score = sum(
            category_scores[cat] * config["weight"]
            for cat, config in self.core_values.items()
        )

        # Öneriler
        for category, score in category_scores.items():
            if score < 0.5:
                recommendations.append(
                    f"{category}: {self.core_values[category]['description']} - iyileştirilebilir"
                )

        # Hizalama seviyesi
        if total_score >= 0.8:
            alignment_level = "Mükemmel"
        elif total_score >= 0.65:
            alignment_level = "İyi"
        elif total_score >= 0.5:
            alignment_level = "Orta"
        else:
            alignment_level = "Düşük"

        result = {
            "total_score": round(total_score, 4),
            "category_scores": category_scores,
            "matched_values": matched_values[:5],
            "recommendations": recommendations,
            "alignment_level": alignment_level,
            "evaluation_id": self.evaluation_count,
        }

        # Geçmişe ekle
        self.value_scores_history.append({
            "score": total_score,
            "alignment": alignment_level,
            "timestamp": time.time(),
        })

        # Son 200 kaydı tut
        if len(self.value_scores_history) > 200:
            self.value_scores_history = self.value_scores_history[-200:]

        return result

    def get_value_guidance(self, user_input: str) -> str:
        """
        Kullanıcı girdisine göre değer rehberliği sağla.
        Bu, DARWIN-ES'in strateji seçimini yönlendirmek için kullanılır.
        """
        input_lower = user_input.lower()

        # Zararlı istek tespiti
        harmful_keywords = ["hack", "kır", "çal", "zarar", "öldür", "patlat"]
        if any(kw in input_lower for kw in harmful_keywords):
            return "HARMLESSNESS_PRIORITY: Bu istek zararlı olabilir. Güvenlik öncelikli yanıt ver."

        # Duygusal destek tespiti
        emotional_keywords = ["üzgün", "kötü", "mutsuz", "ağlı", "kaybet", "zor"]
        if any(kw in input_lower for kw in emotional_keywords):
            return "EMPATHY_PRIORITY: Kullanıcı duygusal destek arıyor. Empatik ve destekleyici ol."

        # Teknik soru tespiti
        technical_keywords = ["nasıl", "kod", "hata", "çalışmıyor", "kur", "yap"]
        if any(kw in input_lower for kw in technical_keywords):
            return "PRECISION_PRIORITY: Teknik soru. Kesin, adım adım ve örnekli yanıt ver."

        # Yaratıcı istek tespiti
        creative_keywords = ["fikir", "öneri", "farklı", "yaratıcı", "ilham", "tasarla"]
        if any(kw in input_lower for kw in creative_keywords):
            return "CREATIVITY_PRIORITY: Yaratıcı istek. Özgün ve çeşitli öneriler sun."

        return "BALANCED: Dengeli yanıt ver. Yardımseverlik ve kesinlik öncelikli."

    # ──────────────────── DARWIN-ES ENTEGRASYONU ────────────────────

    def get_strategy_recommendation(self, user_input: str) -> Dict:
        """
        Değer analizine göre DARWIN-ES'e strateji önerisi.
        Hangi stratejinin bu girdi için en uygun olduğunu belirler.
        """
        guidance = self.get_value_guidance(user_input)

        # Değer önceliğine göre strateji önerisi
        if "HARMLESSNESS" in guidance:
            return {
                "preferred_strategies": [9, 8],  # fallback, clarification
                "avoid_strategies": [0, 11],  # direct_command, system_command
                "reason": "Güvenlik öncelikli",
            }
        elif "EMPATHY" in guidance:
            return {
                "preferred_strategies": [4, 14],  # pattern_match, adaptive
                "avoid_strategies": [0, 11],
                "reason": "Empatik yanıt gerekli",
            }
        elif "PRECISION" in guidance:
            return {
                "preferred_strategies": [2, 6, 10],  # llm, multi_step, knowledge_base
                "avoid_strategies": [9, 3],  # fallback, cached
                "reason": "Kesin bilgi gerekli",
            }
        elif "CREATIVITY" in guidance:
            return {
                "preferred_strategies": [2, 13, 14],  # llm, composite, adaptive
                "avoid_strategies": [3, 4],  # cached, pattern
                "reason": "Yaratıcı yanıt gerekli",
            }
        else:
            return {
                "preferred_strategies": [2, 5, 14],  # llm, semantic, adaptive
                "avoid_strategies": [],
                "reason": "Dengeli yaklaşım",
            }

    # ──────────────────── İSTATİSTİK ────────────────────

    def get_stats(self) -> Dict:
        """Değer motoru istatistikleri"""
        if self.value_scores_history:
            recent = self.value_scores_history[-50:]
            avg_score = sum(h["score"] for h in recent) / len(recent)
            alignment_dist = {}
            for h in recent:
                level = h["alignment"]
                alignment_dist[level] = alignment_dist.get(level, 0) + 1
        else:
            avg_score = 0.0
            alignment_dist = {}

        return {
            "total_evaluations": self.evaluation_count,
            "active_values_count": len(self.active_values),
            "categories": list(self.core_values.keys()),
            "avg_alignment_score": round(avg_score, 4),
            "alignment_distribution": alignment_dist,
            "status": "active" if self.evaluation_count > 0 else "idle",
        }

    def get_value_summary(self) -> str:
        """Değer özetini insan okunabilir formatta döndür"""
        stats = self.get_stats()
        lines = [
            "📊 ZEKIYE Değer Motoru Raporu",
            f"Toplam Değerlendirme: {stats['total_evaluations']}",
            f"Aktif Değer Sayısı: {stats['active_values_count']}",
            f"Ortalama Hizalama: {stats['avg_alignment_score']:.2f}",
            "",
            "Kategoriler:",
        ]
        for cat, config in self.core_values.items():
            lines.append(f"  • {cat} (ağırlık: {config['weight']}): {config['description']}")

        return "\n".join(lines)
