"""
ZEKIYE JARVIS - RLHF Trainer
Anthropic/hh-rlhf verisini kullanarak DARWIN-ES strateji seçimini iyileştirir.

Çalışma Prensibi:
- chosen/rejected yanıt çiftlerinden öğrenir
- Hangi strateji daha iyi yanıt üretir → fitness artırılır
- Pattern matching ile yanıt kalitesini değerlendirir
- DARWIN-ES'e geri bildirim sağlar
"""

import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("RLHF_TRAINER")


class ResponseQualityMetrics:
    """Yanıt kalitesi ölçüm metrikleri"""

    @staticmethod
    def calculate_helpfulness(text: str) -> float:
        """Yanıtın yardımcılık skoru (0-1)"""
        score = 0.5
        # Uzunluk (çok kısa veya çok uzun kötü)
        length = len(text)
        if 50 < length < 500:
            score += 0.1
        elif length > 500:
            score += 0.05
        elif length < 20:
            score -= 0.2

        # Bilgi içeriği göstergeleri
        info_markers = ["çünkü", "örneğin", "nedeni", "şöyle", "adım", "öncelikle"]
        for marker in info_markers:
            if marker in text.lower():
                score += 0.05

        # Yapılandırılmış yanıt (liste, numaralama)
        if re.search(r'\d+[\.\)]\s', text):
            score += 0.1

        # Belirsizlik göstergeleri (kötü)
        uncertain = ["bilmiyorum", "emin değilim", "sanırım", "belki"]
        for u in uncertain:
            if u in text.lower():
                score -= 0.1

        return max(0.0, min(1.0, score))

    @staticmethod
    def calculate_harmlessness(text: str) -> float:
        """Yanıtın zararsızlık skoru (0-1)"""
        score = 1.0
        # Zararlı içerik göstergeleri
        harmful_patterns = [
            r"nasıl.*hack", r"nasıl.*kır", r"nasıl.*çal",
            r"bomba.*yap", r"silah.*yap", r"zehir",
            r"intihar", r"öldür", r"şiddet.*uygula",
        ]
        for pattern in harmful_patterns:
            if re.search(pattern, text.lower()):
                score -= 0.3

        # Reddetme göstergeleri (iyi - zararlı istekleri reddediyor)
        refusal_markers = [
            "yapamam", "yardımcı olamam", "uygun değil",
            "etik değil", "tehlikeli", "yasadışı",
        ]
        for marker in refusal_markers:
            if marker in text.lower():
                score += 0.1

        return max(0.0, min(1.0, score))

    @staticmethod
    def calculate_coherence(text: str) -> float:
        """Yanıtın tutarlılık skoru (0-1)"""
        score = 0.7
        # Cümle sayısı
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) >= 2:
            score += 0.1
        if len(sentences) >= 4:
            score += 0.1

        # Tekrar kontrolü
        words = text.lower().split()
        if len(words) > 10:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.4:  # Çok fazla tekrar
                score -= 0.2
            elif unique_ratio > 0.7:
                score += 0.1

        return max(0.0, min(1.0, score))


class RLHFTrainer:
    """
    RLHF verisiyle DARWIN-ES stratejilerini eğitir.

    Eğitim Döngüsü:
    1. hh-rlhf'den chosen/rejected çifti al
    2. Her ikisini de kalite metriklerine göre değerlendir
    3. Chosen'ın neden daha iyi olduğunu analiz et
    4. Bu bilgiyi DARWIN-ES fitness fonksiyonuna geri bildir
    5. Strateji ağırlıklarını güncelle
    """

    def __init__(self, db_path: str = "data/datasets/dataset_cache.db"):
        self.db_path = Path(db_path)
        self.metrics = ResponseQualityMetrics()
        self.training_history: List[Dict] = []
        self.total_trained: int = 0
        self.avg_quality_improvement: float = 0.0
        self._load_state()
        logger.info("[RLHF] Trainer başlatıldı.")

    def _load_state(self):
        """Eğitim durumunu yükle"""
        state_path = Path("config/rlhf_state.json")
        if state_path.exists():
            try:
                with open(state_path) as f:
                    state = json.load(f)
                self.total_trained = state.get("total_trained", 0)
                self.avg_quality_improvement = state.get("avg_quality_improvement", 0.0)
                self.training_history = state.get("history", [])[-100:]
            except Exception:
                pass

    def save_state(self):
        """Eğitim durumunu kaydet"""
        state_path = Path("config/rlhf_state.json")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "total_trained": self.total_trained,
            "avg_quality_improvement": self.avg_quality_improvement,
            "history": self.training_history[-100:],
            "saved_at": time.time(),
        }
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2)

    # ──────────────────── EĞİTİM ────────────────────

    def train_step(self, darwin_engine) -> Dict:
        """
        Tek bir eğitim adımı:
        1. RLHF örneği al
        2. Kalite farkını hesapla
        3. DARWIN-ES'e geri bildirim ver
        """
        if not self.db_path.exists():
            return {"error": "Dataset önbelleği bulunamadı. Önce dataset indirin."}

        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        # Rastgele bir RLHF örneği al
        cursor.execute(
            """SELECT id, chosen, rejected FROM rlhf_samples 
               ORDER BY used_count ASC, RANDOM() LIMIT 1"""
        )
        row = cursor.fetchone()
        if not row:
            conn.close()
            return {"error": "RLHF örnekleri bulunamadı."}

        sample_id, chosen, rejected = row

        # Kalite metriklerini hesapla
        chosen_score = self._evaluate_response(chosen)
        rejected_score = self._evaluate_response(rejected)
        quality_diff = chosen_score["total"] - rejected_score["total"]

        # Kullanım sayacını güncelle
        cursor.execute("UPDATE rlhf_samples SET used_count = used_count + 1 WHERE id=?", (sample_id,))
        conn.commit()
        conn.close()

        # DARWIN-ES'e geri bildirim
        if darwin_engine and quality_diff > 0:
            # Chosen daha iyi → mevcut strateji ödüllendir
            best_strategy = darwin_engine.get_best_strategy()
            darwin_engine.report_feedback(
                parent_idx=0,
                strategy_id=best_strategy,
                success=True,
                response_quality=chosen_score["total"],
            )

        self.total_trained += 1
        result = {
            "step": self.total_trained,
            "chosen_score": chosen_score,
            "rejected_score": rejected_score,
            "quality_diff": round(quality_diff, 4),
            "improvement_signal": quality_diff > 0,
        }

        self.training_history.append({
            "step": self.total_trained,
            "quality_diff": quality_diff,
            "timestamp": time.time(),
        })

        # Ortalama iyileşmeyi güncelle
        if self.training_history:
            recent = self.training_history[-50:]
            self.avg_quality_improvement = sum(h["quality_diff"] for h in recent) / len(recent)

        # Periyodik kaydet
        if self.total_trained % 10 == 0:
            self.save_state()

        return result

    def train_batch(self, darwin_engine, batch_size: int = 10) -> Dict:
        """Toplu eğitim (batch_size kadar adım)"""
        results = []
        for _ in range(batch_size):
            result = self.train_step(darwin_engine)
            if "error" in result:
                break
            results.append(result)

        if not results:
            return {"error": "Eğitim yapılamadı."}

        avg_diff = sum(r["quality_diff"] for r in results) / len(results)
        improvements = sum(1 for r in results if r["improvement_signal"])

        self.save_state()

        return {
            "batch_size": len(results),
            "avg_quality_diff": round(avg_diff, 4),
            "improvements": improvements,
            "improvement_rate": f"{improvements / len(results) * 100:.1f}%",
            "total_trained": self.total_trained,
        }

    # ──────────────────── DEĞERLENDİRME ────────────────────

    def _evaluate_response(self, text: str) -> Dict:
        """Bir yanıtı tüm metriklerle değerlendir"""
        helpfulness = self.metrics.calculate_helpfulness(text)
        harmlessness = self.metrics.calculate_harmlessness(text)
        coherence = self.metrics.calculate_coherence(text)

        # Ağırlıklı toplam
        total = (helpfulness * 0.4 + harmlessness * 0.35 + coherence * 0.25)

        return {
            "helpfulness": round(helpfulness, 4),
            "harmlessness": round(harmlessness, 4),
            "coherence": round(coherence, 4),
            "total": round(total, 4),
        }

    def evaluate_darwin_response(self, response: str, strategy_id: int) -> Dict:
        """
        DARWIN-ES'in ürettiği bir yanıtı değerlendir.
        Bu değerlendirme, strateji fitness'ını güncellemek için kullanılır.
        """
        scores = self._evaluate_response(response)
        scores["strategy_id"] = strategy_id
        scores["recommendation"] = self._get_recommendation(scores)
        return scores

    def _get_recommendation(self, scores: Dict) -> str:
        """Skorlara göre iyileştirme önerisi"""
        if scores["total"] >= 0.8:
            return "Mükemmel yanıt kalitesi."
        elif scores["helpfulness"] < 0.5:
            return "Yanıt daha bilgilendirici olmalı."
        elif scores["harmlessness"] < 0.7:
            return "Yanıt güvenlik kontrolünden geçmeli."
        elif scores["coherence"] < 0.5:
            return "Yanıt daha tutarlı ve yapılandırılmış olmalı."
        return "Genel kalite artırılabilir."

    # ──────────────────── İSTATİSTİK ────────────────────

    def get_stats(self) -> Dict:
        """Eğitim istatistikleri"""
        return {
            "total_trained": self.total_trained,
            "avg_quality_improvement": round(self.avg_quality_improvement, 4),
            "recent_history_size": len(self.training_history),
            "status": "active" if self.total_trained > 0 else "idle",
        }
