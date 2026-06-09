"""
DARWIN Evolution Strategy Engine
Kaynak: "DARWIN: Survival of the Fittest Fuzzing Mutators" (Jauernig et al., 2022)
JARVIS adaptasyonu: Komut stratejisi optimizasyonu için (µ+λ)-ES algoritması

Orijinal makale: arXiv:2210.11783v1
"""

import random
import math
import time
import json
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("DARWIN_ES")


# ─────────────────────────────────────────────
#  KOMUT STRATEJİLERİ (mutation operators analog)
# ─────────────────────────────────────────────
JARVIS_STRATEGIES = {
    0:  "direct_command",          # Doğrudan komut çalıştır
    1:  "context_lookup",          # Bağlam veritabanında ara
    2:  "llm_inference",           # Ollama LLM kullan
    3:  "cached_response",         # Önbellekten yanıt ver
    4:  "pattern_match",           # Regex/pattern eşleştir
    5:  "semantic_search",         # Anlamsal arama
    6:  "multi_step_plan",         # Çok adımlı plan yap
    7:  "tool_call",               # Araç/plugin çağır
    8:  "clarification_request",   # Açıklama iste
    9:  "fallback_response",       # Yedek yanıt
    10: "knowledge_base_query",    # Bilgi tabanı sorgusu
    11: "system_command",          # Sistem komutu çalıştır
    12: "memory_retrieve",         # Bellek geri çağır
    13: "composite_strategy",      # Birden fazla strateji birleştir
    14: "adaptive_response",       # Bağlama göre adapte ol
    # ── HuggingFace Transformers stratejileri (DeepWiki entegrasyonu) ──
    15: "hf_pipeline",             # HF Pipeline API (summarization, qa, translation...)
    16: "hf_text_generation",      # HF AutoModel ile metin üretimi
    17: "hf_zero_shot",            # HF sıfır-atış sınıflandırma
    18: "hf_sentiment",            # HF duygu analizi
    19: "hf_summarize",            # HF özetleme (BART/T5)
}

NUM_STRATEGIES = len(JARVIS_STRATEGIES)  # 20 strateji (15 orijinal + 5 HF)


@dataclass
class Individual:
    """
    ES bireyi - strateji seçim vektörü (binary encoding)
    Makale Bölüm IV-C: Binary vector encoding, her eleman 0 veya 1
    """
    genes: List[int]           # binary vektör, 1 = strateji aktif
    fitness: float = 0.0       # fitness skoru (başarı oranı)
    use_count: int = 0         # kaç kez kullanıldı
    success_count: int = 0     # kaç kez başarılı oldu
    creation_time: float = field(default_factory=time.time)

    def active_strategies(self) -> List[int]:
        """Aktif strateji ID'lerini döndür"""
        return [i for i, g in enumerate(self.genes) if g == 1]

    def select_strategy(self) -> int:
        """Aktif stratejiler arasından rastgele seç"""
        active = self.active_strategies()
        if not active:
            return random.randint(0, NUM_STRATEGIES - 1)
        return random.choice(active)

    def to_dict(self) -> dict:
        return {
            "genes": self.genes,
            "fitness": self.fitness,
            "use_count": self.use_count,
            "success_count": self.success_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Individual":
        ind = cls(genes=d["genes"])
        ind.fitness = d.get("fitness", 0.0)
        ind.use_count = d.get("use_count", 0)
        ind.success_count = d.get("success_count", 0)
        return ind


class DarwinES:
    """
    (µ+λ)-ES tabanlı JARVIS strateji optimizasyon motoru

    Makale parametreleri:
        µ = 5  (parent sayısı)
        λ = 4  (her parent için child sayısı)

    Fitness fonksiyonu:
        f(x) = başarılı yanıt sayısı / toplam deneme (makale Eq. 1 analog)
    """

    MU  = 5   # parent sayısı
    LAMBDA = 4   # child sayısı per parent

    def __init__(self, save_path: str = "config/darwin_state.json"):
        self.save_path = Path(save_path)
        self.parents: List[Individual] = []
        self.generation: int = 0
        self.total_evaluations: int = 0
        self.history: List[Dict] = []

        # İstatistikler
        self.strategy_usage: Dict[int, int] = {i: 0 for i in range(NUM_STRATEGIES)}
        self.strategy_success: Dict[int, int] = {i: 0 for i in range(NUM_STRATEGIES)}

        self._load_or_init()

    # ──────────────────── INIT ────────────────────

    def _load_or_init(self):
        """Kayıtlı durum varsa yükle, yoksa sıfırdan başlat"""
        if self.save_path.exists():
            try:
                with open(self.save_path) as f:
                    state = json.load(f)
                self.parents = [Individual.from_dict(p) for p in state["parents"]]
                self.generation = state.get("generation", 0)
                self.total_evaluations = state.get("total_evaluations", 0)
                self.strategy_usage = {int(k): v for k, v in state.get("strategy_usage", {}).items()}
                self.strategy_success = {int(k): v for k, v in state.get("strategy_success", {}).items()}
                logger.info(f"[DARWIN] Durum yüklendi. Nesil: {self.generation}")
                return
            except Exception as e:
                logger.warning(f"[DARWIN] Durum yüklenemedi: {e}, sıfırlanıyor")

        self._initialize_population()

    def _initialize_population(self):
        """
        Makale Algoritma 2, Satır 1:
        µ farklı parent çözümü başlat (rastgele binary vektörler)
        En az 1 gen aktif olacak şekilde
        """
        self.parents = []
        for _ in range(self.MU):
            genes = [random.randint(0, 1) for _ in range(NUM_STRATEGIES)]
            # En az 1 strateji aktif olsun
            if sum(genes) == 0:
                genes[random.randint(0, NUM_STRATEGIES - 1)] = 1
            self.parents.append(Individual(genes=genes))

        logger.info(f"[DARWIN] Popülasyon başlatıldı. µ={self.MU}, λ={self.LAMBDA}")

    # ──────────────────── PERTURBATION ────────────────────

    def _perturb(self, parent: Individual) -> Individual:
        """
        Makale Bölüm IV-C, Figure 8(b):
        Binary vektör için bit-flip pertürbasyonu
        Rastgele seçilen 1 bit tersine çevrilir
        """
        new_genes = parent.genes.copy()
        flip_idx = random.randint(0, NUM_STRATEGIES - 1)
        new_genes[flip_idx] = 1 - new_genes[flip_idx]

        # Tüm genler 0 ise, flip'i geri al ve farklı bir strateji aktifleştir
        if sum(new_genes) == 0:
            new_genes[flip_idx] = 1
            new_genes[random.randint(0, NUM_STRATEGIES - 1)] = 1

        child = Individual(genes=new_genes)
        return child

    # ──────────────────── ANA DÖNGÜ ────────────────────

    def select_strategy(self) -> Tuple[int, int]:
        """
        Makale Algoritma 2, Satır 4:
        Aktif parentlardan biri seçilir, onun aktif stratejilerinden biri uygulanır
        Returns: (strategy_id, parent_index)
        """
        parent_idx = random.randint(0, len(self.parents) - 1)
        parent = self.parents[parent_idx]
        strategy_id = parent.select_strategy()
        self.strategy_usage[strategy_id] = self.strategy_usage.get(strategy_id, 0) + 1
        return strategy_id, parent_idx

    def report_feedback(self, parent_idx: int, strategy_id: int,
                        success: bool, response_quality: float = 0.5):
        """
        Makale Bölüm IV-D, Eq. 1 analog:
        Fitness = başarılı yanıt sayısı

        Adımlar (Makale Algoritma 2):
        1. Parent için λ child üret (pertürbasyonla)
        2. Her child fitness'ını tahmin et
        3. En iyi çözümü yeni parent olarak seç
        """
        parent = self.parents[parent_idx]
        parent.use_count += 1
        if success:
            parent.success_count += 1
            self.strategy_success[strategy_id] = self.strategy_success.get(strategy_id, 0) + 1

        # Fitness güncelle
        if parent.use_count > 0:
            parent.fitness = parent.success_count / parent.use_count

        self.total_evaluations += 1

        # Yeterli veri toplandıysa evrim adımı yap
        if self.total_evaluations % (self.LAMBDA * self.MU) == 0:
            self._evolution_step(parent_idx)

        # Periyodik kaydet
        if self.total_evaluations % 50 == 0:
            self.save_state()

    def _evolution_step(self, parent_idx: int):
        """
        Makale Algoritma 2, Satır 4-6:
        1. Parent'tan λ child üret
        2. En iyi çözümü seç (parent dahil)
        3. Yeni parent olarak ata
        """
        parent = self.parents[parent_idx]

        # λ child üret
        children = [self._perturb(parent) for _ in range(self.LAMBDA)]

        # Her child'a fitness skoru tahmin et (parent fitness transfer)
        for child in children:
            # Yeni child başlangıçta parent fitness'ının %80'i ile başlar
            child.fitness = parent.fitness * 0.8

        # (µ+λ)-ES: parent + children arasından en iyi seç
        candidates = [parent] + children
        best = max(candidates, key=lambda x: x.fitness)

        # Eğer child kazandıysa parent'ı güncelle
        if best is not parent:
            best.use_count = max(1, parent.use_count // 2)
            best.success_count = int(best.use_count * best.fitness)
            self.parents[parent_idx] = best
            logger.debug(f"[DARWIN] Nesil {self.generation}: Parent {parent_idx} evrildi. "
                        f"Aktif stratejiler: {best.active_strategies()}")

        self.generation += 1

        # Nesil logla
        self.history.append({
            "generation": self.generation,
            "parent_idx": parent_idx,
            "best_fitness": best.fitness,
            "active_strategies": best.active_strategies(),
            "timestamp": time.time(),
        })

        # History sınırla (son 1000 nesil)
        if len(self.history) > 1000:
            self.history = self.history[-1000:]

    # ──────────────────── STATİSTİK ────────────────────

    def get_probability_distribution(self) -> Dict[int, float]:
        """
        Makale Figure 1, Adım 4:
        Güncel strateji olasılık dağılımını döndür
        """
        total_usage = sum(self.strategy_usage.values()) or 1
        distribution = {}
        for i in range(NUM_STRATEGIES):
            usage = self.strategy_usage.get(i, 0)
            distribution[i] = usage / total_usage
        return distribution

    def get_active_strategies_summary(self) -> List[Dict]:
        """Tüm parent'lardaki aktif stratejilerin özeti"""
        summary = []
        for idx, parent in enumerate(self.parents):
            active = parent.active_strategies()
            summary.append({
                "parent_id": idx,
                "fitness": round(parent.fitness, 4),
                "active_strategies": [
                    {"id": sid, "name": JARVIS_STRATEGIES[sid]}
                    for sid in active
                ],
                "use_count": parent.use_count,
                "success_rate": f"{parent.fitness * 100:.1f}%",
            })
        return summary

    def get_best_strategy(self) -> int:
        """En yüksek başarı oranına sahip stratejiyi döndür"""
        best_id = 0
        best_rate = 0.0
        for sid, usage in self.strategy_usage.items():
            if usage > 0:
                rate = self.strategy_success.get(sid, 0) / usage
                if rate > best_rate:
                    best_rate = rate
                    best_id = sid
        return best_id

    def get_stats(self) -> Dict:
        """Genel istatistik raporu"""
        dist = self.get_probability_distribution()
        top_strategies = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:5]

        return {
            "generation": self.generation,
            "total_evaluations": self.total_evaluations,
            "mu": self.MU,
            "lambda": self.LAMBDA,
            "num_strategies": NUM_STRATEGIES,
            "top_strategies": [
                {
                    "id": sid,
                    "name": JARVIS_STRATEGIES[sid],
                    "usage_share": f"{prob * 100:.1f}%",
                    "success_rate": f"{(self.strategy_success.get(sid, 0) / max(self.strategy_usage.get(sid, 1), 1)) * 100:.1f}%",
                }
                for sid, prob in top_strategies
            ],
            "parents": self.get_active_strategies_summary(),
        }

    # ──────────────────── PERSIST ────────────────────

    def save_state(self):
        """Durum kaydet"""
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "generation": self.generation,
            "total_evaluations": self.total_evaluations,
            "parents": [p.to_dict() for p in self.parents],
            "strategy_usage": self.strategy_usage,
            "strategy_success": self.strategy_success,
            "history": self.history[-100:],
            "saved_at": time.time(),
        }
        with open(self.save_path, "w") as f:
            json.dump(state, f, indent=2)

    def reset(self):
        """Sıfırla"""
        if self.save_path.exists():
            self.save_path.unlink()
        self.history = []
        self.strategy_usage = {i: 0 for i in range(NUM_STRATEGIES)}
        self.strategy_success = {i: 0 for i in range(NUM_STRATEGIES)}
        self.generation = 0
        self.total_evaluations = 0
        self._initialize_population()
        logger.info("[DARWIN] Sıfırlandı.")
