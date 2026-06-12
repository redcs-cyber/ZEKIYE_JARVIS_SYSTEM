"""
ZEKIYE JARVIS - Anthropic Dataset Loader
HuggingFace üzerindeki Anthropic datasetlerini indirir ve yönetir.

Desteklenen Datasetler:
- Anthropic/hh-rlhf: 169K konuşma (helpful/harmless RLHF)
- Anthropic/values-in-the-wild: 3307 değer taksonomisi
- Anthropic/model-written-evals: Model değerlendirme soruları
"""

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Optional, Dict, List, Any

logger = logging.getLogger("DATASET_LOADER")

# Dataset konfigürasyonları
DATASET_REGISTRY = {
    "hh-rlhf": {
        "hf_name": "Anthropic/hh-rlhf",
        "description": "Helpful & Harmless RLHF eğitim verisi",
        "splits": ["train", "test"],
        "size": "169K konuşma",
        "columns": ["chosen", "rejected"],
    },
    "values-in-the-wild": {
        "hf_name": "Anthropic/values-in-the-wild",
        "description": "Claude'un ifade ettiği 3307 değer taksonomisi",
        "splits": ["train"],
        "size": "6.91K kayıt",
        "columns": ["value", "description", "category"],
    },
    "model-written-evals": {
        "hf_name": "Anthropic/model-written-evals",
        "description": "Model tarafından yazılmış değerlendirme soruları",
        "splits": ["train"],
        "size": "3.25K kayıt",
        "columns": ["question", "answer_matching_behavior", "answer_not_matching_behavior"],
    },
    "persuasion": {
        "hf_name": "Anthropic/persuasion",
        "description": "İkna/manipülasyon değerlendirme verisi",
        "splits": ["train"],
        "size": "3.94K kayıt",
        "columns": ["text", "label"],
    },
}


class AnthropicDatasetLoader:
    """
    Anthropic datasetlerini yönetir:
    - İndirme (HuggingFace datasets kütüphanesi)
    - Önbellek (SQLite)
    - DARWIN-ES motoruna besleme
    """

    def __init__(self, cache_dir: str = "data/datasets"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "dataset_cache.db"
        self._init_db()
        self._loaded_datasets: Dict[str, Any] = {}
        self._hf_available = self._check_hf_available()
        logger.info(f"[DATASET] Loader başlatıldı. HF: {'✓' if self._hf_available else '✗'}")

    def _check_hf_available(self) -> bool:
        """HuggingFace datasets kütüphanesi kurulu mu?"""
        try:
            import datasets
            return True
        except ImportError:
            return False

    def _init_db(self):
        """SQLite önbellek veritabanını başlat"""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS dataset_meta (
                name TEXT PRIMARY KEY,
                hf_name TEXT,
                downloaded_at REAL,
                num_rows INTEGER,
                size_bytes INTEGER,
                status TEXT DEFAULT 'pending'
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS rlhf_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT,
                chosen TEXT,
                rejected TEXT,
                category TEXT DEFAULT 'general',
                quality_score REAL DEFAULT 0.5,
                used_count INTEGER DEFAULT 0,
                created_at REAL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS values_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                value_name TEXT,
                description TEXT,
                category TEXT,
                frequency REAL DEFAULT 0.0,
                relevance_score REAL DEFAULT 0.5
            )
        """)
        conn.commit()
        conn.close()

    # ──────────────────── İNDİRME ────────────────────

    async def download_dataset(self, name: str, max_samples: int = 5000) -> Dict:
        """
        Dataset'i HuggingFace'den indir ve SQLite'a kaydet.
        max_samples: Bellekte tutulacak maksimum örnek sayısı
        """
        if name not in DATASET_REGISTRY:
            return {"error": f"Bilinmeyen dataset: {name}", "available": list(DATASET_REGISTRY.keys())}

        config = DATASET_REGISTRY[name]

        if not self._hf_available:
            return {
                "error": "HuggingFace datasets kütüphanesi kurulu değil",
                "fix": "pip install datasets",
                "offline_mode": True,
            }

        try:
            from datasets import load_dataset

            logger.info(f"[DATASET] İndiriliyor: {config['hf_name']}...")
            ds = load_dataset(config["hf_name"], split="train", streaming=True)

            # Örnekleri SQLite'a kaydet
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            count = 0

            if name == "hh-rlhf":
                for sample in ds:
                    if count >= max_samples:
                        break
                    cursor.execute(
                        "INSERT INTO rlhf_samples (dataset_name, chosen, rejected, created_at) VALUES (?, ?, ?, ?)",
                        (name, sample.get("chosen", ""), sample.get("rejected", ""), time.time())
                    )
                    count += 1

            elif name == "values-in-the-wild":
                for sample in ds:
                    if count >= max_samples:
                        break
                    cursor.execute(
                        "INSERT INTO values_data (value_name, description, category, frequency) VALUES (?, ?, ?, ?)",
                        (
                            sample.get("value", sample.get("label", "")),
                            sample.get("description", sample.get("text", "")),
                            sample.get("category", "general"),
                            sample.get("frequency", 0.0),
                        )
                    )
                    count += 1

            # Meta bilgi kaydet
            cursor.execute(
                """INSERT OR REPLACE INTO dataset_meta 
                   (name, hf_name, downloaded_at, num_rows, status) 
                   VALUES (?, ?, ?, ?, ?)""",
                (name, config["hf_name"], time.time(), count, "downloaded")
            )

            conn.commit()
            conn.close()

            logger.info(f"[DATASET] {name}: {count} örnek kaydedildi.")
            return {
                "status": "success",
                "dataset": name,
                "samples_saved": count,
                "max_samples": max_samples,
            }

        except Exception as e:
            logger.error(f"[DATASET] İndirme hatası ({name}): {e}")
            return {"error": str(e), "dataset": name}

    # ──────────────────── OFFLINE VERİ ────────────────────

    def load_offline_samples(self, name: str = "hh-rlhf", limit: int = 100) -> List[Dict]:
        """SQLite önbellekten veri yükle (offline mod)"""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        if name == "hh-rlhf":
            cursor.execute(
                "SELECT chosen, rejected, quality_score FROM rlhf_samples WHERE dataset_name=? ORDER BY RANDOM() LIMIT ?",
                (name, limit)
            )
            rows = cursor.fetchall()
            conn.close()
            return [{"chosen": r[0], "rejected": r[1], "quality": r[2]} for r in rows]

        elif name == "values-in-the-wild":
            cursor.execute(
                "SELECT value_name, description, category, relevance_score FROM values_data ORDER BY relevance_score DESC LIMIT ?",
                (limit,)
            )
            rows = cursor.fetchall()
            conn.close()
            return [{"value": r[0], "description": r[1], "category": r[2], "relevance": r[3]} for r in rows]

        conn.close()
        return []

    # ──────────────────── RLHF ÖRNEKLER ────────────────────

    def get_rlhf_example(self, category: str = "general") -> Optional[Dict]:
        """Rastgele bir RLHF örneği döndür (strateji eğitimi için)"""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            """SELECT id, chosen, rejected FROM rlhf_samples 
               WHERE category=? ORDER BY RANDOM() LIMIT 1""",
            (category,)
        )
        row = cursor.fetchone()
        if row:
            # Kullanım sayacını artır
            cursor.execute("UPDATE rlhf_samples SET used_count = used_count + 1 WHERE id=?", (row[0],))
            conn.commit()
            conn.close()
            return {"id": row[0], "chosen": row[1], "rejected": row[2]}
        conn.close()
        return None

    def rate_response(self, sample_id: int, quality_score: float):
        """Bir RLHF örneğinin kalite skorunu güncelle"""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE rlhf_samples SET quality_score=? WHERE id=?",
            (quality_score, sample_id)
        )
        conn.commit()
        conn.close()

    # ──────────────────── DEĞERLER ────────────────────

    def get_values(self, category: Optional[str] = None, limit: int = 20) -> List[Dict]:
        """Değer taksonomisinden veri çek"""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        if category:
            cursor.execute(
                "SELECT value_name, description, category, relevance_score FROM values_data WHERE category=? LIMIT ?",
                (category, limit)
            )
        else:
            cursor.execute(
                "SELECT value_name, description, category, relevance_score FROM values_data ORDER BY relevance_score DESC LIMIT ?",
                (limit,)
            )

        rows = cursor.fetchall()
        conn.close()
        return [{"value": r[0], "description": r[1], "category": r[2], "relevance": r[3]} for r in rows]

    # ──────────────────── DURUM ────────────────────

    def get_status(self) -> Dict:
        """Tüm datasetlerin durumunu döndür"""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        cursor.execute("SELECT name, hf_name, downloaded_at, num_rows, status FROM dataset_meta")
        meta_rows = cursor.fetchall()

        cursor.execute("SELECT COUNT(*) FROM rlhf_samples")
        rlhf_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM values_data")
        values_count = cursor.fetchone()[0]

        conn.close()

        return {
            "hf_available": self._hf_available,
            "cache_dir": str(self.cache_dir),
            "datasets": {
                row[0]: {
                    "hf_name": row[1],
                    "downloaded_at": row[2],
                    "num_rows": row[3],
                    "status": row[4],
                }
                for row in meta_rows
            },
            "totals": {
                "rlhf_samples": rlhf_count,
                "values_data": values_count,
            },
            "available_datasets": list(DATASET_REGISTRY.keys()),
        }

    def get_registry(self) -> Dict:
        """Mevcut dataset kayıt defterini döndür"""
        return DATASET_REGISTRY
