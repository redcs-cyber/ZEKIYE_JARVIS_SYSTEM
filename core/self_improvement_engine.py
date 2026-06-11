"""
ZEKIYE JARVIS - Öz-Gelişim Motoru
====================================
Sistem kendi performansını izler, zayıf noktaları tespit eder,
LLM aracılığıyla yeni kod üretir ve güvenli şekilde yükler.

Gelişim Döngüsü:
  1. Profile  → Hangi stratejiler başarısız? Hangi komutlar yavaş?
  2. Diagnose → Neden başarısız? Pattern analizi
  3. Generate → LLM'den iyileştirme kodu iste
  4. Validate → Sandbox'ta test et
  5. Deploy   → Başarılıysa aktifleştir, değilse eski versiyona dön
  6. Learn    → Sonucu DARWIN-ES'e besle → döngü tekrar
"""

import ast
import asyncio
import hashlib
import importlib.util
import inspect
import json
import logging
import os
import sys
import tempfile
import textwrap
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger("SELF_IMPROVE")

OLLAMA_URL = "http://localhost:11434"
MODEL = os.getenv("JARVIS_MODEL", "mistral")
IMPROVE_INTERVAL = 300      # 5 dakikada bir gelişim değerlendirmesi
MIN_SAMPLES = 20            # En az 20 veri noktası olsun
IMPROVEMENT_THRESHOLD = 0.60  # %60 altı başarı → iyileştirme tetiklenir


# ─────────────────────────────────────────────────────────────
#  VERİ YAPILARI
# ─────────────────────────────────────────────────────────────

@dataclass
class PerformanceSnapshot:
    """Belirli bir andaki sistem performans anlık görüntüsü"""
    timestamp: float = field(default_factory=time.time)
    strategy_success_rates: Dict[int, float] = field(default_factory=dict)
    avg_response_time_ms: float = 0.0
    total_commands: int = 0
    error_patterns: List[str] = field(default_factory=list)
    weak_areas: List[str] = field(default_factory=list)     # Zayıf tespit edilen alanlar
    improvement_score: float = 0.0                          # 0-1 arası genel skor

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "strategy_success_rates": {str(k): v for k, v in self.strategy_success_rates.items()},
            "avg_response_time_ms": self.avg_response_time_ms,
            "total_commands": self.total_commands,
            "error_patterns": self.error_patterns,
            "weak_areas": self.weak_areas,
            "improvement_score": self.improvement_score,
        }


@dataclass
class ImprovementProposal:
    """LLM'in ürettiği bir iyileştirme önerisi"""
    target_module: str          # Hangi modül iyileştirilecek (örn: "core/engine.py")
    target_function: str        # Hangi fonksiyon (örn: "_pattern_match")
    problem_description: str    # Tespit edilen problem
    new_code: str               # LLM'in yazdığı yeni kod
    expected_improvement: str   # Beklenen iyileştirme açıklaması
    generation: int = 0         # Kaçıncı nesil gelişim
    validated: bool = False
    deployed: bool = False
    rollback: bool = False


@dataclass
class ImprovementRecord:
    """Uygulanan/reddedilen tüm iyileştirmelerin logu"""
    proposals: List[dict] = field(default_factory=list)
    deployments: int = 0
    rollbacks: int = 0
    generation: int = 0

    def add(self, proposal: ImprovementProposal, outcome: str):
        self.proposals.append({
            "generation": self.generation,
            "target": proposal.target_function,
            "module": proposal.target_module,
            "problem": proposal.problem_description[:200],
            "expected": proposal.expected_improvement[:200],
            "outcome": outcome,
            "timestamp": time.time(),
        })
        if outcome == "deployed":
            self.deployments += 1
        elif outcome == "rollback":
            self.rollbacks += 1
        self.generation += 1


# ─────────────────────────────────────────────────────────────
#  ÖZ-GELİŞİM MOTORU
# ─────────────────────────────────────────────────────────────

class SelfImprovementEngine:
    """
    ZEKIYE JARVIS'in kendini geliştiren çekirdeği.
    Periyodik olarak çalışır, zayıf noktaları bulur, kod üretir, dağıtır.
    """

    def __init__(self, darwin_engine, command_engine):
        self.darwin = darwin_engine
        self.cmd_engine = command_engine
        self.record = ImprovementRecord()
        self.snapshots: List[PerformanceSnapshot] = []
        self.active = False
        self._load_record()
        self._project_root = Path(__file__).parent.parent

    # ──────── KAYIT ────────────────────────────────────

    def _load_record(self):
        path = Path("config/improvement_record.json")
        if path.exists():
            try:
                with open(path) as f:
                    d = json.load(f)
                self.record.proposals = d.get("proposals", [])
                self.record.deployments = d.get("deployments", 0)
                self.record.rollbacks = d.get("rollbacks", 0)
                self.record.generation = d.get("generation", 0)
                logger.info(f"[IMPROVE] Kayıt yüklendi. Nesil: {self.record.generation}, "
                           f"Dağıtım: {self.record.deployments}, Geri alma: {self.record.rollbacks}")
            except Exception:
                pass

    def _save_record(self):
        Path("config").mkdir(exist_ok=True)
        with open("config/improvement_record.json", "w") as f:
            json.dump({
                "proposals": self.record.proposals[-500:],
                "deployments": self.record.deployments,
                "rollbacks": self.record.rollbacks,
                "generation": self.record.generation,
            }, f, indent=2)

    # ──────── ANA DÖNGÜ ────────────────────────────────

    async def start_loop(self):
        """Periyodik öz-gelişim döngüsünü başlat"""
        self.active = True
        logger.info(f"[IMPROVE] Öz-gelişim döngüsü başladı. Aralık: {IMPROVE_INTERVAL}s")

        # İlk çalışma için küçük bekleme
        await asyncio.sleep(60)

        while self.active:
            try:
                await self._improvement_cycle()
            except Exception as e:
                logger.error(f"[IMPROVE] Döngü hatası: {e}")
                logger.debug(traceback.format_exc())

            await asyncio.sleep(IMPROVE_INTERVAL)

    def stop(self):
        self.active = False

    async def _improvement_cycle(self):
        """Tek bir gelişim döngüsü: Profil → Teşhis → Üret → Doğrula → Dağıt"""
        logger.info(f"[IMPROVE] ── Gelişim döngüsü #{self.record.generation + 1} başlıyor ──")

        # 1. Profil al
        snapshot = self._profile()
        self.snapshots.append(snapshot)
        if len(self.snapshots) > 100:
            self.snapshots = self.snapshots[-100:]

        logger.info(f"[IMPROVE] Performans skoru: {snapshot.improvement_score:.2f} | "
                   f"Komut sayısı: {snapshot.total_commands} | "
                   f"Zayıf alan: {snapshot.weak_areas}")

        # Yeterli veri yoksa bekle
        if snapshot.total_commands < MIN_SAMPLES:
            logger.info(f"[IMPROVE] Yetersiz veri ({snapshot.total_commands}/{MIN_SAMPLES}), bekleniyor.")
            return

        # Yeterince iyi ise gelişim gerekmez
        if snapshot.improvement_score >= 0.85:
            logger.info(f"[IMPROVE] Sistem iyi durumda ({snapshot.improvement_score:.0%}), gelişim atlandı.")
            return

        # 2. Teşhis
        diagnosis = self._diagnose(snapshot)
        if not diagnosis:
            return

        logger.info(f"[IMPROVE] Teşhis: {diagnosis['problem']}")

        # 3. LLM'den iyileştirme üret
        proposal = await self._generate_improvement(diagnosis, snapshot)
        if not proposal:
            logger.warning("[IMPROVE] Öneri üretilemedi.")
            return

        # 4. Sandbox'ta doğrula
        valid, error_msg = self._validate(proposal)
        proposal.validated = valid

        if not valid:
            logger.warning(f"[IMPROVE] Doğrulama başarısız: {error_msg}")
            self.record.add(proposal, "rejected")
            self._save_record()
            return

        # 5. Dağıt (güvenli)
        deployed = self._safe_deploy(proposal)
        proposal.deployed = deployed

        if deployed:
            logger.info(f"[IMPROVE] ✓ Dağıtıldı: {proposal.target_function} → {proposal.expected_improvement}")
            self.record.add(proposal, "deployed")

            # DARWIN'e başarı bildир
            self.darwin.strategy_success[2] = self.darwin.strategy_success.get(2, 0) + 2

        else:
            logger.warning(f"[IMPROVE] Dağıtım başarısız, geri alındı.")
            self.record.add(proposal, "rollback")

        self._save_record()

    # ──────── 1. PROFİL ────────────────────────────────

    def _profile(self) -> PerformanceSnapshot:
        """Sistem performansını ölç"""
        snap = PerformanceSnapshot()
        snap.total_commands = self.darwin.total_evaluations

        # Strateji başarı oranları
        weak_areas = []
        success_rates = []

        for sid in range(15):
            usage = self.darwin.strategy_usage.get(sid, 0)
            if usage < 3:
                continue
            success = self.darwin.strategy_success.get(sid, 0)
            rate = success / usage
            snap.strategy_success_rates[sid] = rate
            success_rates.append(rate)

            if rate < IMPROVEMENT_THRESHOLD:
                from darwin_engine.darwin_es import JARVIS_STRATEGIES
                weak_areas.append(JARVIS_STRATEGIES.get(sid, str(sid)))

        snap.weak_areas = weak_areas

        # Ortalama yanıt süresi (varsa)
        try:
            snap.avg_response_time_ms = getattr(self.cmd_engine, '_avg_response_ms', 0.0)
        except Exception:
            pass

        # Genel skor
        if success_rates:
            snap.improvement_score = sum(success_rates) / len(success_rates)
        else:
            snap.improvement_score = 0.5  # Bilinmiyor

        # Hata pattern'leri
        snap.error_patterns = list(getattr(self.cmd_engine, '_error_patterns', set()))[:10]

        return snap

    # ──────── 2. TEŞHİS ────────────────────────────────

    def _diagnose(self, snap: PerformanceSnapshot) -> Optional[Dict]:
        """Zayıf alanı seç ve ne yapılacağını belirle"""

        # En düşük başarı oranlı stratejiyi bul
        worst_sid = None
        worst_rate = 1.0

        for sid, rate in snap.strategy_success_rates.items():
            if rate < worst_rate:
                worst_rate = rate
                worst_sid = sid

        if worst_sid is None:
            return None

        from darwin_engine.darwin_es import JARVIS_STRATEGIES
        strategy_name = JARVIS_STRATEGIES.get(worst_sid, str(worst_sid))

        # Hangi modülü iyileştireceğimize karar ver
        module_map = {
            "pattern_match": ("core/engine.py", "_pattern_match",
                             "Pattern eşleştirme regex'leri yetersiz veya yavaş"),
            "cached_response": ("core/engine.py", "_check_cache",
                               "Önbellek sadece tam eşleşme yapıyor, bulanık arama yok"),
            "semantic_search": ("core/engine.py", "_search_context",
                               "Anlamsal arama yüzeysel, sadece kelime uzunluğuna bakıyor"),
            "context_lookup": ("core/engine.py", "_get_relevant_memory",
                              "Bağlam geri çağırma çok basit, bağlamlılık hesaplanmıyor"),
            "direct_command": ("core/engine.py", "_strategy_direct",
                              "Doğrudan komut yönlendirmesi yetersiz"),
        }

        if strategy_name in module_map:
            module, func, reason = module_map[strategy_name]
        else:
            # Genel engine iyileştirmesi
            module = "core/engine.py"
            func = "_apply_strategy"
            reason = f"'{strategy_name}' stratejisi başarı oranı düşük ({worst_rate:.0%})"

        return {
            "strategy_id": worst_sid,
            "strategy_name": strategy_name,
            "success_rate": worst_rate,
            "problem": reason,
            "module": module,
            "function": func,
            "weak_areas": snap.weak_areas,
            "error_patterns": snap.error_patterns,
        }

    # ──────── 3. ÜRETİM ────────────────────────────────

    async def _generate_improvement(
        self, diagnosis: Dict, snap: PerformanceSnapshot
    ) -> Optional[ImprovementProposal]:
        """
        LLM'den iyileştirme kodu üret.
        Mevcut kodu göster, problemi açıkla, yeni versiyonu iste.
        """
        target_file = self._project_root / diagnosis["module"]

        # Mevcut fonksiyonu oku
        current_code = self._extract_function(target_file, diagnosis["function"])
        if not current_code:
            logger.warning(f"[IMPROVE] Fonksiyon bulunamadı: {diagnosis['function']} in {diagnosis['module']}")
            return None

        # Geçmiş iyileştirmeleri özetle
        history_summary = self._summarize_history()

        prompt = f"""Sen ZEKIYE JARVIS'in öz-geliştirme modülüsün. Python kodu yazıyorsun.

MEVCUT DURUM:
- Modül: {diagnosis['module']}
- Fonksiyon: {diagnosis['function']}
- Başarı oranı: {diagnosis['success_rate']:.0%} (hedef: {IMPROVEMENT_THRESHOLD:.0%}+)
- Problem: {diagnosis['problem']}
- Zayıf alanlar: {', '.join(snap.weak_areas) or 'yok'}
- Hata patternleri: {', '.join(snap.error_patterns[:5]) or 'yok'}

MEVCUT KOD:
```python
{current_code}
```

GEÇMİŞ İYİLEŞTİRMELER:
{history_summary}

GÖREV:
Yukarıdaki Python fonksiyonunu iyileştir.

KURALLAR:
1. Sadece o fonksiyonun kodunu yaz, class tanımı YAZMA
2. Aynı imza (self, ...) koru
3. Async ise async kal, değilse sync kal
4. Türkçe yorum ekleyebilirsin
5. Import ekleme — sadece standart kütüphane ve zaten var olanlar
6. Kodun başına ```python yaz, sonuna ``` yaz
7. Açıklama/yorum YOK — sadece kod bloğu

Örnek format:
```python
def _pattern_match(self, query: str) -> Optional[str]:
    # iyileştirilmiş kod buraya
    ...
```"""

        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(
                    f"{OLLAMA_URL}/api/generate",
                    json={
                        "model": MODEL,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.3, "num_predict": 800},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                raw_response = data.get("response", "")

            # Kod bloğunu çıkar
            new_code = self._extract_code_block(raw_response)
            if not new_code:
                logger.warning("[IMPROVE] LLM yanıtında kod bloğu bulunamadı.")
                return None

            return ImprovementProposal(
                target_module=diagnosis["module"],
                target_function=diagnosis["function"],
                problem_description=diagnosis["problem"],
                new_code=new_code,
                expected_improvement=f"{diagnosis['strategy_name']} başarı oranını {diagnosis['success_rate']:.0%}'dan yükse çıkar",
                generation=self.record.generation,
            )

        except Exception as e:
            logger.error(f"[IMPROVE] LLM hatası: {e}")
            return None

    # ──────── 4. DOĞRULAMA ─────────────────────────────

    def _validate(self, proposal: ImprovementProposal) -> Tuple[bool, str]:
        """
        Yeni kodu güvenli sandbox'ta doğrula:
        1. Syntax kontrolü
        2. Tehlikeli fonksiyon taraması
        3. Import kontrolü
        4. Basit çalışma testi
        """
        code = proposal.new_code

        # 1. Syntax
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax hatası: {e}"

        # 2. Tehlikeli fonksiyon tarama
        BLACKLIST = {
            "exec", "eval", "__import__", "compile",
            "open",  # dosya yazma için değil okuma için ayrıca kontrol edilir
            "subprocess", "os.system", "os.popen",
            "shutil.rmtree", "rmdir", "unlink",
            "socket",  # ağ kodu değiştirilemesin
        }

        code_lower = code.lower()
        for danger in BLACKLIST:
            if danger in code_lower and danger != "open":
                return False, f"Tehlikeli fonksiyon: {danger}"

        # open() — sadece read modu izinli
        if "open(" in code:
            # Yazma modlarını kontrol et
            for bad_mode in ['"w"', '"a"', '"wb"', "'w'", "'a'", "'wb'"]:
                if bad_mode in code:
                    return False, f"Dosya yazma izni yok: open(..., {bad_mode})"

        # 3. Yabancı import yok
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                # İzin verilen modüller
                allowed = {
                    "re", "json", "time", "math", "random", "string",
                    "collections", "itertools", "functools", "typing",
                    "pathlib", "datetime", "hashlib", "difflib",
                    "logging", "os", "sys",
                }
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod = alias.name.split(".")[0]
                        if mod not in allowed:
                            return False, f"İzinsiz import: {mod}"
                elif isinstance(node, ast.ImportFrom):
                    mod = (node.module or "").split(".")[0]
                    if mod not in allowed:
                        return False, f"İzinsiz from import: {mod}"

        # 4. Fonksiyon imza kontrolü
        func_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        if not func_nodes:
            # async def de olabilir
            func_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)]

        if not func_nodes:
            return False, "Kod içinde fonksiyon tanımı yok"

        # Doğru fonksiyon adı var mı?
        func_names = [n.name for n in func_nodes]
        if proposal.target_function not in func_names:
            return False, f"Beklenen fonksiyon bulunamadı: {proposal.target_function} (bulunanlar: {func_names})"

        # 5. Sandbox çalışma testi
        try:
            sandbox_globals = {
                "__builtins__": {
                    "None": None, "True": True, "False": False,
                    "len": len, "str": str, "int": int, "float": float,
                    "list": list, "dict": dict, "set": set, "tuple": tuple,
                    "range": range, "enumerate": enumerate, "zip": zip,
                    "sorted": sorted, "reversed": reversed, "max": max, "min": min,
                    "sum": sum, "any": any, "all": all, "print": print,
                    "isinstance": isinstance, "hasattr": hasattr, "getattr": getattr,
                    "type": type, "repr": repr,
                },
                "Optional": Optional,
                "List": List,
                "Dict": Dict,
                "re": __import__("re"),
                "time": __import__("time"),
                "logging": __import__("logging"),
                "logger": logging.getLogger("SANDBOX"),
            }
            exec(code, sandbox_globals)
            logger.debug("[IMPROVE] Sandbox çalışma testi geçti.")
        except Exception as e:
            return False, f"Sandbox çalışma hatası: {e}"

        return True, ""

    # ──────── 5. DAĞITIM ───────────────────────────────

    def _safe_deploy(self, proposal: ImprovementProposal) -> bool:
        """
        Yeni kodu dosyaya yaz, geri alma (rollback) mekanizması ile.
        Başarısızsa otomatik eski versiyona döner.
        """
        target_path = self._project_root / proposal.target_module

        if not target_path.exists():
            logger.error(f"[IMPROVE] Hedef dosya yok: {target_path}")
            return False

        # Yedek al
        backup_path = target_path.with_suffix(".py.bak")
        original_content = target_path.read_text(encoding="utf-8")
        backup_path.write_text(original_content, encoding="utf-8")

        try:
            # Fonksiyonu kaynak dosyada değiştir
            new_content = self._replace_function(
                original_content,
                proposal.target_function,
                proposal.new_code
            )

            if new_content == original_content:
                logger.warning("[IMPROVE] Değişiklik yapılamadı (fonksiyon bulunamadı veya aynı).")
                return False

            # Yeni içeriği yaz
            target_path.write_text(new_content, encoding="utf-8")

            # Son syntax kontrolü
            try:
                ast.parse(new_content)
            except SyntaxError as e:
                logger.error(f"[IMPROVE] Yazılan dosya syntax hatası: {e}, geri alınıyor.")
                target_path.write_text(original_content, encoding="utf-8")
                return False

            # Başarılı → yedek sil
            backup_path.unlink(missing_ok=True)

            # Modülü hot-reload
            self._hot_reload(proposal.target_module)

            logger.info(f"[IMPROVE] ✓ {proposal.target_function} güncellendi → {target_path.name}")
            return True

        except Exception as e:
            logger.error(f"[IMPROVE] Dağıtım hatası: {e}, geri alınıyor.")
            # Geri al
            if backup_path.exists():
                target_path.write_text(backup_path.read_text(encoding="utf-8"), encoding="utf-8")
                backup_path.unlink()
            proposal.rollback = True
            return False

    # ──────── HOT RELOAD ───────────────────────────────

    def _hot_reload(self, module_path: str):
        """
        Değiştirilen Python modülünü yeniden yükle.
        Motor referansını canlı tutar.
        """
        try:
            # module_path: "core/engine.py" → "core.engine"
            mod_name = module_path.replace("/", ".").replace("\\", ".").removesuffix(".py")

            if mod_name in sys.modules:
                mod = sys.modules[mod_name]
                spec = importlib.util.spec_from_file_location(
                    mod_name,
                    self._project_root / module_path
                )
                if spec and spec.loader:
                    spec.loader.exec_module(mod)
                    logger.info(f"[IMPROVE] Hot-reload: {mod_name}")
        except Exception as e:
            logger.warning(f"[IMPROVE] Hot-reload başarısız ({module_path}): {e}")

    # ──────── YARDIMCI ─────────────────────────────────

    def _extract_function(self, file_path: Path, func_name: str) -> Optional[str]:
        """Kaynak dosyadan belirli bir fonksiyonu çıkar"""
        if not file_path.exists():
            return None
        try:
            source = file_path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            lines = source.splitlines()

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name == func_name:
                        start = node.lineno - 1
                        end = node.end_lineno
                        return "\n".join(lines[start:end])
        except Exception as e:
            logger.error(f"[IMPROVE] Fonksiyon çıkarma hatası: {e}")
        return None

    def _extract_code_block(self, text: str) -> Optional[str]:
        """LLM yanıtından ```python ... ``` bloğunu çıkar"""
        import re
        # Önce python bloğunu dene
        match = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # Sonra genel kod bloğunu dene
        match = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
        if match:
            code = match.group(1).strip()
            # En az bir def satırı içermelidir
            if "def " in code:
                return code
        return None

    def _replace_function(self, source: str, func_name: str, new_func_code: str) -> str:
        """Kaynak kodundaki fonksiyon bloğunu yenisiyle değiştir"""
        try:
            tree = ast.parse(source)
            lines = source.splitlines()

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name == func_name:
                        start = node.lineno - 1
                        end = node.end_lineno

                        # Girinti seviyesini algıla
                        original_line = lines[start]
                        indent = len(original_line) - len(original_line.lstrip())
                        indent_str = " " * indent

                        # Yeni kodu girintile
                        new_lines = new_func_code.splitlines()
                        indented_new = []
                        for i, line in enumerate(new_lines):
                            if i == 0:
                                # İlk satır zaten doğru girintide gelmiş olabilir
                                if not line.startswith(indent_str):
                                    indented_new.append(indent_str + line.lstrip())
                                else:
                                    indented_new.append(line)
                            else:
                                if line.strip():
                                    indented_new.append(indent_str + line.lstrip() if not line.startswith(indent_str) else line)
                                else:
                                    indented_new.append("")

                        # Kaynak kodu güncelle
                        new_source_lines = lines[:start] + indented_new + lines[end:]
                        return "\n".join(new_source_lines)

        except Exception as e:
            logger.error(f"[IMPROVE] Fonksiyon değiştirme hatası: {e}")

        return source

    def _summarize_history(self) -> str:
        """Son 5 iyileştirmenin özetini döndür"""
        recent = self.record.proposals[-5:]
        if not recent:
            return "Henüz iyileştirme yapılmadı."
        lines = []
        for r in recent:
            lines.append(f"  - Gen {r['generation']}: {r['target']} → {r['outcome']} ({r['problem'][:60]})")
        return "\n".join(lines)

    # ──────── DURUM RAPORU ─────────────────────────────

    def get_status(self) -> Dict:
        """Öz-gelişim motoru durum raporu"""
        latest_snap = self.snapshots[-1].to_dict() if self.snapshots else {}
        return {
            "active": self.active,
            "improvement_generation": self.record.generation,
            "total_deployments": self.record.deployments,
            "total_rollbacks": self.record.rollbacks,
            "improve_interval_seconds": IMPROVE_INTERVAL,
            "min_samples_required": MIN_SAMPLES,
            "improvement_threshold": IMPROVEMENT_THRESHOLD,
            "latest_snapshot": latest_snap,
            "recent_improvements": self.record.proposals[-10:],
        }

    async def force_cycle(self) -> Dict:
        """Manuel olarak bir gelişim döngüsü tetikle"""
        logger.info("[IMPROVE] Manuel döngü tetiklendi.")
        await self._improvement_cycle()
        return self.get_status()
