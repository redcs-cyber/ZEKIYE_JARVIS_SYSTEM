# ZEKIYE JARVIS v1.0.0
### DARWIN-ES Mutation Scheduler Entegreli Akıllı Asistan

---

## Nedir?

ZEKIYE JARVIS; **DARWIN: Survival of the Fittest Fuzzing Mutators** *(Jauernig et al., 2022, arXiv:2210.11783)* makalesindeki **Evolution Strategy** algoritmasını komut optimizasyonu için kullanan, Türkçe, offline-öncelikli, modüler bir kişisel AI asistan sistemidir.

Orijinal makalede fuzzing mutasyonlarını optimize etmek için kullanılan `(µ+λ)-ES` algoritması burada **hangi yanıt stratejisinin kullanılacağını öğrenmek** için adapte edilmiştir.

---

## DARWIN-ES: Nasıl Çalışır?

```
Kullanıcı Girdisi
       │
       ▼
┌─────────────────────────────────┐
│   DARWIN Mutation Scheduler     │
│                                 │
│  µ=5 Parent (binary vektörler)  │
│  Her parent: aktif strateji seti│
│                                 │
│  1. Parent seç                  │
│  2. Strateji seç (aktif olanlar)│
│  3. Uygula                      │
│  4. Feedback al (başarı/başarız)│
│  5. λ=4 child üret (bit-flip)   │
│  6. En iyi → yeni parent        │
└─────────────────────────────────┘
       │
       ▼
  Yanıt → Kullanıcı
```

### Makaleden Alınan Parametreler

| Parametre | Değer | Kaynak (Makale) |
|-----------|-------|-----------------|
| µ (parent sayısı) | 5 | Bölüm IV-B |
| λ (child sayısı) | 4 | Bölüm IV-B |
| Encoding | Binary vektör | Bölüm IV-C |
| Pertürbsyon | Tek bit flip | Figure 8(b) |
| Fitness | Başarı sayısı | Bölüm IV-D, Eq.1 |
| ES tipi | (µ+λ)-ES | Algoritma 2 |

### 15 Komut Stratejisi (Mutation Operators Analog)

| ID | Strateji | Açıklama |
|----|----------|----------|
| 0 | direct_command | Doğrudan sistem komutu |
| 1 | context_lookup | Bağlam DB'de ara |
| 2 | llm_inference | Ollama LLM kullan |
| 3 | cached_response | Önbellekten yanıt |
| 4 | pattern_match | Regex eşleştir |
| 5 | semantic_search | Anlamsal arama |
| 6 | multi_step_plan | Çok adımlı plan |
| 7 | tool_call | Plugin çağır |
| 8 | clarification_request | Açıklama iste |
| 9 | fallback_response | Yedek yanıt |
| 10 | knowledge_base_query | Bilgi tabanı |
| 11 | system_command | Sistem komutu |
| 12 | memory_retrieve | Bellek geri çağır |
| 13 | composite_strategy | Birleşik strateji |
| 14 | adaptive_response | Adaptif yanıt |

---

## Kurulum

### Windows

```batch
installer\install.bat
```

Otomatik olarak:
- Python 3.11 (yoksa indirir)
- Ollama + Mistral modeli
- Tüm Python paketleri
- Vosk Türkçe STT modeli (opsiyonel)
- Windows startup kaydı

### Linux / Mac

```bash
pip install -r requirements.txt
chmod +x installer/start.sh
./installer/start.sh
```

### Manuel

```bash
# Gereksinimler
pip install -r requirements.txt

# Ollama (ayrı terminalde)
ollama serve
ollama pull mistral

# JARVIS başlat
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

---

## Kullanım

### Tarayıcı Arayüzü

```
http://localhost:8000
```

Cyberpunk tasarımlı tam arayüz. Sol panel sistem metrikleri, sağ panel DARWIN-ES strateji dağılımı.

### Komutlar

```
saat          → Sistem saati
tarih         → Tarih
cpu           → CPU kullanımı
ram           → RAM durumu
sistem        → Genel sistem durumu
ip            → IP bilgisi
ping <host>   → Network testi
dizin <yol>   → Dizin listesi
temizle       → Bağlam belleği sıfırla
istatistik    → DARWIN-ES raporu
reset         → DARWIN sıfırla
yardım        → Komut listesi
<herhangi>    → LLM yanıtı (Mistral)
```

### Wake Word

```bash
python core/wake_word.py
```

Mikrofon açık, "zekiye ..." dediğinizde aktivasyon.

### Mobil (LAN)

```
http://<BİLGİSAYAR_IP>:8000
```

Aynı WiFi ağındaki telefon veya tablet tarayıcısından erişim.

LAN keşif:
```bash
python mobile_bridge/discovery.py
```

---

## API Referansı

```
POST /command
  {"text": "saat kaç", "source": "api"}
  → {"response":"...", "strategy":{...}, "elapsed_ms":45, "generation":7}

GET  /health
GET  /darwin/stats
GET  /darwin/distribution
POST /darwin/reset
POST /tts  {"text": "..."}
WS   ws://localhost:8000/ws
```

---

## Dosya Yapısı

```
ZEKIYE_JARVIS_SYSTEM/
├── darwin_engine/
│   ├── __init__.py
│   └── darwin_es.py          ← (µ+λ)-ES algoritması
├── core/
│   ├── __init__.py
│   ├── engine.py             ← Komut motoru (DARWIN entegre)
│   └── wake_word.py          ← "zekiye" dinleyici
├── api/
│   ├── __init__.py
│   └── main.py               ← FastAPI + WebSocket
├── ui/
│   └── index.html            ← Cyberpunk UI
├── mobile_bridge/
│   └── discovery.py          ← LAN keşif
├── installer/
│   ├── install.bat           ← Windows kurulum
│   ├── start.bat             ← Windows başlat
│   └── start.sh              ← Linux/Mac başlat
├── logs/                     ← Otomatik oluşur
├── config/
│   └── darwin_state.json     ← DARWIN kalıcı durum
├── models/                   ← Vosk STT modeli
├── requirements.txt
└── README.md
```

---

## Ortam Değişkenleri

```env
JARVIS_PORT=8000          # API port (varsayılan: 8000)
JARVIS_HOST=0.0.0.0       # Bind adresi
JARVIS_MODEL=mistral      # Ollama modeli
ENABLE_WAKE_WORD=1        # Wake word aktif et
```

---

## Kaynak

Bu sistem **DARWIN: Survival of the Fittest Fuzzing Mutators** makalesinin Evolution Strategy algoritmasını adapte eder:

> Jauernig, P., Jakobovic, D., Picek, S., Stapf, E., & Sadeghi, A.R. (2022).
> DARWIN: Survival of the Fittest Fuzzing Mutators.
> arXiv:2210.11783v1 [cs.SE]
> https://github.com/TUDA-SSL/DARWIN
