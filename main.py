"""
ZEKIYE JARVIS - FastAPI Ana Sunucu
Tüm endpoint'ler, WebSocket, CORS, TTS/STT bridge
"""

import asyncio
import base64
import io
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Proje root'unu path'e ekle
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.engine import JarvisCommandEngine

# ──────────────────── LOGGING ────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler("logs/jarvis.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("JARVIS_API")

# ──────────────────── APP ────────────────────
app = FastAPI(
    title="ZEKIYE JARVIS",
    description="DARWIN-ES destekli akıllı asistan API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static dosyalar (UI)
ui_path = Path(__file__).parent.parent / "ui" / "static"
if ui_path.exists():
    app.mount("/static", StaticFiles(directory=str(ui_path)), name="static")

# ──────────────────── ENGINE ────────────────────
engine = JarvisCommandEngine()
active_connections: list[WebSocket] = []

# ──────────────────── MODELLER ────────────────────

class CommandRequest(BaseModel):
    text: str
    source: str = "api"  # api | mobile | voice | ui

class TTSRequest(BaseModel):
    text: str
    rate: int = 150
    volume: float = 0.9

# ──────────────────── ENDPOINTS ────────────────────

@app.get("/")
async def root():
    """Ana UI sayfası"""
    html_path = Path(__file__).parent.parent / "ui" / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return JSONResponse({"status": "ZEKIYE JARVIS çalışıyor", "version": "1.0.0"})


@app.get("/health")
async def health():
    """Sağlık kontrolü - mobil uygulama keşif endpoint'i"""
    return {
        "status": "online",
        "name": "ZEKIYE_JARVIS",
        "version": "1.0.0",
        "darwin_generation": engine.darwin.generation,
        "uptime_seconds": round(time.time() - engine.session_start),
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/command")
async def command(req: CommandRequest):
    """
    Ana komut endpoint'i.
    DARWIN-ES otomatik olarak en iyi stratejiyi seçer.
    """
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Boş komut")

    result = await engine.process(req.text)
    result["source"] = req.source

    # WebSocket üzerinden tüm bağlı istemcilere bildir
    await broadcast({
        "type": "command_processed",
        "data": result,
    })

    return result


@app.get("/darwin/stats")
async def darwin_stats():
    """DARWIN-ES detaylı istatistik raporu"""
    return engine.darwin.get_stats()


@app.get("/darwin/distribution")
async def darwin_distribution():
    """Strateji olasılık dağılımı"""
    dist = engine.darwin.get_probability_distribution()
    from darwin_engine.darwin_es import JARVIS_STRATEGIES
    return {
        str(sid): {
            "name": JARVIS_STRATEGIES[sid],
            "probability": round(prob, 4),
            "usage": engine.darwin.strategy_usage.get(sid, 0),
            "success": engine.darwin.strategy_success.get(sid, 0),
        }
        for sid, prob in sorted(dist.items(), key=lambda x: x[1], reverse=True)
    }


@app.post("/darwin/reset")
async def darwin_reset():
    """DARWIN-ES sıfırla"""
    engine.darwin.reset()
    return {"status": "reset", "message": "DARWIN-ES yeniden başlatıldı"}


# ──────────────────── HUGGINGFACE ENDPOINTS ──────────────────

@app.get("/hf/status")
async def hf_status():
    """HuggingFace Transformers bridge durumu"""
    return engine.hf.get_status()


@app.get("/hf/tasks")
async def hf_tasks():
    """Desteklenen tüm HF görevleri"""
    from core.hf_bridge import TASK_MAP, DEFAULT_MODELS, TURKISH_MODELS
    return {
        "tasks": TASK_MAP,
        "default_models": DEFAULT_MODELS,
        "turkish_models": TURKISH_MODELS,
    }


@app.post("/hf/run")
async def hf_run(req: dict):
    """
    Doğrudan HF görevi çalıştır.
    Body: {"task": "summarization", "text": "...", "model": null}
    """
    task = req.get("task")
    text = req.get("text", "")
    model = req.get("model")

    if not task or not text:
        raise HTTPException(status_code=400, detail="task ve text zorunlu")

    result = await engine.hf.run_task(task, text, model_name=model)
    return {
        "task": result.task,
        "model": result.model_name,
        "output": result.output,
        "elapsed_ms": result.elapsed_ms,
        "success": result.success,
        "error": result.error,
    }


@app.post("/hf/summarize")
async def hf_summarize(req: dict):
    """Hızlı özetleme endpoint'i"""
    text = req.get("text", "")
    if len(text) < 30:
        raise HTTPException(status_code=400, detail="Metin çok kısa (min 30 karakter)")
    result = await engine.hf.run_task("summarization", text)
    if not result.success:
        raise HTTPException(status_code=500, detail=result.error)
    return {"summary": result.output, "model": result.model_name, "elapsed_ms": result.elapsed_ms}


@app.post("/hf/translate")
async def hf_translate(req: dict):
    """TR → EN çeviri"""
    text = req.get("text", "")
    if not text:
        raise HTTPException(status_code=400, detail="text zorunlu")
    result = await engine.hf.run_task("translation", text)
    if not result.success:
        raise HTTPException(status_code=500, detail=result.error)
    return {"translation": result.output, "model": result.model_name, "elapsed_ms": result.elapsed_ms}


@app.post("/hf/sentiment")
async def hf_sentiment(req: dict):
    """Duygu analizi"""
    text = req.get("text", "")
    if not text:
        raise HTTPException(status_code=400, detail="text zorunlu")
    result = await engine.hf.run_task("text-classification", text)
    if not result.success:
        raise HTTPException(status_code=500, detail=result.error)
    return {"sentiment": result.output, "model": result.model_name, "elapsed_ms": result.elapsed_ms}


@app.delete("/hf/unload/{task}")
async def hf_unload(task: str):
    """Pipeline'ı bellekten kaldır"""
    engine.hf.unload_pipeline(task)
    return {"status": "unloaded", "task": task}


@app.get("/session/stats")
async def session_stats():
    """Oturum istatistikleri"""
    uptime = time.time() - engine.session_start
    return {
        "uptime_seconds": round(uptime),
        "uptime_human": _format_uptime(uptime),
        "command_count": engine.command_count,
        "context_size": len(engine.context_memory),
        "darwin_generation": engine.darwin.generation,
        "darwin_evaluations": engine.darwin.total_evaluations,
    }


@app.post("/tts")
async def text_to_speech(req: TTSRequest):
    """
    Text-to-Speech endpoint.
    pyttsx3 kullanır (offline, sistem sesi).
    """
    try:
        import pyttsx3
        import threading
        import tempfile

        def _speak():
            engine_tts = pyttsx3.init()
            engine_tts.setProperty("rate", req.rate)
            engine_tts.setProperty("volume", req.volume)

            # Türkçe ses varsa seç
            voices = engine_tts.getProperty("voices")
            for voice in voices:
                if "tr" in voice.id.lower() or "turkish" in voice.name.lower():
                    engine_tts.setProperty("voice", voice.id)
                    break

            engine_tts.say(req.text)
            engine_tts.runAndWait()

        t = threading.Thread(target=_speak, daemon=True)
        t.start()

        return {"status": "speaking", "text": req.text[:100]}

    except ImportError:
        raise HTTPException(status_code=503, detail="pyttsx3 kurulu değil")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────── WEBSOCKET ────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """
    WebSocket - gerçek zamanlı çift yönlü iletişim.
    Mobil uygulama ve Cyberpunk UI buraya bağlanır.
    """
    await ws.accept()
    active_connections.append(ws)
    logger.info(f"[WS] Yeni bağlantı. Toplam: {len(active_connections)}")

    try:
        # Karşılama mesajı
        await ws.send_json({
            "type": "welcome",
            "message": "ZEKIYE JARVIS bağlantısı kuruldu.",
            "darwin_generation": engine.darwin.generation,
        })

        while True:
            data = await ws.receive_text()

            try:
                msg = json.loads(data)
                user_text = msg.get("text", "").strip()
            except json.JSONDecodeError:
                user_text = data.strip()

            if not user_text:
                continue

            # İşle
            result = await engine.process(user_text)

            await ws.send_json({
                "type": "response",
                "data": result,
            })

    except WebSocketDisconnect:
        active_connections.remove(ws)
        logger.info(f"[WS] Bağlantı kesildi. Kalan: {len(active_connections)}")
    except Exception as e:
        logger.error(f"[WS] Hata: {e}")
        if ws in active_connections:
            active_connections.remove(ws)


async def broadcast(message: dict):
    """Tüm WebSocket istemcilerine mesaj gönder"""
    dead = []
    for ws in active_connections:
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in active_connections:
            active_connections.remove(ws)


# ──────────────────── YARDIMCI ────────────────────

def _format_uptime(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}s {m}dk {sec}sn"
    if m:
        return f"{m}dk {sec}sn"
    return f"{sec}sn"


# ──────────────────── STARTUP / SHUTDOWN ────────────────────

@app.on_event("startup")
async def startup():
    Path("logs").mkdir(exist_ok=True)
    Path("config").mkdir(exist_ok=True)
    logger.info("=" * 60)
    logger.info("  ZEKIYE JARVIS başlatıldı")
    logger.info(f"  DARWIN-ES Nesil: {engine.darwin.generation}")
    logger.info(f"  Model: {engine.MODEL}")
    logger.info("=" * 60)


@app.on_event("shutdown")
async def shutdown():
    engine.darwin.save_state()
    logger.info("[JARVIS] Durum kaydedildi. Kapanıyor.")


# ──────────────────── MAIN ────────────────────

if __name__ == "__main__":
    port = int(os.getenv("JARVIS_PORT", 8000))
    host = os.getenv("JARVIS_HOST", "0.0.0.0")

    print(f"""
╔══════════════════════════════════════════════╗
║         ZEKIYE JARVIS v1.0.0                 ║
║         DARWIN-ES Mutation Scheduler         ║
╚══════════════════════════════════════════════╝
  URL   : http://{host}:{port}
  WS    : ws://{host}:{port}/ws
  Sağlık: http://{host}:{port}/health
""")

    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )
