#!/bin/bash
# ZEKIYE JARVIS - Linux/Mac başlatıcı

set -e
cd "$(dirname "$0")/.."

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║         ZEKIYE JARVIS Başlatılıyor           ║"
echo "║         DARWIN-ES Mutation Scheduler         ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# Dizinler
mkdir -p logs config models

# Ollama
if ! pgrep -x "ollama" > /dev/null; then
    echo "[i] Ollama başlatılıyor..."
    ollama serve &
    sleep 3
fi

# JARVIS API
echo "[i] JARVIS API başlatılıyor..."
python -m uvicorn api.main:app \
    --host 0.0.0.0 \
    --port "${JARVIS_PORT:-8000}" \
    --log-level info &

API_PID=$!
echo "[✓] API PID: $API_PID"
echo "[i] URL: http://localhost:${JARVIS_PORT:-8000}"
echo ""
echo "Durdurmak için Ctrl+C"

# Wake word (opsiyonel)
if [ "${ENABLE_WAKE_WORD:-0}" = "1" ]; then
    echo "[i] Wake word dinleyici başlatılıyor..."
    python core/wake_word.py &
fi

# Sinyal yakalayıcı
trap "echo '[i] Kapatılıyor...'; kill $API_PID 2>/dev/null; exit 0" INT TERM

wait $API_PID
