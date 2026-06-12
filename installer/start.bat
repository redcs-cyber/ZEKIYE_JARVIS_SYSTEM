@echo off
chcp 65001 >nul
title ZEKIYE JARVIS

cd /d "%~dp0\.."

echo.
echo ╔══════════════════════════════════════════════╗
echo ║         ZEKIYE JARVIS Başlatılıyor           ║
echo ╚══════════════════════════════════════════════╝

:: Ollama başlat (çalışmıyorsa)
tasklist | find "ollama" >nul 2>&1
if errorlevel 1 (
    echo [i] Ollama servisi başlatılıyor...
    start /B "" ollama serve
    timeout /t 4 /nobreak >nul
)

:: JARVIS API
echo [i] JARVIS API başlatılıyor: http://localhost:8000
start "ZEKIYE JARVIS API" /B python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

:: Tarayıcı aç
timeout /t 3 /nobreak >nul
echo [i] Tarayıcı açılıyor...
start http://localhost:8000

echo.
echo [✓] ZEKIYE JARVIS çalışıyor.
echo [i] Durdurmak için bu pencereyi kapatın.
echo.

pause
