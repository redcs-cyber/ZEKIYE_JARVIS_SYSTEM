@echo off
chcp 65001 >nul
title ZEKIYE JARVIS Kurulum

echo.
echo ╔══════════════════════════════════════════════╗
echo ║      ZEKIYE JARVIS - Kurulum Başlatıldı      ║
echo ║      DARWIN-ES Mutation Scheduler v1.0       ║
echo ╚══════════════════════════════════════════════╝
echo.

:: ── Python Kontrolü ──────────────────────────────
echo [1/8] Python kontrol ediliyor...
python --version >nul 2>&1
if errorlevel 1 (
    echo [!] Python bulunamadi. Indiriliyor...
    powershell -Command "& {
        $url = 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe'
        $out = '%TEMP%\python_installer.exe'
        Invoke-WebRequest -Uri $url -OutFile $out
        Start-Process $out -ArgumentList '/quiet InstallAllUsers=1 PrependPath=1' -Wait
    }"
    echo [✓] Python kuruldu.
) else (
    echo [✓] Python mevcut.
)

:: ── pip Güncelleme ────────────────────────────────
echo [2/8] pip güncelleniyor...
python -m pip install --upgrade pip --quiet
echo [✓] pip güncel.

:: ── Gereksinimler ─────────────────────────────────
echo [3/8] Python paketleri kuruluyor...
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [!] Hata: Paketler kurulamaді. requirements.txt kontrol edin.
    pause
    exit /b 1
)
echo [✓] Paketler kuruldu.

:: ── Ollama ────────────────────────────────────────
echo [4/8] Ollama kontrol ediliyor...
ollama --version >nul 2>&1
if errorlevel 1 (
    echo [!] Ollama bulunamadi. Indiriliyor...
    powershell -Command "& {
        $url = 'https://ollama.ai/download/OllamaSetup.exe'
        $out = '%TEMP%\ollama_setup.exe'
        Invoke-WebRequest -Uri $url -OutFile $out
        Start-Process $out -ArgumentList '/quiet' -Wait
    }"
    echo [✓] Ollama kuruldu.
    echo [i] Ollama servisi başlatılıyor...
    start /B ollama serve
    timeout /t 5 /nobreak >nul
) else (
    echo [✓] Ollama mevcut.
)

:: ── Model İndir ───────────────────────────────────
echo [5/8] Mistral modeli indiriliyor (ilk kurulumda uzun sürebilir)...
ollama pull mistral
if errorlevel 1 (
    echo [!] Mistral indirilemedi, llama3 deneniyor...
    ollama pull llama3
)
echo [✓] Model hazır.

:: ── Dizinler ──────────────────────────────────────
echo [6/8] Dizinler oluşturuluyor...
if not exist "logs"   mkdir logs
if not exist "config" mkdir config
if not exist "models" mkdir models
echo [✓] Dizinler hazır.

:: ── Vosk Model (opsiyonel) ───────────────────────
echo [7/8] Vosk Türkçe modeli (offline STT)...
if not exist "models\vosk-model-tr" (
    echo [i] Vosk modeli indirilmek isteniyor. (Opsiyonel, 50MB)
    choice /C YN /M "Vosk offline STT modeli indirilsin mi?"
    if errorlevel 1 if not errorlevel 2 (
        powershell -Command "& {
            $url = 'https://alphacephei.com/vosk/models/vosk-model-small-tr-0.3.zip'
            $out = '%TEMP%\vosk_tr.zip'
            Invoke-WebRequest -Uri $url -OutFile $out
            Expand-Archive $out -DestinationPath 'models\'
            Rename-Item 'models\vosk-model-small-tr-0.3' 'models\vosk-model-tr'
        }"
        echo [✓] Vosk modeli kuruldu.
    )
) else (
    echo [✓] Vosk modeli mevcut.
)

:: ── Startup Kaydı ─────────────────────────────────
echo [8/8] Windows startup'a ekleniyor...
set STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup
set CURRENT_DIR=%~dp0

echo @echo off > "%STARTUP%\zekiye_jarvis.bat"
echo cd /d "%CURRENT_DIR%" >> "%STARTUP%\zekiye_jarvis.bat"
echo start /B ollama serve >> "%STARTUP%\zekiye_jarvis.bat"
echo timeout /t 3 /nobreak ^>nul >> "%STARTUP%\zekiye_jarvis.bat"
echo start /B python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 >> "%STARTUP%\zekiye_jarvis.bat"

echo [✓] Startup kaydı yapıldı.

echo.
echo ╔══════════════════════════════════════════════╗
echo ║            KURULUM TAMAMLANDI!               ║
echo ║                                              ║
echo ║  Başlatmak için: start.bat                   ║
echo ║  Tarayıcı: http://localhost:8000             ║
echo ║  Mobil: http://[IP]:8000                     ║
echo ╚══════════════════════════════════════════════╝
echo.

choice /C YN /M "Şimdi başlatılsın mı?"
if errorlevel 1 if not errorlevel 2 (
    call start.bat
)

pause
