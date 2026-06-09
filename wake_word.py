"""
ZEKIYE Wake Word Detector
"zekiye" kelimesini sürekli dinler, algılayınca API'ye yönlendirir
Vosk (offline) veya SpeechRecognition (online fallback) kullanır
"""

import asyncio
import json
import logging
import queue
import threading
import time
from pathlib import Path

import httpx

logger = logging.getLogger("WAKE_WORD")

WAKE_WORD = "zekiye"
API_URL = "http://localhost:8000/command"
VOSK_MODEL_PATH = "models/vosk-model-tr"


class WakeWordDetector:
    """
    Sürekli dinleme modülü.
    "zekiye" kelimesi duyulunca aktif komut moduna geçer.
    """

    def __init__(self):
        self.active = False
        self.listening = False
        self._stop_event = threading.Event()
        self.audio_queue = queue.Queue()
        self._backend = self._detect_backend()

    def _detect_backend(self) -> str:
        """Kullanılabilir STT backend'i tespit et"""
        vosk_path = Path(VOSK_MODEL_PATH)
        if vosk_path.exists():
            try:
                import vosk
                logger.info("[WAKE] Vosk backend seçildi (offline)")
                return "vosk"
            except ImportError:
                pass

        try:
            import speech_recognition
            logger.info("[WAKE] SpeechRecognition backend seçildi (online fallback)")
            return "sr"
        except ImportError:
            logger.warning("[WAKE] Hiçbir STT backend bulunamadı. Yalnızca API modu aktif.")
            return "none"

    def start(self):
        """Arka planda dinlemeyi başlat"""
        if self._backend == "none":
            logger.warning("[WAKE] STT yok — wake word devre dışı")
            return

        self._stop_event.clear()
        thread = threading.Thread(target=self._listen_loop, daemon=True)
        thread.start()
        logger.info(f"[WAKE] Dinleme başladı. Wake word: '{WAKE_WORD}'")

    def stop(self):
        self._stop_event.set()
        logger.info("[WAKE] Dinleme durduruldu.")

    def _listen_loop(self):
        if self._backend == "vosk":
            self._vosk_loop()
        elif self._backend == "sr":
            self._sr_loop()

    def _vosk_loop(self):
        """Vosk ile offline tanıma döngüsü"""
        try:
            import vosk
            import sounddevice as sd

            sample_rate = 16000
            model = vosk.Model(VOSK_MODEL_PATH)
            rec = vosk.KaldiRecognizer(model, sample_rate)

            with sd.RawInputStream(
                samplerate=sample_rate,
                blocksize=8000,
                dtype="int16",
                channels=1,
                callback=lambda data, *_: self.audio_queue.put(bytes(data))
            ):
                logger.info("[WAKE] Vosk dinliyor...")
                while not self._stop_event.is_set():
                    try:
                        data = self.audio_queue.get(timeout=0.5)
                    except queue.Empty:
                        continue

                    if rec.AcceptWaveform(data):
                        result = json.loads(rec.Result())
                        text = result.get("text", "").lower()
                        if text:
                            logger.debug(f"[VOSK] Duyuldu: {text}")
                            self._process_text(text)

        except Exception as e:
            logger.error(f"[WAKE] Vosk hatası: {e}")

    def _sr_loop(self):
        """SpeechRecognition ile dinleme döngüsü"""
        try:
            import speech_recognition as sr

            r = sr.Recognizer()
            r.energy_threshold = 300
            r.pause_threshold = 0.8

            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=1)
                logger.info("[WAKE] SpeechRecognition dinliyor...")

                while not self._stop_event.is_set():
                    try:
                        audio = r.listen(source, timeout=2, phrase_time_limit=5)
                        text = r.recognize_google(audio, language="tr-TR").lower()
                        logger.debug(f"[SR] Duyuldu: {text}")
                        self._process_text(text)
                    except sr.WaitTimeoutError:
                        pass
                    except sr.UnknownValueError:
                        pass
                    except sr.RequestError as e:
                        logger.error(f"[SR] API hatası: {e}")
                        time.sleep(2)

        except Exception as e:
            logger.error(f"[WAKE] SR hatası: {e}")

    def _process_text(self, text: str):
        """Metni işle - wake word kontrolü yap"""
        if WAKE_WORD not in text:
            return

        # Wake word'ü temizle, kalan komut al
        command = text.replace(WAKE_WORD, "").strip()

        if command:
            logger.info(f"[WAKE] ✓ Wake word + komut: '{command}'")
            asyncio.run(self._send_command(command))
        else:
            logger.info(f"[WAKE] ✓ Wake word algılandı, komut bekleniyor...")
            # Kısa bir pencere daha dinle
            time.sleep(0.5)

    async def _send_command(self, text: str):
        """Komutu API'ye gönder"""
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    API_URL,
                    json={"text": text, "source": "wake_word"},
                )
                data = resp.json()
                logger.info(f"[WAKE] Yanıt: {data.get('response', '')[:100]}")

                # TTS ile yanıtı seslendir
                await self._speak(data.get("response", ""))

        except Exception as e:
            logger.error(f"[WAKE] API hatası: {e}")

    async def _speak(self, text: str):
        """TTS endpoint'ini çağır"""
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                await client.post(
                    "http://localhost:8000/tts",
                    json={"text": text[:300]},
                )
        except Exception:
            pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    detector = WakeWordDetector()
    detector.start()

    print(f"""
╔══════════════════════════════════════╗
║  ZEKIYE Wake Word Detector           ║
║  Wake word : '{WAKE_WORD}'           ║
║  Backend   : {detector._backend}     ║
║  Ctrl+C ile durdur                   ║
╚══════════════════════════════════════╝
""")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        detector.stop()
        print("\n[WAKE] Durduruldu.")
