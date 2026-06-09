"""
ZEKIYE JARVIS - Mobil Köprü
Flutter uygulaması için LAN IP keşif ve bağlantı yönetimi
"""

import asyncio
import json
import socket
import time
from typing import List, Optional

import httpx

DISCOVERY_PORT = 8000
DISCOVERY_TIMEOUT = 2.0


async def discover_jarvis_on_lan() -> List[dict]:
    """
    LAN'da ZEKIYE JARVIS sunucularını tara.
    /health endpoint'ini kontrol eder.
    """
    # Yerel IP'yi al
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
    finally:
        s.close()

    # Subnet tara (örn: 192.168.1.x)
    subnet = ".".join(local_ip.split(".")[:3])
    found = []

    async def check_host(ip: str):
        url = f"http://{ip}:{DISCOVERY_PORT}/health"
        try:
            async with httpx.AsyncClient(timeout=DISCOVERY_TIMEOUT) as client:
                resp = await client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("name") == "ZEKIYE_JARVIS":
                        found.append({"ip": ip, "url": f"http://{ip}:{DISCOVERY_PORT}", **data})
        except Exception:
            pass

    tasks = [check_host(f"{subnet}.{i}") for i in range(1, 255)]
    await asyncio.gather(*tasks)
    return found


# Flutter için REST endpoint'leri dokumentasyonu
MOBILE_API_DOCS = """
ZEKIYE JARVIS Mobil API
========================

BASE_URL: http://<JARVIS_IP>:8000

Endpoint'ler:
─────────────────────────────────────────
GET  /health
  → {"status":"online","name":"ZEKIYE_JARVIS","darwin_generation":42,...}

POST /command
  Body: {"text": "saat kaç", "source": "mobile"}
  → {"response":"...","strategy":{"id":2,"name":"llm_inference"},"elapsed_ms":120,...}

GET  /darwin/stats
  → Tüm DARWIN-ES istatistikleri

GET  /darwin/distribution
  → Strateji olasılık dağılımı

WS   ws://<IP>:8000/ws
  Send: {"text": "komut"}
  Recv: {"type":"response","data":{...}}

POST /tts
  Body: {"text": "seslendirilecek metin"}

POST /darwin/reset
  → DARWIN-ES sıfırla
─────────────────────────────────────────
"""


if __name__ == "__main__":
    import asyncio
    print("LAN taranıyor...")
    servers = asyncio.run(discover_jarvis_on_lan())
    if servers:
        print(f"\n{len(servers)} JARVIS sunucusu bulundu:")
        for s in servers:
            print(f"  {s['ip']} → {s['url']} (GEN:{s.get('darwin_generation',0)})")
    else:
        print("JARVIS sunucusu bulunamadı.")
    print(MOBILE_API_DOCS)
