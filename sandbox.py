import asyncio
import logging
import os
import tempfile
from typing import Tuple

logger = logging.getLogger("SANDBOX")

class Sandbox:
    """
    Güvenli kod çalıştırma ortamı.
    Şimdilik basit bir tempfile ve subprocess kullanıyor.
    Gelecekte Docker/gVisor gibi daha izole ortamlar kullanılabilir.
    """
    def __init__(self):
        pass

    async def run_code(self, code: str, timeout: int = 10) -> Tuple[bool, str]:
        """Verilen Python kodunu güvenli bir ortamda çalıştırır."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            temp_file_path = f.name

        cmd = ["python3", temp_file_path]
        process = None
        stdout = ""
        stderr = ""
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
            stdout = stdout.decode().strip()
            stderr = stderr.decode().strip()

            if process.returncode == 0:
                logger.info(f"Sandbox kodu başarıyla çalıştı. Çıktı: {stdout}")
                return True, stdout
            else:
                logger.warning(f"Sandbox kodu hata ile çalıştı. Hata: {stderr}")
                return False, stderr
        except asyncio.TimeoutError:
            if process:
                process.kill()
                await process.wait()
            logger.error(f"Sandbox kodu zaman aşımına uğradı ({timeout}s).")
            return False, f"Zaman aşımı ({timeout}s)"
        except Exception as e:
            logger.error(f"Sandbox çalıştırma hatası: {e}")
            return False, str(e)
        finally:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)

# Örnek kullanım
if __name__ == "__main__":
    async def test_sandbox():
        sandbox = Sandbox()

        # Başarılı kod
        success, output = await sandbox.run_code("print(\"Hello from sandbox!\")")
        print(f"Başarılı test: {success}, Çıktı: {output}")

        # Hatalı kod
        success, output = await sandbox.run_code("raise ValueError(\"Test hatası\")")
        print(f"Hatalı test: {success}, Çıktı: {output}")

        # Zaman aşımı
        success, output = await sandbox.run_code("import time\ntime.sleep(5)", timeout=2)
        print(f"Zaman aşımı testi: {success}, Çıktı: {output}")

    asyncio.run(test_sandbox())
