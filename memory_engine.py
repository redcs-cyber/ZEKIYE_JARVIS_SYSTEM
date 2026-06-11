import sqlite3
import json
import time
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("MEMORY_ENGINE")

class MemoryEngine:
    def __init__(self, db_path: str = "memory.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                type TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT
            )
        """)
        conn.commit()
        conn.close()
        logger.info(f"Bellek veritabanı başlatıldı: {self.db_path}")

    def add_memory(self, type: str, content: str, metadata: Optional[Dict[str, Any]] = None):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        timestamp = time.time()
        metadata_json = json.dumps(metadata) if metadata else "{}"
        cursor.execute(
            "INSERT INTO memories (timestamp, type, content, metadata) VALUES (?, ?, ?, ?)",
            (timestamp, type, content, metadata_json)
        )
        conn.commit()
        conn.close()
        logger.debug(f"Bellek eklendi (tip: {type}, içerik: {content[:50]}...)")

    def get_memories(self, type: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        query = "SELECT timestamp, type, content, metadata FROM memories"
        params = []
        if type:
            query += " WHERE type = ?"
            params.append(type)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        memories = []
        for row in rows:
            timestamp, mem_type, content, metadata_json = row
            memories.append({
                "timestamp": timestamp,
                "type": mem_type,
                "content": content,
                "metadata": json.loads(metadata_json)
            })
        logger.debug(f"{len(memories)} adet bellek getirildi (tip: {type or 'tümü'})")
        return memories

    def clear_memories(self, type: Optional[str] = None):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        if type:
            cursor.execute("DELETE FROM memories WHERE type = ?", (type,))
            logger.info(f"'{type}' tipindeki tüm bellekler temizlendi.")
        else:
            cursor.execute("DELETE FROM memories")
            logger.info("Tüm bellekler temizlendi.")
        conn.commit()
        conn.close()

# Örnek kullanım
if __name__ == "__main__":
    async def test_memory_engine():
        mem_engine = MemoryEngine("test_memory.db")
        mem_engine.clear_memories() # Önceki test verilerini temizle

        mem_engine.add_memory("chat", "Merhaba, nasılsın?", {"user": "Alice"})
        mem_engine.add_memory("action", "Dosya oluşturuldu: rapor.txt", {"file_name": "rapor.txt"})
        mem_engine.add_memory("chat", "İyiyim, teşekkür ederim. Sen nasılsın?", {"user": "Bob"})

        print("\nTüm bellekler:")
        all_memories = mem_engine.get_memories()
        for mem in all_memories:
            print(mem)

        print("\n'chat' tipindeki bellekler:")
        chat_memories = mem_engine.get_memories(type="chat", limit=1)
        for mem in chat_memories:
            print(mem)

        mem_engine.clear_memories(type="action")
        print("\n'action' bellekleri temizlendikten sonra tüm bellekler:")
        all_memories_after_clear = mem_engine.get_memories()
        for mem in all_memories_after_clear:
            print(mem)

    import asyncio
    asyncio.run(test_memory_engine())
