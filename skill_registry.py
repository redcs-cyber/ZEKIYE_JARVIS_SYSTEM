import json
import logging
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger("SKILL_REGISTRY")

class SkillRegistry:
    def __init__(self, skill_dir: str = "skills"):
        self.skill_dir = Path(skill_dir)
        self.skills: Dict[str, Dict[str, Any]] = {}
        self._load_skills()

    def _load_skills(self):
        self.skill_dir.mkdir(exist_ok=True)
        for skill_path in self.skill_dir.glob("*.json"):
            try:
                with open(skill_path, "r") as f:
                    skill_data = json.load(f)
                skill_name = skill_path.stem
                self.skills[skill_name] = skill_data
                logger.info(f"Skill yüklendi: {skill_name}")
            except Exception as e:
                logger.error(f"Skill yüklenirken hata oluştu {skill_path}: {e}")

    def get_skill(self, name: str) -> Optional[Dict[str, Any]]:
        return self.skills.get(name)

    def list_skills(self) -> List[str]:
        return list(self.skills.keys())

    def add_skill(self, name: str, skill_data: Dict[str, Any]):
        skill_path = self.skill_dir / f"{name}.json"
        with open(skill_path, "w") as f:
            json.dump(skill_data, f, indent=2)
        self.skills[name] = skill_data
        logger.info(f"Skill eklendi: {name}")

    def remove_skill(self, name: str):
        skill_path = self.skill_dir / f"{name}.json"
        if skill_path.exists():
            skill_path.unlink()
            if name in self.skills:
                del self.skills[name]
                logger.info(f"Skill silindi: {name}")

# Örnek kullanım (isteğe bağlı)
if __name__ == "__main__":
    registry = SkillRegistry()
    registry.add_skill("weather", {
        "description": "Hava durumu bilgisini getirir.",
        "function": "get_weather",
        "parameters": {"location": "str"}
    })
    print(registry.list_skills())
    print(registry.get_skill("weather"))
