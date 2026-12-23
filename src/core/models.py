from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent
MODELS_DIR = CORE_DIR / "models"


async def check_models() -> bool:
    return True
