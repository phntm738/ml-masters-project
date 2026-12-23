import os
import time
from urllib.parse import quote_plus

# Service
START_TIME = time.time()

INFO = """Сервис автоматической классификации электрокардиографических сигналов разработан на базе фреймворка FastAPI с использованием моделей машинного обучения, обученных на данных PTB-XL.
Сервис позволяет пользователю получить перечень доступных моделей, выбрать одну из них, загрузить запись ЭКГ в формате CSV и получить результат классификации. 
В процессе обработки выполняются проверка корректности входных данных, предобработка сигнала, извлечение признаков и применение выбранной модели. При отсутствии выбора по умолчанию используется логистическая регрессия.
Результат классификации возвращается в формате JSON в виде бинарного вектора, отражающего принадлежность ЭКГ к одному или нескольким диагностическим суперклассам: NORM, MI, STTC, CD и HYP.
Предусмотрены авторизация пользователей посредством JWT, обработка ошибочных запросов и возможность интеграции с базой данных для хранения истории классификаций.
"""  # noqa: E501

DEBUG = os.environ.get("DEBUG", "False").strip().lower() == "true"

# Auth
JWT_KEY = os.environ.get("JWT_KEY")
if not JWT_KEY:
    raise ValueError("JWT_KEY environment variable not set")

# Database
DB_USER = os.environ.get("DB_USER")
if not DB_USER:
    raise ValueError("DB_USER environment variable not set")

DB_PASSWORD = os.environ.get("DB_PASSWORD")
if not DB_PASSWORD:
    raise ValueError("DB_PASSWORD environment variable not set")

DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_PORT = int(os.environ.get("DB_PORT", 5432))

DB_NAME = os.environ.get("DB_NAME", "ecg_classifier")

DB_POOL_SIZE = int(os.environ.get("DB_POOL_SIZE", 10))

pwd = quote_plus(DB_PASSWORD)
DB_URL = os.environ.get(
    "DB_URL", f"postgresql+asyncpg://{DB_USER}:{pwd}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)


__all__ = [
    "START_TIME",
    "INFO",
    "DEBUG",
    "JWT_KEY",
    "DB_USER",
    "DB_PASSWORD",
    "DB_HOST",
    "DB_PORT",
    "DB_NAME",
    "DB_POOL_SIZE",
    "DB_URL",
]
