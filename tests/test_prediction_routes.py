"""Проверка командного маршрута без подключения к PostgreSQL."""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "src")]
with patch.dict(os.environ, JWT_KEY="test-only", DB_USER="test", DB_PASSWORD="test"):
    from routing.models import get_user, router
    from services import classification

app = FastAPI()
app.include_router(router)


@pytest.fixture
def client():
    app.dependency_overrides[get_user] = lambda: object()
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


HEADER = b"I,II,III,AVR,AVL,AVF,V1,V2,V3,V4,V5,V6\n"
ROW = b"0," * 11 + b"0\n"
VALID = HEADER + ROW * 1000
LIMIT = 2 * 1024 * 1024


def cases():
    yield "Нет файла", None, 422, ""
    yield "Пустой CSV", b"", 422, ""
    yield "Расширение .txt", VALID, 422, ""
    yield "Неверная кодировка", b"\xff" + VALID, 422, ""
    yield "Нет заголовка", ROW * 1000, 422, ""
    yield "Другой порядок отведений", VALID.replace(b"I,II,", b"II,I,", 1), 422, ""
    yield "Дубликат отведения", VALID.replace(b"V6", b"V5"), 422, ""
    yield "11 отведений", VALID.replace(b",V6", b"").replace(b",0\n", b"\n"), 422, ""
    yield (
        "13 отведений",
        VALID.replace(b"V6", b"V6,V7").replace(b"0\n", b"0,0\n"),
        422,
        "",
    )
    yield "999 отсчётов", HEADER + ROW * 999, 422, ""
    yield "1001 отсчёт", VALID + ROW, 422, ""
    yield "Короткая строка", VALID[: -len(ROW)] + b"0,0\n", 422, ""
    yield "Лишняя ячейка", VALID[:-1] + b",0\n", 422, ""
    yield "Пустая строка", HEADER + ROW * 500 + b"\n" + ROW * 499, 422, ""
    yield "Разделитель ;", VALID.replace(b",", b";"), 422, ""
    yield "Незакрытая кавычка", HEADER + b'"' + ROW * 1000, 422, ""
    for value in ("", "abc", "NaN", "Inf", "-Inf", "1e999"):
        yield (
            f"Ячейка: {value or 'пропуск'}",
            VALID.replace(b"0,", value.encode() + b",", 1),
            422,
            "",
        )
    yield "Превышение 2 МиБ на 1 байт", b"x" * (LIMIT + 1), 413, ""
    yield "Неизвестная модель", VALID, 404, "?modelname=unknown"
    yield "Пустое имя модели", VALID, 422, "?modelname="
    yield "Имя модели: 101 символ", VALID, 422, "?modelname=" + "a" * 101
    yield "Метка tag: 51 символ", VALID, 422, "?tag=" + "a" * 51


def send(client, title, payload, query):
    name = "signal.txt" if title == "Расширение .txt" else "signal.csv"
    files = None if payload is None else {"file": (name, payload, "text/csv")}
    return client.post("/predict" + query, files=files)


@pytest.mark.parametrize(
    "title,payload,expected,query", list(cases()), ids=[case[0] for case in cases()]
)
def test_rejected_before_inference(client, title, payload, expected, query):
    with (
        patch.object(
            classification, "model_predict", new_callable=AsyncMock
        ) as inference,
    ):
        response = send(client, title, payload, query)
        inference.assert_not_called()
        assert response.status_code == expected, response.text
        assert response.json()["detail"]


def test_valid_control(client):
    with (
        patch.object(
            classification,
            "model_predict",
            new_callable=AsyncMock,
            return_value=[1, 0, 0, 0, 0],
        ) as inference,
    ):
        response = send(client, "Контроль", VALID, "?tag=" + "a" * 50)
        assert response.status_code == 200
        inference.assert_awaited_once()
        assert inference.await_args.args[0].shape == (1000, 12)


def test_requires_auth():
    with TestClient(app) as c:
        assert send(c, "Без токена", VALID, "").status_code in (401, 403)


def test_select_model(client):
    with patch.object(
        classification,
        "model_predict",
        new_callable=AsyncMock,
        return_value=[0, 1, 0, 0, 0],
    ) as infer:
        r = send(client, "Выбор", VALID, "?modelname=dwt_random_forest")
        assert r.json() == [0, 1, 0, 0, 0]
        assert infer.await_args.args[1] == "ML/models/dwt_random_forest.joblib"
