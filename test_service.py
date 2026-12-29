"""Интеграционное тестирование HTTP API в отдельном процессе Uvicorn."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pyarrow.dataset as ds
import pyarrow.parquet as pq

from recommendations_service import DEFAULT_DATA_DIR, key_filter

ROOT = Path(__file__).resolve().parent
K = 10


def http(base_url: str, path: str, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(base_url + path, data=data,
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=180) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


@contextmanager
def running_service(data_dir: Path):
    """Запускаем настоящий HTTP-сервис на свободном локальном порту."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, RECOMMENDATIONS_DATA_DIR=str(data_dir.resolve()))
    with tempfile.TemporaryFile(mode="w+t") as server_log:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "recommendations_service:app",
             "--host", "127.0.0.1", "--port", str(port), "--workers", "1"],
            cwd=ROOT, env=env, stdout=server_log, stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(150):
                if process.poll() is not None:
                    raise RuntimeError("Uvicorn завершился до запуска")
                try:
                    status, body = http(base_url, "/health")
                    if status == 200 and body == {"status": "ok"}:
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("Сервис не запустился за 30 секунд")
            yield base_url
        except BaseException:
            server_log.seek(0)
            print("\n--- Uvicorn log ---\n" + server_log.read(), file=sys.stderr)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def first_values(path: Path, column: str, n: int) -> list[int]:
    result = {}
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1000, columns=[column]
    ):
        for value in batch.column(0).to_pylist():
            result[int(value)] = None
            if len(result) == n:
                return list(result)
    if not result:
        raise RuntimeError(f"Пустой файл: {path}")
    return list(result)


def read_ranked(path: Path, id_col: str, key: int | None = None) -> list[int]:
    dataset = ds.dataset(path, format="parquet")
    condition = None if key is None else key_filter(dataset, "user_id", key)
    if key is not None and condition is None:
        return []
    rows = dataset.to_table(columns=[id_col, "rank"], filter=condition).to_pylist()
    rows.sort(key=lambda row: (row["rank"], row[id_col]))
    return list(dict.fromkeys(int(row[id_col]) for row in rows))


def assert_response(base_url: str, user_id: int, k: int = K):
    status, body = http(base_url, "/recommendations", {"user_id": user_id, "k": k})
    print(f"POST /recommendations user_id={user_id}, k={k}: HTTP {status}")
    print(json.dumps(body, ensure_ascii=False))
    assert status == 200, body
    assert body["user_id"] == user_id
    assert 0 < len(body["recommendations"]) <= k
    assert len(body["recommendations"]) == len(set(body["recommendations"]))
    assert len(body["recommendations"]) == len(body["sources"])
    assert set(body["sources"]) <= {"offline", "online", "popular"}
    return body


def run_tests(data_dir: Path):
    personal_path = data_dir / "recommendations.parquet"
    popular_path = data_dir / "top_popular.parquet"
    similar_path = data_dir / "similar.parquet"

    known_user = first_values(personal_path, "user_id", 1)[0]
    # В проекте user_id хранится как int32. Проверяем отсутствие и для int64.
    unknown_user = 2**63 - 1
    while read_ranked(personal_path, "track_id", unknown_user):
        unknown_user -= 1
    offline = read_ranked(personal_path, "track_id", known_user)
    popular = read_ranked(popular_path, "track_id")
    event_ids = first_values(similar_path, "track_id", 3)
    expected_history = list(reversed(event_ids))

    print("Тестирование на реальных parquet-файлах проекта")
    with running_service(data_dir) as base_url:
        print("\n[1] Новый пользователь: нет персональных рекомендаций и истории")
        body = assert_response(base_url, unknown_user)
        assert body["recent_history"] == []
        assert body["recommendations"] == popular[:K]
        assert body["sources"] == ["popular"] * min(K, len(popular))
        print("PASS: fallback на популярные треки")

        print("\n[2] Известный пользователь: персональные рекомендации, нет истории")
        body = assert_response(base_url, known_user)
        expected = list(dict.fromkeys(offline + popular))[:K]
        assert body["recent_history"] == []
        assert body["recommendations"] == expected
        assert body["sources"] == [
            "offline" if index < len(offline) else "popular"
            for index in range(len(expected))
        ]
        print("PASS: персональный офлайн-список в порядке ранга")

        print("\n[3] Известный пользователь: персональные рекомендации и история")
        for track_id in event_ids:
            status, body = http(base_url, "/events",
                                {"user_id": known_user, "track_id": track_id})
            print(f"POST /events track_id={track_id}: HTTP {status} {body}")
            assert status == 200 and body["status"] == "ok"

        body = assert_response(base_url, known_user)
        assert body["recent_history"] == expected_history
        assert not set(body["recommendations"]) & set(expected_history)
        assert body["sources"][0] == "online"
        if set(offline) - set(expected_history) - {body["recommendations"][0]}:
            assert body["sources"][1] == "offline"

        # Проверяем происхождение всех кандидатов online и offline.
        similar = ds.dataset(similar_path, format="parquet")
        candidates = set(
            similar.to_table(
                columns=["similar_track_id"],
                filter=ds.field("track_id").isin(event_ids),
            ).column("similar_track_id").to_pylist()
        )
        for track, source in zip(body["recommendations"], body["sources"]):
            if source == "online":
                assert track in candidates
            elif source == "offline":
                assert track in offline
            else:
                assert track in popular
        print("PASS: смешивание источников, история, отсутствие дубликатов")

        print("\n[Дополнительно] Проверка ограничения k")
        status, _ = http(base_url, "/recommendations", {"user_id": known_user, "k": 0})
        assert status == 422
        print("PASS: некорректный k отклонён с HTTP 422")

        body = assert_response(base_url, known_user, k=1)
        assert len(body["recommendations"]) == 1
        print("PASS: k=1 соблюдается")

    print("\nИТОГ: 3/3 обязательных сценариев и 2 дополнительные проверки пройдены.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Папка с реальными рекомендациями этапов 1–3.")
    args = parser.parse_args()
    run_tests(args.data_dir.resolve())


if __name__ == "__main__":
    main()
