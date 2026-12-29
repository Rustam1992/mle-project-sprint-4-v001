"""FastAPI-сервис музыкальных рекомендаций: offline + online."""
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
import math
import os

import pyarrow.dataset as ds
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "artifacts" / "recommendations"
MAX_K = 100
HISTORY_SIZE = 10
ONLINE_HISTORY_SIZE = 3


class RecommendationRequest(BaseModel):
    user_id: int = Field(ge=0, le=2**63 - 1)
    k: int = Field(default=10, ge=1, le=MAX_K)


class EventRequest(BaseModel):
    user_id: int = Field(ge=0, le=2**63 - 1)
    track_id: int = Field(ge=0, le=2**63 - 1)


class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: list[int]
    sources: list[str]
    recent_history: list[int]


class EventStore:
    """Хранит последние события текущей сессии сервиса в памяти."""

    def __init__(self):
        self.events = defaultdict(lambda: deque(maxlen=HISTORY_SIZE))
        self.lock = Lock()

    def put(self, user_id: int, track_id: int) -> None:
        with self.lock:
            self.events[user_id].appendleft(track_id)

    def get(self, user_id: int) -> list[int]:
        with self.lock:
            # Копия: события могут добавляться параллельно с рекомендациями.
            return list(self.events.get(user_id, ()))


def open_dataset(path: Path, columns: set[str]):
    """Проверяем наличие файла и требуемых столбцов при запуске."""
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл: {path}. Выполните этапы 1–3.")
    dataset = ds.dataset(path, format="parquet")
    missing = columns - set(dataset.schema.names)
    if missing:
        raise ValueError(f"{path.name}: отсутствуют поля {sorted(missing)}")
    return dataset


def ranked_ids(rows: list[dict], id_column: str) -> tuple[int, ...]:
    """Сортируем по рангу (не полагаемся на порядок строк в parquet)."""
    ordered = sorted(rows, key=lambda row: (row["rank"], row[id_column]))
    return tuple(dict.fromkeys(int(row[id_column]) for row in ordered))


def key_filter(dataset, column: str, identifier: int):
    """Не обращаемся к parquet с ID вне диапазона типа его столбца."""
    import pyarrow as pa

    dtype = dataset.schema.field(column).type
    if pa.types.is_integer(dtype):
        bits = dtype.bit_width
        if pa.types.is_signed_integer(dtype):
            if not -(2 ** (bits - 1)) <= identifier < 2 ** (bits - 1):
                return None
        elif not 0 <= identifier < 2**bits:
            return None
    return ds.field(column) == identifier


class Recommendations:
    def __init__(self, data_dir: Path):
        self.personal = open_dataset(
            data_dir / "recommendations.parquet",
            {"user_id", "track_id", "rank"},
        )
        self.similar = open_dataset(
            data_dir / "similar.parquet",
            {"track_id", "similar_track_id", "score", "rank"},
        )
        popular = open_dataset(
            data_dir / "top_popular.parquet", {"track_id", "rank"}
        )
        self.popular = ranked_ids(
            popular.to_table(columns=["track_id", "rank"]).to_pylist(),
            "track_id",
        )
        if not self.popular:
            raise ValueError("top_popular.parquet не содержит рекомендаций")

    @lru_cache(maxsize=4096)
    def offline(self, user_id: int) -> tuple[int, ...]:
        """Готовые персональные рекомендации ALS + CatBoost."""
        condition = key_filter(self.personal, "user_id", user_id)
        if condition is None:
            return ()
        rows = self.personal.to_table(
            columns=["track_id", "rank"],
            filter=condition,
        ).to_pylist()
        return ranked_ids(rows, "track_id")

    @lru_cache(maxsize=4096)
    def similar_to(self, track_id: int) -> tuple[tuple[int, float, int], ...]:
        """Кандидаты Item-to-Item ALS для одного прослушанного трека."""
        condition = key_filter(self.similar, "track_id", track_id)
        if condition is None:
            return ()
        rows = self.similar.to_table(
            columns=["similar_track_id", "score", "rank"],
            filter=condition,
        ).to_pylist()
        return tuple(
            (int(row["similar_track_id"]), float(row["score"]), int(row["rank"]))
            for row in rows
            if math.isfinite(row["score"])
        )

    def online(self, history: list[int]) -> list[int]:
        """Объединяем похожие треки для трёх последних событий."""
        # score, свежесть исходного события, rank похожего трека.
        best: dict[int, tuple[float, int, int]] = {}
        seen = set(history)
        for recency, track_id in enumerate(history[:ONLINE_HISTORY_SIZE]):
            for candidate, score, rank in self.similar_to(track_id):
                if candidate in seen:
                    continue
                value = (score, -recency, -rank)
                if candidate not in best or value > best[candidate]:
                    best[candidate] = value

        # Максимальный ALS score; при равенстве — свежесть, rank и ID.
        return sorted(
            best, key=lambda item: (-best[item][0], -best[item][1], -best[item][2], item)
        )


def blend(
    online: list[int],
    offline: tuple[int, ...],
    popular: tuple[int, ...],
    history: list[int],
    k: int,
) -> tuple[list[int], list[str]]:
    """Нечётные позиции — online, чётные — offline; без дубликатов."""
    result, sources = [], []
    seen = set(history)
    online_iter = iter(online)
    offline_iter = iter(offline if offline else popular)
    offline_source = "offline" if offline else "popular"

    def add_next(iterator, source):
        for item in iterator:
            if item not in seen:
                seen.add(item)
                result.append(item)
                sources.append(source)
                return True
        return False

    while len(result) < k:
        added_online = add_next(online_iter, "online")
        if len(result) == k:
            break
        added_offline = add_next(offline_iter, offline_source)
        if not added_online and not added_offline:
            break

    # Если одного источника недостаточно, другой уже продолжит выдачу.
    # Если обоих не хватило, дополняем популярными треками.
    popular_iter = iter(popular)
    while len(result) < k and add_next(popular_iter, "popular"):
        pass
    return result, sources


@asynccontextmanager
async def lifespan(app: FastAPI):
    data_dir = Path(os.environ.get("RECOMMENDATIONS_DATA_DIR", str(DEFAULT_DATA_DIR)))
    app.state.recommender = Recommendations(data_dir)
    app.state.events = EventStore()
    yield
    # Не оставляем закэшированные экземпляры при повторном запуске.
    app.state.recommender.offline.cache_clear()
    app.state.recommender.similar_to.cache_clear()


app = FastAPI(title="Music Recommendations", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/events")
def put_event(body: EventRequest, request: Request):
    request.app.state.events.put(body.user_id, body.track_id)
    return {"status": "ok"}


@app.post("/recommendations", response_model=RecommendationResponse)
def get_recommendations(body: RecommendationRequest, request: Request):
    recommender = request.app.state.recommender
    history = request.app.state.events.get(body.user_id)
    personal = recommender.offline(body.user_id)
    online = recommender.online(history)
    tracks, sources = blend(online, personal, recommender.popular, history, body.k)
    return RecommendationResponse(
        user_id=body.user_id,
        recommendations=tracks,
        sources=sources,
        recent_history=history,
    )
