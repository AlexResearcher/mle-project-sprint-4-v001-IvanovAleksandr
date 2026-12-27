import logging
from collections import deque
from contextlib import asynccontextmanager
from itertools import zip_longest
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Query, Request
from pydantic import BaseModel, Field

DATA_DIR = Path(__file__).resolve().parent / "service_data"
MAX_RECOMMENDATIONS = 10
HISTORY_SIZE = 3
logger = logging.getLogger("uvicorn.error")


class ListeningEvent(BaseModel):
    user_id: int = Field(ge=0)
    track_id: int = Field(ge=0)


class Recommendations:
    def __init__(self, data_dir: Path):
        top = pd.read_parquet(
            data_dir / "top_popular.parquet",
            columns=["track_id", "rank"],
        )
        self.popular = top.sort_values("rank")["track_id"].head(MAX_RECOMMENDATIONS).tolist()

        personal = pd.read_parquet(
            data_dir / "recommendations.parquet",
            columns=["user_id", "track_id", "rank"],
            filters=[("rank", "<=", MAX_RECOMMENDATIONS)],
        )
        self.personal = (
            personal.sort_values(["user_id", "rank"])
            .set_index("user_id")["track_id"]
        )

        similar = pd.read_parquet(
            data_dir / "similar.parquet",
            columns=["track_id", "similar_track_id", "score", "rank"],
            filters=[("rank", "<=", MAX_RECOMMENDATIONS)],
        )
        self.similar = similar.sort_values(["track_id", "rank"]).set_index("track_id")

        self.history: dict[int, deque[int]] = {}
        logger.info("Готово: %d персональных пар, %d похожих пар", len(self.personal), len(self.similar))

    def record_listen(self, user_id: int, track_id: int) -> None:
        # возвращает существующий словарь последних прослушиваний либо создает его при первом событии
        history = self.history.setdefault(user_id, deque(maxlen=HISTORY_SIZE))
        history.appendleft(track_id)

    def get_online(self, user_id: int) -> list[int]:
        """  
        Подбирает треки по онлайн-истории.
        Для каждого недавнего прослушивания метод ищет похожие треки в self.similar. 
        Если у исходного трека есть соседи, метод перебирает пары similar_track_id и score. 
        Треки из самой недавней истории пропускаются при формировании онлайн-кандидатов.
        """
        recent_tracks = self.history.get(user_id, ())
        scores = {}

        for track_id in recent_tracks:
            if track_id not in self.similar.index:
                continue
            neighbors = self.similar.loc[[track_id], ["similar_track_id", "score"]]
            for neighbor_id, score in neighbors.itertuples(index=False, name=None):
                if neighbor_id in recent_tracks:
                    continue
                scores[neighbor_id] = max(score, scores.get(neighbor_id, float("-inf")))

        return sorted(scores, key=scores.__getitem__, reverse=True)

    def get(self, user_id: int, k: int) -> list[int]:
        """
        Сначала get() выбирает офлайн-список. 
        Если user_id есть в self.personal.index, берет персональные треки. Иначе использует self.popular. 
        Затем вызывает get_online() и чередует два списка через zip_longest(online, offline).
        Как только в recs набралось k треков, метод возвращает результат. 
        При пустом онлайн-списке весь результат берется из офлайн-выдачи.
        """
        if user_id in self.personal.index:
            offline = self.personal.loc[[user_id]].tolist()
        else:
            offline = self.popular

        online = self.get_online(user_id)
        recs = []
        seen = set()

        for pair in zip_longest(online, offline):
            for track_id in pair:
                if track_id is None or track_id in seen:
                    continue
                recs.append(track_id)
                seen.add(track_id)
                if len(recs) == k:
                    return recs

        return recs


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommendations = Recommendations(DATA_DIR)
    yield


app = FastAPI(title="Рекомендации музыки", lifespan=lifespan)


@app.post("/events", status_code=201)
async def record_event(event: ListeningEvent, request: Request):
    request.app.state.recommendations.record_listen(event.user_id, event.track_id)
    return {"status": "ok"}


@app.post("/recommendations")
async def recommend(
    request: Request,
    user_id: int = Query(ge=0),
    k: int = Query(default=MAX_RECOMMENDATIONS, ge=1, le=MAX_RECOMMENDATIONS),
):
    return {"recs": request.app.state.recommendations.get(user_id, k)}
