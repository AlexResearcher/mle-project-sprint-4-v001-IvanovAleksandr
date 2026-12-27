import argparse
from itertools import zip_longest
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

DATA_DIR = Path(__file__).resolve().parent / "service_data"
K = 10
# Берем вымышленный ID для теста за пределами диапазона реальных ID
COLD_USER_ID = 2**31


def fetch_recommendations(base_url: str, user_id: int) -> list[int]:
    response = requests.post(
        f"{base_url}/recommendations",
        params={"user_id": user_id, "k": K},
        timeout=30,
    )
    response.raise_for_status()
    recs = response.json()["recs"]
    assert isinstance(recs, list), f"Ожидался список: {recs}"
    assert 0 < len(recs) <= K, f"Некорректная длина выдачи: {recs}"
    assert all(type(track_id) is int for track_id in recs), f"Некорректные ID: {recs}"
    assert len(recs) == len(set(recs)), f"Повторы в выдаче: {recs}"
    return recs


def find_online_example(first_offline_track: int) -> tuple[int, list[int]]:
    """  
    Ищем наиболее подходящий трек, 
    который будет предложен пользователю, 
    который не похож на первую офлайн рекомендацию и на только что прослушанный
    """
    path = DATA_DIR / "similar.parquet"
    source = pq.ParquetFile(path)

    for batch in source.iter_batches(batch_size=2048, columns=["track_id", "similar_track_id", "rank"]):
        rows = batch.to_pandas()
        example = rows.loc[
            (rows["rank"] == 1)
            & (rows["similar_track_id"] != first_offline_track)
            & (rows["similar_track_id"] != rows["track_id"])
        ]
        if not example.empty:
            listened_track = int(example["track_id"].iloc[0])
            break
    else:
        raise AssertionError("В similar.parquet нет подходящего трека для проверки.")

    neighbors = pd.read_parquet(
        path,
        columns=["similar_track_id", "score", "rank"],
        filters=[("track_id", "==", listened_track), ("rank", "<=", K)],
    )
    online = (
        neighbors.loc[neighbors["similar_track_id"] != listened_track]
        .sort_values(["score", "rank"], ascending=[False, True])["similar_track_id"]
        .drop_duplicates()
        .tolist()
    )
    return listened_track, online


def main():
    parser = argparse.ArgumentParser(description="Три HTTP-проверки сервиса рекомендаций")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    # убираем завершающий слеш, чтобы при добавлении /recommendations получился корректный URL
    base_url = parser.parse_args().base_url.rstrip("/")

    # Вариант 1: Пользователь без персональных рекомендаций
    top = pd.read_parquet(DATA_DIR / "top_popular.parquet", columns=["track_id", "rank"])
    expected_popular = top.sort_values("rank")["track_id"].head(K).tolist()
    cold_recs = fetch_recommendations(base_url, COLD_USER_ID)
    # скрипт запрашивает рекомендации для COLD_USER_ID и сравнивает два списка для проверки холодного топа:
    assert cold_recs == expected_popular, f"Ожидался топ популярных: {expected_popular}, получено: {cold_recs}"
    print(f"Пользователь без персональных рекомендаций | user_id={COLD_USER_ID} | {cold_recs}", flush=True)

    # Вариант 2: Известный пользователь без онлайн-истории
    personal_path = DATA_DIR / "recommendations.parquet"
    # выбираем реального пользователя из файла рекомендаций
    first_batch = next(pq.ParquetFile(personal_path).iter_batches(batch_size=1, columns=["user_id"]))
    user_id = int(first_batch.column(0)[0].as_py())
    personal = pd.read_parquet(
        personal_path,
        columns=["track_id", "rank"],
        filters=[("user_id", "==", user_id), ("rank", "<=", K)],
    )
    expected_offline = personal.sort_values("rank")["track_id"].tolist()

    offline_recs = fetch_recommendations(base_url, user_id)
    assert offline_recs == expected_offline, (
        f"Ожидался офлайн-топ: {expected_offline}, получено: {offline_recs}. "
        "Перед повторным тестом перезапустите сервис, чтобы очистить историю."
    )
    print(f"Пользователь с персональными рекомендации без онлайн-истории | user_id={user_id} | {offline_recs}", flush=True)

    # Вариант 3: Записываем прослушивание и проверяем смешивание онлайн и офлайн рекомендаций
    listened_track, online = find_online_example(expected_offline[0])
    # online - похожие треки из similar.parquet для трека, который пользователь только что послушал
    # listened_track - трек для прослушивания
    response = requests.post(
        f"{base_url}/events",
        json={"user_id": user_id, "track_id": listened_track},
        timeout=30,
    )
    response.raise_for_status()
    assert response.status_code == 201, f"Ожидался статус 201, получено: {response.status_code}"

    """ 
    Строим ожидаемый список смешанных рекомендаций для теста. 
    Чередуем треки из двух списков, убираем повторы и оставляем  первые K треков.
    """
    interleaved = [
        track_id
        for pair in zip_longest(online, expected_offline)
        for track_id in pair
        if track_id is not None
    ]
    expected_blended = list(dict.fromkeys(interleaved))[:K]
    assert expected_blended != expected_offline, "Тестовое событие должно изменить выдачу."
    # После добавления только что прослушанного трека обновляем список рекомендаций
    blended_recs = fetch_recommendations(base_url, user_id) 
    assert blended_recs == expected_blended, (
        f"Ожидалось смешивание: {expected_blended}, получено: {blended_recs}"
    )
    print(
        f"Персональные рекомендации для пользователя с онлайн-историей | user_id={user_id} "
        f"| прослушал track_id={listened_track} | {blended_recs}",
        flush=True,
    )
    print("Все три HTTP-проверки прошли.", flush=True)


if __name__ == "__main__":
    main()
