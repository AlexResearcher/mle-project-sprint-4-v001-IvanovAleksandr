import os
from pathlib import Path

import boto3
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
FILENAMES = ["top_popular.parquet", "recommendations.parquet", "similar.parquet"]


def main():
    load_dotenv(PROJECT_DIR / ".env", override=True)
    bucket = os.environ.get("RECSYS_BUCKET")
    if not bucket:
        raise SystemExit("Укажи RECSYS_BUCKET в файле .env в корне проекта.")

    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )
    data_dir = PROJECT_DIR / "service_data"
    data_dir.mkdir(exist_ok=True)

    for filename in FILENAMES:
        key = f"recsys/recommendations/{filename}"
        destination = data_dir / filename
        partial = data_dir / f"{filename}.part"

        try:
            s3.download_file(bucket, key, str(partial))
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)

        print(f"Скачано {key} → {destination}", flush=True)


if __name__ == "__main__":
    main()
