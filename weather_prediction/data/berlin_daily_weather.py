import os
import time
import pandas as pd
import requests
from dotenv import load_dotenv, find_dotenv

def fetch_noaa_tmax_df(
    station: str = "GHCND:GME00111445",
    start_year: int = 2010,
    end_year: int = 2025,
    token: str | None = None,
) -> pd.DataFrame:

    load_dotenv(find_dotenv())
    token = token or os.getenv("NCEI_TOKEN")
    if not token:
        raise RuntimeError("NCEI_TOKEN is missing. Add it to your environment or .env")

    url = "https://www.ncei.noaa.gov/cdo-web/api/v2/data"
    headers = {"token": token}
    rows: list[dict] = []

    session = requests.Session()

    for year in range(start_year, end_year + 1):
        params = {
            "datasetid": "GHCND",
            "datatypeid": "TMAX",
            "stationid": station,
            "units": "metric",
            "startdate": f"{year}-01-01",
            "enddate": f"{year}-12-31",
            "limit": 1000,
            "offset": 1,
        }

        while True:

            for attempt in range(3):
                r = session.get(url, headers=headers, params=params, timeout=30)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1 + attempt)  # backoff
                    continue
                r.raise_for_status()
                break

            payload = r.json()
            batch = payload.get("results", [])
            rows.extend(batch)

            meta = payload.get("metadata", {}).get("resultset", {}) or {}
            count = int(meta.get("count", 0))
            limit = int(meta.get("limit", params["limit"]))
            offset = int(meta.get("offset", params["offset"]))

            next_offset = offset + limit
            if next_offset > count or not batch:
                break
            params["offset"] = next_offset

    # Build DataFrame safely
    if not rows:
        return pd.DataFrame(columns=["date", "station", "datatype", "tmax", "attributes"])

    df = pd.DataFrame(rows)

    # keep only available columns, then normalize types
    keep = [c for c in ["date", "station", "datatype", "value", "attributes"] if c in df.columns]
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"])

    df["tmax"] = df["value"]
    df = df.drop(columns=["value"]).sort_values("date").reset_index(drop=True)
    return df

# --- usage ---
df = fetch_noaa_tmax_df()
df.to_parquet("max_temp_berlin.parquet",index=False)

