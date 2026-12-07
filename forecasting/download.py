"""Download the original study's daily series; retain attribution and provenance."""

import json, hashlib
from urllib.request import urlopen
from pathlib import Path
import pandas as pd

URL = "https://archive-api.open-meteo.com/v1/archive?latitude=39.9042&longitude=116.4074&start_date=1990-01-01&end_date=2025-12-31&daily=temperature_2m_mean&timezone=GMT"


def main():
    with urlopen(URL, timeout=120) as response:
        raw = response.read()
    data = json.loads(raw)["daily"]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(data["time"]),
            "temperature": data["temperature_2m_mean"],
        }
    )
    if df.temperature.isna().any():
        raise ValueError("Missing daily temperatures; refuse silent interpolation")
    p = Path("data")
    p.mkdir(exist_ok=True)
    df.set_index("date").resample("MS").mean().to_csv(p / "monthly.csv")
    (p / "provenance.json").write_text(
        json.dumps(
            {
                "source": URL,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "attribution": "Weather data by Open-Meteo, CC BY 4.0",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
