from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

HILLSTROM_URLS = (
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_cache_path(cache_path: str | Path) -> Path:
    path = Path(cache_path)
    if path.is_absolute() or path.exists():
        return path
    repo_candidate = PROJECT_ROOT / path
    if repo_candidate.exists():
        return repo_candidate
    return path


def load_hillstrom(cache_path: str | Path = "data/hillstrom.csv.gz") -> pd.DataFrame:
    resolved_path = _resolve_cache_path(cache_path)
    if resolved_path.exists():
        return pd.read_csv(resolved_path)

    last_error: Exception | None = None
    raw_bytes: bytes | None = None
    for url in HILLSTROM_URLS:
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=30) as response:
                raw_bytes = response.read()
            break
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc

    if raw_bytes is None:
        raise RuntimeError(f"Failed to download Hillstrom dataset: {last_error}")

    df = pd.read_csv(BytesIO(raw_bytes))
    target_path = Path(cache_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_path, index=False, compression="gzip")
    return df


def generate_synthetic_uplift_data(
    n: int = 12000,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    if n < 40:
        raise ValueError("n must be at least 40")

    rng = np.random.default_rng(seed)
    persona_names = np.array(
        ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"],
        dtype=object,
    )
    persona_ids = rng.integers(0, 4, size=n)
    segment_persona = persona_names[persona_ids]

    recency = np.empty(n, dtype=float)
    history = np.empty(n, dtype=float)
    engagement = np.empty(n, dtype=float)
    tenure = np.empty(n, dtype=float)
    base_prob = np.empty(n, dtype=float)
    true_cate = np.empty(n, dtype=float)

    persuadable_mask = persona_ids == 0
    sure_thing_mask = persona_ids == 1
    lost_cause_mask = persona_ids == 2
    sleeping_dog_mask = persona_ids == 3

    n_persuadable = int(np.sum(persuadable_mask))
    recency[persuadable_mask] = np.clip(rng.normal(6.0, 1.2, size=n_persuadable), 1.0, 12.0)
    history[persuadable_mask] = np.clip(rng.normal(240.0, 55.0, size=n_persuadable), 20.0, 1200.0)
    engagement[persuadable_mask] = np.clip(rng.normal(0.68, 0.08, size=n_persuadable), 0.0, 1.0)
    tenure[persuadable_mask] = np.clip(rng.normal(12.0, 3.5, size=n_persuadable), 1.0, 60.0)
    base_prob[persuadable_mask] = np.clip(
        0.10 + 0.03 * (engagement[persuadable_mask] - 0.68), 0.02, 0.25
    )
    true_cate[persuadable_mask] = np.clip(
        0.30 + 0.08 * (engagement[persuadable_mask] - 0.68), 0.20, 0.42
    )

    n_sure = int(np.sum(sure_thing_mask))
    recency[sure_thing_mask] = np.clip(rng.normal(1.8, 0.7, size=n_sure), 1.0, 12.0)
    history[sure_thing_mask] = np.clip(rng.normal(720.0, 120.0, size=n_sure), 20.0, 1500.0)
    engagement[sure_thing_mask] = np.clip(rng.normal(0.90, 0.05, size=n_sure), 0.0, 1.0)
    tenure[sure_thing_mask] = np.clip(rng.normal(36.0, 6.0, size=n_sure), 1.0, 60.0)
    base_prob[sure_thing_mask] = np.clip(
        0.75 + 0.05 * (engagement[sure_thing_mask] - 0.90), 0.60, 0.90
    )
    true_cate[sure_thing_mask] = np.clip(
        0.01 + 0.01 * (engagement[sure_thing_mask] - 0.90), -0.01, 0.03
    )

    n_lost = int(np.sum(lost_cause_mask))
    recency[lost_cause_mask] = np.clip(rng.normal(10.5, 1.0, size=n_lost), 1.0, 12.0)
    history[lost_cause_mask] = np.clip(rng.normal(65.0, 25.0, size=n_lost), 10.0, 1200.0)
    engagement[lost_cause_mask] = np.clip(rng.normal(0.14, 0.06, size=n_lost), 0.0, 1.0)
    tenure[lost_cause_mask] = np.clip(rng.normal(5.0, 2.5, size=n_lost), 1.0, 60.0)
    base_prob[lost_cause_mask] = np.clip(
        0.05 + 0.02 * (engagement[lost_cause_mask] - 0.14), 0.01, 0.12
    )
    true_cate[lost_cause_mask] = 0.0

    n_sleeping = int(np.sum(sleeping_dog_mask))
    recency[sleeping_dog_mask] = np.clip(rng.normal(3.5, 0.9, size=n_sleeping), 1.0, 12.0)
    history[sleeping_dog_mask] = np.clip(rng.normal(460.0, 80.0, size=n_sleeping), 20.0, 1200.0)
    engagement[sleeping_dog_mask] = np.clip(rng.normal(0.34, 0.07, size=n_sleeping), 0.0, 1.0)
    tenure[sleeping_dog_mask] = np.clip(rng.normal(26.0, 5.0, size=n_sleeping), 1.0, 60.0)
    base_prob[sleeping_dog_mask] = np.clip(
        0.35 + 0.04 * (engagement[sleeping_dog_mask] - 0.34), 0.22, 0.48
    )
    true_cate[sleeping_dog_mask] = np.clip(
        -0.20 - 0.05 * (0.34 - engagement[sleeping_dog_mask]), -0.30, -0.12
    )

    treatment = rng.binomial(1, 0.5, size=n).astype(int)
    outcome_prob = np.clip(base_prob + treatment * true_cate, 0.0, 1.0)
    outcome = rng.binomial(1, outcome_prob).astype(int)

    df = pd.DataFrame(
        {
            "recency": np.round(recency, 2),
            "history": np.round(history, 2),
            "engagement": np.round(engagement, 4),
            "tenure": np.round(tenure, 2),
            "segment_persona": segment_persona,
            "treatment": treatment,
            "outcome": outcome,
        }
    )
    return df, true_cate
