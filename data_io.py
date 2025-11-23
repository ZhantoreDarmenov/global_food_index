# data_io.py
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import pandas as pd

BASE_DATA_DIR = "data"
RESULTS_DIR = "results"
DEFAULT_DATA_PATH = os.path.join(BASE_DATA_DIR, "fao_food_price_index.csv")
SETTINGS_PATH = "settings.json"


def ensure_directories() -> None:

    for directory in (BASE_DATA_DIR, RESULTS_DIR):
        os.makedirs(directory, exist_ok=True)


def load_settings() -> Dict[str, Any]:

    if not os.path.exists(SETTINGS_PATH):
        return {}

    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        return {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_settings(settings: Dict[str, Any]) -> None:

    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
    except OSError as e:
        print("Не удалось сохранить настройки:", e)


def _read_and_clean_csv(path: str, skiprows: int = 0) -> pd.DataFrame:

    df = pd.read_csv(path, skiprows=skiprows)

    df = df.dropna(axis=1, how="all")

    def _normalize_name(col: str) -> str:
        return col.replace("\ufeff", "").strip().lower().replace(" ", "_")

    df.columns = [_normalize_name(c) for c in df.columns]
    return df


def _select_date_column(df: pd.DataFrame) -> Optional[str]:
    for candidate in ("date", "month", "time", "period"):
        if candidate in df.columns:
            return candidate
    return None


def load_fao_data(path: str = DEFAULT_DATA_PATH) -> Optional[pd.DataFrame]:

    ensure_directories()

    if not os.path.exists(path):
        print(f"Файл с данными не найден: {path}")
        print("Пожалуйста, скачайте CSV с сайта FAO и сохраните его по этому пути.")
        return None

    try:
        df = _read_and_clean_csv(path)
    except Exception as e:
        print("Ошибка при чтении CSV:", e)
        return None

    date_col = _select_date_column(df)

    if date_col is None:
        try:
            df_alt = _read_and_clean_csv(path, skiprows=2)
            if _select_date_column(df_alt):
                df = df_alt
                date_col = _select_date_column(df_alt)
        except Exception:
            # fallback на первоначальный df
            pass

    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        df = df.sort_values(by=date_col)
    else:
        print(
            "Предупреждение: колонка с датой не найдена. "
            "Графики и временные модели могут работать некорректно."
        )

    df = df[[c for c in df.columns if not c.startswith("unnamed")]]

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    if date_col:
        cols = [date_col] + numeric_cols
        df = df[cols]
    else:
        df = df[numeric_cols]

    return df


def get_results_path(filename: str) -> str:
    if os.path.dirname(filename):
        return filename
    return os.path.join(RESULTS_DIR, filename)


def save_dataframe_to_csv(df: pd.DataFrame, filename: str) -> None:

    ensure_directories()
    path = get_results_path(filename)

    try:
        df.to_csv(path, index=False)
        print(f"Файл успешно сохранён: {path}")
    except Exception as e:
        print("Ошибка при сохранении CSV:", e)
