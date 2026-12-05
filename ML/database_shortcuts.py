import json
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd


class DatasetType(StrEnum):
    train = "train"
    val = "val"
    test = "test"


DATABASE_DIR = "databases"


def read_database(db_type: DatasetType, db_dir: str = DATABASE_DIR) -> pd.DataFrame:
    db_dir = Path(db_dir)
    df: pd.DataFrame = pd.read_csv(f"{db_dir}/database_{db_type}.csv")
    if isinstance(df["target"].dropna().iloc[0], str):
        df["target"] = df["target"].apply(
            lambda x: np.asarray(json.loads(x) if isinstance(x, str) else x, dtype=int)
        )
    return df


def save_database(
    df: pd.DataFrame, db_type: DatasetType, db_dir: str = DATABASE_DIR
) -> None:
    db_dir = Path(db_dir)
    if not isinstance(df["target"].dropna().iloc[0], str):
        df["target"] = df["target"].apply(
            lambda x: json.dumps(x.tolist() if isinstance(x, np.ndarray) else x)
        )
    df.to_csv(f"{db_dir}/database_{db_type}.csv", index=False)


def read_train(db_dir: str = DATABASE_DIR) -> pd.DataFrame:
    return read_database(DatasetType.train, db_dir)


def read_val(db_dir: str = DATABASE_DIR) -> pd.DataFrame:
    return read_database(DatasetType.val, db_dir)


def read_test(db_dir: str = DATABASE_DIR) -> pd.DataFrame:
    return read_database(DatasetType.test, db_dir)


def save_train(df: pd.DataFrame, db_dir: str = DATABASE_DIR) -> None:
    save_database(df, DatasetType.train, db_dir)


def save_val(df: pd.DataFrame, db_dir: str = DATABASE_DIR) -> None:
    save_database(df, DatasetType.val, db_dir)


def save_test(df: pd.DataFrame, db_dir: str = DATABASE_DIR) -> None:
    save_database(df, DatasetType.test, db_dir)
