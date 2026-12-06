"""Загрузка проверенных исходных файлов и фиксированные разбиения практикума."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
VOWEL_URL = (
    "https://archive.ics.uci.edu/static/public/152/"
    "connectionist+bench+vowel+recognition+deterding+data.zip"
)
BODY_URL = "https://www.openintro.org/data/csv/bdims.csv"
ACOUSTIC_FEATURES = [f"lpc_{i}" for i in range(1, 11)]


def _source(url, filename, digest):
    directory = ROOT / ".cache"
    directory.mkdir(exist_ok=True)
    file = directory / filename
    if file.exists() and sha256(file.read_bytes()).hexdigest() == digest:
        return file

    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; ai-frameworks-labs/1.0)"})
    with urlopen(request, timeout=60) as response:
        content = response.read()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Контрольная сумма изменилась. Проверьте источник {url}")
    with NamedTemporaryFile(dir=directory, delete=False) as pending:
        pending.write(content)
    temp = Path(pending.name)
    try:
        temp.replace(file)
    except PermissionError:
        # Windows can keep a verified cache file open in a parallel notebook.
        if not file.exists() or sha256(file.read_bytes()).hexdigest() != digest:
            raise
    finally:
        temp.unlink(missing_ok=True)
    return file


def read_vowels():
    archive = _source(VOWEL_URL, "vowels.zip",
                      "65af0381f52f1805cd0e0c18e84652a95da6bd6e0288337e6642e4b6d5f51018")
    with ZipFile(archive) as data, data.open("vowel-context.data") as source:
        return pd.read_csv(source, sep=r"\s+", header=None,
                           names=["split", "speaker", "sex", *ACOUSTIC_FEATURES, "vowel"])


def read_body():
    source = _source(BODY_URL, "bdims.csv",
                     "7694a30e15119facffb9544a4857e2bb81e92a0395fafd52881e560c4a4c991e")
    return pd.read_csv(source)


@dataclass
class Task:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    cv: list


def split_vowels(vowels):
    train = vowels.loc[vowels["split"] == 0]
    test = vowels.loc[vowels["split"] == 1]
    folds = GroupKFold(n_splits=4).split(train, train["vowel"], groups=train["speaker"])
    return train, test, list(folds)


def split_body(body):
    train, test = train_test_split(body, test_size=0.2, random_state=SEED, stratify=body["sex"])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(train, train["sex"])
    return train, test, list(folds)


def load_tasks():
    train_v, test_v, folds_v = split_vowels(read_vowels())
    train_b, test_b, folds_b = split_body(read_body())
    body_features = train_b.columns.drop(["wgt", "sex", "age"])
    return {
        "classification": Task(
            "classification", train_v[ACOUSTIC_FEATURES].to_numpy(), test_v[ACOUSTIC_FEATURES].to_numpy(),
            train_v["vowel"].to_numpy(), test_v["vowel"].to_numpy(), folds_v,
        ),
        "regression": Task(
            "regression", train_b[body_features].to_numpy(), test_b[body_features].to_numpy(),
            train_b["wgt"].to_numpy(), test_b["wgt"].to_numpy(), folds_b,
        ),
    }
