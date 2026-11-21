"""Validate a submission CSV against test.csv. Usage: python src/validate_submission.py submissions/x.csv"""
import sys

import pandas as pd

from common import CLASSES, ROOT


def validate(path) -> pd.Series:
    sub = pd.read_csv(path)
    test = pd.read_csv(ROOT / "test.csv")
    assert list(sub.columns) == ["id", "name_class"], f"bad header: {list(sub.columns)}"
    assert len(sub) == len(test) == 3986, f"rows: {len(sub)}"
    assert sub["id"].is_unique, "duplicate ids"
    assert set(sub["id"]) == set(test["id"]), "ids differ from test.csv"
    bad = set(sub["name_class"]) - set(CLASSES)
    assert not bad, f"invalid classes: {bad}"
    dist = sub["name_class"].value_counts().reindex(CLASSES, fill_value=0)
    return dist


if __name__ == "__main__":
    d = validate(sys.argv[1])
    print("OK")
    print(pd.DataFrame({"n": d, "frac": (d / d.sum()).round(3)}))
