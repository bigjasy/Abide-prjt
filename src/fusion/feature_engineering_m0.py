import numpy as np
import pandas as pd
from preprocessing_m0 import BASE_FEATURES

def build_m0_features(data: pd.DataFrame, engineered: bool = False) -> pd.DataFrame:

    missing = set(BASE_FEATURES) - set(data.columns)
    if missing:
        raise ValueError(f"Variables M0 absentes : {sorted(missing)}")

    X = data[BASE_FEATURES].copy()
    for col in BASE_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if not engineered:
        return X

    age = X["age"]
    sex = X["sex"]
    fiq = X["fiq"]

    X["age_x_fiq"] = age * fiq

    return X.replace([np.inf, -np.inf], np.nan)
