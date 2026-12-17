import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

def fe_numeric(df: pd.DataFrame) -> pd.DataFrame:
  df_new = df.copy()
  df_new["area"] = np.log1p(df_new["area"].clip(lower=0))
  df_new["bedrooms_x_area"] = df_new["area"] * df_new["bedrooms"]
  df_new["bathrooms_x_area"] = df_new["area"] * df_new["bathrooms"]
  df_new["stories_x_area"] = df_new["area"] * df_new["stories"]
  df_new["parking_x_area"] = df_new["area"] * df_new["parking"]
  df_new.drop(columns=["bedrooms","bathrooms","stories","parking"])
  return df_new

def fe_categorical(df: pd.DataFrame) -> pd.DataFrame:
    df_new = df.copy()
    df_new["furnishingstatus"] = (df_new["furnishingstatus"].str.strip().str.lower().replace({"semi-furnish": "semi-furnished"}))
    return df_new

feature_engineering = Pipeline(
    steps=[
        ("fe_num", FunctionTransformer(fe_numeric, validate=False)),
        ("fe_cat", FunctionTransformer(fe_categorical, validate=False)),
    ]
)