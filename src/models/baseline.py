from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_baseline_model(dense_cols, categorical_cols, random_state: int, class_weight: str, verbose: int = 0):
    dense_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("dense", dense_pipeline, dense_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ]
    )
    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=-1,
        verbose=verbose,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
