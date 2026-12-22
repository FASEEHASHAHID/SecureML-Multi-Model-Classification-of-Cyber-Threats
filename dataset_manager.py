"""
dataset_manager.py

DataSetManager loads one dataset, inspects it, splits it into train/test,
and preprocesses it (imputation, encoding, scaling) WITHOUT data leakage.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class DataSetManager:
    """Handles loading, inspecting, splitting and preprocessing one dataset."""

    def __init__(self, name, path, target_col, negative_label,
                 drop_cols=None, cat_cols=None, sample_size=None, random_state=42):
        """
        name           : short name used for printing and file names
        path           : path to the CSV file
        target_col     : name of the label column
        negative_label : label value that means "normal" (becomes 0).
                         Every other label value becomes 1 (the positive class).
        drop_cols      : columns to remove (IDs, text, timestamps)
        cat_cols       : categorical columns that need one-hot encoding
        sample_size    : if the file is very large, keep only this many rows
        """
        self.name = name
        self.path = path
        self.target_col = target_col
        self.negative_label = negative_label
        self.drop_cols = drop_cols if drop_cols else []
        self.cat_cols = cat_cols if cat_cols else []
        self.sample_size = sample_size
        self.random_state = random_state

        self.df = None
        self.duplicates_found = 0
        self.bad_text_values = {}
        self.inf_counts = {}

    # ------------------------------------------------------------------
    # 1. Loading and cleaning
    # ------------------------------------------------------------------
    def load(self):
        """Read the CSV and clean the problems we found in the raw files."""
        print(f"\n[{self.name}] Loading {self.path} ...")
        df = pd.read_csv(self.path, low_memory=False)

        # Column names sometimes have spaces around them
        df.columns = df.columns.str.strip()

        # Some IDS-2018 files repeat the header row inside the data.
        # Those rows have the column name written in the label column.
        df = df[df[self.target_col].astype(str) != self.target_col]

        # Remove ID / text / time columns that are not useful features
        cols_to_drop = [c for c in self.drop_cols if c in df.columns]
        df = df.drop(columns=cols_to_drop)

        # Turn the label into 0 (normal) and 1 (attack / phishing / malware)
        labels = df[self.target_col].astype(str).str.strip()
        df[self.target_col] = np.where(labels == self.negative_label, 0, 1)

        # Feature columns read as text (because of values like "?") -> numbers
        feature_cols = [c for c in df.columns if c != self.target_col and c not in self.cat_cols]
        for col in feature_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                converted = pd.to_numeric(df[col], errors="coerce")
                bad = int(converted.isna().sum() - df[col].isna().sum())
                if bad > 0:
                    self.bad_text_values[col] = bad
                df[col] = converted

        # Categorical columns (e.g. Protocol = 0 / 6 / 17) are kept as text labels
        for col in self.cat_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()

        # Infinite values (e.g. Flow Byts/s when duration = 0) -> treat as missing
        numbers = df.select_dtypes(include="number")
        inf_per_col = np.isinf(numbers).sum()
        self.inf_counts = inf_per_col[inf_per_col > 0].to_dict()
        df = df.replace([np.inf, -np.inf], np.nan)

        # Columns that are completely empty are useless
        df = df.dropna(axis=1, how="all")

        # Duplicate rows could end up in both train and test -> remove them
        self.duplicates_found = int(df.duplicated().sum())
        df = df.drop_duplicates()

        # Large files: keep a stratified sample so KNN etc. can run in time
        if self.sample_size and len(df) > self.sample_size:
            df, _ = train_test_split(df, train_size=self.sample_size,
                                     stratify=df[self.target_col],
                                     random_state=self.random_state)

        self.df = df.reset_index(drop=True)
        print(f"[{self.name}] Loaded shape after cleaning: {self.df.shape}")
        return self.df

    # ------------------------------------------------------------------
    # 2. Inspection (EDA numbers)
    # ------------------------------------------------------------------
    def inspect(self):
        """Print shape, missing values, duplicates, outliers and class balance."""
        df = self.df
        print(f"\n===== Inspecting: {self.name} =====")
        print("Shape (rows, columns):", df.shape)

        missing = df.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        print("Columns with missing values:", len(missing))
        if len(missing) > 0:
            print(missing.head(10))

        print("Infinite values found (turned into missing):", self.inf_counts if self.inf_counts else 0)
        print("Duplicate rows removed:", self.duplicates_found)

        if self.bad_text_values:
            print("Non-numeric values turned into missing:", self.bad_text_values)

        # Outliers with the IQR rule (only counted, not removed)
        numeric = df.drop(columns=[self.target_col] + self.cat_cols, errors="ignore")
        q1 = numeric.quantile(0.25)
        q3 = numeric.quantile(0.75)
        iqr = q3 - q1
        outliers = ((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum()
        print("Top 5 columns with most outliers (IQR rule):")
        print(outliers.sort_values(ascending=False).head(5))

        counts = df[self.target_col].value_counts().sort_index()
        percent = (counts / counts.sum() * 100).round(2)
        print("Class distribution (0 = normal, 1 = positive):")
        print(pd.DataFrame({"count": counts, "percent": percent}))

        ratio = counts.max() / counts.min()
        if ratio < 1.5:
            print(f"Balance: BALANCED (ratio {ratio:.2f} : 1)")
        else:
            print(f"Balance: IMBALANCED (ratio {ratio:.2f} : 1)")
        return counts

    # ------------------------------------------------------------------
    # 3. Train / test split
    # ------------------------------------------------------------------
    def split(self, test_size=0.2):
        """Split into train and test with a fixed random_state and stratify."""
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y)
        print(f"[{self.name}] Train: {self.X_train.shape}, Test: {self.X_test.shape}")

    # ------------------------------------------------------------------
    # 4. Preprocessing (fit on TRAIN only)
    # ------------------------------------------------------------------
    def preprocess(self):
        """
        Builds two versions of the data:
          *_raw    : missing values filled + one-hot encoding, NO scaling
                     (used by trees, and by Logistic Regression "without scaling")
          *_scaled : same, plus StandardScaler
                     (used by Logistic Regression "with scaling" and KNN)
        Every transformer is fitted on X_train only, then applied to X_test.
        """
        # Drop columns that have only one value in the training data
        constant_cols = [c for c in self.X_train.columns if self.X_train[c].nunique() <= 1]
        self.X_train = self.X_train.drop(columns=constant_cols)
        self.X_test = self.X_test.drop(columns=constant_cols)
        print(f"[{self.name}] Constant columns removed: {len(constant_cols)}")

        cat_cols = [c for c in self.cat_cols if c in self.X_train.columns]
        num_cols = [c for c in self.X_train.columns if c not in cat_cols]

        numeric_raw = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        numeric_scaled = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])

        raw_transformer = ColumnTransformer([
            ("num", numeric_raw, num_cols),
            ("cat", categorical, cat_cols),
        ], sparse_threshold=0)
        scaled_transformer = ColumnTransformer([
            ("num", numeric_scaled, num_cols),
            ("cat", categorical, cat_cols),
        ], sparse_threshold=0)

        # fit_transform on train, transform on test -> no leakage
        self.X_train_raw = raw_transformer.fit_transform(self.X_train)
        self.X_test_raw = raw_transformer.transform(self.X_test)

        self.X_train_scaled = scaled_transformer.fit_transform(self.X_train)
        self.X_test_scaled = scaled_transformer.transform(self.X_test)

        self.feature_names = list(raw_transformer.get_feature_names_out())
        print(f"[{self.name}] Features after preprocessing: {self.X_train_raw.shape[1]}")
