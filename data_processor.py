# ============================================================
# data_processor.py
# ============================================================

from typing import Tuple, List
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from tqdm import tqdm

from config import Columns


class DataProcessor:
    """Handles data preprocessing and feature engineering."""

    def __init__(self, delimiter: str = " | ", random_state: int = 42):
        """
        Initialize DataProcessor.

        Args:
            delimiter: Delimiter used in drug_categories column
            random_state: Random seed for reproducibility
        """
        self.delimiter = delimiter
        self.random_state = random_state

    def separate_multi_diagnosis(
            self,
            df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Separate samples with single vs multiple diagnoses.

        Args:
            df: Input DataFrame

        Returns:
            Tuple of (single_diagnosis_df, multi_diagnosis_df)
        """
        # Parse diagnoses
        df = df.copy()
        df[Columns.CCS_1_DESC.value] = df[Columns.CCS_1_DESC.value].astype(str)

        # Check for multiple diagnoses (contains delimiter)
        has_multiple = df[Columns.CCS_1_DESC.value].str.contains(
            self.delimiter,
            regex=False,
            na=False
        )

        df_single = df[~has_multiple].copy()
        df_multi = df[has_multiple].copy()

        return df_single, df_multi

    def prepare_features_and_target(
            self,
            df: pd.DataFrame
    ) -> Tuple[csr_matrix, np.ndarray, MultiLabelBinarizer, LabelEncoder]:
        """
        Prepare features (multi-hot drug encoding) and target (diagnosis labels).

        Args:
            df: DataFrame with single diagnoses

        Returns:
            X: Sparse feature matrix
            y: Encoded target labels
            mlb: Fitted MultiLabelBinarizer for drugs
            le: Fitted LabelEncoder for diagnoses
        """
        df = df[df[Columns.CCS_1_DESC.value].notna()].copy()
        df = df[~df[Columns.CCS_1_DESC.value].str.lower().str.contains('nan', na=False)].copy()
        df = df[~df[Columns.CCS_1_DESC.value].str.lower().str.contains('unclassified', na=False)].copy()

        # Parse drug categories (split by delimiter)
        drug_lists = df[Columns.DRUG_CATEGORIES.value].apply(
            lambda x: [drug.strip() for drug in str(x).split(self.delimiter)]
            if pd.notna(x) else []
        ).tolist()

        # Multi-hot encode drugs
        mlb = MultiLabelBinarizer()
        X = mlb.fit_transform(tqdm(drug_lists, desc="  Encoding drugs", leave=False))

        # Convert to float32 and sparse
        X = X.astype(np.float32)
        X = csr_matrix(X)

        # Encode diagnoses
        le = LabelEncoder()
        y = le.fit_transform(df[Columns.CCS_1_DESC.value])

        return X, y, mlb, le

    def prepare_multi_diagnosis_features(
            self,
            df: pd.DataFrame,
            mlb: MultiLabelBinarizer,
            le: LabelEncoder
    ) -> Tuple[csr_matrix, List[List[str]]]:
        """
        Prepare features for multi-diagnosis evaluation set.

        Args:
            df: DataFrame with multiple diagnoses
            mlb: Fitted MultiLabelBinarizer for drugs
            le: Fitted LabelEncoder for diagnoses

        Returns:
            X: Sparse feature matrix
            y_lists: List of diagnosis lists (strings, not encoded)
        """
        # Parse drugs
        drug_lists = df[Columns.DRUG_CATEGORIES.value].apply(
            lambda x: [drug.strip() for drug in str(x).split(self.delimiter)]
            if pd.notna(x) else []
        ).tolist()

        # Transform with existing MLB
        X = mlb.transform(drug_lists)

        # Convert to float32 and sparse
        X = X.astype(np.float32)
        X = csr_matrix(X)

        # Parse diagnoses (keep as lists of strings)
        y_lists = df[Columns.CCS_1_DESC.value].apply(
            lambda x: [diag.strip() for diag in str(x).split(self.delimiter)]
            if pd.notna(x) else []
        ).tolist()

        # Filter to only diagnoses seen during training
        known_diagnoses = set(le.classes_)
        y_lists_filtered = [
            [diag for diag in diag_list if diag in known_diagnoses]
            for diag_list in y_lists
        ]

        return X, y_lists_filtered

    def train_test_split(
            self,
            X: csr_matrix,
            y: np.ndarray,
            test_size: float = 0.2
    ) -> Tuple[csr_matrix, csr_matrix, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets with stratification.

        Args:
            X: Feature matrix
            y: Target labels
            test_size: Proportion of test set

        Returns:
            X_train, X_test, y_train, y_test
        """
        return train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=self.random_state
        )