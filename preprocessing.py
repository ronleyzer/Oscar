import os
import pandas as pd
from enum import Enum
from typing import Dict, Union


class DataFrameName(str, Enum):
    CCS = "ccs"
    CLAIM_LINES = "claim_lines"
    PRESCRIPTION_DRUG = "prescription_drugs"  # file base name: 'prescription_drug.csv'


class CcsColumns(str, Enum):
    DIAG = "diag"
    DIAG_DESC = "diag_desc"
    CCS_1_DESC = "ccs_1_desc"
    CCS_2_DESC = "ccs_2_desc"
    CCS_3_DESC = "ccs_3_desc"


class ClaimLinesColumns(str, Enum):
    RECORD_ID = "record_id"
    MEMBER_ID = "member_id"
    DATE_SVC = "date_svc"
    DIAG1 = "diag1"


class PrescriptionDrugColumns(str, Enum):
    RECORD_ID = "record_id"
    MEMBER_ID = "member_id"
    DATE_SVC = "date_svc"
    NDC = "ndc"
    DRUG_CATEGORY = "drug_category"
    DRUG_GROUP = "drug_group"
    DRUG_CLASS = "drug_class"


ColumnLike = Union[str, Enum]


class PreProcessingData:
    def __init__(self, directory_name: str):
        """
        Initialize with a directory name, and build the absolute path using os.path.
        """
        self.base_path = os.path.abspath(os.path.join(os.getcwd(), directory_name))
        self.allowed_names = {df_name.value for df_name in DataFrameName}

    def read_all_csvs(self) -> Dict[str, pd.DataFrame]:
        """
        Reads all CSV files in the directory whose filenames (without extension)
        match one of the allowed DataFrameName values.

        Returns:
            dict: { "filename": DataFrame, ... }
        """
        csv_data: Dict[str, pd.DataFrame] = {}

        if not os.path.isdir(self.base_path):
            raise FileNotFoundError(f"Directory not found: {self.base_path}")

        for file in os.listdir(self.base_path):
            if not file.lower().endswith(".csv"):
                continue

            base_name = os.path.splitext(file)[0].lower()  # <-- base name only

            if base_name not in self.allowed_names:
                raise ValueError(
                    f"Unexpected CSV file found: {file!r}. "
                    f"Only the following base names are allowed: "
                    f"{sorted(self.allowed_names)}"
                )

            file_path = os.path.join(self.base_path, file)

            try:
                df = pd.read_csv(file_path)
                csv_data[base_name] = df
            except Exception as e:
                print(f"Error reading {file}: {e}")

        return csv_data

    @staticmethod
    def drop_dots_from_column(column: pd.Series) -> pd.Series:
        """
        Takes a Pandas Series (a column) and returns it cleaned by removing '.' characters.

        Args:
            column: A Pandas Series.

        Returns:
            A cleaned Pandas Series with '.' removed.
        """
        if not isinstance(column, pd.Series):
            raise TypeError("Input must be a pandas Series (column).")

        cleaned = (column.astype(str).str.replace(".", "", regex=False))

        return cleaned


class RunPreProcess:
    """
    Orchestrates the end-to-end run:
    - reads CSVs via PreProcessingData
    - cleans specified columns (dropping '.')
    - merges CCS and claim_lines
    """

    def __init__(self, directory_name: str):
        self.preprocessor = PreProcessingData(directory_name)

    def run(
        self
    ) -> pd.DataFrame:
        csv_data = self.preprocessor.read_all_csvs()
        csv_data[DataFrameName.CLAIM_LINES][ClaimLinesColumns.DIAG1] = self.preprocessor.drop_dots_from_column(csv_data[DataFrameName.CLAIM_LINES][ClaimLinesColumns.DIAG1])
        merged_df = csv_data[DataFrameName.CLAIM_LINES].merge(csv_data[DataFrameName.CCS], left_on=ClaimLinesColumns.DIAG1, right_on=CcsColumns.DIAG, how="left")
        return merged_df
