import os
import pandas as pd
from enum import Enum
from typing import Dict, Union, List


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

    @staticmethod
    def add_next_value_column(
            df: pd.DataFrame,
            id_col: Union[str, Enum],
            value_col: Union[str, Enum],
            new_col: str = "next_value"
    ) -> pd.DataFrame:
        """
        Adds a new column containing the *next* value of `value_col`,
        grouped by `id_col`, ordered by the natural row order.

        Args:
            df: Input DataFrame.
            id_col: Column (or Enum) identifying the group.
            value_col: Column (or Enum) for which the next value should be computed.
            new_col: Name of the output column to create.

        Returns:
            A new DataFrame with the additional `new_col` column.
        """

        # normalize Enum → string if needed
        def col_name(c):
            return c.value if isinstance(c, Enum) else str(c)

        id_col = col_name(id_col)
        value_col = col_name(value_col)

        # group by ID and shift UP by 1 → gives next row's value
        df[new_col] = df.groupby(id_col)[value_col].shift(-1)

        return df

    @staticmethod
    def group_text_by_id_and_date(df: pd.DataFrame, id_col: str, date_col: str, text_cols: List[str], sep: str = " | "):
        """
        Groups multiple text columns for the same (ID, date), joining values like 'a | b | c'
        WITHOUT using lambda.

        Parameters:
            df        : input DataFrame
            id_col    : ID column name
            date_col  : date column name
            text_cols : list of text column names to aggregate
            sep       : separator used when concatenating text values

        Returns:
            A DataFrame with one row per (ID, date) and aggregated text columns.
        """

        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

        # Ensure text_cols is a list
        if isinstance(text_cols, str):
            text_cols = [text_cols]

        # Remove duplicates across all key columns
        df = df.drop_duplicates(subset=[id_col, date_col] + text_cols)

        # Build aggregation dictionary:
        # each text column aggregated using sep.join
        agg_dict = {col: sep.join for col in text_cols}

        grouped = (
            df.groupby([id_col, date_col])
            .agg(agg_dict)  # NO lambda
            .reset_index()
        )

        return grouped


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
        claim = csv_data[DataFrameName.CLAIM_LINES.value]
        drug = csv_data[DataFrameName.PRESCRIPTION_DRUG.value]
        ccs = csv_data[DataFrameName.CCS.value]

        selected_ids = ["M0248191", "M0000001"]

        claim = claim[claim[ClaimLinesColumns.MEMBER_ID].isin(selected_ids)]
        drug = drug[drug[PrescriptionDrugColumns.MEMBER_ID].isin(selected_ids)][
            [PrescriptionDrugColumns.MEMBER_ID.value,
             PrescriptionDrugColumns.DATE_SVC.value,
             PrescriptionDrugColumns.DRUG_CATEGORY]]

        claim[ClaimLinesColumns.DIAG1.value] = self.preprocessor.drop_dots_from_column(
            claim[ClaimLinesColumns.DIAG1.value])

        merged_df = claim.merge(ccs,
                                left_on=ClaimLinesColumns.DIAG1.value,
                                right_on=CcsColumns.DIAG.value,
                                how="left")

        group_diag = self.preprocessor.group_text_by_id_and_date(
            df=merged_df,
            id_col=ClaimLinesColumns.MEMBER_ID.value,
            date_col=ClaimLinesColumns.DATE_SVC.value,
            text_cols=[ClaimLinesColumns.DIAG1.value, CcsColumns.CCS_3_DESC.value],
        )

        next_date = self.preprocessor.add_next_value_column(
            df=group_diag,
            id_col=ClaimLinesColumns.MEMBER_ID.value,
            value_col=ClaimLinesColumns.DATE_SVC.value,
            new_col=f"next_{ClaimLinesColumns.DATE_SVC.value}"
        )


        return merged_df
