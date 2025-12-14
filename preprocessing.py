import os
import pandas as pd
from enum import Enum
from typing import Dict, Union, List


class DataFrameName(str, Enum):
    CCS = "ccs"
    CLAIM_LINES = "claim_lines"
    PRESCRIPTION_DRUG = "prescription_drugs"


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

            base_name = os.path.splitext(file)[0].lower()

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

        def col_name(c):
            return c.value if isinstance(c, Enum) else str(c)

        id_col = col_name(id_col)
        value_col = col_name(value_col)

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

        if isinstance(text_cols, str):
            text_cols = [text_cols]

        df = df.drop_duplicates(subset=[id_col, date_col] + text_cols)

        agg_dict = {col: sep.join for col in text_cols}

        grouped = (
            df.groupby([id_col, date_col])
            .agg(agg_dict)
            .reset_index()
        )

        return grouped

    @staticmethod
    def _col_val(col: ColumnLike) -> str:
        """Helper to get string value from column enum or string."""
        return col.value if isinstance(col, Enum) else col

    def attach_drugs_between_diagnoses_fast(
            self,
            diagnosis_df: pd.DataFrame,
            drug_df: pd.DataFrame,
            diag_member_col: ColumnLike,
            diag_date_col: ColumnLike,
            diag_next_date_col: ColumnLike,
            drug_member_col: ColumnLike,
            drug_date_col: ColumnLike,
            drug_category_col: ColumnLike,
            output_col_name: str = "drug_categories",
    ) -> pd.DataFrame:
        """
        Efficiently adds all drugs taken between consecutive diagnosis dates for each member.

        Parameters:
        -----------
        diagnosis_df : pd.DataFrame
            DataFrame containing diagnosis records with date_svc and next_date_svc
        drug_df : pd.DataFrame
            DataFrame containing drug/prescription records
        diag_member_col : ColumnLike
            Column name for member_id in diagnosis_df
        diag_date_col : ColumnLike
            Column name for service date in diagnosis_df
        diag_next_date_col : ColumnLike
            Column name for next service date in diagnosis_df
        drug_member_col : ColumnLike
            Column name for member_id in drug_df
        drug_date_col : ColumnLike
            Column name for service date in drug_df
        drug_category_col : ColumnLike
            Column name for drug category in drug_df
        output_col_name : str
            Name for the output column containing concatenated drugs
        Returns:
        --------
        pd.DataFrame
            Original diagnosis_df with additional column containing drug categories
        """

        # Convert enum columns to strings
        diag_member = self._col_val(diag_member_col)
        diag_date = self._col_val(diag_date_col)
        diag_next_date = self._col_val(diag_next_date_col)
        drug_member = self._col_val(drug_member_col)
        drug_date = self._col_val(drug_date_col)
        drug_category = self._col_val(drug_category_col)

        drug_df[PrescriptionDrugColumns.DATE_SVC] = pd.to_datetime(drug_df[PrescriptionDrugColumns.DATE_SVC],
                                                                   format='%Y-%m-%d', errors='coerce')

        drug_df = drug_df.sort_values(
            by=[PrescriptionDrugColumns.MEMBER_ID.value, PrescriptionDrugColumns.DATE_SVC.value]
        ).reset_index(drop=True)

        # Create copies to avoid modifying originals
        result_df = diagnosis_df.copy()
        drug_df_copy = drug_df[[drug_member, drug_date, drug_category]].copy()

        # Store original date formats for later restoration
        orig_diag_date = result_df[diag_date].copy()
        orig_next_date = result_df[diag_next_date].copy()

        # Add index to preserve original order
        result_df['_orig_idx'] = result_df.index

        # Rename columns in drug_df to avoid suffix issues during merge
        drug_df_renamed = drug_df_copy.rename(columns={
            drug_member: '_drug_member',
            drug_date: '_drug_date',
            drug_category: '_drug_category'
        })

        # Merge drugs with diagnosis dates on member_id
        merged = result_df.merge(
            drug_df_renamed,
            left_on=diag_member,
            right_on='_drug_member',
            how='left'
        )

        # Filter: drug_date must be > diag_date AND < next_date (or any date if next_date is NaN)
        mask = (merged['_drug_date'] >= merged[diag_date])
        mask &= (merged['_drug_date'] < merged[diag_next_date]) | (merged[diag_next_date].isna())

        drugs_filtered = merged[mask]

        # Group by original index and concatenate drug categories
        if len(drugs_filtered) > 0:
            drugs_grouped = drugs_filtered.groupby('_orig_idx')['_drug_category'].apply(
                lambda x: ' | '.join(x.astype(str))
            ).reset_index()
            drugs_grouped.columns = ['_orig_idx', output_col_name]
        else:
            # Handle case where no drugs match
            drugs_grouped = pd.DataFrame({'_orig_idx': [], output_col_name: []})

        # Merge back to original dataframe
        result_df = result_df.merge(
            drugs_grouped,
            on='_orig_idx',
            how='left'
        )

        # Fill NaN with empty string
        result_df[output_col_name] = result_df[output_col_name].fillna('')

        # Restore original date formats
        result_df[diag_date] = orig_diag_date
        result_df[diag_next_date] = orig_next_date

        # Clean up temporary column
        result_df = result_df.drop('_orig_idx', axis=1)

        return result_df

    @staticmethod
    def fast_one_hot_diagnosis_drugs_optimized(
            df: pd.DataFrame,
            diagnosis_col: str = 'ccs_3_desc',
            drug_col: str = 'drug_categories',
            id_cols: List[str] = ['member_id', 'date_svc'],
            delimiter: str = '|'
    ) -> pd.DataFrame:

        # Pre-compute all unique drugs
        all_drugs_set = set()
        for drugs in df[drug_col].dropna():
            all_drugs_set.update(d.strip() for d in str(drugs).split(delimiter))
        all_drugs = sorted(all_drugs_set)
        drug_to_idx = {drug: idx for idx, drug in enumerate(all_drugs)}

        # Build result lists directly
        result_data = {col: [] for col in id_cols + [diagnosis_col] + all_drugs}

        # Process each row
        for _, row in df.iterrows():
            # Get ID values
            id_values = {col: row[col] for col in id_cols}

            # Split diagnoses and drugs
            diagnoses = [d.strip() for d in str(row[diagnosis_col]).split(delimiter)]
            drugs_present = set(d.strip() for d in str(row[drug_col]).split(delimiter))

            # Create binary vector for drugs
            drug_vector = [0] * len(all_drugs)
            for drug in drugs_present:
                if drug in drug_to_idx:
                    drug_vector[drug_to_idx[drug]] = 1

            # Add one row for each diagnosis with same drug pattern
            for diagnosis in diagnoses:
                # Add ID columns
                for col in id_cols:
                    result_data[col].append(id_values[col])

                # Add diagnosis
                result_data[diagnosis_col].append(diagnosis)

                # Add drug one-hot values
                for drug, value in zip(all_drugs, drug_vector):
                    result_data[drug].append(value)

        # Create DataFrame
        result_df = pd.DataFrame(result_data)

        # Set index to start from 1
        result_df.index = result_df.index + 1

        return result_df


class RunPreProcess:
    """
    Orchestrates the end-to-end run:
    - reads CSVs via PreProcessingData
    - cleans specified columns (dropping '.')
    - merges CCS and claim_lines
    """

    def __init__(self, directory_name: str):
        self.preprocessor = PreProcessingData(directory_name)

    def run(self) -> pd.DataFrame:
        csv_data = self.preprocessor.read_all_csvs()
        claim = csv_data[DataFrameName.CLAIM_LINES.value]
        drug = csv_data[DataFrameName.PRESCRIPTION_DRUG.value]
        ccs = csv_data[DataFrameName.CCS.value]

        selected_ids = ["M0248191", "M0000001"]
        claim = claim[claim[ClaimLinesColumns.MEMBER_ID].isin(selected_ids)]
        drug = drug[drug[PrescriptionDrugColumns.MEMBER_ID].isin(selected_ids)]

        drug = drug[[PrescriptionDrugColumns.MEMBER_ID.value,
                     PrescriptionDrugColumns.DATE_SVC.value,
                     PrescriptionDrugColumns.DRUG_CATEGORY.value]]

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

        cum_drugs = 'drug_categories'

        drugs_between_diag = self.preprocessor.attach_drugs_between_diagnoses_fast(
            diagnosis_df=next_date,
            drug_df=drug,
            diag_member_col=ClaimLinesColumns.MEMBER_ID,
            diag_date_col=ClaimLinesColumns.DATE_SVC,
            diag_next_date_col="next_date_svc",
            drug_member_col=PrescriptionDrugColumns.MEMBER_ID,
            drug_date_col=PrescriptionDrugColumns.DATE_SVC,
            drug_category_col=PrescriptionDrugColumns.DRUG_CATEGORY,
            output_col_name=cum_drugs,
        )

        # Drop null drugs
        drugs_between_diag = drugs_between_diag[drugs_between_diag[cum_drugs].str.strip() != '']
        drugs_between_diag_sub = drugs_between_diag[[ClaimLinesColumns.MEMBER_ID.value,
                                                     ClaimLinesColumns.DATE_SVC.value,
                                                     CcsColumns.CCS_3_DESC, cum_drugs]]

        drug_diag_ohe = self.preprocessor.fast_one_hot_diagnosis_drugs_optimized(drugs_between_diag_sub,
                                                                                 diagnosis_col=CcsColumns.CCS_3_DESC.value,
                                                                                 drug_col=cum_drugs,
                                                                                 id_cols=[
                                                                                     ClaimLinesColumns.MEMBER_ID.value,
                                                                                     ClaimLinesColumns.DATE_SVC.value])

        return drug_diag_ohe


if __name__ == '__main__':
    runner = RunPreProcess("input_data")
    drug_diag_ohe = runner.run()
    drug_diag_ohe.to_csv("/Users/ron/PycharmProjects/Oscar/outputs/drug_diag_ohe.csv")
