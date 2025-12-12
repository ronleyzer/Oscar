import os
import pandas as pd
from typing import Dict


class PreProcessingData:
    def __init__(self, directory_name: str):
        """
        Initialize with a directory name, and build the absolute path using os.path.
        """
        self.base_path = os.path.abspath(os.path.join(os.getcwd(), directory_name))

    def read_all_csvs(self) -> Dict[str, pd.DataFrame]:
        """
        Reads all CSV files in the directory and returns
        a dictionary of DataFrames keyed by filename.

        Returns:
            dict: { "filename.csv": DataFrame, ... }
        """
        csv_data = {}

        # Check if directory exists
        if not os.path.isdir(self.base_path):
            raise FileNotFoundError(f"Directory not found: {self.base_path}")

        # Read each CSV file
        for file in os.listdir(self.base_path):
            if file.lower().endswith(".csv"):
                file_path = os.path.join(self.base_path, file)

                try:
                    df = pd.read_csv(file_path)
                    csv_data[file] = df
                except Exception as e:
                    print(f"Error reading {file}: {e}")

        return csv_data
