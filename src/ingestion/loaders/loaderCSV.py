from src.ingestion.loaders.loaderBase import LoaderBase
import pandas as pd
from pathlib import Path


class LoaderCSV(LoaderBase):
    """
    Loader for CSV files.

    This loader reads CSV files with pandas, extracts basic metadata,
    and converts each row into a text representation that can be used
    downstream for chunking, embeddings, and retrieval.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.metadata = None

    def extract_metadata(self):
        """
        Extract basic metadata from the CSV file.

        Returns:
            dict | False: metadata dictionary if valid, otherwise False
        """
        try:
            df = pd.read_csv(self.filepath)

            metadata = {
                "filename": Path(self.filepath).name,
                "filepath": str(Path(self.filepath).resolve()),
                "num_rows": len(df),
                "num_columns": len(df.columns),
                "columns": list(df.columns),
            }

            self.metadata = metadata
            return (
                self.metadata
                if self.all_keys_have_values(metadata=self.metadata)
                else False
            )

        except Exception as e:
            print(f"Error extracting CSV metadata from {self.filepath}: {e}")
            return False

    def extract_text(self):
        """
        Convert the CSV into a text format.

        Each row becomes a structured text block like:
        column1: value1 | column2: value2 | ...

        Returns:
            str: textual representation of the CSV contents
        """
        try:
            df = pd.read_csv(self.filepath)

            rows_as_text = []
            for _, row in df.iterrows():
                row_text = " | ".join(
                    f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])
                )
                rows_as_text.append(row_text)

            return "\n".join(rows_as_text)

        except Exception as e:
            print(f"Error extracting CSV text from {self.filepath}: {e}")
            return ""

    def all_keys_have_values(
        self, metadata, value_check=lambda x: x is not None and x != ""
    ):
        return all(value_check(value) for value in metadata.values())
