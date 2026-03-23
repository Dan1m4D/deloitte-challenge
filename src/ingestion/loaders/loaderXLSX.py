from src.ingestion.loaders.loaderBase import LoaderBase
from pathlib import Path
import pandas as pd


class LoaderXLSX(LoaderBase):

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.metadata = None

    def extract_metadata(self):
        try:
            excel_file = pd.ExcelFile(self.filepath)

            metadata = {
                "filename": Path(self.filepath).name,
                "filepath": str(Path(self.filepath).resolve()),
                "sheet_names": excel_file.sheet_names,
                "number_of_sheets": len(excel_file.sheet_names),
            }

            self.metadata = metadata
            return self.metadata if self.all_keys_have_values(self.metadata) else False

        except Exception as e:
            print(f"Error extracting XLSX metadata: {e}")
            return False

    def extract_text(self):
        try:
            excel_file = pd.ExcelFile(self.filepath)
            text = ""

            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(self.filepath, sheet_name=sheet_name)
                text += f"\n--- Sheet: {sheet_name} ---\n"

                for _, row in df.iterrows():
                    row_text = " | ".join(
                        f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])
                    )
                    text += row_text + "\n"

            return text.strip()

        except Exception as e:
            print(f"Error extracting XLSX text: {e}")
            return ""

    def all_keys_have_values(
        self, metadata, value_check=lambda x: x is not None and x != ""
    ):
        return all(value_check(value) for value in metadata.values())
