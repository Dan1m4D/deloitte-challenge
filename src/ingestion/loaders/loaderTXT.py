from src.ingestion.loaders.loaderBase import LoaderBase
from pathlib import Path
import os


class LoaderTXT(LoaderBase):

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.metadata = None

    def extract_metadata(self):
        try:
            path = Path(self.filepath)

            metadata = {
                "filename": path.name,
                "filepath": str(path.resolve()),
                "extension": path.suffix,
                "size_bytes": os.path.getsize(self.filepath),
            }

            self.metadata = metadata
            return self.metadata if self.all_keys_have_values(self.metadata) else False

        except Exception as e:
            print(f"Error extracting TXT metadata: {e}")
            return False

    def extract_text(self):
        encodings_to_try = ["utf-8", "latin-1", "cp1252"]

        for encoding in encodings_to_try:
            try:
                with open(self.filepath, "r", encoding=encoding) as file:
                    return file.read()
            except UnicodeDecodeError:
                continue
            except Exception as e:
                print(f"Error extracting TXT text: {e}")
                return ""

        print(f"Could not decode TXT file: {self.filepath}")
        return ""

    def all_keys_have_values(
        self, metadata, value_check=lambda x: x is not None and x != ""
    ):
        return all(value_check(value) for value in metadata.values())
