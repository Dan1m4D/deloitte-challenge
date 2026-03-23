from src.ingestion.loaders.loaderBase import LoaderBase
from pathlib import Path
import os
import json


class LoaderJSON(LoaderBase):

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.metadata = None

    def extract_metadata(self):
        try:
            path = Path(self.filepath)

            with open(self.filepath, "r", encoding="utf-8") as file:
                data = json.load(file)

            metadata = {
                "filename": path.name,
                "filepath": str(path.resolve()),
                "extension": path.suffix,
                "size_bytes": os.path.getsize(self.filepath),
                "root_type": type(data).__name__,
            }

            if isinstance(data, dict):
                metadata["top_level_keys"] = list(data.keys())
            elif isinstance(data, list):
                metadata["list_length"] = len(data)

            self.metadata = metadata
            return (
                self.metadata
                if self.all_keys_have_values_basic(self.metadata)
                else False
            )

        except Exception as e:
            print(f"Error extracting JSON metadata: {e}")
            return False

    def extract_text(self):
        try:
            with open(self.filepath, "r", encoding="utf-8") as file:
                data = json.load(file)

            return json.dumps(data, indent=2, ensure_ascii=False)

        except Exception as e:
            print(f"Error extracting JSON text: {e}")
            return ""

    def all_keys_have_values_basic(self, metadata, value_check=lambda x: x is not None):
        return all(value_check(value) for value in metadata.values())
