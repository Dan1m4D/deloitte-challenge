from src.ingestion.loaders.loaderBase import LoaderBase
from pathlib import Path
from PIL import Image
import os


class LoaderIMG(LoaderBase):

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.metadata = None

    def extract_metadata(self):
        try:
            path = Path(self.filepath)

            with Image.open(self.filepath) as img:
                metadata = {
                    "filename": path.name,
                    "filepath": str(path.resolve()),
                    "extension": path.suffix.lower(),
                    "size_bytes": os.path.getsize(self.filepath),
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode,
                    "format": img.format,
                }

            self.metadata = metadata
            return self.metadata if self.all_keys_have_values(self.metadata) else False

        except Exception as e:
            print(f"Error extracting image metadata: {e}")
            return False

    def extract_text(self):
        """
        Minimal placeholder text for image files.

        OCR is not enabled here by default. If you want real text extraction
        from images later, we can add pytesseract as an optional enhancement.
        """
        try:
            metadata = self.extract_metadata()
            if not metadata:
                return ""

            return (
                f"Image file: {metadata['filename']}. "
                f"Format: {metadata['format']}. "
                f"Dimensions: {metadata['width']}x{metadata['height']}. "
                f"Color mode: {metadata['mode']}."
            )

        except Exception as e:
            print(f"Error extracting image text: {e}")
            return ""

    def all_keys_have_values(
        self, metadata, value_check=lambda x: x is not None and x != ""
    ):
        return all(value_check(value) for value in metadata.values())
