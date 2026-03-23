import os
from src.services.vectorial_db.faiss_index import FAISSIndex
from src.ingestion.loaders.loader import Loader
from src.ingestion.loaders.loaderPDF import LoaderPDF
from src.ingestion.loaders.loaderDOCX import LoaderDOCX
from src.ingestion.loaders.loaderHTML import LoaderHTML
from src.ingestion.loaders.loaderPPTX import LoaderPPTX
from src.ingestion.chunking.token_chunking import text_to_chunks

# TODO: Check if the existing files in data/ will result in duplicated chunks
DATA_FOLDER = "data"


def ingest_files_data_folder(index: FAISSIndex):
    """Ingests all files in the data folder into the FAISS index."""
    for file in os.listdir(DATA_FOLDER):
        if os.path.isdir(os.path.join(DATA_FOLDER, file)):
            # ignore directories
            continue

        # Skip CSV files as they contain product data, not document content
        # CSV files should be handled separately for product recommendations
        if file.endswith(".csv"):
            print(
                f"Skipping {file} (CSV files are for product recommendations, not document ingestion)"
            )
            continue

        loader = Loader(
            extension=file.split(".")[-1], filepath=os.path.join(DATA_FOLDER, file)
        )
        extracted_metadata = loader.extract_metadata()
        metadata = {
            "source_file": file,
            "file_type": file.split(".")[-1].lower(),
        }
        if isinstance(extracted_metadata, dict):
            metadata.update(
                {
                    key: value
                    for key, value in extracted_metadata.items()
                    if value not in (None, "", False)
                }
            )

        print(f"Ingesting {file}")
        if isinstance(loader.loader, LoaderPDF):
            index.ingest_text(
                text_chunks=index_pdf_chunks_with_metadata(loader.loader, metadata)
            )
            continue
        if isinstance(loader.loader, LoaderDOCX):
            index.ingest_text(
                text_chunks=index_docx_chunks_with_metadata(loader.loader, metadata)
            )
            continue
        if isinstance(loader.loader, LoaderHTML):
            index.ingest_text(
                text_chunks=index_html_chunks_with_metadata(loader.loader, metadata)
            )
            continue
        if isinstance(loader.loader, LoaderPPTX):
            index.ingest_text(
                text_chunks=index_pptx_chunks_with_metadata(loader.loader, metadata)
            )
            continue

        text = loader.extract_text()
        index.ingest_text(text_chunks=index_chunks_with_metadata(text, metadata))


def index_chunks_with_metadata(text: str, metadata: dict) -> list[dict]:
    """Chunk text while preserving document metadata for source citations."""
    return text_to_chunks(text, base_metadata=metadata)


def index_pdf_chunks_with_metadata(loader: LoaderPDF, metadata: dict) -> list[dict]:
    """Chunk PDF pages individually so each chunk keeps its source page number."""
    chunks = []

    for page in loader.extract_pages():
        page_text = (page.get("text") or "").strip()
        if not page_text:
            continue

        page_metadata = {**metadata, "page_number": page["page_number"]}
        chunks.extend(text_to_chunks(page_text, base_metadata=page_metadata))

    return chunks


def index_docx_chunks_with_metadata(loader: LoaderDOCX, metadata: dict) -> list[dict]:
    """Chunk DOCX paragraphs individually so each chunk keeps its source paragraph number."""
    chunks = []

    for paragraph in loader.extract_paragraphs():
        paragraph_text = (paragraph.get("text") or "").strip()
        if not paragraph_text:
            continue

        paragraph_metadata = {
            **metadata,
            "paragraph_number": paragraph["paragraph_number"],
        }
        chunks.extend(text_to_chunks(paragraph_text, base_metadata=paragraph_metadata))

    return chunks


def index_html_chunks_with_metadata(loader: LoaderHTML, metadata: dict) -> list[dict]:
    """Chunk HTML sections individually so each chunk keeps its source section number."""
    chunks = []

    for section in loader.extract_sections():
        section_text = (section.get("text") or "").strip()
        if not section_text:
            continue

        section_metadata = {**metadata, "section_number": section["section_number"]}
        chunks.extend(text_to_chunks(section_text, base_metadata=section_metadata))

    return chunks


def index_pptx_chunks_with_metadata(loader: LoaderPPTX, metadata: dict) -> list[dict]:
    """Chunk PPTX slides individually so each chunk keeps its source slide number."""
    chunks = []

    for slide in loader.extract_slides():
        slide_text = (slide.get("text") or "").strip()
        if not slide_text:
            continue

        slide_metadata = {**metadata, "slide_number": slide["slide_number"]}
        chunks.extend(text_to_chunks(slide_text, base_metadata=slide_metadata))

    return chunks


if __name__ == "__main__":
    from src.services.models.embeddings import Embeddings
    from faiss_index import FAISSIndex

    # run with `python -m src.ingestion.ingest_files_data_folder`

    embeddings = Embeddings()
    index = FAISSIndex(embeddings=embeddings.get_embeddings)
    ingest_files_data_folder(index)
    index.save_index()
