"""
Gradio Web Interface for EcoGuide Chatbot
"""

import os
import json
import shutil
import tempfile
from datetime import datetime

import gradio as gr
from dotenv import load_dotenv

from src.services.vectorial_db.faiss_index import FAISSIndex
from src.services.models.llm import LLM
from src.services.models.embeddings import Embeddings
from src.ingestion.ingest_files import ingest_files_data_folder

load_dotenv(override=True)


# ============================================================================
# GLOBAL STATE — initialised once at startup
# ============================================================================

print("🔧 Initialising RAG components…")

embeddings_service = Embeddings()
# Pass the method, not the instance — FAISSIndex expects a callable
faiss_index = FAISSIndex(dimension=3072, embeddings=embeddings_service.get_embeddings)
llm = LLM()

try:
    faiss_index.load_index()
    print("✅ Loaded existing FAISS index")
except Exception:
    print("📁 No existing index found — ingesting documents…")
    ingest_files_data_folder(faiss_index)
    faiss_index.save_index()
    print("✅ Documents ingested and index saved")


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def format_sources(retrieved_chunks: list, num_sources: int = 3) -> str:
    """Return a Markdown block listing the retrieved source snippets."""
    if not retrieved_chunks:
        return ""

    lines = ["\n\n---\n**📚 Sources**"]
    for i, chunk in enumerate(retrieved_chunks[:num_sources], 1):
        # retrieve_chunks() returns dicts: {"text": "...", "metadata": {...}}
        if isinstance(chunk, dict):
            text = chunk.get("text", "")
            metadata = chunk.get("metadata", {})
            source = metadata.get("source") or metadata.get("file_name") or metadata.get("file_type") or ""
            source_str = f" *({source})*" if source else ""
        else:
            text = chunk
            source_str = ""

        preview = text.replace("\n", " ").strip()[:120]
        lines.append(f"{i}.{source_str} _{preview}…_")

    return "\n".join(lines)


def extract_product_recommendations(response_text: str) -> str:
    """
    Scan the LLM response for product-related keywords and, if found,
    return a formatted Markdown block with matching rows from
    sustainable_products.csv.
    """
    import csv

    product_keywords = ["product", "recommend", "buy", "purchase", "item", "shop"]
    if not any(kw in response_text.lower() for kw in product_keywords):
        return ""

    csv_path = os.path.join("data", "sustainable_products.csv")
    if not os.path.exists(csv_path):
        return ""

    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception:
        return ""

    if not rows:
        return ""

    # Simple heuristic: pick up to 3 rows whose text overlaps with the response
    response_lower = response_text.lower()
    scored = []
    for row in rows:
        row_text = " ".join(row.values()).lower()
        score = sum(1 for word in row_text.split() if len(word) > 4 and word in response_lower)
        scored.append((score, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [row for score, row in scored[:3] if score > 0]

    if not top:
        top = rows[:3]  # fallback: first 3 products

    lines = ["\n\n---\n**🛒 Sustainable Product Recommendations**"]
    for row in top:
        name = row.get("name", row.get("Product Name", "Product"))
        desc = row.get("Description", "")
        price = row.get("Price ($)", "")
        price_str = f" — {price}" if price else ""
        lines.append(f"- **{name}**{price_str}: {desc}")

    return "\n".join(lines)


def _build_context(retrieved_chunks: list) -> str:
    """Join chunk texts into a single context string for the LLM."""
    texts = [c["text"] if isinstance(c, dict) else c for c in retrieved_chunks]
    return "\n\n#####\n\n".join(texts)


def _history_to_llm(history: list) -> list:
    """Convert Gradio messages-format history to LLM message list."""
    llm_history = []
    for entry in history:
        if isinstance(entry, dict):
            if entry.get("content"):
                llm_history.append({"role": entry["role"], "content": entry["content"]})
        else:
            # fallback for old tuple format
            user_msg, bot_msg = entry
            llm_history.append({"role": "user", "content": user_msg})
            if bot_msg:
                llm_history.append({"role": "assistant", "content": bot_msg})
    return llm_history


def chatbot_response(message: str, history: list) -> str:
    """Core RAG pipeline — called by both the simple submit handler and patched_response."""
    if not message.strip():
        return "Please enter a question."

    # Step 1 — Convert history
    llm_history = _history_to_llm(history)

    # Step 2 — Retrieve context
    try:
        retrieved_chunks = faiss_index.retrieve_chunks(message, num_chunks=5)
    except Exception as e:
        retrieved_chunks = []
        print(f"⚠️  FAISS retrieval error: {e}")

    context = _build_context(retrieved_chunks)

    # Step 3 — Generate LLM response
    try:
        response = llm.get_response(llm_history, context, message)
    except Exception as e:
        response = f"⚠️ Error generating response: {e}"

    print(f"DEBUG | response type={type(response).__name__} | preview={str(response)[:80]!r}")
    print(f"DEBUG | chunks count={len(retrieved_chunks)}")
    if retrieved_chunks:
        print(f"DEBUG | first chunk={str(retrieved_chunks[0])[:120]!r}")

    # Step 4 — Append sources
    sources = format_sources(retrieved_chunks)

    # Step 5 — Append product recommendations (if relevant)
    response_str = str(response)
    products = extract_product_recommendations(response_str)

    return response_str + sources + products


def export_conversation(history: list):
    """Export the full conversation to a timestamped JSON file."""
    if not history:
        return None, "No conversation to export."

    export_data = {
        "exported_at": datetime.now().isoformat(),
        "turns": history,  # list of {"role", "content"} dicts
    }

    filename = f"ecoguide_conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    filepath = os.path.join(tempfile.gettempdir(), filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    return filepath, f"✅ Exported to {filename}"


def upload_document(file) -> str:
    """Ingest an uploaded document (PDF, HTML, DOCX, CSV) into the FAISS index."""
    if file is None:
        return "❌ No file selected."

    try:
        from src.ingestion.loaders.loader import Loader
        from src.ingestion.chunking.token_chunking import text_to_chunks

        ext = os.path.splitext(file.name)[1].lower()
        allowed = {".pdf", ".html", ".htm", ".docx", ".csv", ".txt"}
        if ext not in allowed:
            return f"❌ Unsupported file type: {ext}. Allowed: {', '.join(allowed)}"

        tmp_path = tempfile.mktemp(suffix=ext)
        shutil.copy(file.name, tmp_path)

        loader = Loader()
        text = loader.load(tmp_path)

        if not text.strip():
            return "⚠️ File appears to be empty or could not be read."

        chunks = text_to_chunks(text)
        faiss_index.ingest_text(text_chunks=chunks)
        faiss_index.save_index()

        os.remove(tmp_path)
        basename = os.path.basename(file.name)
        return f"✅ Successfully ingested **{basename}** ({len(chunks)} chunks added)."

    except Exception as e:
        return f"❌ Ingestion failed: {e}"


def list_data_documents() -> str:
    """Return a Markdown list of files currently in the data folder."""
    data_dir = "data"
    if not os.path.isdir(data_dir):
        return "_No data folder found._"
    files = [f for f in os.listdir(data_dir) if not f.startswith(".")]
    if not files:
        return "_No documents found in the data folder._"
    return "\n".join(f"- `{f}`" for f in sorted(files))


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_interface():
    theme = gr.themes.Soft(
        primary_hue="emerald",
        secondary_hue="teal",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("DM Sans"), "sans-serif"],
    )

    with gr.Blocks(
        theme=theme,
        title="🌍 EcoGuide — Climate Change Chatbot",
        css="""
        #chatbot { height: 520px; }
        #header { text-align: center; padding: 1rem 0 0.5rem; }
        #header h1 { font-size: 2rem; font-weight: 700; }
        #header p  { color: var(--body-text-color-subdued); }
        """,
    ) as demo:

        # ── Header ──────────────────────────────────────────────────────────
        with gr.Column(elem_id="header"):
            gr.Markdown(
                "# 🌍 EcoGuide\n"
                "**Your AI assistant for climate change, carbon emissions & sustainable living.**"
            )

        # ── Tabs ────────────────────────────────────────────────────────────
        with gr.Tabs():

            # ── Tab 1: Chat ────────────────────────────────────────────────
            with gr.Tab("💬 Chat"):
                chatbot = gr.Chatbot(
                    elem_id="chatbot",
                    show_label=False,
                    avatar_images=(None, "🌿"),
                )

                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Ask about climate change, carbon footprints, sustainable products…",
                        show_label=False,
                        scale=9,
                        container=False,
                    )
                    send_btn = gr.Button("Send ➤", variant="primary", scale=1, min_width=80)

                with gr.Row():
                    clear_btn = gr.Button("🗑️ Clear", variant="secondary")
                    export_btn = gr.Button("💾 Export", variant="secondary")
                    export_file = gr.File(label="Download", visible=False, interactive=False)

                export_status = gr.Textbox(
                    label="Export status",
                    interactive=False,
                    visible=False,
                    lines=1,
                )

                gr.Examples(
                    examples=[
                        "What is climate change and why does it matter?",
                        "How can I reduce my household carbon footprint?",
                        "What are the best carbon offset strategies for businesses?",
                        "Recommend sustainable products for my home",
                        "Explain Scope 1, 2 and 3 emissions under the GHG Protocol",
                    ],
                    inputs=msg,
                    label="Try an example →",
                )

                # ── Event handlers ──────────────────────────────────────────

                def submit(message, history):
                    if not message.strip():
                        return history, ""
                    response = chatbot_response(message, history)
                    history = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": response},
                    ]
                    return history, ""

                def handle_clear():
                    return [], ""

                def handle_export(history):
                    path, status = export_conversation(history)
                    if path:
                        return gr.update(value=path, visible=True), gr.update(value=status, visible=True)
                    return gr.update(visible=False), gr.update(value=status, visible=True)

                msg.submit(submit, [msg, chatbot], [chatbot, msg])
                send_btn.click(submit, [msg, chatbot], [chatbot, msg])
                clear_btn.click(handle_clear, None, [chatbot, msg])
                export_btn.click(handle_export, [chatbot], [export_file, export_status])

            # ── Tab 2: Documents ───────────────────────────────────────────
            with gr.Tab("📁 Documents"):
                gr.Markdown("### Upload a new document")
                gr.Markdown(
                    "Supported formats: **PDF, HTML, DOCX, CSV, TXT**. "
                    "The document will be chunked, embedded, and added to the FAISS index immediately."
                )

                with gr.Row():
                    file_upload = gr.File(
                        label="Choose file",
                        file_types=[".pdf", ".html", ".htm", ".docx", ".csv", ".txt"],
                    )
                    upload_btn = gr.Button("Upload & Ingest ⬆️", variant="primary", scale=0)

                upload_status = gr.Textbox(label="Status", interactive=False, lines=2)
                upload_btn.click(upload_document, [file_upload], [upload_status])

                gr.Markdown("---")
                gr.Markdown("### Documents currently in the data folder")
                doc_list = gr.Markdown(list_data_documents())
                refresh_btn = gr.Button("🔄 Refresh list")
                refresh_btn.click(list_data_documents, None, [doc_list])

            # ── Tab 3: Settings ────────────────────────────────────────────
            with gr.Tab("⚙️ Settings"):
                gr.Markdown(
                    "Adjust retrieval and generation parameters. "
                    "Changes take effect on your next message."
                )

                num_chunks = gr.Slider(
                    minimum=1, maximum=10, value=5, step=1,
                    label="Chunks to retrieve",
                    info="More chunks = richer context but slower responses",
                )
                show_sources = gr.Checkbox(value=True, label="Show source excerpts below each answer")
                show_products = gr.Checkbox(value=True, label="Show sustainable product recommendations when relevant")

                gr.Markdown("_Changes take effect on your next message._")

                def patched_response(message, history, n_chunks, sources_on, products_on):
                    if not message.strip():
                        return history, ""

                    llm_history = _history_to_llm(history)

                    try:
                        retrieved_chunks = faiss_index.retrieve_chunks(message, num_chunks=int(n_chunks))
                    except Exception:
                        retrieved_chunks = []

                    context = _build_context(retrieved_chunks)

                    try:
                        response = llm.get_response(llm_history, context, message)
                    except Exception as e:
                        response = f"⚠️ Error: {e}"

                    if sources_on:
                        response += format_sources(retrieved_chunks)
                    if products_on:
                        response += extract_product_recommendations(response)

                    history = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": response},
                    ]
                    return history, ""

                # These override the simple handlers wired above in the Chat tab
                send_btn.click(
                    patched_response,
                    [msg, chatbot, num_chunks, show_sources, show_products],
                    [chatbot, msg],
                )
                msg.submit(
                    patched_response,
                    [msg, chatbot, num_chunks, show_sources, show_products],
                    [chatbot, msg],
                )

    return demo


# ============================================================================
# ENTRYPOINT
# ============================================================================

def main():
    print("=" * 70)
    print("🌍  EcoGuide Chatbot — Gradio Web Interface")
    print("=" * 70)
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True,
        show_error=True,
    )


if __name__ == "__main__":
    main()
