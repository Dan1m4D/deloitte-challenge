"""
EcoGuide Chatbot - Main Application Entry Point

This is the main script for running the RAG-based climate change chatbot for the
Deloitte Tech Experience Bootcamp challenge. The chatbot answers questions about
climate change using a knowledge base of scientific documents and can recommend
sustainable products.

Architecture:
- RAG (Retrieval-Augmented Generation) pattern
- FAISS vector database for semantic search
- Azure OpenAI for embeddings and LLM
- Terminal-based interface (Gradio frontend to be implemented)

Usage:
    python main.py

The chatbot will:
1. Load environment variables from .env
2. Initialize the LLM and embedding models
3. Load or create the FAISS index from documents
4. Enter an interactive loop for user queries
5. Type 'exit' to quit

#daniel fzr isto
TODO: Implement Gradio web interface to replace terminal interaction
#Nós
TODO: Add source citation in responses
#iris e ricardo
TODO: Implement CSV-based product recommendations
TODO: Implement multimodal RAG for image processing
"""

import faiss
from openai import AzureOpenAI
from src.services.models.embeddings import Embeddings
from src.services.vectorial_db.faiss_index import FAISSIndex
from src.ingestion.ingest_files import ingest_files_data_folder
from src.services.models.llm import LLM
from dotenv import load_dotenv
import time
import os

CLIMATE_DOMAIN_KEYWORDS = {
    "climate",
    "climate change",
    "global warming",
    "sustainability",
    "sustainable",
    "emissions",
    "emission",
    "greenhouse gas",
    "greenhouse gases",
    "ghg",
    "co2",
    "carbon",
    "carbon footprint",
    "net zero",
    "renewable",
    "renewables",
    "energy",
    "decarbonization",
    "decarbonisation",
    "offset",
    "offsets",
    "scope 1",
    "scope 2",
    "scope 3",
    "protocol",
    "paris agreement",
    "environment",
    "environmental",
    "esg",
    "biodiversity",
    "pollution",
    "recycling",
    "waste",
    "solar",
    "wind",
}

GREETING_KEYWORDS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
}


def classify_user_prompt(input_text: str) -> str:
    """
    Classify whether the prompt is a greeting, climate-related, or off-topic.
    """
    normalized_text = input_text.strip().lower()

    if not normalized_text:
        return "off_topic"

    if any(greeting in normalized_text for greeting in GREETING_KEYWORDS):
        if any(keyword in normalized_text for keyword in CLIMATE_DOMAIN_KEYWORDS):
            return "climate"
        if len(normalized_text.split()) <= 6:
            return "greeting"

    if any(keyword in normalized_text for keyword in CLIMATE_DOMAIN_KEYWORDS):
        return "climate"

    return "off_topic"


def off_topic_response() -> str:
    """
    Response shown when the user asks for something outside the chatbot scope.
    """
    return (
        "I can help with climate change, sustainability, greenhouse gas emissions, "
        "and related sustainable product questions. If you want, ask me something in "
        "that area and I'll do my best to help."
    )


def greeting_response() -> str:
    """
    Response shown for simple greetings without triggering retrieval.
    """
    return (
        "Hello! I'm EcoGuide. I can help with climate change, sustainability, "
        "emissions, and related topics."
    )


def format_sources(retrieved_chunks: list[dict], max_sources: int = 5) -> str:
    """
    Format retrieved chunks into a compact source citation block.
    """
    seen_sources = []

    for chunk in retrieved_chunks:
        metadata = chunk.get("metadata", {})
        source_file = metadata.get("source_file")
        if not source_file:
            continue

        if metadata.get("page_number") is not None:
            page_number = metadata["page_number"]
            source_label = f"{source_file} (page {page_number})"
        elif metadata.get("slide_number") is not None:
            slide_number = metadata["slide_number"]
            source_label = f"{source_file} (slide {slide_number})"
        elif metadata.get("paragraph_number") is not None:
            paragraph_number = metadata["paragraph_number"]
            source_label = f"{source_file} (paragraph {paragraph_number})"
        elif metadata.get("section_number") is not None:
            section_number = metadata["section_number"]
            source_label = f"{source_file} (section {section_number})"
        else:
            source_label = source_file

        if source_label not in seen_sources:
            seen_sources.append(source_label)

        if len(seen_sources) >= max_sources:
            break

    if not seen_sources:
        return ""

    formatted_sources = "\n".join(f"- {source}" for source in seen_sources)
    return f"\n\nSources:\n{formatted_sources}"


def chatbot(llm: LLM, input_text: str, history: list, index: FAISSIndex):
    """
    Processes a user query through the RAG pipeline and returns a response.

    This function implements the complete RAG workflow:
    1. RETRIEVAL: Use the FAISS index to find relevant document chunks
    2. AUGMENTATION: Combine retrieved chunks into context
    3. GENERATION: Use LLM to generate an answer based on context

    The function also manages conversation history and provides timing information
    for performance monitoring.

    Args:
        llm (LLM): An instance of the LLM class for generating responses.
        input_text (str): The user's input question or message.
        history (list): A list of previous messages in the conversation history.
                       Each message is a dict with 'role' and 'content' keys.
        index (FAISSIndex): An instance of the FAISSIndex class for retrieving
                           relevant information from the knowledge base.

    Returns:
        tuple: A tuple containing two elements:
            - response (str): The AI's generated response to the user's query
            - history (list): The updated conversation history including the new
                            user message and AI response

    TODO: Add source citation - track which documents were used
    """
    prompt_type = classify_user_prompt(input_text)

    if prompt_type == "greeting":
        response = greeting_response()
        history.append({"role": "user", "content": input_text})
        history.append({"role": "assistant", "content": response})
        return response, history

    if prompt_type == "off_topic":
        response = off_topic_response()
        history.append({"role": "user", "content": input_text})
        history.append({"role": "assistant", "content": response})
        return response, history

    # STEP 1: RETRIEVAL - Find relevant document chunks
    start = time.time()
    retrieved_chunks = index.retrieve_chunks(input_text, num_chunks=5)

    # Combine retrieved chunks into a single context string
    # Chunks are separated by ##### for clarity in the prompt
    # TODO: Add source attribution - include document names with each chunk
    context = "\n\n#####\n\n".join(chunk["text"] for chunk in retrieved_chunks)

    print("Time for retrieval =", time.time() - start, "seconds")

    # STEP 2: GENERATION - Use LLM to generate answer with context
    start = time.time()
    response = llm.get_response(history, context, input_text)
    response_with_sources = f"{response}{format_sources(retrieved_chunks)}"
    print("Time for response =", time.time() - start, "seconds")

    # STEP 3: HISTORY MANAGEMENT - Update conversation history
    # TODO: Consider limiting history length to avoid token limits
    # TODO: Implement conversation summarization for long chats
    history.append({"role": "user", "content": input_text})
    history.append({"role": "assistant", "content": response})

    return response_with_sources, history


def main():
    """
    Main function to run the chatbot application.

    This function orchestrates the entire chatbot lifecycle:
    1. Initialize Azure OpenAI clients (LLM and embeddings)
    2. Create or load the FAISS vector index
    3. Run the interactive chat loop

    The function handles:
    - Environment setup
    - Model initialization
    - Index loading/creation
    - User interaction loop
    - Graceful shutdown

    TODO: Replace terminal loop with Gradio web interface
    TODO: Add error handling
    TODO: Implement logging for monitoring and debugging
    """
    # Initialize the LLM (GPT-4o) for response generation
    llm = LLM()

    # Initialize the embeddings model (text-embedding-3-large) for vector conversion
    # Note: Dimension is 3072 for text-embedding-3-large
    embeddings = Embeddings()
    index = FAISSIndex(embeddings=embeddings.get_embeddings, dimension=3072)

    # Try to load existing index from disk, or create new one if not found
    try:
        # Loading existing index avoids re-processing all documents and API costs
        index.load_index()
        if not index.has_structured_metadata():
            raise ValueError("Legacy index found without chunk metadata")
        if not index.has_source_location_metadata():
            raise ValueError("Legacy index found without source location metadata")
    except (FileNotFoundError, ValueError):
        # First time setup: ingest all documents from the data folder
        print("\nNo compatible index found. Creating new index from documents...")
        print("This may take a few minutes on first run...\n")
        index = FAISSIndex(embeddings=embeddings.get_embeddings, dimension=3072)
        ingest_files_data_folder(index)

        # Save the index for future runs
        index.save_index()
        print("\nIndex created and saved successfully!\n")

    # Initialize empty conversation history
    history = []

    print(
        "Hello! I'm EcoGuide, your climate change expert. Ask me anything about climate change or sustainable products!"
    )
    print("Ask me anything about climate change!")
    print("Type 'exit' to quit.\n")

    # TODO: Replace this terminal loop with Gradio web interface
    # The Gradio interface should include:
    # - Chat interface with message history
    # - Source citation display
    # - Product recommendation cards
    # - Export conversation button
    # - File upload for adding documents (optional)

    # Main interaction loop
    while True:
        # Get user input from terminal
        # TODO: Replace with Gradio chat interface
        user_input = str(input("You:  "))

        # Check for exit command
        if user_input.lower() == "exit":
            print("\nThank you for using EcoGuide! Goodbye!")
            break

        # Process the query through the RAG pipeline
        response, history = chatbot(llm, user_input, history, index)

        # Display the response
        # TODO: In Gradio, this would be rendered as a chat message
        # TODO: Add source citations below the response
        print("AI: ", response)
        print()  # Blank line for readability


if __name__ == "__main__":
    # Load environment variables from .env file
    # This must be done before importing any modules that use environment variables
    load_dotenv(override=True)

    # Run the main chatbot function
    main()
