# Building RAG

Small local RAG app for asking questions about PDF files. It uses Streamlit for the UI, `PdfReader` to extract text, `LocalEmbedding` to build a vector index, and `AiModel` to answer questions with a local Qwen model.

## How to use

1. Create and activate the virtual environment.
2. Install dependencies.
3. Start the Streamlit app.
4. Upload a PDF and ask questions in the chat box.

## Commands

```powershell
& ".venv/Scripts/activate"
pip install -r requirements.txt
streamlit run main.py
```

## Files

- `main.py` - Streamlit app
- `pdf_reader.py` - PDF text extraction
- `local_embedding.py` - text embeddings and search
- `local_llm.py` - local LLM question answering
- `vector_index.py` - simple in-memory vector store