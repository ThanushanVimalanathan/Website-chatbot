# Llama-2 RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions grounded in real web content. The pipeline scrapes source articles, embeds them into a vector database, and uses **Llama-2-7b-chat** to generate answers that cite only the retrieved context — reducing hallucination compared to a plain LLM query.

Built using the **latest LangChain modular packages** (`langchain-core`, `langchain-community`, `langchain-huggingface`, `langchain-pinecone`, `langchain-text-splitters`, `langchain-classic`) and the current **HuggingFace `pipeline` + `AutoModelForCausalLM`** loading pattern, rather than the older deprecated single-package LangChain imports.

## Features

- **Document ingestion** — loads and parses unstructured content directly from URLs (`UnstructuredURLLoader`)
- **Chunking** — splits long documents into overlapping chunks for better retrieval (`CharacterTextSplitter`)
- **Embeddings** — generates semantic embeddings using `langchain-huggingface`'s `HuggingFaceEmbeddings`
- **Vector storage & search** — stores and queries embeddings in a **Pinecone** serverless vector index
- **LLM inference** — runs **Llama-2-7b-chat-hf** locally via HuggingFace `transformers`, wrapped as a LangChain-compatible pipeline (`HuggingFacePipeline`)
- **RAG chain** — combines retrieval + generation using the modern `create_retrieval_chain` / `create_stuff_documents_chain` pattern (replacing the deprecated `RetrievalQA` chain)
- **Interactive CLI** — simple question-answer loop in the terminal

## Tech Stack

| Component        | Tool/Library                                   |
|-------------------|------------------------------------------------|
| LLM                | Llama-2-7b-chat-hf (via HuggingFace Transformers) |
| Orchestration      | LangChain (modular, updated packages)          |
| Embeddings         | HuggingFace Sentence Embeddings                |
| Vector Database    | Pinecone (serverless)                          |
| Document Loading   | Unstructured / LangChain community loaders     |

## Project Workflow

1. Load articles from a list of source URLs
2. Split documents into chunks (`chunk_size=1000`, `chunk_overlap=200`)
3. Generate embeddings for each chunk
4. Upsert embeddings into a Pinecone index
5. Load Llama-2-7b-chat and wrap it in a HuggingFace `pipeline`
6. Build a retrieval chain: query → similarity search → context-grounded generation
7. Ask questions through an interactive terminal loop

## Setup

### 1. Clone and install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set environment variables

This project reads credentials from environment variables — **no keys are hardcoded in the notebook**. Create a `.env` file (and make sure it's listed in `.gitignore`) or export these directly in your shell:

```bash
export PINECONE_API_KEY="your-pinecone-api-key"
export HUGGINGFACE_TOKEN="your-huggingface-access-token"
```

Then load them in the notebook with:

```python
import os
PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
HF_TOKEN = os.environ["HUGGINGFACE_TOKEN"]
```

### 3. Create a Pinecone index (if it doesn't already exist)

```python
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "llama-chatbot"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
```

### 4. Run the notebook

Open `Lama_chatbot.ipynb` and run the cells in order. You'll be prompted to authenticate with HuggingFace (`notebook_login()`) to access the gated Llama-2 model.

## Example Usage

```
Enter Question: How good is Vicuna?

Question:
How good is Vicuna?

Answer:
...

Explanation:
...
```

## Notes

- Requires access approval for `meta-llama/Llama-2-7b-chat-hf` on HuggingFace (request access on the model page first).
- GPU with sufficient VRAM is recommended; an 8-bit quantized loading path (`BitsAndBytesConfig`) is included for lower-memory environments.
- Never commit API keys or tokens to version control — always load them from environment variables or a `.env` file excluded via `.gitignore`.

## Possible Improvements

- Add a web UI (Streamlit/Gradio) instead of the CLI loop
- Support PDF/document upload in addition to URLs
- Add conversation memory for multi-turn context
- Swap in a smaller/quantized model for faster local inference