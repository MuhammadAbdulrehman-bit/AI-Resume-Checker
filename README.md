# AI Resume Checker (Resume Icebreaker Bot)

A local Gradio app that lets you upload a resume (PDF, DOCX or TXT) and ask
questions about the person, answered **only from the resume text**. Despite
the repo name, it does not score, grade or "check" a resume — it is a
retrieval-augmented Q&A / icebreaker bot: the resume is chunked, embedded
into a Chroma vector store, and a local LLM answers questions from the
retrieved chunks, replying "I don't know" when the resume doesn't say.

Everything runs locally through [Ollama](https://ollama.com): embeddings use
`nomic-embed-text`, answers use `mistral`. No cloud API keys are needed.

## Stack

Python, Gradio (UI), LangChain (document loaders, text splitter, retrieval
chain), Chroma (in-memory vector store), Ollama (`mistral` +
`nomic-embed-text`).

## Setup

There is no `requirements.txt` in the repo; install the imports directly:

```bash
pip install gradio langchain langchain-community langchain-ollama chromadb pypdf docx2txt
ollama pull mistral
ollama pull nomic-embed-text
```

Ollama must be running locally before you upload a resume or ask a question.
Note the code uses older LangChain import paths
(`langchain.text_splitter`, `langchain.chains`), so a current LangChain
release may need those imports updated (e.g. to `langchain_text_splitters` /
`langchain_classic`) before it starts.

## Run

```bash
python ice_breaker_logic.py
```

This launches the Gradio UI ("Resume-based Icebreaker Bot"). Upload a
resume, wait for the "processed successfully" status, then type a question
and submit.

## How it works

1. `process_document()` loads the uploaded file (`PyPDFLoader` for `.pdf`,
   `Docx2txtLoader` for `.docx`, `TextLoader` otherwise), splits it with
   `RecursiveCharacterTextSplitter`, embeds the chunks with
   `nomic-embed-text`, and stores them in Chroma (top-3 retrieval).
2. `chatbot()` runs a LangChain retrieval chain: the retrieved chunks plus
   your question go to `mistral` with a strict system prompt to answer only
   from the documents or say "I don't know".

## Structure

- `ice_breaker_logic.py` — the whole app: loaders, embeddings, prompt,
  Gradio UI, `demo.launch()` at import time.

## Limitations / known issues

- **Upload handler bug:** the Gradio file input uses `type="filepath"`, so
  `process_document()` receives a path string, but the code reads
  `file_path.name` to get the extension — a string has no `.name`, so
  uploading raises `AttributeError` as committed. Fix by using
  `os.path.splitext(file_path)` (and passing the string to the loaders).
- One global retriever: uploading a second resume replaces the first, and
  all visitors share the same resume. The Chroma store is in-memory only —
  nothing persists between runs.
- No resume scoring, ATS checks, or job-description matching.
- Answer quality is bounded by the local `mistral` model and by how cleanly
  the resume text extracts; scanned/image PDFs will load as empty text.
- No environment variables are used; model names are hardcoded in
  `ice_breaker_logic.py`.
