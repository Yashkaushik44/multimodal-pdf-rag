# Multimodal RAG for PDFs

A command-line Retrieval-Augmented Generation (RAG) app that answers questions about a PDF containing **text, tables, and images**. It uses the multi-vector retrieval pattern: summaries are embedded for search, while the original chunks (raw text, tables, base64 images) are returned to the LLM for answering.

## How it works

1. **Partition** – `unstructured` (`hi_res` strategy) splits the PDF into title-based text chunks, tables (as HTML), and images (as base64).
2. **Summarize** – Groq-hosted LLMs summarize text chunks and tables; a vision model describes each image.
3. **Index** – Summaries are embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in Chroma. Original content is stored in an in-memory docstore, linked by `doc_id`.
4. **Retrieve** – `MultiVectorRetriever` searches summaries and returns the matching original chunks.
5. **Answer** – Retrieved text and images are sent to a multimodal Groq model, which answers strictly from that context.

```
PDF → unstructured → text / tables / images
                          ↓ (LLM summaries)
                 Chroma (summary embeddings)  ⇄  InMemoryStore (originals)
                          ↓
Question → MultiVectorRetriever → prompt builder → Groq LLM → Answer (+ sources)
```

## Features

- Extracts text, tables, and images from PDFs
- Image-aware answers via a vision-capable model
- Two modes: answer **with sources** (text + page numbers + images) or **without sources**
- Fully local embeddings (no embedding API needed)

## Requirements

- Python 3.12 is recommended for the PDF and ML dependencies.
- A [Groq API key](https://console.groq.com/keys)
- System dependencies for `unstructured` `hi_res` mode:
  - [Poppler](https://poppler.freedesktop.org/) (PDF rendering)
  - [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
  - libmagic (file-type detection)

## Installation

```bash
git clone https://github.com/Yashkaushik44/multimodal-pdf-rag.git
cd multimodal-pdf-rag
```

Install system dependencies:

```bash
# Ubuntu/Debian
sudo apt install poppler-utils tesseract-ocr libmagic1

# Fedora
sudo dnf install poppler-utils tesseract file-libs

# macOS
brew install poppler tesseract libmagic
```

On Windows, install Poppler and Tesseract manually and add them to your `PATH`. For the quickest path, use WSL with the Ubuntu/Debian commands above.

Create a Python 3.12 virtual environment and install the dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux without a GPU, you can install the smaller CPU builds of PyTorch first: `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`, then run the requirements install. The first run may download the document-layout and embedding models.

## Configuration

Copy the example environment file and add your key:

```bash
cp .env.example .env              # PowerShell: Copy-Item .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never commit `.env`. It is already listed in `.gitignore`.

## Usage

1. The repository includes a sample PDF at `content/test.pdf`. Use it for a first run, then replace it with your own PDF locally if you like. Only process PDFs you are allowed to send to Groq: document chunks and selected images are sent to its API.
2. Run:

```bash
python main.py
```

3. Try `What is this document about?`, choose option `1`, and check the answer against the printed page numbers.

| Option | Action |
|--------|--------|
| `0` | Exit |
| `1` | Answer with sources (retrieved text, page numbers, images) |
| `2` | Answer only; images open only if your question contains words like "image", "figure", "diagram" |

Retrieved images open in your OS default image viewer.

## Project structure

```
.
├── main.py            # Full pipeline: ingest, index, query loop
├── content/
│   └── test.pdf       # Included sample PDF
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Configuration notes

| Setting | Location | Purpose |
|---------|----------|---------|
| `max_characters`, `new_after_n_chars`, `combine_text_under_n_chars` | `partition_pdf(...)` | Chunk size control |
| `max_concurrency` | `.batch(...)` | Limits parallel Groq requests (avoids rate limits) |
| Model names | `ChatGroq(model=...)` | Swap in any Groq model; the image/answer model must support vision |
| `image_prompt` text | image summary prompt | Update the context description to match your document |

## Limitations

- The vector store and docstore are in-memory: everything is rebuilt on every run.
- `hi_res` partitioning is slow on large PDFs.
- Summarizing every chunk costs API calls; large documents may hit Groq rate limits.

## Tech stack

[LangChain](https://www.langchain.com/) · [Unstructured](https://unstructured.io/) · [Groq](https://groq.com/) · [ChromaDB](https://www.trychroma.com/) · [Hugging Face Sentence Transformers](https://www.sbert.net/) · Pillow

## License

MIT License

Copyright (c) 2026 Yash Kaushik

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
