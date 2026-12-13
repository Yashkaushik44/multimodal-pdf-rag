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

- Python 3.10 to 3.13 (uses `match` statements; Python 3.14 and newer are not supported by some dependencies)
- A [Groq API key](https://console.groq.com/keys)
- System dependencies for `unstructured` `hi_res` mode:
  - [Poppler](https://poppler.freedesktop.org/) (PDF rendering)
  - [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Install system dependencies:

```bash
# Ubuntu/Debian
sudo apt install poppler-utils tesseract-ocr

# macOS
brew install poppler tesseract
```

On Windows, install Poppler and Tesseract manually and add them to your `PATH`.

## Configuration

Copy the example environment file and add your key:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never commit `.env`. It is already listed in `.gitignore`.

## Usage

1. Place your PDF at `content/test.pdf` (or change `file_path` in `main.py`).
2. Run:

```bash
python main.py
```

3. Enter a question, then choose an option:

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
│   └── test.pdf       # Your input PDF (not tracked by git)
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
