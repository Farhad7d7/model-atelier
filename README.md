# Model Atelier

Model Atelier is a local AI model training workbench with a web interface for managing Hugging Face models, preparing datasets, fine-tuning with PEFT/LoRA, building document-based RAG knowledge bases, and testing results through chat.

The project was built as a practical end-to-end prototype for learning and demonstrating modern LLM application workflows: model download, dataset preparation, adapter training, vector search, retrieval-grounded generation, and portable local deployment.

## Highlights

- Local web UI for model management, training, RAG, and chat testing.
- Hugging Face model registry with small test models and Persian-friendly options.
- PEFT/LoRA fine-tuning pipeline for causal language models.
- Dataset creation from plain text, Q&A pairs, and uploaded documents.
- Document ingestion for `.txt`, `.md`, `.csv`, `.json`, `.pdf`, and `.docx` files.
- Local RAG pipeline with document chunking, TF-IDF vectorization, and FAISS similarity search.
- Chat interface that clearly shows whether the answer uses the base model, a LoRA adapter, and/or a knowledge base.
- Background job tracking for downloads, indexing, and training.
- Windows batch scripts for install, start, reset, and portable packaging.
- Offline-friendly portable package generation with local Python wheels.

## Tech Stack

### Backend

- Python
- FastAPI
- Uvicorn
- Pydantic

### Machine Learning

- PyTorch
- Transformers
- Hugging Face Hub
- Datasets
- PEFT
- LoRA adapters
- Safetensors

### Retrieval-Augmented Generation

- FAISS
- Local TF-IDF vectorization
- Document chunking
- Similarity search
- Grounded chat prompting

### Document Processing

- pypdf
- docx2txt
- JSONL dataset generation

### Frontend

- HTML
- CSS
- JavaScript
- Responsive local web interface

### Packaging and Local Deployment

- Windows batch scripts
- Python virtual environments
- Offline wheelhouse packaging
- Portable zip generation

## What This Project Demonstrates

Model Atelier demonstrates how to connect several important parts of a modern local LLM workflow:

1. Model discovery and download from Hugging Face.
2. Local dataset creation from user-provided files and text.
3. PEFT/LoRA adapter training without modifying the full base model.
4. Adapter-based inference for testing fine-tuned behavior.
5. RAG-based question answering over private documents.
6. FAISS-backed similarity search for local retrieval.
7. A browser-based interface for managing the full workflow.
8. A portable installation flow for running the app on another Windows machine.

The goal is not only to fine-tune a model, but to make the complete workflow visible and easier to understand.

## Screens and Workflow

The app is organized around four main panels:

- **Models**: choose and download prepared Hugging Face models.
- **Training Source**: create datasets from text, Q&A pairs, or uploaded documents.
- **Fine Tune**: train PEFT/LoRA adapters and monitor job progress.
- **Chat Test**: compare base model, adapter, and document-grounded responses.

Typical workflow:

1. Select a model from the prepared registry.
2. Download the model locally.
3. Create a dataset from text, Q&A pairs, or documents.
4. Train a LoRA adapter using PEFT.
5. Select the trained adapter in chat.
6. Optionally build a knowledge base from documents.
7. Ask questions and compare base, adapter, and RAG-grounded answers.

## PEFT/LoRA Fine-Tuning

The project uses PEFT with LoRA adapters to fine-tune models efficiently. Instead of updating the entire base model, the training process creates a lightweight adapter stored under:

```text
models/adapters/<adapter-name>/
```

This makes experiments faster, smaller, and easier to compare. The chat UI shows when a LoRA adapter is loaded, which helps verify whether the answer is coming from the base model or the fine-tuned adapter.

For best results, instruction-style or Q&A datasets are recommended. Raw documents can be used, but they often teach text continuation more than question-answering behavior.

## RAG Knowledge Bases

For domain-specific assistants, such as a resume assistant or a document assistant, the project includes a local RAG pipeline.

RAG flow:

1. Upload documents into a named knowledge base.
2. Extract text from supported file formats.
3. Split text into chunks.
4. Convert chunks into local TF-IDF vectors.
5. Store vectors in a FAISS index.
6. Retrieve the most relevant chunks for each question.
7. Ask the model to answer only from retrieved context.

Knowledge base storage:

```text
data/knowledge_bases/<name>/chunks.jsonl
data/knowledge_bases/<name>/index.faiss
data/knowledge_bases/<name>/vectorizer.json
data/knowledge_bases/<name>/atelier_meta.json
```

This design keeps the default RAG pipeline local, transparent, and offline-friendly.

## PEFT vs RAG

The project intentionally supports both PEFT and RAG because they solve different problems.

- **PEFT/LoRA** changes model behavior through trainable adapter weights.
- **RAG** retrieves factual information from documents at chat time.
- **PEFT** is useful for tone, format, style, and repeated domain behavior.
- **RAG** is better for accurate document-grounded answers.

For example, a resume assistant should usually use RAG as the source of truth and PEFT for response style or assistant behavior.

## Prepared Model Examples

The model registry includes small models suitable for local testing:

- `HuggingFaceTB/SmolLM2-135M-Instruct`
- `HuggingFaceTB/SmolLM2-360M-Instruct`
- `Qwen/Qwen2.5-0.5B-Instruct`
- `HooshvareLab/gpt2-fa`
- `bolbolzaban/gpt2-persian`
- `Qwen/Qwen2.5-1.5B-Instruct`
- `microsoft/Phi-3.5-mini-instruct`
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

Small models are useful for testing the workflow quickly. Larger models usually produce better answers but require more memory and training time.

## Installation

Requirements:

- Windows
- Python `3.10`, `3.11`, `3.12`, or `3.13`
- Internet connection for the first install and model downloads

Install dependencies:

```bat
install.bat
```

Start the app:

```bat
start.bat
```

Open:

```text
http://127.0.0.1:7860
```

`start.bat` runs `reset_app.bat` first, so old server instances on port `7860` are stopped before starting a fresh one.

## Portable Package

To create a portable Windows package:

```bat
package.bat
```

This creates:

```text
dist/llm-atelier-portable.zip
```

The portable package includes the application source and Python wheels for offline installation. It does not include downloaded models, trained adapters, uploaded documents, datasets, or private knowledge bases.

## Repository Privacy

Runtime data is ignored by Git:

```text
data/uploads/
data/datasets/
data/knowledge_bases/
models/base/
models/adapters/
models/embeddings/
dist/
.venv/
```

Only `.gitkeep` placeholder files are committed for runtime folders. This helps keep private documents, model weights, adapters, indexes, and generated packages out of the public repository.

## Project Structure

```text
atelier/          FastAPI backend, model registry, training, inference, RAG
web/              Browser UI
scripts/          Environment checks and Python discovery helpers
data/             Ignored runtime data folders
models/           Ignored downloaded models and adapters
install.bat       One-time dependency setup
start.bat         Reset and start the local app
reset_app.bat     Stop existing local server instances
package.bat       Build a portable offline-wheel zip
```

## Use Cases

- Learning PEFT/LoRA fine-tuning.
- Building a resume assistant from private documents.
- Testing Persian and multilingual local models.
- Comparing base model, adapter, and RAG behavior.
- Prototyping local document assistants.
- Demonstrating an end-to-end LLM engineering workflow.

## Troubleshooting

If a tokenizer error mentions `sentencepiece` or `tiktoken`, run:

```bat
install.bat
```

If a model download is incomplete, delete the related folder under `models/base` and download it again from the UI.

If adapter answers look the same as the base model, the adapter may not have trained for enough optimizer steps. Use Q&A or instruction-style examples and train for more steps.

If the port is already in use:

```bat
reset_app.bat
start.bat
```

## Status

This is an experimental local AI engineering project intended for learning, prototyping, and portfolio demonstration. It is not intended for production medical, legal, financial, or safety-critical decision making without additional evaluation, security, monitoring, and expert review.

## License

No license has been selected yet. Add a license before publishing if you want others to use, modify, or redistribute the project.
