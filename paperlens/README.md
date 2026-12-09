# PaperLens: AI Research Paper Reviewer Agent

A multi-agent language model system that reads academic manuscripts (PDF uploads, arXiv identifiers, or raw text) and produces rigorous, conference-grade peer reviews conforming to venue rubrics (NeurIPS, ICLR, ACL, or Friendly Mentor).

Engineered for university LLM courses, research labs, and academic reviewers seeking structured evaluation, prior-art novelty verification, and reproducibility auditing.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Specialized Agents](#specialized-agents)
- [Design Direction & Interface](#design-direction--interface)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Quickstart: Run in 5 Steps](#quickstart-run-in-5-steps)
- [CLI Reference](#cli-reference)
- [Docker Deployment](#docker-deployment)
- [Testing](#testing)
- [Design Decisions](#design-decisions)
- [Limitations](#limitations)
- [Ethical Considerations](#ethical-considerations)
- [Future Work](#future-work)

---

## Overview

Peer review is the cornerstone of scientific publication, yet human reviewers frequently face cognitive overload, missed citations, subtle empirical overclaims, and reproducibility blind spots.

PaperLens addresses these challenges by orchestrating a pipeline of specialized, persona-driven agents. Rather than asking a single LLM prompt to perform an all-in-one critique—which typically produces shallow, affirmative reviews—PaperLens decomposes evaluation into dedicated analytical stages:

1. **Deterministic & Semantic Parsing**: Extracts title, authors, abstract, and standard academic sections with heuristic regex fallbacks.
2. **Context Budgeting with RAG**: Employs sentence embeddings and FAISS vector indexing to feed relevant excerpts to agents when papers exceed token limits.
3. **Concurrent Core Review**: Dispatches Summarizer, Methodology, Novelty, and Reproducibility agents in parallel via thread pooling.
4. **Adversarial Critique**: Deploys a Devil's Advocate Critic tasked exclusively with uncovering unstated assumptions, missing baselines, and cherry-picked metrics.
5. **Area Chair Meta-Review**: Calibrates individual agent findings into standardized scores (overall 1-10, confidence 1-5, dimensions 1-4), an official recommendation, and a comprehensive narrative review.
6. **Multi-Format Export**: Generates validated reviews as Markdown, JSON, and typeset ReportLab PDF documents.

---

## System Architecture

```mermaid
flowchart TD
    A[Paper Input<br/>PDF / arXiv / Text] --> B[ParserAgent<br/>PyMuPDF and Heuristic Regex]
    B --> C{Token Budget<br/>> 12,000 Tokens?}
    C -- Yes --> D[Vector Retrieval Engine<br/>FAISS + all-MiniLM-L6-v2]
    C -- No --> E[Direct In-Memory Context]

    D --> F[Concurrent Review Phase<br/>ThreadPoolExecutor]
    E --> F

    subgraph ParallelAgents [Parallel Evaluation Agents]
        F --> G[SummarizerAgent<br/>Core claims, problem statement, contributions]
        F --> H[MethodologyAgent<br/>Soundness, baselines, ablations, evidence quotes]
        F --> I[NoveltyAgent<br/>arXiv & Semantic Scholar bibliographic delta]
        F --> J[ReproducibilityAgent<br/>Code link, hyperparameter tables, seeds, hardware]
    end

    G & H & I & J --> K[CriticAgent<br/>Devil's Advocate Adversarial Interrogation]
    K --> L[MetaReviewerAgent<br/>Score Calibration & Synthesis]

    L --> M[Export Layer]
    M --> N[Streamlit UI<br/>Document-style reader]
    M --> O[Markdown .md / JSON .json]
    M --> P[ReportLab PDF Document]

    subgraph CacheLayer [Deterministic Cache]
        B -. SHA-256 Hash .-> Q[(Local .cache/)]
        L -. Store FullReview .-> Q
    end
```

---

## Specialized Agents

Every agent inherits from a unified base class with exponential backoff (3 attempts), automatic JSON repair, and strict Pydantic v2 validation contracts.

| Agent | Module | Core Responsibility | Output Contract |
| :--- | :--- | :--- | :--- |
| **ParserAgent** | `agents/parser_agent.py` | Extracts title, authors, abstract, and segments sections (Introduction, Related Work, Method, Experiments, Results, Conclusion, References). Falls back to regex segmentation if layout is non-standard. | `ParsedPaper` |
| **SummarizerAgent** | `agents/summarizer.py` | Produces an executive 150-word synthesis, formal problem statement, key algorithmic idea, and prioritized list of claimed contributions. | `SummarizerOutput` |
| **MethodologyAgent** | `agents/methodology.py` | Audits theoretical derivations, stated assumptions, baseline competitiveness, and ablation rigor. Every strength and weakness must cite verbatim evidence and section references. | `MethodologyOutput` |
| **NoveltyAgent** | `agents/novelty.py` | Extracts 3-5 core claims, queries arXiv API and Semantic Scholar Graph API for prior art, assesses intellectual delta, and assigns a 1-10 novelty score. | `NoveltyOutput` |
| **ReproducibilityAgent** | `agents/reproducibility.py` | Verifies public code links, hyperparameter tables, dataset splits, random seed reporting, and compute budget against the ML Reproducibility Checklist. | `ReproducibilityOutput` |
| **CriticAgent** | `agents/critic.py` | Acts as devil's advocate. Interrogates preliminary findings to uncover overclaimed generalizability, omitted baselines, unaddressed edge cases, and societal/ethical harms. | `CriticOutput` |
| **MetaReviewerAgent** | `agents/meta_reviewer.py` | Synthesizes all agent dossiers into calibrated conference scores (Overall 1-10, Confidence 1-5, Soundness 1-4, Novelty 1-4, Clarity 1-4, Significance 1-4), an official recommendation, and a 300-500 word narrative review. | `MetaReviewOutput` |

---

## Design Direction & Interface

PaperLens rejects the generic "AI-generated" dashboard aesthetic (bright red buttons, emojis, gradient cards, floating metric boxes, and aggressive drop-shadows). Instead, the interface adopts a calm, document-first visual hierarchy inspired by Notion, Linear, and typeset academic publishing.

### Typography
- **Review Prose & Headings**: `Source Serif 4` (serif, line-height 1.68, constrained reading width ~720px).
- **UI Labels & Controls**: `Inter` (sans-serif, medium weights, sentence case).
- **Scores & Logs**: `JetBrains Mono` (tabular numerals, hairline score indicators).

### Color Tokens
- **Light Palette**: Page `#FAFAF8`, surface `#FFFFFF`, text `#1A1A1A`, muted text `#6B6B6B`, hairline borders `#E6E6E1`.
- **Dark Palette**: Page `#121212`, surface `#1C1C1C`, text `#EDEDED`, muted text `#9A9A9A`, hairline borders `#2E2E2E`.
- **Single Accent**: Deep ink blue `#1F3A5F` in light mode, soft slate `#8FB0DA` in dark mode.
- **Status Accents**: Text-only color treatments (Accept: `#2F6B4F`/`#68B684`, Borderline: `#8A6D1F`/`#D4B35D`, Reject: `#8C3B3B`/`#E07070`). No filled alert banners.

### Capturing Clean Screenshots
To capture publication-ready screenshots:
1. Launch the web application: `streamlit run app.py`.
2. Select **Demo** and click **Review paper**.
3. Collapse the sidebar using the chevron control in the top-left corner.
4. Use your browser's full-page screenshot command (`Ctrl+Shift+P` -> "Capture full size screenshot" in Chromium-based browsers).

---

## Project Structure

```text
paperlens/
├── app.py                      # Streamlit application entry point
├── cli.py                      # Command-line interface
├── config.py                   # Centralized configuration & environment loader
├── requirements.txt            # Project dependencies
├── .env.example                # Template for environment variables
├── Dockerfile                  # Container definition
├── README.md                   # Project documentation
├── .streamlit/
│   └── config.toml             # Streamlit theme & chrome configuration
├── ui/
│   ├── __init__.py             # UI module definition
│   ├── theme.py                # Design tokens & CSS injector
│   ├── styles.css              # Typography, layout & dark/light theme CSS
│   ├── components.py           # Header, sidebar, scores row, logs, export bar
│   └── views.py                # Input segmented control & document review view
├── agents/
│   ├── base.py                 # Abstract Agent class with retries & repair
│   ├── parser_agent.py         # Heuristic & semantic document parser
│   ├── summarizer.py           # Executive summary & claims extractor
│   ├── methodology.py          # Technical soundness & ablations evaluator
│   ├── novelty.py              # Prior-art bibliographic auditor
│   ├── reproducibility.py      # ML reproducibility checklist auditor
│   ├── critic.py               # Devil's advocate adversarial reviewer
│   └── meta_reviewer.py        # AC synthesis, score calibration & decision
├── core/
│   ├── orchestrator.py         # Multi-agent concurrent pipeline manager
│   ├── schemas.py              # Pydantic v2 validated data contracts
│   ├── pdf_utils.py            # PyMuPDF / pypdf text extraction & scan detection
│   ├── arxiv_utils.py          # arXiv downloader & Semantic Scholar search
│   ├── retrieval.py            # Semantic chunking & FAISS dense/lexical RAG
│   ├── cache.py                # Hash-keyed review persistence (.cache/)
│   └── export.py               # Markdown, JSON, and ReportLab PDF exporters
├── llm/
│   ├── client.py               # Provider-agnostic LLM client with retries
│   └── mock.py                 # Canned schema-compliant offline mock data
├── prompts/                    # Editable agent prompt templates
│   ├── parser.txt
│   ├── summarizer.txt
│   ├── methodology.txt
│   ├── novelty.txt
│   ├── reproducibility.txt
│   ├── critic.txt
│   └── meta_reviewer.txt
├── samples/
│   ├── sample_paper.txt        # Full sample research manuscript (Stanford CS)
│   ├── sample_paper.pdf        # Typeset sample PDF
│   └── generate_sample_pdf.py  # Script to compile sample text into PDF
└── tests/
    ├── __init__.py
    ├── test_schemas.py         # Pydantic v2 validation and boundary tests
    ├── test_pdf_utils.py       # PDF parsing, hashing, and scan detection tests
    └── test_orchestrator_mock.py # End-to-end mock pipeline integration tests
```

---

## Installation & Setup

### Requirements
- Python 3.10+
- Gemini API key from Google AI Studio (optional: PaperLens operates fully offline in Mock Mode)

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-username/paperlens.git
cd paperlens
```

### Step 2: Create and Activate a Virtual Environment
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Edit `.env` to configure your API keys and parameters:
```env
# Gemini API key from Google AI Studio (leave empty to default to Mock Mode)
GEMINI_API_KEY=your_gemini_api_key_here

# LLM Model Configuration
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash

# Set to true to run completely offline with mock data
MOCK_MODE=false

# Context & RAG Configuration
MAX_CONTEXT_TOKENS=12000
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
TOP_K_CHUNKS=5

# Default Review Settings
DEFAULT_REVIEW_STYLE=NeurIPS
DEFAULT_STRICTNESS=balanced
```

---

## Quickstart: Run in 5 Steps

```bash
# 1. Navigate to the project root
cd paperlens

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment (or leave unset for offline mock mode)
cp .env.example .env

# 4. Verify the test suite
pytest tests/ -v

# 5. Launch the Streamlit application
streamlit run app.py
```

Open `http://localhost:8501` in your browser. Select **Demo** and click **Review paper** to generate an immediate review.

---

## CLI Reference

The CLI provides terminal-based peer review generation with direct export to Markdown, JSON, or PDF:

```bash
# Review a local PDF paper with NeurIPS rubric
python cli.py --pdf samples/sample_paper.pdf --style NeurIPS --out review.md

# Review an arXiv paper by ID with strict evaluation and export to PDF
python cli.py --arxiv 2307.08691 --style ICLR --strictness harsh --out review.pdf

# Run fully offline in mock mode and export to structured JSON
python cli.py --mock --pdf samples/sample_paper.pdf --out review.json

# Review a raw text or markdown draft
python cli.py --text draft.txt --style ACL --out review.md
```

### CLI Arguments

| Flag | Type | Description |
| :--- | :--- | :--- |
| `--pdf` | `FILE` | Path to a local PDF manuscript. |
| `--arxiv` | `STR` | arXiv ID or URL (e.g. `2307.08691` or `https://arxiv.org/abs/2307.08691`). |
| `--text` | `FILE` | Path to raw text manuscript file. |
| `--style` | `STR` | Rubric: `NeurIPS`, `ICLR`, `ACL`, or `Friendly mentor` (default: `NeurIPS`). |
| `--strictness` | `STR` | Strictness: `lenient`, `balanced`, or `harsh` (default: `balanced`). |
| `--out` | `FILE` | Output file destination (default: `review.md`). |
| `--format` | `STR` | Format: `md`, `json`, or `pdf` (inferred from `--out` if omitted). |
| `--mock` | `FLAG` | Force offline execution using canned schema-compliant outputs. |
| `--no-cache` | `FLAG` | Bypass hash-based review cache. |
| `--verbose` | `FLAG` | Enable detailed debug logs. |

---

## Docker Deployment

Build and run PaperLens inside an isolated container:

```bash
# Build Docker image
docker build -t paperlens .

# Run container with API key passed as environment variable
docker run -p 8501:8501 -e GEMINI_API_KEY="your-gemini-api-key" paperlens

# Run container in offline mock mode
docker run -p 8501:8501 -e MOCK_MODE="true" paperlens
```

Access the interface at `http://localhost:8501`.

---

## Testing

PaperLens includes a pytest suite covering Pydantic v2 schemas, score boundary validations, PDF text extraction, corrupted stream handling, scanned image detection, and end-to-end pipeline execution in mock mode.

All tests run completely offline without requiring network access or external API credentials:

```bash
# Run full test suite
pytest tests/ -v

# Run specific test modules
pytest tests/test_schemas.py -v
pytest tests/test_pdf_utils.py -v
pytest tests/test_orchestrator_mock.py -v
```

---

## Design Decisions

### 1. Why Multi-Agent Decomposition?
Single-prompt LLM evaluation suffers from prompt dilution, confirmation bias, and superficial praise. By partitioning review responsibilities into distinct agents with opposing objectives (e.g., a supportive Summarizer vs. a skeptical Devil's Advocate Critic), PaperLens produces nuanced, balanced assessments that reflect authentic conference deliberation.

### 2. Why Strict Pydantic v2 Schema Contracts?
Unstructured text outputs vary widely between runs, making quantitative comparison difficult. Enforcing rigid Pydantic v2 schemas guarantees that all scores fall within exact integer bounds (e.g., 1-10 overall, 1-4 dimensional), recommendations match conference taxonomies, and strengths/weaknesses include verbatim quotes and section pointers.

### 3. Why Context Budgeting with FAISS RAG?
Academic papers frequently exceed 30 pages with appendices, surpassing standard context budgets or incurring high latency. When a manuscript exceeds the token budget (default: 12,000 tokens), PaperLens indexes semantic chunks into a FAISS vector store, retrieving only the most relevant paragraphs for each specialized agent.

### 4. Why Deterministic Heuristics + LLM Hybrid Parsing?
Pure LLM parsers often drop formulas, misidentify references, or fail on non-standard column layouts. PaperLens combines regex-based canonical section splitting with PyMuPDF to extract text verbatim, falling back to LLM extraction only when document structure is ambiguous.

---

## Limitations

- **Symbolic Proof Verification**: While the MethodologyAgent checks derivation consistency and theorem framing, language models cannot formally prove complex symbolic theorems.
- **Figure & Visual Plot Extraction**: Current analysis focuses on text, tables, and algorithmic blocks; rasterized vector diagrams and training loss curves are not parsed by vision models.
- **Concurrent Submissions**: Bibliographic novelty searches query publicly indexed arXiv and Semantic Scholar APIs. Manuscripts under double-blind review cannot be searched.

---

## Ethical Considerations

Academic peer review is fundamentally a human consensus process based on scientific integrity, mentorship, and community judgment.

PaperLens is explicitly engineered as an **editorial and reviewer assistant tool**. It is intended to help human reviewers discover related literature, audit reproducibility checklists, spot missing baselines, and draft preliminary feedback. Final conference acceptance decisions must always remain in the hands of qualified human area chairs and reviewers.

---

## Future Work

- [ ] **Multimodal Diagram Analysis**: Incorporate vision models to inspect architectural diagrams, ablation curves, and qualitative sample figures.
- [ ] **LaTeX AST Ingestion**: Direct parsing of `.tex` source archives from arXiv e-prints to preserve mathematical equations and citation trees.
- [ ] **Automated Code Execution Sandbox**: Spin up isolated micro-containers to clone detected repositories, install dependencies, and run verification scripts.
- [ ] **Multi-Model Ensemble Review**: Aggregate opinions from multiple LLM providers (Gemini, GPT-4o, local Ollama models) into a consensus meta-review.

---

## License

MIT License. See `LICENSE` for details.
