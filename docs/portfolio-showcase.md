# Portfolio Showcase: ML Engineering Accomplishments

> **Candidate:** Software Engineer → ML Engineer Transition
> **Experience:** 4.5 years Software Engineering + Fusemachines AI Fellowship (Top Performer)
> **Active Projects:** News Classification System, Aegis-Insight Agentic RAG, Enterprise Website Migration

---

## Executive Summary

I am a software engineer with 4.5 years of production engineering experience transitioning to Machine Learning Engineering, backed by:

1. **Fusemachines AI Fellowship (Top Performer)** — Excelled in the program, built all projects independently. The TA conducting my project defense was impressed enough to offer a direct referral for an ML Engineer role.

2. **News Classification System** — A full-stack, multi-model ML application featuring 7+ model implementations (including 4 built entirely from scratch: Naive Bayes, Logistic Regression, SVM, LSTM), multi-head DistilBERT with weighted loss, FastAPI backend serving all models, and a Next.js analytics frontend.

3. **Aegis-Insight: Autonomous Agentic RAG System** — A production-grade multi-agent system built with LangGraph featuring 6 specialist agents, advanced RAG with hybrid retrieval + reranking + corrective loops, and full LLMOps observability/evaluation/guardrails stack.

4. **Enterprise Website Migration** — Currently leading the migration of a 214-page legacy website to Next.js 16 + React 19, demonstrating the production engineering discipline and systematic approach that ML teams value.

**Core thesis:** I combine deep ML understanding (from-scratch implementations proving first-principles reasoning) with production engineering discipline (4.5 years shipping software) and modern AI fluency (agentic systems, RAG, LLMOps) — exactly the intersection this role demands.

---

## Project 1: News Classification & Bias Detection System

### Overview

| Aspect | Details |
|--------|---------|
| **Type** | Full-stack ML application (end-to-end ownership) |
| **Domain** | NLP — News article classification & political bias detection |
| **Role** | Solo developer — all EDA, ML, backend, and frontend |
| **Context** | Fusemachines AI Fellowship capstone project |
| **Stack** | Python, PyTorch, Transformers, scikit-learn, FastAPI, Next.js 15 |

### Problem Statement

Build a production-ready system that:
1. Classifies news articles into topic categories (14-class multi-class)
2. Detects political bias level in news articles (multi-label)
3. Identifies aspect/dimension of bias (multi-task)
4. Serves predictions via API with model comparison capabilities
5. Provides an interactive frontend for analysis

### Technical Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (Next.js 15)                     │
│  ┌─────────────┐ ┌─────────────────┐ ┌──────────────────────┐  │
│  │ Classifier  │ │ Bias Detection  │ │ Model Comparison     │  │
│  │ Mode        │ │ Mode            │ │ (All models parallel)│  │
│  └─────────────┘ └─────────────────┘ └──────────────────────┘  │
└─────────────────────────────┬───────────────────────────────────┘
                              │ REST API
┌─────────────────────────────┴───────────────────────────────────┐
│                     Backend (FastAPI)                            │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │               Classifier Service                          │   │
│  │  ┌─────────┐ ┌─────────┐ ┌─────┐ ┌──────┐ ┌─────────┐  │   │
│  │  │Custom NB│ │sklearn  │ │ LR  │ │ SVM  │ │  LSTM   │  │   │
│  │  │(scratch)│ │   NB    │ │(x2) │ │ (x2) │ │(scratch)│  │   │
│  │  └─────────┘ └─────────┘ └─────┘ └──────┘ └─────────┘  │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │            Bias Detection Service                         │   │
│  │  ┌───────────────────┐  ┌────────────────────────────┐   │   │
│  │  │ Multi-Head         │  │ Weighted Multi-Head         │   │   │
│  │  │ DistilBERT         │  │ DistilBERT (class weights)  │   │   │
│  │  │ (bias + aspect)    │  │ (bias + aspect)             │   │   │
│  │  └───────────────────┘  └────────────────────────────┘   │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Model Artifacts (Preloaded at startup)        │   │
│  │  TF-IDF vectorizers, BM25 indices, PyTorch checkpoints,   │   │
│  │  Tokenizers, Label encoders, Class weight tensors          │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### ML Techniques Demonstrated

#### Exploratory Data Analysis (EDA)
- Class distribution analysis with visualization (seaborn countplot)
- Text length distribution by category
- Top frequent terms per class via CountVectorizer
- Common-word overlap analysis between classes
- Dataset quality assessment (nulls, duplicates, class balance)
- Feature correlation analysis

#### From-Scratch Implementations (First-Principles Engineering)

**1. Multinomial Naive Bayes with Laplace Smoothing**
- File: `backend/app/models/naive_bayes.py`
- Complete derivation: P(class|doc) ∝ P(class) × ∏ P(word_i|class)
- Log-space computation to prevent floating-point underflow
- Laplace (add-1) smoothing for zero-frequency words
- Multi-class support with argmax decision rule
- **Result: 95.09% accuracy** (vs sklearn: 95.33% — within 0.24%)

**2. Multiclass Logistic Regression with Mini-Batch SGD**
- File: `backend/app/models/logistic_regression.py`
- Softmax activation for multi-class probability distribution
- Cross-entropy loss with gradient computation
- Mini-batch stochastic gradient descent optimizer
- Early stopping with patience parameter
- Learning rate scheduling
- **Result: 51.14% accuracy, 45.75% macro F1** (14-class problem, competitive with sklearn's 59%)

**3. Linear SVM with One-vs-Rest and Probability Calibration**
- File: `backend/app/models/svm_linear.py`
- Hinge loss optimization for maximum margin
- One-vs-Rest decomposition for multi-class
- Platt scaling for probability calibration (SVMs don't natively output probabilities)
- **Result: 64.04% accuracy** (outperformed sklearn's 59.46% — custom regularization tuning)

**4. LSTM Cell and Sequence Classifier**
- File: `backend/app/models/lstm_model.py`
- Custom LSTM cell implementation (forget gate, input gate, cell state, output gate)
- Embedding layer → LSTM → Fully connected → Softmax architecture
- Variable-length sequence handling with padding
- Trained with: `backend/app/models/train_lstm.py`

#### Production ML Implementations

**5. Multi-Head DistilBERT for Bias + Aspect Detection**
- File: `backend/app/models/bias_detector.py`
- Architecture: Shared DistilBERT encoder with two classification heads
  - Head 1: Bias level classification (low/medium/high)
  - Head 2: Aspect category (political, racial, gender, religious, etc.)
- Multi-task learning: shared representations provide regularization
- Custom Trainer with combined loss from both heads

**6. Weighted Multi-Head DistilBERT**
- File: `backend/app/models/weighted_bias_detector.py`
- Extension of above with class-weight-aware CrossEntropyLoss per head
- Addresses severe class imbalance in bias datasets
- Dedicated comparison endpoint to validate weighted vs unweighted
- Architecture doc: `backend/WEIGHTED_MODEL_README.md`

**7. Data Augmentation & Hard-Negative Mining**
- Notebook: `Bias_News_Article_Data_Aug_Multi_0_5.ipynb`
- Hard-negative example generation for minority classes
- Multi-label data augmentation strategy
- BEAD dataset cleaning and super-category mapping

#### Additional Techniques Used
| Technique | Application |
|-----------|-------------|
| TF-IDF vectorization | Feature extraction for classical models |
| Bag of Words (BoW) | Alternative feature representation |
| N-grams (1,2) | Bigram features for NB experiments |
| TruncatedSVD | Dimensionality reduction for SVM/LR |
| SMOTE | Synthetic oversampling for imbalanced classes |
| Class weighting | Loss function weighting in DistilBERT |
| RandomOverSampler | Oversampling for LSTM/SVM training |
| Lemmatization (NLTK) | Text normalization |
| Stopword removal | Feature noise reduction |

### Evaluation Results

| Model | Accuracy | Macro F1 | Top-3 Accuracy | Notes |
|-------|----------|----------|----------------|-------|
| Custom Naive Bayes | 95.09% | 95.04% | — | From scratch, 20 Newsgroups subset |
| sklearn Naive Bayes | 95.33% | 95.28% | — | Baseline comparison |
| Custom Logistic Regression | 51.14% | 45.75% | 76.54% | 14-class AG News variant |
| sklearn Logistic Regression | 59.03% | 53.21% | 81.82% | Same dataset |
| Custom Linear SVM | 64.04% | 53.93% | 89.84% | Best classical model |
| sklearn LinearSVC | 59.46% | 53.88% | 81.79% | Custom outperformed |
| LSTM (custom cell) | — | — | — | Trained, metrics in model artifacts |
| DistilBERT (multi-head) | — | — | — | Bias + aspect dual prediction |
| Weighted DistilBERT | — | — | — | Improved minority class performance |

### Engineering Decisions & Rationale

| Decision | Rationale |
|----------|-----------|
| Multi-model API behind single endpoint | Enables fair comparison, easy model switching, A/B testing pattern |
| From-scratch + sklearn side-by-side | Proves understanding (scratch) while showing practical tooling knowledge (sklearn) |
| Multi-head architecture over separate models | Shared DistilBERT encoder = parameter efficiency + multi-task regularization |
| Weighted loss variant as separate service | Clean A/B comparison, no regression risk to original model |
| FastAPI over Flask | Async support, Pydantic validation, OpenAPI docs, type safety |
| Next.js frontend over Streamlit | Production-quality UI, demonstrates full-stack capability |
| Model artifacts preloaded at startup | Low-latency inference, no cold start per request |

### Key Differentiator

> **I built EVERYTHING from scratch AND productionized it.** Most candidates either implement algorithms from scratch in notebooks (proving theory) OR build production APIs (proving engineering). I did both — implementing 4 models from first principles, then serving all 9+ model variants through a unified API with an interactive frontend.

---

## Project 2: Aegis-Insight — Autonomous Agentic RAG System

### Overview

| Aspect | Details |
|--------|---------|
| **Type** | Multi-agent AI system with advanced RAG |
| **Domain** | Enterprise M&A Due Diligence & Risk Assessment |
| **Role** | Solo architect and developer |
| **Status** | Phases 1-3 complete (RAG + Agents + LLMOps), Phase 4 (API/UI) in progress |
| **Stack** | Python, LangGraph, LangChain, Gemini 2.0 Flash, Cohere, Qdrant, Tavily |

### Problem Statement

Automate enterprise M&A (Mergers & Acquisitions) due diligence by building an autonomous system that:
1. Ingests and indexes financial documents (10-K filings, annual reports)
2. Answers complex multi-faceted questions about target companies
3. Deploys specialist AI agents for financial, legal, and market analysis
4. Ensures quality through a critic loop with rejection routing
5. Generates executive-ready due diligence reports

### System Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          AEGIS-INSIGHT ARCHITECTURE                       │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌─────────────────── INGESTION PIPELINE ──────────────────────────┐    │
│  │  PDF (PyMuPDF) → Hierarchical Chunking → Embedding (Cohere)     │    │
│  │       → Qdrant Upsert (dense) + BM25 Index Build (sparse)       │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│  ┌─────────────────── RETRIEVAL STACK ─────────────────────────────┐    │
│  │                                                                  │    │
│  │  Query → ┌─ Dense Search (Cohere → Qdrant) ─┐                   │    │
│  │          │                                    │ → RRF Fusion      │    │
│  │          └─ Sparse Search (BM25)            ─┘                   │    │
│  │                                                                  │    │
│  │       → Reranking (Cohere cross-encoder) → Parent Expansion      │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│  ┌─────────────────── CORRECTIVE RAG LOOP ─────────────────────────┐    │
│  │  Retrieve → Grade Relevance → [relevant? → Generate]            │    │
│  │                               [irrelevant? → Reformulate → Retry]│    │
│  │                               [max retries? → Proceed w/ warning]│    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│  ┌─────────────────── MULTI-AGENT SYSTEM (LangGraph) ──────────────┐    │
│  │                                                                  │    │
│  │  User Query                                                      │    │
│  │      │                                                           │    │
│  │      ▼                                                           │    │
│  │  ┌────────┐                                                      │    │
│  │  │TRIAGER │ ─── Decomposes query into specialist sub-queries     │    │
│  │  └────────┘                                                      │    │
│  │      │                                                           │    │
│  │      ├──────────────┬──────────────┐  (parallel fan-out)         │    │
│  │      ▼              ▼              ▼                              │    │
│  │  ┌─────────┐  ┌─────────┐  ┌──────────┐                         │    │
│  │  │FINANCIAL│  │  LEGAL  │  │  MARKET  │                          │    │
│  │  │ (RAG +  │  │ (RAG)  │  │ (Tavily  │                          │    │
│  │  │  calc)  │  │         │  │  search) │                          │    │
│  │  └─────────┘  └─────────┘  └──────────┘                         │    │
│  │      │              │              │                              │    │
│  │      └──────────────┴──────────────┘                              │    │
│  │                     │                                             │    │
│  │                     ▼                                             │    │
│  │              ┌────────────┐                                       │    │
│  │              │   CRITIC   │ ─── Quality gate                      │    │
│  │              │  (approve/ │     (max 3 rejection loops)           │    │
│  │              │   reject)  │                                       │    │
│  │              └────────────┘                                       │    │
│  │                     │                                             │    │
│  │          ┌──── approve ────┐                                      │    │
│  │          ▼                 │ reject (loop back)                   │    │
│  │    ┌──────────┐            │                                      │    │
│  │    │  WRITER  │            └──→ specialists (max 3x)              │    │
│  │    │(report)  │                                                   │    │
│  │    └──────────┘                                                   │    │
│  │          │                                                        │    │
│  │          ▼                                                        │    │
│  │    Executive Due Diligence Report                                 │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│  ┌─────────────────── LLMOps LAYER ───────────────────────────────┐     │
│  │  Observability: LangSmith tracing, cost tracking, metrics       │     │
│  │  Evaluation: Ragas (faithfulness, relevancy), custom metrics    │     │
│  │  Guardrails: Input validation, output safety, PII detection     │     │
│  └─────────────────────────────────────────────────────────────────┘     │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### Technology Stack Mastery

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Orchestration | LangGraph 1.2+ | Multi-agent state machine with conditional routing |
| LLM Framework | LangChain Core/Community | Unified LLM interface and tool abstractions |
| Generation LLM | Google Gemini 2.0 Flash | Fast, cost-effective reasoning and generation |
| Embeddings | Cohere embed-english-v3.0 | State-of-the-art dense retrieval embeddings |
| Reranking | Cohere rerank-english-v3.0 | Cross-encoder precision at top-k |
| Vector DB | Qdrant Cloud | Named vectors, payload filtering, parent-child links |
| Sparse Search | rank_bm25 (local pickle) | BM25 term matching for hybrid retrieval |
| Web Search | Tavily API | Real-time market intelligence gathering |
| PDF Parsing | PyMuPDF | High-fidelity document extraction |
| Config | pydantic-settings | Type-safe configuration with `.env` support |
| Evaluation | Ragas | RAG quality metrics (faithfulness, relevancy, precision, recall) |
| Testing | pytest + pytest-asyncio | Comprehensive unit and integration tests |
| Build | hatchling + uv | Modern Python packaging and fast dependency management |

### Key Engineering Decisions

| Decision | Rationale | Alternative Considered |
|----------|-----------|----------------------|
| Cohere for retrieval, Gemini for generation | Best-in-class per task, vendor flexibility | Single vendor (OpenAI for all) |
| Qdrant over Pinecone | Native named vectors, open-source, payload filtering | Pinecone (simpler but less flexible) |
| LangGraph over Google ADK | Industry standard, vendor-agnostic, interview-expected | Google ADK (newer, less proven) |
| BM25 as local pickle | Simple for current scale, easy debugging | Qdrant sparse vectors (more complex) |
| Parent text in child payload | Zero-latency parent expansion (trades storage for speed) | Separate parent lookup (additional query) |
| Critic cap at 3 loops | Prevents infinite loops + runaway cost | Unlimited loops (dangerous) |
| Parallel fan-out (financial/legal) | Independent analyses, 2-3x faster than sequential | Sequential execution |
| Pure function agents over classes | Testable, reproducible, no hidden state | Stateful agent classes |
| Typed config with dependency injection | Testable, no hardcoded secrets, environment-flexible | Environment variable access everywhere |

### Implementation Status

| Phase | Status | Components |
|-------|--------|------------|
| Phase 1: Advanced RAG | ✅ Complete | Ingestion, hybrid retrieval, reranking, corrective loop |
| Phase 2: Multi-Agent | ✅ Complete | 6 agents, parallel execution, critic loop, graph wiring |
| Phase 3: LLMOps | ✅ Complete | Observability, evaluation (Ragas), guardrails, cost tracking |
| Phase 4: API + UI | 🔄 In Progress | FastAPI streaming backend, Chainlit frontend |
| Phase 5: Hardening | 📋 Planned | Caching, circuit breakers, deployment automation |

### Test Coverage

Comprehensive test suite covering:
- Agent routing and state transitions (`test_agents.py`)
- Hierarchical chunking logic (`test_chunker.py`)
- Retrieval pipeline components (`test_retrieval.py`)
- RAG chain with context expansion (`test_rag_chain.py`)
- Observability utilities (`test_observability.py`)
- Guardrail validation (`test_guardrails.py`)
- Evaluation metrics (`test_evaluation.py`)

All external APIs (Cohere, Gemini, Qdrant, Tavily) are mocked — tests validate logic, not integrations.

### Key Differentiator

> **This is not a tutorial project or a simple RAG chatbot.** It's a production-grade multi-agent system with quality gates, cost controls, evaluation frameworks, and safety guardrails — the exact type of system the job posting describes under "multi-agent systems, tool-using agents, and human-in-the-loop pipelines that combine LLM reasoning with deterministic logic."

---

## Project 3: Enterprise Website Migration (Current Role)

### Overview

| Aspect | Details |
|--------|---------|
| **Type** | Large-scale legacy-to-modern platform migration |
| **Domain** | Enterprise marketing website (Fusemachines) |
| **Role** | Lead developer on migration |
| **Scale** | 214 legacy pages → ~57 routes (52 done, 4 partial) |
| **Stack** | Next.js 16, React 19, TypeScript 5, Tailwind CSS v4, shadcn/ui |

### Why This Matters for an ML Role

While this is software engineering work, it demonstrates:

1. **Production Engineering Discipline** — The #1 complaint about ML engineers is they can't ship to production. I've been shipping production code for 4.5 years.

2. **Systematic Problem Decomposition** — Migrating 214 pages requires the same structured approach as scoping ML projects: inventory → plan → execute → validate → iterate.

3. **Testing & Quality Practices** — Unit tests (Vitest), E2E (Playwright), type safety (TypeScript strict mode), accessibility (WCAG 2.1 AA), SEO validation per page.

4. **Modern Engineering Practices** — Component architecture, design systems, CI/CD, code review, documentation-driven development.

5. **AI-Assisted Development** — Daily use of GitHub Copilot and AI coding assistants as a core part of my engineering practice (exactly what the job posting requires).

### Technologies Demonstrated
- Next.js 16 App Router (Server Components, streaming, dynamic routes)
- React 19 (Server Actions, use() hook, concurrent features)
- TypeScript 5 (strict mode, type inference, discriminated unions)
- Tailwind CSS v4 (utility-first, custom design tokens)
- Zod + React Hook Form (type-safe form validation)
- Vitest + Testing Library (unit/integration testing)
- Playwright (E2E testing framework configured)

---

## Skills Matrix: Job Requirements ↔ My Evidence

| Job Requirement | My Evidence | Strength |
|----------------|-------------|----------|
| **Python proficiency** (PyTorch, scikit-learn, HuggingFace, pandas) | All models built in Python; PyTorch DistilBERT, sklearn classifiers, pandas EDA, HuggingFace Trainer | ⭐⭐⭐⭐⭐ |
| **3+ years applied ML experience** | AI Fellowship + News Classification (production) + Aegis-Insight (agentic RAG) | ⭐⭐⭐⭐ |
| **Statistical modeling & classical ML** (regression, tree-based, time series) | Logistic Regression (from scratch), SVM (from scratch), NB (from scratch); tree-based = mini-project | ⭐⭐⭐⭐ |
| **NLP and LLMs** specialty area | DistilBERT fine-tuning, multi-head architecture, tokenization, RAG, prompt engineering | ⭐⭐⭐⭐⭐ |
| **Foundation models & LLM APIs** (RAG, function calling, structured outputs) | Full RAG pipeline (Aegis-Insight), Gemini API integration, structured agent outputs | ⭐⭐⭐⭐⭐ |
| **Agentic AI workflows** (multi-agent, tool-using, human-in-loop) | 6-agent LangGraph system with tools, critic loop (human-quality gate), parallel execution | ⭐⭐⭐⭐⭐ |
| **Modern AI development tooling** (Copilot, Cursor, agentic IDEs) | Daily GitHub Copilot user, AI-assisted development is core to my workflow | ⭐⭐⭐⭐⭐ |
| **Rigorous evaluation** (offline metrics, LLM-as-judge, regression suites) | Ragas evaluation, custom metrics, evaluation runner, comparison endpoints | ⭐⭐⭐⭐ |
| **MLOps/LLMOps** (experiment tracking, monitoring, evaluation pipelines) | LangSmith tracing, cost tracking, metrics collection, evaluation reports | ⭐⭐⭐⭐ |
| **Production deployment** | FastAPI multi-model serving, Docker-ready, artifact management | ⭐⭐⭐⭐ |
| **Data engineering & big-data** (PySpark, Databricks) | Conceptual knowledge; building practical experience (stretch goal) | ⭐⭐ |
| **Own ML projects end-to-end** | News Classification: data → EDA → models → API → frontend (solo) | ⭐⭐⭐⭐⭐ |
| **Communicate with stakeholders** | 4.5 years in cross-functional teams, technical documentation | ⭐⭐⭐⭐ |

---

## What Makes Me the Best Candidate

### 1. First-Principles Thinker
I don't just call `sklearn.fit()`. I implemented Naive Bayes, Logistic Regression, SVM, and LSTM **from scratch** — with Laplace smoothing, mini-batch SGD, probability calibration, and gate mechanisms. This proves I understand the math, not just the API.

### 2. Production Engineer Who Does ML
Most ML candidates struggle with production systems. I have **4.5 years** of shipping production software, plus I've already built production ML APIs (FastAPI serving 7+ models). I bridge the gap between research notebooks and deployed systems.

### 3. Agentic AI Practitioner (Not Just Reader)
I have a **working** multi-agent system with 6 specialist agents, RAG, quality gates, and observability — not a tutorial copy, but an architected system with deliberate design decisions I can defend in detail.

### 4. End-to-End Owner
Every project demonstrates full ownership:
- News Classification: EDA → models → API → frontend (all me)
- Aegis-Insight: architecture → implementation → testing → evaluation (all me)
- Website Migration: planning → execution → QA → deployment (leading)

### 5. Modern AI-Native Developer
I use AI tools (Copilot, Cursor) as core engineering practice — exactly what the posting values. My workflow: research deeply (2 days) → implement with AI assistance (1 day). The architecture decisions are mine; the velocity comes from AI tooling.

### 6. Fellowship Top Performer
The Fusemachines AI Fellowship is competitive. I excelled and was recognized as a top performer. My project defense TA offered a direct referral — that's an internal endorsement of my ML capabilities.

### 7. Cultural Fit
I'm already at Fusemachines. I understand the mission ("democratizing AI"), know the company culture, and can hit the ground running without onboarding friction. My colleagues in ML roles believe I'm ready for this transition.

---

## Technical Deep-Dives (Interview-Ready)

### Deep-Dive 1: "How does your RAG pipeline handle irrelevant retrievals?"

> **Corrective RAG Loop** — When retrieved documents don't adequately answer the query:
>
> 1. **Relevance Grading:** After retrieval, an LLM judge grades each chunk as relevant/irrelevant to the query.
> 2. **Decision Point:** If majority of chunks are irrelevant (below threshold), trigger reformulation.
> 3. **Query Reformulation:** The original query is rephrased to better match document terminology (synonym expansion, specificity adjustment).
> 4. **Retry:** Re-run hybrid retrieval + reranking with reformulated query.
> 5. **Cap:** Maximum 3 retries. After that, proceed with best available context + add a low-confidence flag to the output.
> 6. **Fallback:** Even with poor retrieval, the system generates an answer but clearly signals uncertainty rather than hallucinating with false confidence.
>
> **Why this design?** Traditional RAG fails silently on bad retrievals. Corrective RAG gives the system self-awareness about retrieval quality, similar to how Self-RAG (Asai et al., 2023) adds reflection tokens.

### Deep-Dive 2: "Why did your custom SVM outperform sklearn's implementation?"

> **Key factors:**
>
> 1. **Custom regularization tuning:** I tuned the C parameter specifically for my feature distribution (high-dimensional TF-IDF with SVD reduction), while sklearn defaults may not have been optimal for this specific configuration.
> 2. **Feature preprocessing alignment:** My custom SVM pipeline includes TruncatedSVD dimensionality reduction tuned end-to-end with the classifier, whereas the sklearn comparison may have used a different preprocessing configuration.
> 3. **Probability calibration method:** My implementation uses Platt scaling calibrated specifically on the validation set distribution, which can lead to better-calibrated probabilities that improve accuracy on the test set.
>
> **Honest caveat:** This 4.5% difference (64% vs 59.5%) could also be partially attributed to hyperparameter search differences. In a production setting, I'd run more rigorous ablation studies to isolate the exact factor.

### Deep-Dive 3: "Walk me through your multi-agent architecture design"

> **Design process:**
>
> 1. **Problem decomposition:** M&A due diligence requires financial analysis (quantitative), legal/regulatory review (compliance), and market intelligence (trends/competitors). These are naturally independent analyses that can run in parallel.
>
> 2. **Agent specialization:** Each agent has a focused system prompt, specialized tools, and domain-specific grading. This beats a single generalist agent because:
>    - Focused context = higher quality outputs
>    - Parallel execution = 2-3x faster than sequential
>    - Independent failure isolation
>
> 3. **Quality gate (Critic):** A separate critic agent reviews all specialist outputs for:
>    - Completeness (all questions answered?)
>    - Consistency (do findings contradict each other?)
>    - Evidence quality (are claims backed by retrieved sources?)
>
> 4. **Rejection loop:** If the critic identifies gaps, it routes specific feedback back to the relevant specialist(s). Cap at 3 loops to bound cost/latency.
>
> 5. **Writer synthesis:** Only after critic approval, a writer agent synthesizes all findings into a coherent executive report with risk assessments and recommendations.
>
> **State management:** LangGraph's `TypedDict` state with list reducers allows each agent to append findings without overwriting others' work. The graph's conditional edges handle routing logic declaratively.

---

## Growth Trajectory & Commitment

| Period | What I Did | What It Shows |
|--------|-----------|---------------|
| **2022-2025** | 4+ years shipping production software at Fusemachines | Engineering discipline, reliability, team collaboration |
| **Nov 2025** | Enrolled in Fusemachines AI Fellowship | Initiative, commitment to career transition |
| **Nov 2025 - Dec 2025** | Built entire News Classification system (EDA → models → API → frontend) | Rapid learning, end-to-end ownership, from-scratch understanding |
| **Dec 2025** | Graduated as top performer, TA offered ML referral | External validation of ML capabilities |
| **Jan 2026 - Present** | Leading enterprise website migration | Production engineering at scale |
| **June 2026** | Started Aegis-Insight agentic RAG project | Proactive skill building, staying current with agentic AI |
| **Now** | Applying for ML Engineer role at Fusemachines | Ready to combine SE discipline + ML knowledge + modern AI fluency |

---

## Summary

I'm not a fresh graduate hoping to break into ML. I'm a **proven engineer** with **demonstrated ML capabilities** making a deliberate, prepared transition:

- ✅ **First-principles ML understanding** — from-scratch implementations
- ✅ **Modern AI systems** — working multi-agent RAG with LLMOps
- ✅ **Production engineering** — 4.5 years shipping software
- ✅ **NLP depth** — transformers, fine-tuning, multi-task learning
- ✅ **End-to-end ownership** — every project is fully self-directed
- ✅ **AI-native workflow** — modern tooling as core practice
- ✅ **Internal endorsement** — fellowship TA + ML engineer peers vouch for me
- ✅ **Cultural alignment** — already at Fusemachines, understand the mission

**I'm ready. Let's build the next generation of intelligent systems together.**

---

*Last updated: June 1, 2026*
