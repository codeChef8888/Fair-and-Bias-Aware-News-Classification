# ML Engineer Interview Preparation Roadmap

> **Target Role:** Mid-Level Data Scientist / ML Engineer — Fusemachines
> **Current Status:** 4.5 years Software Engineering + AI Fellowship (Top Performer) + Active ML/Agentic AI Projects
> **Timeline:** 6 weeks (flexible — adjust based on interview scheduling)

---

## Table of Contents

1. [Week 1: Python & Data Foundations Revival](#week-1-python--data-foundations-revival)
2. [Week 2: Classical ML Deep Dive](#week-2-classical-ml-deep-dive)
3. [Week 3: Deep Learning & NLP](#week-3-deep-learning--nlp)
4. [Week 4: LLMs, RAG & Agentic AI](#week-4-llms-rag--agentic-ai)
5. [Week 5: Production ML & System Design](#week-5-production-ml--system-design)
6. [Week 6: Interview Preparation & Mock](#week-6-interview-preparation--mock)
7. [Daily Practice Routine](#daily-practice-routine)
8. [Resources](#resources)
9. [Gap Analysis & Priority Matrix](#gap-analysis--priority-matrix)

---

## Week 1: Python & Data Foundations Revival

> **Goal:** Regain fluency in Python data manipulation. You did all this during the fellowship — this is muscle memory recovery, not learning from scratch.

### Day 1-2: Python Core

- [ ] List comprehensions, dict comprehensions, generator expressions
- [ ] Decorators (write `@timer`, `@retry`, `@cache` from memory)
- [ ] Context managers (`__enter__`/`__exit__`, `contextlib`)
- [ ] Type hints (`X | Y` unions, `TypedDict`, `Protocol`, generics)
- [ ] OOP patterns (dataclasses, `__slots__`, inheritance vs composition)
- [ ] Itertools & functools (`chain`, `groupby`, `partial`, `reduce`)
- [ ] Exception handling patterns (custom exceptions, chaining)

**Practice:** Solve 5 LeetCode Easy/Medium in Python focusing on clean, Pythonic solutions.

### Day 3-4: NumPy

- [ ] Array creation (`zeros`, `ones`, `arange`, `linspace`, `random`)
- [ ] Indexing (fancy indexing, boolean masks, slicing)
- [ ] Broadcasting rules (shape alignment, dimension expansion)
- [ ] Vectorized operations (avoid loops — `np.where`, `np.select`, `np.vectorize`)
- [ ] Linear algebra (`dot`, `matmul`, `inv`, `det`, `eig`, `svd`)
- [ ] Statistical functions (`mean`, `std`, `var`, `percentile`, `corrcoef`)
- [ ] Reshape, transpose, concatenate, stack operations

**Practice:** Implement matrix multiplication from scratch, then verify with `np.matmul`. Implement softmax, sigmoid, and cross-entropy loss using only NumPy.

### Day 5-6: Pandas

- [ ] DataFrame creation, indexing (`loc`, `iloc`, `at`, `iat`)
- [ ] Data cleaning (`fillna`, `dropna`, `replace`, `astype`, `map`)
- [ ] GroupBy operations (aggregation, transform, filter, `apply`)
- [ ] Merge/Join (inner, outer, left, right, on multiple keys)
- [ ] Pivot tables and cross-tabulations
- [ ] Window functions (`rolling`, `expanding`, `ewm`)
- [ ] Method chaining with `pipe()`, `assign()`, `query()`
- [ ] String operations (`str.contains`, `str.extract`, `str.split`)
- [ ] DateTime operations (`to_datetime`, `dt` accessor, resampling)

**Practice:** Take the AG News dataset from your project (`backend/datasets/`) and redo the entire EDA pipeline from memory:
1. Load → inspect shape, dtypes, nulls
2. Class distribution bar chart
3. Text length distribution by class
4. Top 20 words per class (after stopword removal)
5. Word overlap analysis between classes
6. Feature correlation heatmap (word counts, text length, unique words)

### Day 7: Matplotlib & Seaborn

- [ ] Figure/axes API (`fig, ax = plt.subplots()`)
- [ ] Plot types: bar, hist, scatter, box, violin, heatmap, pair plot
- [ ] Customization: titles, labels, legends, colors, annotations
- [ ] Seaborn: `countplot`, `distplot`/`histplot`, `catplot`, `heatmap`
- [ ] Multi-panel figures with `gridspec`
- [ ] Saving publication-quality figures

**Practice:** Recreate all visualization plots from your `Fair & Bias Aware News Classification.ipynb` notebook without looking at the original code.

---

## Week 2: Classical ML Deep Dive

> **Goal:** Solid theoretical foundation + practical implementation. You already built NB, LR, and SVM from scratch — now understand them deeply enough to explain to an interviewer and add tree-based methods.

### Day 1: Statistics & Probability Foundations

- [ ] Probability rules (joint, marginal, conditional, chain rule)
- [ ] Bayes' Theorem — derive and explain with 3 different examples
- [ ] Common distributions (Bernoulli, Binomial, Gaussian, Poisson, Exponential)
- [ ] Central Limit Theorem and Law of Large Numbers
- [ ] Maximum Likelihood Estimation (MLE) — derive for Gaussian, Bernoulli
- [ ] Maximum A Posteriori (MAP) — connection to regularization
- [ ] Hypothesis testing (p-value, Type I/II errors, power)
- [ ] Confidence intervals vs. credible intervals

### Day 2: Supervised Learning Theory

- [ ] Bias-Variance tradeoff — explain with diagrams, relate to model complexity
- [ ] Overfitting vs underfitting — detection and remediation strategies
- [ ] Regularization (L1/Lasso, L2/Ridge, Elastic Net) — geometric interpretation
- [ ] Cross-validation (k-fold, stratified, leave-one-out, time-series split)
- [ ] Learning curves — how to diagnose bias vs variance from them
- [ ] Train/validation/test split philosophy
- [ ] No Free Lunch theorem — what it means practically

### Day 3: Revise Your From-Scratch Implementations

**Naive Bayes** (your file: `backend/app/models/naive_bayes.py`)
- [ ] Re-derive the math: P(class|features) ∝ P(class) × ∏ P(feature_i|class)
- [ ] Log-space computation to avoid underflow
- [ ] Laplace smoothing — why and the formula
- [ ] Multinomial vs Gaussian vs Bernoulli variants
- [ ] Your accuracy: 95.09% (scratch) vs 95.33% (sklearn) on 20 Newsgroups — explain the gap

**Logistic Regression** (your file: `backend/app/models/logistic_regression.py`)
- [ ] Sigmoid function derivation and properties
- [ ] Cross-entropy loss derivation from MLE
- [ ] Gradient descent update rule — derive the gradient
- [ ] Mini-batch SGD vs full-batch vs stochastic — tradeoffs
- [ ] Early stopping strategy (your implementation uses patience)
- [ ] Multi-class: One-vs-Rest vs Softmax (multinomial)
- [ ] Your result: 51.14% accuracy — explain why (hard multi-class, 14 categories)

**SVM** (your file: `backend/app/models/svm_linear.py`)
- [ ] Maximum margin intuition — geometric interpretation
- [ ] Primal vs dual formulation (conceptual)
- [ ] Soft margin: slack variables and C parameter
- [ ] Kernel trick (RBF, polynomial) — when and why
- [ ] One-vs-Rest for multi-class
- [ ] Probability calibration (Platt scaling, isotonic) — why SVMs need it
- [ ] Your result: 64.04% (custom) vs 59.46% (sklearn) — explain why custom outperformed

### Day 4-5: Tree-Based Methods (NEW — Mini-Project)

> **Critical gap:** The job posting explicitly requires "tree-based methods (Random Forest, XGBoost, LightGBM)." Fill this gap by adding them to your News Classification pipeline.

**Theory:**
- [ ] Decision tree fundamentals (Gini impurity, entropy, information gain)
- [ ] CART algorithm (recursive binary splitting, pruning)
- [ ] Random Forest (bagging, feature subsampling, out-of-bag error)
- [ ] Gradient Boosting (additive modeling, learning rate, shrinkage)
- [ ] XGBoost specifics (regularized objective, column sampling, histogram binning)
- [ ] LightGBM specifics (leaf-wise growth, GOSS, EFB)
- [ ] Hyperparameter tuning (n_estimators, max_depth, learning_rate, subsample)

**Mini-Project: Add to News Classification Pipeline**
```python
# Add to backend/app/models/train_tree_models.py
# 1. Load your existing TF-IDF features from the news dataset
# 2. Train Random Forest, XGBoost, LightGBM
# 3. Hyperparameter search with Optuna or GridSearchCV
# 4. Compare against your existing models (NB, LR, SVM, LSTM, DistilBERT)
# 5. Save evaluation report to backend/reports/
# 6. Add tree model serving to the classify endpoint
```

**Deliverable:** Working tree-based classifiers added to your multi-model API, with benchmark report showing comparison across all 9+ model variants.

### Day 6: Evaluation Metrics Mastery

- [ ] Confusion matrix — interpret every quadrant
- [ ] Precision, Recall, F1-Score — when to prefer each
- [ ] Macro vs Micro vs Weighted averaging — your use cases
- [ ] ROC curve and AUC — interpretation, multi-class extension
- [ ] Precision-Recall curve — when it's better than ROC
- [ ] Log loss (cross-entropy) — probabilistic evaluation
- [ ] Top-k accuracy (you used this: Top-3 accuracy in reports)
- [ ] Cohen's Kappa, Matthews Correlation Coefficient
- [ ] Calibration plots and reliability diagrams

### Day 7: Feature Engineering & Class Imbalance

**Feature Engineering:**
- [ ] TF-IDF intuition and formula (term frequency × inverse document frequency)
- [ ] Bag of Words vs TF-IDF — when to use which
- [ ] N-grams (unigrams, bigrams, trigrams) — your experiments with `ngram_range=(1,2)`
- [ ] Dimensionality reduction (TruncatedSVD — you used this, PCA, t-SNE for viz)
- [ ] Feature selection (chi-squared, mutual information, L1 regularization)

**Class Imbalance Handling:**
- [ ] SMOTE (Synthetic Minority Over-sampling) — you experimented with this
- [ ] Random oversampling / undersampling — tradeoffs
- [ ] Class weights in loss function — your weighted DistilBERT approach
- [ ] Threshold tuning for imbalanced classification
- [ ] Stratified sampling for train/test splits

---

## Week 3: Deep Learning & NLP

> **Goal:** Deeply understand the neural networks you've built (LSTM, DistilBERT) and the Transformer architecture that powers modern AI.

### Day 1: Neural Network Fundamentals

- [ ] Perceptron → multi-layer network progression
- [ ] Forward pass computation (matrix multiplication + bias + activation)
- [ ] Activation functions (ReLU, sigmoid, tanh, GELU, Swish) — properties, derivatives, when to use
- [ ] Loss functions (MSE, cross-entropy, focal loss) — derivations
- [ ] Backpropagation — chain rule applied layer by layer, derive for a 2-layer network
- [ ] Gradient descent variants (SGD, Momentum, RMSProp, Adam) — update rules
- [ ] Weight initialization (Xavier/Glorot, He, random)
- [ ] Batch normalization and Layer normalization — why they help

### Day 2: LSTM Deep Dive

> **Your implementation:** `backend/app/models/lstm_model.py`

- [ ] Vanilla RNN limitations (vanishing/exploding gradients)
- [ ] LSTM cell anatomy: forget gate, input gate, cell state, output gate
- [ ] Gate equations (write from memory):
  ```
  f_t = σ(W_f · [h_{t-1}, x_t] + b_f)     # forget gate
  i_t = σ(W_i · [h_{t-1}, x_t] + b_i)     # input gate
  C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)  # candidate
  C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t         # cell state update
  o_t = σ(W_o · [h_{t-1}, x_t] + b_o)     # output gate
  h_t = o_t ⊙ tanh(C_t)                    # hidden state
  ```
- [ ] GRU vs LSTM — architectural differences, when to use each
- [ ] Bidirectional LSTM — why it captures both past and future context
- [ ] Your implementation specifics: embedding → LSTM → FC → softmax
- [ ] Training details: how you handled variable-length sequences (padding, packing)

**Practice:** Re-implement a minimal LSTM cell in NumPy (forward pass only), then verify against PyTorch `nn.LSTMCell`.

### Day 3-4: Transformer Architecture

- [ ] Attention mechanism intuition ("which parts of input to focus on")
- [ ] Scaled dot-product attention: Attention(Q,K,V) = softmax(QK^T / √d_k)V
- [ ] Multi-head attention — why multiple heads, how they're computed
- [ ] Positional encoding (sinusoidal, learned) — why transformers need position info
- [ ] Encoder architecture: self-attention → add & norm → FFN → add & norm
- [ ] Decoder architecture: masked self-attention → cross-attention → FFN
- [ ] BERT: encoder-only, MLM + NSP pre-training objectives
- [ ] DistilBERT: knowledge distillation, 40% smaller, 60% faster, 97% performance
- [ ] GPT family: decoder-only, autoregressive generation

**Key interview questions to prepare:**
1. "Explain self-attention from scratch"
2. "Why does attention scale by √d_k?"
3. "How does BERT differ from GPT architecturally?"
4. "What is knowledge distillation and how does DistilBERT use it?"

### Day 5-6: Hugging Face & Fine-Tuning

> **Your implementations:** `backend/app/models/bias_detector.py`, `weighted_bias_detector.py`

- [ ] Tokenization (WordPiece, BPE, SentencePiece) — how DistilBERT tokenizes
- [ ] Model loading (`AutoModel`, `AutoTokenizer`, `from_pretrained`)
- [ ] Fine-tuning patterns:
  - Feature extraction (freeze base, train head)
  - Full fine-tuning (unfreeze all layers)
  - Gradual unfreezing (progressive layer unfreezing)
- [ ] Trainer API (training arguments, callbacks, evaluation strategy)
- [ ] Your multi-head architecture decisions:
  - Two classification heads on shared DistilBERT encoder
  - Head 1: Bias level classification
  - Head 2: Aspect/category classification
  - Why multi-task? Shared representations + regularization effect
- [ ] Weighted loss for class imbalance — your approach:
  - Compute class weights from training distribution
  - Apply weights in CrossEntropyLoss per head
  - Compare weighted vs unweighted performance
- [ ] Data augmentation strategies (your hard-negative mining approach)

### Day 7: NLP Evaluation & Transfer Learning

- [ ] NLP-specific metrics: perplexity, BLEU, ROUGE, BERTScore
- [ ] Classification metrics in NLP context (your reports)
- [ ] Transfer learning lifecycle: pre-train → fine-tune → evaluate → deploy
- [ ] Domain adaptation strategies
- [ ] When to fine-tune vs prompt vs RAG — decision framework
- [ ] Zero-shot and few-shot classification patterns

---

## Week 4: LLMs, RAG & Agentic AI

> **Goal:** This is your strongest differentiator. You have a working multi-agent RAG system (Aegis-Insight). Master every component deeply enough to whiteboard the architecture and explain design decisions under pressure.

### Day 1: Foundation Model Concepts

- [ ] Pre-training objectives (CLM, MLM, span corruption)
- [ ] Scaling laws (Chinchilla, emergent abilities)
- [ ] Instruction tuning and RLHF (reward model, PPO, DPO)
- [ ] Prompt engineering taxonomy (zero-shot, few-shot, chain-of-thought, ReAct)
- [ ] Structured outputs (JSON mode, function calling, tool use)
- [ ] Context windows and attention complexity (O(n²) → solutions: sparse, linear, ring)
- [ ] Model selection tradeoffs (cost, latency, quality, context length)

### Day 2-3: RAG Architecture (Your Aegis-Insight System)

> **Your code:** `super-rag/src/aegis_insight/retrieval/` and `rag/`

**Ingestion Pipeline** (`ingestion/pipeline.py`, `ingestion/chunker.py`):
- [ ] PDF parsing with PyMuPDF — page-level extraction
- [ ] Hierarchical chunking strategy:
  - Parent chunks (larger context windows)
  - Child chunks (smaller, more precise)
  - Parent text denormalized into child payload for zero-latency expansion
- [ ] Embedding generation (Cohere embed-english-v3.0)
- [ ] Vector storage in Qdrant (named vectors, payload filtering)
- [ ] BM25 index building and persistence (rank_bm25 → pickle)

**Retrieval Stack:**
- [ ] Dense retrieval (`retrieval/dense.py`): Cohere embeddings → Qdrant similarity search
- [ ] Sparse retrieval (`retrieval/sparse.py`): BM25 term matching
- [ ] Hybrid fusion (`retrieval/hybrid.py`): Reciprocal Rank Fusion (RRF)
  - RRF formula: score(d) = Σ 1/(k + rank_i(d)) for each retrieval system
  - Why RRF over linear combination? Robust to score scale differences
- [ ] Reranking (`retrieval/reranker.py`): Cohere rerank-english-v3.0 cross-encoder
  - Why rerank after initial retrieval? Precision at top-k
  - Parent expansion after reranking — retrieve child, expand to parent context

**Corrective RAG Loop** (`rag/corrective.py`):
- [ ] Relevance grading: LLM judges if retrieved chunks answer the query
- [ ] Query reformulation: if chunks are irrelevant, rephrase and retry
- [ ] Retry cap: maximum 3 attempts to prevent infinite loops
- [ ] Fallback: if all retries fail, proceed with best available context + low confidence flag

**Key interview questions:**
1. "Walk me through your RAG pipeline end-to-end"
2. "Why hybrid retrieval over pure dense?"
3. "How do you handle irrelevant retrievals?"
4. "What's the tradeoff of parent-text denormalization?"
5. "How would you evaluate RAG quality in production?"

### Day 4-5: Multi-Agent Systems (Your 6-Agent Architecture)

> **Your code:** `super-rag/src/aegis_insight/agents/`

**LangGraph Fundamentals:**
- [ ] StateGraph concept: nodes (functions) + edges (routing) + state (TypedDict)
- [ ] State reducers: how `Annotated[list[dict], _merge_list]` merges agent outputs
- [ ] Conditional edges: routing based on state values
- [ ] Parallel execution: fan-out to multiple nodes simultaneously

**Your Agent Architecture** (`agents/graph.py`):
```
User Query → Triager → [Financial | Legal | Market] (parallel) → Critic → Writer → Report
                                                                    ↓ (reject)
                                                              ← loop back (max 3) ←
```

- [ ] **Triager** (`triager.py`): Decomposes user query into sub-queries for specialist agents
- [ ] **Financial** (`financial.py`): Analyzes financial data using RAG retrieval + calculator tools
- [ ] **Legal** (`legal.py`): Assesses regulatory/compliance risks using RAG
- [ ] **Market** (`market.py`): Gathers real-time market intelligence via Tavily web search
- [ ] **Critic** (`critic.py`): Quality gate — grades completeness, accuracy, coherence
  - Approve → proceed to Writer
  - Reject → loop back to specialists (max 3 loops)
  - Force approve after 3 rejections → prevent infinite loops
- [ ] **Writer** (`writer.py`): Synthesizes all findings into executive due diligence report

**Agent Tools:**
- [ ] RAG retriever tool (`tools/retriever.py`): wraps the full retrieval pipeline
- [ ] Financial calculator (`tools/calculator.py`): deterministic computations (ratios, growth rates)
- [ ] Web search (`tools/web_search.py`): Tavily API for real-time information

**Design Decisions to Explain:**
- Why parallel fan-out for financial/legal/market? (independent analyses, faster execution)
- Why a critic loop rather than single-pass? (quality assurance, catches gaps)
- Why cap at 3 loops? (prevents runaway cost, diminishing returns)
- Why pure functions over stateful agent classes? (testability, reproducibility)

### Day 6: LLMOps & Evaluation

> **Your code:** `super-rag/src/aegis_insight/observability/` and `evaluation/`

**Observability** (`observability/`):
- [ ] LangSmith tracing (`tracing.py`): traces every LLM call, retrieval, and agent step
- [ ] Cost tracking (`cost_tracker.py`): token counting per model, cost per query
- [ ] Metrics collection (`metrics.py`): latency, throughput, error rates

**Evaluation** (`evaluation/`):
- [ ] Ragas framework (`ragas_eval.py`): faithfulness, answer relevancy, context precision/recall
- [ ] Custom metrics (`custom_metrics.py`): domain-specific quality measures
- [ ] Evaluation runner (`runner.py`): batch evaluation over test sets
- [ ] Report generation (`report.py`): structured evaluation outputs

**Guardrails** (`guardrails/`):
- [ ] Input validation (`input_validator.py`): blocks malicious/off-topic queries
- [ ] Output validation (`output_validator.py`): ensures response quality and safety
- [ ] Safety checks (`safety.py`): PII detection, toxicity filtering

### Day 7: Advanced Agentic AI Patterns

- [ ] ReAct (Reasoning + Acting) pattern
- [ ] Plan-and-Execute agents
- [ ] Tool-use patterns (function calling, structured outputs)
- [ ] Memory patterns (short-term, long-term, episodic)
- [ ] Human-in-the-loop design patterns
- [ ] Multi-agent communication (message passing vs shared state)
- [ ] Agent evaluation challenges (non-determinism, multi-step reasoning)
- [ ] Comparison: LangGraph vs CrewAI vs AutoGen vs Google ADK

---

## Week 5: Production ML & System Design

> **Goal:** Demonstrate that you can ship ML systems, not just train models. Your FastAPI multi-model API and migration engineering work show this already — deepen the knowledge.

### Day 1-2: MLOps Lifecycle

- [ ] Experiment tracking (MLflow, Weights & Biases, LangSmith)
- [ ] Model versioning (DVC, MLflow Model Registry)
- [ ] Feature stores (Feast, Tecton) — concepts and when to use
- [ ] ML CI/CD pipelines (test data quality, model performance gates, staging)
- [ ] Model registry and promotion workflow (dev → staging → production)
- [ ] Reproducibility (random seeds, environment pinning, data versioning)

### Day 3: Model Serving & Deployment

> **Your experience:** `News classification /backend/` serves 7+ models behind FastAPI

- [ ] Serving patterns: real-time (API), batch, streaming
- [ ] Your pattern: single FastAPI app, model_type switch, preloaded artifacts
- [ ] Scaling strategies: horizontal (replicas), vertical (GPU), async workers
- [ ] Batching for throughput (dynamic batching, padding strategies)
- [ ] Caching strategies (embedding cache, result cache, LRU)
- [ ] Containerization (Docker, multi-stage builds)
- [ ] Model formats (ONNX, TorchScript, SavedModel) for optimized inference
- [ ] GPU serving (TensorRT, vLLM for LLMs)

### Day 4: Monitoring & Maintenance

- [ ] Data drift detection (KS test, PSI, feature distribution monitoring)
- [ ] Model drift / performance degradation detection
- [ ] Alerting strategies and SLOs for ML systems
- [ ] Retraining triggers (scheduled, performance-based, drift-based)
- [ ] Shadow deployment and canary releases for models
- [ ] A/B testing for ML (your compare-models endpoint is a form of this)
- [ ] Online evaluation (real-time metrics, user feedback loops)

### Day 5: System Design for ML Interviews

**Practice designing these systems (whiteboard format):**
- [ ] "Design a recommendation system for an e-commerce platform"
- [ ] "Design a real-time fraud detection system"
- [ ] "Design an agentic RAG system for enterprise document analysis" (YOUR system)
- [ ] "Design a news article classifier that handles 10M articles/day"

**System design framework:**
1. Clarify requirements (functional, non-functional, scale)
2. High-level architecture (data flow, components)
3. Data pipeline (ingestion, feature engineering, storage)
4. Model selection and training strategy
5. Serving infrastructure (latency, throughput requirements)
6. Monitoring and feedback loops
7. Scaling considerations

### Day 6: Data Engineering Basics (Stretch Goal)

> The job mentions PySpark/Databricks — learn enough to discuss intelligently

- [ ] PySpark DataFrame API (select, filter, groupBy, join, window functions)
- [ ] Spark architecture (driver, executors, partitions)
- [ ] When to use Spark vs Pandas (data size thresholds)
- [ ] Databricks concepts (notebooks, clusters, Delta Lake, Unity Catalog)
- [ ] ETL vs ELT patterns
- [ ] Data lake vs data warehouse vs lakehouse

### Day 7: Time Series & Anomaly Detection (Stretch Goal)

> The job mentions these — have talking points even without a project

- [ ] Time series decomposition (trend, seasonality, residual)
- [ ] ARIMA family (AR, MA, ARIMA, SARIMA) — concepts
- [ ] Prophet (Facebook) — when to use, strengths/weaknesses
- [ ] Deep learning for time series (LSTM, Temporal Fusion Transformer)
- [ ] Anomaly detection approaches:
  - Statistical (Z-score, IQR, Grubbs' test)
  - ML-based (Isolation Forest, One-Class SVM, Autoencoders)
  - Time series specific (STL decomposition residuals)

---

## Week 6: Interview Preparation & Mock

> **Goal:** Translate knowledge into interview performance. Rehearse until explanations are crisp and confident.

### Day 1-2: Behavioral Preparation (STAR Format)

Prepare stories for these themes using your actual experience:

**"Tell me about a complex ML project you owned end-to-end"**
- **S:** AI Fellowship capstone — news bias classification
- **T:** Build production-grade multi-model system from scratch
- **A:** EDA → feature engineering → 7 models (from-scratch + sklearn + transformers) → FastAPI API → Next.js frontend
- **R:** Achieved 95%+ on classification, multi-head bias detection, TA was impressed enough to offer referral

**"Tell me about a time you solved an ambiguous problem"**
- **S:** Aegis-Insight project — how to build enterprise M&A due diligence automation
- **T:** No clear architecture template existed for multi-agent RAG systems
- **A:** Researched for 2 days, designed 6-agent architecture with quality gates, chose vendor-specialized stack
- **R:** Implemented phases 1-3 (RAG + agents + evaluation + guardrails) in working state

**"How do you handle challenges with data quality or model performance?"**
- **S:** News classification on imbalanced multi-class dataset (14 categories)
- **T:** Initial models showed poor performance on minority classes
- **A:** Tried SMOTE, class weighting, hard-negative augmentation, and weighted loss in DistilBERT
- **R:** Weighted multi-head model significantly outperformed unweighted on minority classes

**"How do you work with modern AI tools?"**
- **S:** Daily use of GitHub Copilot and AI coding assistants
- **T:** Accelerate development while maintaining code quality
- **A:** Use AI for research (2 days) + implementation (1 day) workflow; all architecture decisions are mine
- **R:** Built entire Aegis-Insight system and fm-website-2026 migration with AI-assisted development

### Day 3-4: Technical Deep-Dive Rehearsal

Practice explaining these without notes (set a 5-minute timer for each):

- [ ] "Explain your RAG pipeline architecture and why you chose each component"
- [ ] "Walk me through how your multi-agent system handles a query"
- [ ] "How does your Naive Bayes implementation differ from sklearn's?"
- [ ] "Explain your multi-head DistilBERT architecture and the weighted loss decision"
- [ ] "How do you evaluate a RAG system? What metrics matter?"
- [ ] "What's Reciprocal Rank Fusion and why did you choose it over other fusion methods?"
- [ ] "How would you add XGBoost to your classification pipeline and compare it fairly?"
- [ ] "Explain the tradeoffs between your corrective RAG loop and a single-pass approach"

### Day 5: System Design Mock

Practice the full 45-minute system design interview format:

**Problem:** "Design an intelligent document analysis system for a financial services firm that can answer questions about company filings, detect risks, and generate summary reports."

Your approach (you literally built this):
1. Requirements: multi-document QA, risk detection, report generation, 100+ page PDFs
2. Ingestion: PDF parsing → hierarchical chunking → dense + sparse indexing
3. Retrieval: hybrid search → reranking → parent context expansion
4. Generation: corrective RAG loop with relevance grading
5. Agents: specialized analysis (financial, legal, market) with quality gate
6. Serving: FastAPI with streaming, LangSmith observability
7. Evaluation: Ragas metrics, A/B testing, human evaluation

### Day 6: Live Coding Practice

Practice implementing these from scratch in a timed setting (30 min each):

- [ ] Naive Bayes classifier (multinomial, with Laplace smoothing)
- [ ] Logistic Regression with gradient descent
- [ ] Simple 2-layer neural network (NumPy only)
- [ ] Attention mechanism (scaled dot-product)
- [ ] TF-IDF computation from scratch
- [ ] K-means clustering
- [ ] Binary search tree (data structures warm-up)

### Day 7: Final Review & Confidence Building

- [ ] Review all notes from weeks 1-5
- [ ] Re-read your portfolio showcase document
- [ ] Prepare 3-5 questions to ask the interviewer:
  - "What does the current agentic AI stack look like at Fusemachines?"
  - "How does the team evaluate non-deterministic AI systems in production?"
  - "What's the typical lifecycle of an ML project from scoping to production?"
  - "How do you balance using foundation models vs training custom models?"
  - "What opportunities exist for technical leadership growth?"

---

## Daily Practice Routine

| Time | Activity | Duration |
|------|----------|----------|
| Morning | Python/Pandas coding kata (HackerRank, LeetCode) | 30 min |
| Mid-day | Concept study (from weekly topic) | 60 min |
| Afternoon | Implementation practice (build something) | 30 min |
| Evening | Review previous day's notes + flashcards | 15 min |
| **Total** | | **2 hr 15 min/day** |

**Weekends:** Extended project work (XGBoost mini-project, Aegis-Insight Phase 4, system design practice)

---

## Resources

### Books
| Topic | Resource |
|-------|----------|
| ML Fundamentals | *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (Géron) |
| Deep Learning | *Deep Learning* (Goodfellow, Bengio, Courville) — free online |
| NLP | *Speech and Language Processing* (Jurafsky & Martin) — free online |
| Statistics | *Think Stats* / *Think Bayes* (Downey) — free online |
| System Design | *Designing Machine Learning Systems* (Huyen) |

### Courses (Free/Short)
| Topic | Resource |
|-------|----------|
| ML Refresher | Stanford CS229 lecture notes (free) |
| Deep Learning | 3Blue1Brown Neural Networks series (YouTube) |
| Transformers | Jay Alammar's blog posts (illustrated Transformer, BERT, GPT-2) |
| RAG | LangChain RAG tutorial series |
| LangGraph | Official LangGraph documentation + tutorials |

### Practice Platforms
| Platform | Use For |
|----------|---------|
| LeetCode | Python coding fluency |
| Kaggle | ML competitions, datasets for practice |
| HuggingFace | Model fine-tuning exercises |
| Papers With Code | Understanding SOTA methods |

### Papers to Skim
| Paper | Why |
|-------|-----|
| Attention Is All You Need (2017) | Transformer architecture |
| BERT (2018) | Pre-training paradigm |
| DistilBERT (2019) | Knowledge distillation — your model |
| RAG (2020) | Retrieval-Augmented Generation foundations |
| ReAct (2022) | Agent reasoning pattern |
| Self-RAG (2023) | Corrective RAG — similar to your approach |

---

## Gap Analysis & Priority Matrix

### Strength Areas (Revise, Don't Relearn)
| Area | Evidence | Priority |
|------|----------|----------|
| NLP & Transformers | DistilBERT multi-head fine-tuning | 🟢 Revise |
| From-scratch ML | NB, LR, SVM, LSTM all implemented | 🟢 Revise |
| RAG systems | Full pipeline built (Aegis-Insight) | 🟢 Revise |
| Agentic AI | 6-agent LangGraph system | 🟢 Revise |
| Production APIs | FastAPI multi-model serving | 🟢 Revise |
| EDA | Comprehensive work in notebooks | 🟢 Revise |

### Gap Areas (Learn/Build New)
| Area | Job Requirement | Priority |
|------|----------------|----------|
| Tree-based methods | XGBoost, LightGBM, Random Forest | 🔴 Critical — mini-project |
| PySpark/Databricks | Big data tooling | 🟡 Medium — concepts only |
| Time series | Forecasting, demand modeling | 🟡 Medium — talking points |
| Anomaly detection | Production monitoring | 🟡 Medium — theory |
| A/B testing | Online experimentation | 🟡 Medium — theory |
| Computer Vision | Multi-modal systems | 🟠 Low — mention willingness |

### Interview Readiness Checklist
- [ ] Can explain every model in News Classification without notes
- [ ] Can whiteboard RAG pipeline architecture from memory
- [ ] Can walk through multi-agent system design and decisions
- [ ] Can implement Naive Bayes from scratch in 20 minutes
- [ ] Can discuss tradeoffs between classical ML and foundation models
- [ ] Can articulate why you're switching from SE to ML (story)
- [ ] Have 3+ STAR stories prepared and rehearsed
- [ ] Completed XGBoost mini-project and can discuss results
- [ ] Can discuss LLMOps evaluation strategies (Ragas, A/B testing)
- [ ] Have prepared thoughtful questions for the interviewer

---

## Motivation Reminders

- You were a **top performer** in the AI Fellowship — the knowledge is there, it needs reactivation
- Your TA was **impressed enough to offer a referral** — that's external validation of your ability
- You built **from-scratch implementations** that most candidates never attempt
- You have a **working agentic RAG system** — most applicants have only read about these
- You have **4.5 years of production engineering discipline** — ML teams desperately need this
- Your ML engineer friends **believe you can do this** — trust their professional judgment
- The job posting values "ability to reason from first principles" — your from-scratch work proves this
- "Leverage modern AI tools to multiply output" — your vibe coding workflow is exactly this

---

*Last updated: June 1, 2026*
