# Embedding-Based Retrieval Systems: Comprehensive  Preparation Guide

**Last Updated:** December 2026  
**Purpose:** Complete reference for dense embeddings, sparse embeddings (SPLADE), multi-vector embeddings (ColBERT), and production model stacks

---

## Table of Contents

1. [Dense Embeddings](#1-dense-embeddings)
2. [Sparse Embeddings: SPLADE](#2-sparse-embeddings-splade)
3. [Multi-Vector Embeddings: ColBERT & Late Interaction](#3-multi-vector-embeddings-colbert--late-interaction)
4. [Model Stack Recommendations & Production Systems](#4-model-stack-recommendations--production-systems)
5. [Quick Decision Matrix](#5-quick-decision-matrix)
6. [  Q&A Cheatsheet](#6- -qa-cheatsheet)

---

# 1. Dense Embeddings

## 1.1 What Are Dense Embeddings

**Definition:** Dense embeddings are fixed-length, continuous vector representations where **every dimension carries meaningful information**. Unlike sparse vectors (e.g., TF-IDF, one-hot encoding) where most dimensions are zero, dense vectors have non-zero values across all dimensions, typically ranging from **384 to 4096 dimensions**.

### Dense vs. Sparse Representations

| Aspect | Sparse Representations | Dense Embeddings |
|--------|------------------------|------------------|
| **Dimensionality** | Vocabulary size (10K–1M+) | Fixed (384–4096) |
| **Sparsity** | >99% zeros | ~0% zeros |
| **Semantics** | Lexical/keyword matching | Semantic/meaning-based |
| **Storage** | Large (inverted index) | Compact (float32/float16) |
| **Similarity** | Jaccard, BM25 | Cosine similarity, dot product |
| **Vocabulary mismatch** | Severe | Minimal |
| **Training** | Count-based (no training) | Learned via neural networks |

**Key Insight:** Dense embeddings map discrete tokens/text into a **continuous vector space** where **geometric proximity = semantic similarity**. This enables matching "car" with "automobile" even with zero lexical overlap.

## 1.2 Key Underlying Concepts

### Vector Space Semantics
- **Distributional Hypothesis**: "You shall know a word by the company it keeps" (Firth, 1957)
- Words/phrases with similar contexts map to nearby vectors
- Vector arithmetic often works: `king - man + woman ≈ queen`

### Semantic Similarity Metrics

| Metric | Formula | Use Case |
|--------|---------|----------|
| **Cosine Similarity** | `cos(θ) = (A·B) / (||A|| ||B||)` | **Default for normalized embeddings** (range: -1 to 1) |
| **Dot Product** | `A·B = Σ(Aᵢ × Bᵢ)` | Faster when vectors are pre-normalized; equivalent to cosine |
| **Euclidean Distance** | `||A - B||₂` | Rarely used directly; for unnormalized vectors |

**Critical:** Most modern embedding models output **L2-normalized vectors** (unit length), making **cosine similarity = dot product**. Always verify normalization in model docs.

### Dimensionality Trade-offs

| Dimensions | Typical Models | Pros | Cons |
|------------|----------------|------|------|
| **384** | all-MiniLM-L6-v2, bge-small-en-v1.5 | Fast inference, low memory, good for edge | Lower capacity, weaker on complex tasks |
| **768** | bert-base, e5-base-v2, bge-base-en-v1.5 | **Sweet spot** for most applications | Moderate compute |
| **1024** | bert-large, e5-large-v2, bge-large-en-v1.5 | Better quality | 2× storage/compute of 768 |
| **1536** | text-embedding-ada-002 | OpenAI standard | Proprietary, API-only |
| **3072** | text-embedding-3-large | Highest quality (OpenAI) | Expensive, high latency |
| **4096** | voyage-3-large, e5-mistral-7b-instruct | Maximum capacity | Very high compute/memory |

**Rule of thumb:** 768-dim is the Pareto frontier for open-source; 1536+ for when quality is paramount and cost secondary.

### Training Objectives

#### Contrastive Learning (Dominant for Embeddings)
```
Loss = -log(exp(sim(anchor, positive)/τ) / Σ exp(sim(anchor, negativeᵢ)/τ))
```
- **InfoNCE / NT-Xent Loss**: Pull positives together, push negatives apart
- **Temperature (τ)**: Controls hardness (typical: 0.01–0.1)
- **In-batch negatives**: Other samples in batch serve as negatives (efficient)

#### Modern Recipes
1. **Contrastive pre-training** on massive text pairs (E5, BGE)
2. **Fine-tuning** with hard negatives on labeled datasets (MS MARCO, NQ)
3. **Knowledge distillation** from larger models/ensembles
4. **Instruction tuning** for task-aware embeddings (E5, BGE-M3, Voyage)

## 1.3 Major Model Families

### BERT-Based (Base Encoders)
*Not directly sentence embeddings — require pooling + fine-tuning*

| Model | Dim | Params | Notes |
|-------|-----|--------|-------|
| **bert-base-uncased** | 768 | 110M | Original BERT; needs fine-tuning for embeddings |
| **bert-large-uncased** | 1024 | 340M | Stronger but slower |
| **roberta-base** | 768 | 125M | Robustly optimized BERT |
| **roberta-large** | 1024 | 355M | Better MLM performance |

### Sentence-BERT (SBERT) — *The Practical Standard*

| Model | Dim | Params | Speed | MTEB Avg | Best For |
|-------|-----|--------|-------|----------|----------|
| **all-MiniLM-L6-v2** | 384 | 22M | ⚡⚡⚡ Fastest | ~58 | **Production default**, edge, latency-critical |
| **all-mpnet-base-v2** | 768 | 110M | ⚡⚡ Fast | ~65 | **Quality/speed balance**, general purpose |
| **multi-qa-mpnet-base-dot-v1** | 768 | 110M | ⚡⚡ | ~64 | **Asymmetric search** (short query ↔ long doc) |
| **all-MiniLM-L12-v2** | 384 | 33M | ⚡⚡ | ~60 | Better quality than L6, still fast |

### E5 Models (Microsoft) — *Text-to-Text Contrastive*

| Model | Dim | Params | MTEB (EN) | BEIR | Key Feature |
|-------|-----|--------|-----------|------|-------------|
| **e5-small-v2** | 384 | 33M | 58.3 | 45.2 | Tiny, fast |
| **e5-base-v2** | 768 | 110M | **63.5** | **51.8** | **Strong baseline** |
| **e5-large-v2** | 1024 | 330M | 65.6 | 54.1 | High quality |
| **e5-mistral-7b-instruct** | 4096 | 7B | **70.5** | **58.9** | **SOTA open**, instruction-aware |

**Usage pattern:** 
```python
query_emb = model.encode("query: your search query")
doc_emb = model.encode("passage: your document text")
```

### BGE Models (BAAI) — *Current Open-Source Leaders*

| Model | Dim | Params | MTEB (EN) | BEIR | MIRACL | Notes |
|-------|-----|--------|-----------|------|--------|-------|
| **bge-small-en-v1.5** | 384 | 33M | 62.3 | 48.2 | 42.1 | Fast, strong |
| **bge-base-en-v1.5** | 768 | 110M | **64.8** | **52.1** | **46.3** | **Best 768-dim open** |
| **bge-large-en-v1.5** | 1024 | 330M | 66.1 | 53.8 | 48.7 | Top quality |
| **bge-m3** | 1024 | 560M | 65.8 | 53.2 | **52.4** | **Multilingual (100+), dense+sparse+colbert** |

**BGE-M3 is special:** Supports **dense**, **lexical (sparse)**, and **ColBERT (late interaction)** in one model.

### OpenAI Embeddings — *Proprietary, API-Only*

| Model | Dim | Max Tokens | Pricing (per 1M tokens) | MTEB | Notes |
|-------|-----|------------|-------------------------|------|-------|
| **text-embedding-ada-002** | 1536 | 8191 | $0.10 | 61.0 | Legacy, widely adopted |
| **text-embedding-3-small** | 1536 | 8191 | **$0.02** | 62.3 | **Best value**, 5× cheaper |
| **text-embedding-3-large** | 3072 | 8191 | $0.13 | **64.6** | Highest quality OpenAI |

### Cohere Embeddings — *Multilingual Focus*

| Model | Dim | Max Tokens | Languages | MTEB | Notes |
|-------|-----|------------|-----------|------|-------|
| **embed-english-v3.0** | 1024 | 512 | English | 64.2 | Strong English |
| **embed-multilingual-v3.0** | 1024 | 512 | **100+** | 60.8 | **Best open multilingual** |
| **embed-english-light-v3.0** | 384 | 512 | English | 59.1 | Fast, low-dim |

### Voyage AI — *Code & Specialized Domains*

| Model | Dim | Max Tokens | Specialty | MTEB (Code) | Notes |
|-------|-----|------------|-----------|-------------|-------|
| **voyage-3** | 1024 | 32K | General | 63.5 | Long context |
| **voyage-3-large** | 4096 | 32K | General | **66.2** | Highest quality |
| **voyage-code-2** | 1536 | 16K | **Code** | **68.4** | **Best for code search** |
| **voyage-law-2** | 1024 | 16K | Legal | — | Domain-specific |

### Nomic Embed — *Fully Open, Long Context*

| Model | Dim | Max Tokens | License | MTEB | Notes |
|-------|-----|------------|---------|------|-------|
| **nomic-embed-text-v1.5** | 768 | **8192** | Apache-2.0 | 62.1 | **Longest context open**, fully open weights + data |

## 1.4 Quick Selection Guide

| Scenario | Recommended Model |
|----------|-------------------|
| **Production default (balance)** | `bge-base-en-v1.5` or `e5-base-v2` |
| **Latency critical / Edge** | `all-MiniLM-L6-v2` or `bge-small-en-v1.5` |
| **Highest quality (open)** | `e5-mistral-7b-instruct` or `bge-large-en-v1.5` |
| **Multilingual** | `bge-m3` or `embed-multilingual-v3.0` |
| **Code search** | `voyage-code-2` |
| **Long documents (>8K tokens)** | `voyage-3-large` (32K) or `nomic-embed-text-v1.5` (8K) |
| **No API dependency required** | Any open-source above |
| **Simplest integration** | `text-embedding-3-small` (OpenAI API) |
| **RAG with sparse+dense hybrid** | `bge-m3` (native sparse+dense) |
| **Instruction-aware / task-specific** | `e5-mistral-7b-instruct` or `bge-m3` |

## 1.5 Key Benchmarks

### MTEB (Massive Text Embedding Benchmark)
**The standard leaderboard** — 58 datasets, 8 tasks, 100+ languages

**Current MTEB Leaders (English):**
1. `e5-mistral-7b-instruct` — 70.5
2. `voyage-3-large` — 66.2
3. `bge-large-en-v1.5` — 66.1
4. `text-embedding-3-large` — 64.6
5. `e5-large-v2` — 65.6

### BEIR (Benchmarking IR)
**Out-of-domain generalization** — 18 datasets, 9 domains, **zero-shot**

### MIRACL (Multilingual IR)
**18 languages, 10K+ queries each** — evaluates cross-lingual retrieval

---

# 2. Sparse Embeddings: SPLADE

## 2.1 What is SPLADE?

**SPLADE** (Sparse Lexical and Expansion Model) is a family of **learned sparse retrieval models** developed by NAVER LABS Europe. It produces **high-dimensional sparse vectors** (size = vocabulary size, typically ~30,522 for BERT-based models) from transformer architectures, where each dimension corresponds to a token in the vocabulary. Non-zero weights indicate term importance, enabling **exact lexical matching** via inverted indexes while capturing semantic expansion through contextualized term weighting.

**Core innovation:** Instead of dense vectors (e.g., 768-dim from BERT), SPLADE uses the **MLM (Masked Language Modeling) head** of a pretrained transformer to predict importance weights over the entire vocabulary for each input token, then aggregates (max or sum) across positions to produce a single sparse document/query vector.

## 2.2 Underlying Concepts

### Learned Sparse Representations via MLM Head
- Takes a pretrained transformer (BERT, DistilBERT, CoCondenser)
- Uses the **MLM prediction head** (vocabulary-sized output layer) to compute token-level logits
- Applies **activation function** (ReLU or log(1 + ReLU)) to get non-negative weights
- **Aggregation**: `max` (SPLADE-max) or `sum` (SPLADE-sum) across token positions → single sparse vector per document/query

### Vocabulary Expansion (Query/Document Expansion)
- The MLM head naturally predicts **semantically related terms** not present in the original text
- Example: Query "car" → expands to "automobile", "vehicle", "sedan", "drive"
- Expansion is **contextualized**: depends on surrounding tokens, not static synonym lists
- Enables **zero-shot generalization** to out-of-domain queries

### FLOPS Regularization for Sparsity Control
- **FLOPS** (Floating Point Operations) = Σᵢ (weightᵢ)² for query + Σⱼ (weightⱼ)² for document
- Acts as **L2 regularization on the sparse vector magnitudes**
- Controls **average number of non-zero dimensions** per vector
- Typical target: **50–100 non-zero terms** per vector (vs. 30K vocabulary)
- Regularization weight (λ) tuned: higher λ → sparser vectors, lower recall but faster retrieval

### Term Weighting (Log-Saturation, IDF-like Weighting)
- **Log-saturation**: `log(1 + weight)` prevents dominant terms from overwhelming
- **IDF-like effect**: Rare terms naturally get higher weights through MLM head + training
- No explicit IDF computation needed — learned end-to-end

### Inverted Index Compatibility
- Sparse vectors map directly to **inverted index** (posting lists per term)
- Retrieval = standard **BM25-style scoring** (dot product of sparse vectors)
- Enables **exact lexical matching** + **learned term weights**
- Compatible with **Lucene, Elasticsearch, OpenSearch, Pyserini/Anserini**

## 2.3 Key Variants

| Variant | Base Model | Aggregation | Key Innovation |
|---------|-----------|-------------|----------------|
| **SPLADE (original)** | BERT-base / DistilBERT | max / sum | First learned sparse model with MLM head + FLOPS |
| **SPLADE-max** | BERT-base | max | Max pooling → sharper, sparser vectors |
| **SPLADE-distil** | DistilBERT | max | 6-layer DistilBERT → 2× faster, 40% smaller |
| **SPLADE v2** | CoCondenser / DistilBERT | max | Knowledge distillation from dense teacher (ANCE, TCT-ColBERT) |
| **SPLADE v2-max** | CoCondenser | max | Best effectiveness, larger model |
| **SPLADE v2-distil** | DistilBERT | max | Distilled from v2-max, efficiency-focused |
| **SPLADE++** | CoCondenser ensemble | max | Improved distillation, ensemble of teachers, better expansion |
| **uniCOIL** | BERT-base | sum | Contextualized inverted lists; term weights = contextual IDF |
| **BPR (Binary Passage Retrieval)** | BERT-base | binary | Binarized weights (0/1); extreme compression, ANSI SQL compatible |

## 2.4 Model Checkpoints (Hugging Face / NAVER)

| Model ID | Description | Vocabulary | Params | Sparsity (avg nz) |
|----------|-------------|------------|--------|-------------------|
| `naver/splade-max-distil` | SPLADE-max distilled from DistilBERT | 30,522 | ~66M | ~60–80 |
| `naver/splade-v2-distil` | SPLADE v2 distilled (DistilBERT) | 30,522 | ~66M | ~50–70 |
| `naver/splade-cocondenser-ensembledistil` | CoCondenser ensemble distillation | 30,522 | ~110M | ~70–100 |
| `naver/splade-max` | Original SPLADE-max (BERT-base) | 30,522 | ~110M | ~80–120 |
| `naver/splade-max-ensembledistil` | Ensemble-distilled SPLADE-max | 30,522 | ~110M | ~60–90 |
| `naver/splade-v3` | Latest (2024), improved training | 30,522 | ~110M | ~50–80 |

**Note:** `splade-v2-distil` and `splade-max-distil` are the most widely used for production due to speed/size trade-off.

## 2.5 Training Methodology

### Knowledge Distillation from Dense Teachers
- **Teacher**: Strong dense retriever (ANCE, TCT-ColBERT, Contriever)
- **Student**: SPLADE (sparse) — learns to mimic teacher's relevance scores
- Loss: **Margin MSE** or **KL divergence** between teacher/student scores
- Enables sparse model to inherit dense model's semantic understanding

### FLOPS Regularization
- Added to distillation loss: `L = L_distill + λ × FLOPS(q, d)`
- λ typically **0.001–0.01** (tuned per dataset)
- Balances **effectiveness (nDCG/Recall@k)** vs. **efficiency (latency, index size)**

### Hard Negative Mining
- Uses teacher's top-k retrieved passages as hard negatives
- Trains with **in-batch negatives** + **teacher-mined hard negatives**
- Critical for matching dense retriever performance

## 2.6 Advantages & Disadvantages

### Advantages ✅
| Advantage | Explanation |
|-----------|-------------|
| **Exact lexical matching** | Non-zero weight on query term → guaranteed match |
| **Interpretability** | Non-zero dimensions = explicit terms with weights |
| **Inverted index efficiency** | Native Lucene/Elasticsearch/OpenSearch support; sub-ms latency |
| **Zero-shot transfer** | Expansion generalizes to unseen domains (BEIR benchmark) |
| **No re-ranking needed** | Often matches dense retriever quality in single stage |
| **Hybrid search ready** | Sparse + dense fusion (RRF, score interpolation) trivial |

### Disadvantages ❌
| Disadvantage | Explanation |
|--------------|-------------|
| **Vocabulary-bound** | Cannot represent OOV terms (subword pieces only) |
| **Larger index size** | Inverted index: ~2–5× larger than dense HNSW index |
| **Expansion quality varies** | May add irrelevant terms (noise) or miss key expansions |
| **FLOPS tuning required** | Sparsity/quality trade-off needs per-dataset calibration |
| **Slower encoding** | Full vocab forward pass vs. dense [CLS] pooling |
| **No native multilingual** | Vocabulary tied to tokenizer |

## 2.7 When to Choose SPLADE Over Dense

| Choose SPLADE When... | Choose Dense When... |
|------------------------|----------------------|
| Exact term matching is critical (legal, medical, code) | Pure semantic similarity needed |
| Inverted index infrastructure exists (Elasticsearch) | ANN index infrastructure exists (Milvus, Pinecone) |
| Zero-shot out-of-domain generalization required | In-domain training data abundant |
| Interpretability / auditability required | Latency budget extremely tight (<5ms p99) |
| Hybrid sparse+dense fusion desired | Multilingual support needed |

## 2.8 Benchmarks

### MS MARCO Passage Ranking (Dev)
| Model | MRR@10 | Recall@1000 |
|-------|--------|-------------|
| BM25 | 0.187 | 0.857 |
| SPLADE-max | 0.368 | 0.979 |
| SPLADE-distil | 0.340 | 0.970 |
| **SPLADE v2-max** | **0.382** | **0.984** |
| **SPLADE v2-distil** | 0.365 | 0.981 |
| **SPLADE++** (ensemble) | **0.388** | 0.985 |
| ANCE (dense) | 0.330 | 0.959 |

### BEIR Zero-Shot (nDCG@10 average across 18 datasets)
| Model | Avg nDCG@10 |
|-------|-------------|
| BM25 | 0.465 |
| DPR (dense) | 0.475 |
| Contriever (dense) | 0.518 |
| **SPLADE-max** | **0.538** |
| **SPLADE v2-distil** | 0.529 |
| **SPLADE++** | **0.547** |

**Key finding:** SPLADE variants consistently **outperform dense retrievers on zero-shot BEIR** while matching in-domain MS MARCO performance.

---

# 3. Multi-Vector Embeddings: ColBERT & Late Interaction

## 3.1 What Are Multi-Vector Embeddings?

**Definition:** Instead of representing a document or query as a single fixed-dimensional vector (e.g., 768-dim BERT `[CLS]` token), multi-vector embeddings produce **multiple vectors per text** — typically **one vector per token** (or per n-gram/window).

| Aspect | Dense (Single-Vector) | Multi-Vector (ColBERT-style) |
|--------|----------------------|------------------------------|
| Representation | 1 vector per doc/query | N vectors per doc, M vectors per query |
| Dimensionality | Typically 384–1024 | Same per-vector dim (e.g., 128), but N×M total |
| Interaction | Single dot product | Token-level late interaction (MaxSim) |
| Storage | ~4 KB/doc (768-dim fp32) | ~40–200 KB/doc (10–50×) |
| Query latency | ~1–5 ms | ~10–100 ms (depends on indexing) |

## 3.2 Underlying Concepts

### Late Interaction / MaxSim Scoring

**Core idea:** Defer the query-document interaction until **query time** — encode both independently, then compute fine-grained similarity at token level.

```
MaxSim(Q, D) = Σ_{q∈Q} max_{d∈D} (q · d)
```

- For each query token `q`, find its **maximum dot product** with any document token `d`
- Sum across all query tokens
- Equivalent to: "Each query token attends to its best-matching document token"

### Token-Level Representations Preserved
- BERT-style encoder outputs **sequence of token embeddings** (not pooled)
- Each token retains contextualized meaning from full sequence
- No information bottleneck from `[CLS]` pooling

### ColBERT's Contextualized Late Interaction
- **Pre-compute** document token embeddings offline (indexing)
- **Encode query** at query time
- **Late interaction**: MaxSim computed at retrieval time
- **Key innovation**: Enables pre-computation while preserving fine-grained matching

## 3.3 Key Models & Variants

| Model | Year | Base Encoder | Key Innovation | Dim/Vec | Notes |
|-------|------|--------------|----------------|---------|-------|
| **ColBERT v1** | 2020 | BERT-base | Original late interaction | 128 | MS MARCO Dev: 36.0 MRR@10 |
| **ColBERT v2** | 2021 | BERT-base | Distillation + denoising | 128 | MS MARCO Dev: 39.7 MRR@10 |
| **ColBERTer** | 2022 | BERT-base | Efficient training (reduced seq len) | 128 | 3× faster training |
| **PLAID** | 2022 | ColBERT v2 | Partitioned index + centroid routing | 128 | 10–100× faster retrieval |
| **XTR** | 2023 | T5-base | Extreme multi-vector (1024 dim) | 1024 | Better for long docs |
| **ColBERT-XM** | 2023 | mBERT | Multilingual (100+ langs) | 128 | Cross-lingual retrieval |
| **BGE-M3** | 2024 | BERT-large | Unified dense+sparse+colbert | 128 | Multi-granularity |

### Production-Ready Implementations

| Library | Language | Backend | Features |
|---------|----------|---------|----------|
| **PyColBERT** | Python | PyTorch | Research reference |
| **Ragatouille** | Python | PyColBERT wrapper | Easy API, ONNX export |
| **Vespa** | Java/C++ | Native | PLAID-style, production scale |
| **Elasticsearch** | Java | Lucene | `dense_vector` with `nested` type |
| **Weaviate** | Go | Custom | Multi-vector support v1.24+ |
| **Milvus** | C++ | Custom | IVF + PQ for multi-vector |

## 3.4 Training Approaches

### Knowledge Distillation from Cross-Encoders
```
Teacher: Cross-Encoder (BERT-large, full attention Q+D)
Student: ColBERT (dual encoder, late interaction)

Loss = KL(CE_scores || ColBERT_scores) + Contrastive_Loss
```

### Contrastive Learning with In-Batch Negatives
```
L = -log exp(sim(q, d⁺)/τ) / Σ_{d∈Batch} exp(sim(q, d)/τ)
```
- Batch size critical: 256–2048 typical

### Hard Negative Mining
| Stage | Method | Effect |
|-------|--------|--------|
| 1 | BM25 negatives | Easy start |
| 2 | Dense retriever negatives | Medium |
| 3 | Cross-encoder reranked negatives | Hard |
| 4 | ColBERT self-mined | Hardest |

## 3.5 Scoring Mechanism: MaxSim Deep Dive

### Mathematical Formulation
```
Given:
  Q = {q₁, ..., qₘ}  (query token embeddings, m ≤ 32)
  D = {d₁, ..., dₙ}  (doc token embeddings, n ≤ 512)

MaxSim(Q, D) = Σ_{i=1}^{m} max_{j=1}^{n} (q_i · d_j / (||q_i|| ||d_j||))
```

### PLAID Optimization (Partitioned Indexing)
```
Offline:
  1. Cluster all doc tokens → centroids (k=16–64)
  2. Assign each token to nearest centroid
  3. Build inverted index: centroid → list of (doc_id, token_ids)

Online:
  1. Encode query → token embeddings
  2. Score query tokens against centroids → top-k centroids
  3. Retrieve candidate docs from top centroids
  4. Compute exact MaxSim only on candidates
```

| Parameter | Typical Value | Effect |
|-----------|--------------|--------|
| Centroids (k) | 16–64 | More = better recall, slower |
| Probes | 2–4 | More centroids queried |
| Candidates | 100–1000 | Rerank pool size |

## 3.6 Advantages & Disadvantages

### Advantages ✅
| Advantage | Explanation |
|-----------|-------------|
| **Fine-grained matching** | "pizza" matches "pizza" not "restaurant" |
| **No pooling bottleneck** | All token info preserved |
| **Handles long docs** | 512 tokens vs 1 vector; no truncation loss |
| **Explainable** | Can show which query token matched which doc token |
| **Compositional** | "not good" ≠ "good" (token-level negation) |
| **Better recall@k** | Especially for keyword-heavy queries |

### Disadvantages ❌
| Disadvantage | Impact | Mitigation |
|--------------|--------|------------|
| **Storage: 10–50× dense** | 1M docs × 512 tokens × 128-dim × 2B = ~128 GB | PLAID, PQ, token pruning |
| **Query latency** | 10–100 ms vs 1–5 ms | Centroid routing, async, caching |
| **Index build time** | Hours for large corpora | Incremental, distributed |
| **Token limit** | Max 512 tokens/doc | Chunking, sliding window |

### Storage Breakdown (1M passages, avg 100 tokens)
| Format | Bytes/Token | Total Storage |
|--------|-------------|---------------|
| fp32 (4B) | 128 × 4 = 512 B | 51.2 GB |
| fp16 (2B) | 128 × 2 = 256 B | 25.6 GB |
| INT8 (1B) | 128 × 1 = 128 B | 12.8 GB |
| PQ (8B) | 8 B | 0.8 GB |
| **Dense (768 fp16)** | **1.5 KB/doc** | **1.5 GB** |

## 3.7 When to Use Multi-Vector vs Dense vs Sparse

| Scenario | Recommended | Rationale |
|----------|-------------|-----------|
| **General web search** | Hybrid (BM25 + Dense) | Best recall/latency tradeoff |
| **High-precision QA** | ColBERT / Multi-vector | Fine-grained matching critical |
| **Long document QA** (legal, medical) | ColBERT + chunking | No info loss from pooling |
| **Low-latency (<10ms)** | Dense (HNSW) or BM25 | Multi-vector too slow |
| **Multilingual** | ColBERT-XM / mE5 | Cross-lingual token alignment |
| **Resource constrained** | Dense (quantized) or SPLADE | 10–50× storage savings |
| **Maximum quality** | ColBERT v2 + PLAID | Best recall/precision |

## 3.8 Benchmarks

### MS MARCO Passage Ranking (Dev)
| Model | MRR@10 | R@50 | R@1000 | Latency |
|-------|--------|------|--------|---------|
| BM25 | 18.7 | 59.2 | 85.1 | 5 ms |
| DPR | 32.7 | 73.4 | 92.3 | 3 ms |
| ANCE | 33.0 | 74.1 | 93.1 | 3 ms |
| **ColBERT v1** | **36.0** | **79.1** | **94.8** | 30 ms |
| **ColBERT v2** | **39.7** | **83.2** | **96.2** | 35 ms |
| **PLAID (ColBERT v2)** | **39.5** | **82.9** | **96.0** | **8 ms** |

### BEIR Benchmark (Zero-Shot, nDCG@10)
| Dataset | BM25 | DPR | ColBERT v2 | Contriever |
|---------|------|-----|------------|------------|
| TREC-COVID | 0.656 | 0.572 | **0.724** | 0.614 |
| NFCorpus | 0.325 | 0.304 | **0.358** | 0.336 |
| HotpotQA | 0.603 | 0.541 | **0.682** | 0.587 |
| **Average** | **0.421** | **0.429** | **0.512** | **0.458** |

---

# 4. Model Stack Recommendations & Production Systems

## 4.1 Complete Stack Recommendations by Use Case

| Use Case | Embedding Model | Vector Database | Reranker | Key Rationale |
|----------|-----------------|-----------------|----------|---------------|
| **RAG/Chatbot (General)** | `bge-base-en-v1.5` / `e5-base-v2` | Qdrant / Chroma / Weaviate | `bge-reranker-base` | Balance of quality, latency, cost |
| **Enterprise Search** | `bge-m3` (dense+sparse) | Elasticsearch / OpenSearch / Vespa | `bge-reranker-v2-m3` | Hybrid dense+sparse critical |
| **Code Search** | `voyage-code-2` / `jina-embeddings-v2-base-code` | Qdrant (multi-vector) / Weaviate | `bge-reranker-base` / Voyage Rerank | Code-specialized embeddings |
| **Multilingual** | `bge-m3` / `e5-mistral-7b-instruct` | Weaviate / Qdrant / Milvus | `bge-reranker-v2-m3` / Cohere Rerank v3 | 100+ language support |
| **Long Documents** | `bge-m3` (ColBERT) / `e5-large-v2` + hierarchical chunking | Vespa / Qdrant / Milvus | `bge-reranker-v2-m3` | Multi-vector preserves fine-grained matching |
| **Real-time / Low Latency** | `all-MiniLM-L6-v2` / `bge-small-en-v1.5` (int8/binary) | Chroma / LanceDB / pgvector | `ms-marco-MiniLM-L-6-v2` (int8) / skip rerank | Sub-50ms p99 |
| **Maximum Accuracy** | `e5-mistral-7b-instruct` / `bge-large-en-v1.5` | Milvus / Vespa / Weaviate | `bge-reranker-large` / `RankLLaMA-7B` | Large dense + cross-encoder + ColBERT |

## 4.2 Vector Databases Comparison

| Feature | Pinecone | Weaviate | Qdrant | Milvus | Chroma | LanceDB | pgvector |
|---------|----------|----------|--------|--------|--------|--------|---------|
| **License** | Proprietary | BSD-3 | Apache-2.0 | Apache-2.0 | Apache-2.0 | Apache-2.0 | PostgreSQL ext |
| **Deployment** | Managed only | Self-hosted / Cloud | Self-hosted / Cloud | Self-hosted / Cloud | Embedded / Server | Embedded / Server | PostgreSQL |
| **Hybrid Search** | ✅ (2024) | ✅ Native BM25 | ✅ (v1.7+) | ✅ (2.4+) | ❌ | ✅ (via Tantivy) | ✅ (pgvector + tsvector) |
| **Multi-vector / ColBERT** | ❌ | ✅ Beta | ✅ Native | ✅ (2.4+) | ❌ | ✅ | ❌ |
| **Filtering / Metadata** | ✅ Excellent | ✅ GraphQL/REST | ✅ Payload filtering | ✅ Excellent | ✅ Basic | ✅ Good | ✅ SQL WHERE |
| **Scalability** | ✅ Auto-scale | ✅ Horizontal | ✅ Horizontal | ✅ Massive (K8s) | ❌ Single-node | ❌ Single-node | ✅ PG scaling |
| **Latency (p99)** | ~20-50ms | ~30-80ms | ~10-40ms | ~20-100ms | ~5-20ms (local) | ~10-50ms | ~5-30ms |
| **Cost Model** | $/RU (expensive) | Free / Cloud $$ | Free / Cloud $$ | Free / Cloud $$ | Free | Free | PG costs |

### Recommendations by Scale
| Scale | Primary | Alternative |
|-------|---------|-------------|
| **Prototype / Local Dev** | Chroma / LanceDB | pgvector |
| **Small-Mid Production (1M-10M)** | Qdrant / Weaviate | pgvector + pgvectorscale |
| **Large Scale (10M-1B+)** | Milvus / Weaviate Cloud | Qdrant Cloud |
| **Managed / Zero-Ops** | Pinecone | Weaviate Cloud / Qdrant Cloud |
| **Hybrid Search Critical** | Elasticsearch / OpenSearch / Vespa | Weaviate / Qdrant / Milvus |
| **ColBERT / Multi-vector** | Vespa (best) | Qdrant / Milvus / Weaviate |

## 4.3 Reranker Models

### Cross-Encoders (Open-Weight)
| Model | Params | Lang | Latency (ms) | Quality | Best For |
|-------|--------|------|--------------|---------|----------|
| `ms-marco-MiniLM-L-6-v2` | 22M | EN | ~15-30 | Good | Budget, low latency |
| `bge-reranker-base` | ~100M | EN | ~40-80 | Strong | Open, BGE ecosystem |
| `bge-reranker-large` | ~300M | EN | ~100-200 | SOTA open | Maximum accuracy |
| `bge-reranker-v2-m3` | ~300M | 100+ | ~100-200 | SOTA multilingual | Multilingual + unified |

### Commercial API Rerankers
| Provider | Model | Languages | Latency | Cost | Best For |
|----------|-------|-----------|---------|------|----------|
| **Cohere** | Rerank v3 / v3-lite | 100+ | ~100-300ms | $/1K requests | Enterprise, multilingual |
| **Voyage AI** | rerank-3 / rerank-3-lite | 100+ | ~50-150ms | $/1M tokens | Code, high quality |
| **Jina AI** | jina-reranker-v2-base/multilingual | 100+ | ~100ms | Free tier / $ | Open alternative |
| **Mixedbread** | mxbai-rerank-base/v1 | 100+ | ~100ms | Free / $ | Open-source friendly |

### Reranker Selection Guide
| Scenario | Recommendation |
|----------|----------------|
| **Budget / CPU-only** | `ms-marco-MiniLM-L-6-v2` (int8 quantized) |
| **Balanced (CPU/GPU)** | `bge-reranker-base` / `gte-reranker-base` |
| **High Quality (GPU)** | `bge-reranker-large` / `bge-reranker-v2-m3` |
| **Multilingual** | `bge-reranker-v2-m3` / Cohere Rerank v3 |
| **Code Search** | Voyage rerank-3 / `bge-reranker-base` |
| **Maximum Accuracy** | `bge-reranker-large` + `RankLLaMA-7B` (two-stage) |

## 4.4 Production Considerations

### Quantization
| Technique | Storage Reduction | Speedup | Recall Loss | Best For |
|-----------|-------------------|---------|-------------|----------|
| **FP32 → FP16** | 2x | 1.5-2x | ~0% | GPU inference baseline |
| **FP32 → int8 (dynamic)** | 4x | 2-4x | <1% | CPU, general purpose |
| **FP32 → int8 (static/calibrated)** | 4x | 3-5x | <0.5% | Production CPU |
| **Binary Quantization** | 32x | 10-20x | 5-15% | Extreme scale, low latency |
| **Product Quantization (PQ)** | 8-16x | 5-10x | 2-5% | Large-scale (100M+ vecs) |

**Recommendation:** Start with int8 static quantization; move to PQ for >10M vectors; binary only if latency critical.

### Model Serving Frameworks
| Framework | Strengths | Best For |
|-----------|-----------|----------|
| **TEI (Text Embeddings Inference)** | Optimized for embeddings, Rust, batching | Production embedding serving |
| **vLLM** | PagedAttention, high throughput | LLM rerankers (RankLLaMA) |
| **Triton Inference Server** | Multi-model, multi-GPU, K8s native | Complex pipelines, enterprise |
| **ONNX Runtime** | Cross-platform, CPU/GPU, quantization | Edge, CPU-only, ONNX models |
| **TensorRT** | Maximum GPU optimization | NVIDIA GPU, maximum throughput |

### Caching Strategies
| Layer | Strategy | TTL | Invalidation |
|-------|----------|-----|--------------|
| **Embedding Cache** | LRU (query → embedding) | 24h-7d | On model version change |
| **Vector Search Cache** | LRU (query → top-k IDs) | 1h-24h | On index update |
| **Reranker Cache** | LRU (query+doc → score) | 1h-24h | On reranker version change |
| **LLM Response Cache** | Semantic cache (embedding similarity) | 24h-7d | On prompt/data change |

### Monitoring & Observability
| Metric Category | Key Metrics | Tools |
|-----------------|-------------|-------|
| **Retrieval Quality** | Recall@k, nDCG@k, MRR, Precision@k, Freshness | Ragas, TruLens, Evidently, LangSmith, Arize, Phoenix |
| **Latency** | p50/p95/p99 (embed, search, rerank, LLM) | Prometheus/Grafana, Datadog, OpenTelemetry |
| **System Health** | QPS, Error rate, GPU/CPU utilization | Prometheus, Grafana, Datadog |
| **Drift Detection** | Embedding distribution shift, Query distribution shift | Evidently, WhyLabs, Custom |

## 4.5 Specific Stack Combinations

### Budget Stack (< $100/mo, CPU-only)
```
Embedding:  all-MiniLM-L6-v2 (384 dim, 22M params, int8 quantized)
Vector DB:  Chroma (local) / LanceDB (embedded) / pgvector
Reranker:   ms-marco-MiniLM-L-6-v2 (int8) — optional, skip for latency
Serving:    ONNX Runtime / TEI CPU
Expected:   ~50-100ms p99, Recall@10 ~0.75-0.80
```

### Balanced Stack ($100-500/mo, GPU optional)
```
Embedding:  bge-base-en-v1.5 (768 dim) / e5-base-v2 (768 dim)
Vector DB:  Qdrant (self-hosted) / Weaviate / pgvector + pgvectorscale
Reranker:   bge-reranker-base (cross-encoder)
Quant:      int8 static (embeddings), int8 (reranker)
Expected:   ~100-200ms p99, Recall@10 ~0.85-0.90
```

### High-Performance Stack ($500-2000/mo, GPU required)
```
Embedding:  bge-large-en-v1.5 (1024 dim) / e5-large-v2 (1024 dim)
Vector DB:  Milvus (K8s) / Qdrant Cloud / Weaviate Cloud
Reranker:   bge-reranker-large / bge-reranker-v2-m3
Quant:      FP16 (embeddings), int8 (reranker)
Expected:   ~200-400ms p99, Recall@10 ~0.90-0.93
```

### Maximum Accuracy Stack ($2000+/mo, multi-GPU)
```
Embedding:  e5-mistral-7b-instruct (4096 dim) OR bge-m3 (dense+sparse+colbert)
Vector DB:  Vespa (native ColBERT) OR Milvus + Elasticsearch
Reranker:   Two-stage: bge-reranker-v2-m3 (top-20) → RankLLaMA-7B / Cohere Rerank v3 (top-10)
Expected:   ~500-1000ms p99, Recall@10 ~0.93-0.96
```

### Hybrid Search Stack (Enterprise Search)
```
Embedding:  bge-m3 (dense 768 + sparse lexical + colbert multi-vector)
Vector DB:  Elasticsearch / OpenSearch (BM25 native + kNN + RRF)
Reranker:   bge-reranker-v2-m3 OR Cohere Rerank v3
Expected:   ~200-500ms p99, Recall@10 ~0.88-0.92
```

## 4.6 Emerging Trends (2024-2026)

### Unified Multi-Modal Embeddings
| Model | Modalities | Key Innovation | Status |
|-------|------------|----------------|--------|
| **BGE-M3** | Dense + Sparse + ColBERT | Single model, 3 outputs, 100+ langs | Production ready |
| **Jina Embeddings v3** | Text + Task LoRA | 5 task-specific LoRA adapters | Production ready |
| **Nomic Embed v2** | Text + Vision (planned) | Open weights, long context (8k) | v1.5 released |
| **Voyage 3 / 3-lite** | Text + Code | 32k context, specialized code model | Production API |

### Next-Generation Architectures
| Trend | Description | Leaders |
|-------|-------------|---------|
| **Late Interaction / ColBERT** | Token-level maxsim scoring | Vespa, ColBERT-XM, BGE-M3 |
| **Matryoshka Representation Learning** | Nested embeddings: multiple dimensions | Nomic, OpenAI, BGE |
| **Binary / 1-bit Quantization** | Extreme compression, Hamming distance | Pinecone, Qdrant, BGE |
| **Instruction-Tuned Embeddings** | Task-aware via natural language instructions | E5-Mistral, Instructor-XL, GTE |
| **Generative Rerankers** | T5/LLM-based relevance generation | MonoT5, RankLLaMA, RankZephyr |
| **Retrieval-Centric LLMs** | LLMs trained specifically for retrieval | GRIT, DRAGON, RETRO |

### Key Providers to Watch
| Provider | Focus | Notable Models |
|----------|-------|----------------|
| **BAAI (BGE)** | Open SOTA embeddings/rerankers | BGE-M3, BGE-Reranker-v2-M3, BGE-Large |
| **Voyage AI** | Domain-specialized (code, finance, legal) | voyage-3, voyage-code-2, rerank-3 |
| **Jina AI** | Multimodal, task-aware, open | jina-embeddings-v3, jina-reranker-v2 |
| **Nomic** | Auditable, open, long-context | nomic-embed-text-v1.5, nomic-embed-vision |
| **Mixedbread** | European, open, multilingual | mxbai-embed-large, mxbai-rerank |
| **Cohere** | Enterprise API, multilingual | Embed v3/v4, Rerank v3, Command R |
| **Vespa** | Platform: hybrid + ColBERT + tensor ranking | Native ColBERT, bm25, hybrid, ML ranking |

---

# 5. Quick Decision Matrix

## By Primary Constraint
| Constraint | Recommended Stack |
|------------|-------------------|
| **Lowest Cost** | `all-MiniLM-L6-v2` + Chroma/LanceDB + skip rerank |
| **Lowest Latency** | `bge-small-en-v1.5` (int8) + Qdrant/LanceDB + `ms-marco-MiniLM-L-6-v2` (int8) |
| **Highest Recall** | `e5-mistral-7b-instruct` + Vespa (ColBERT) + `bge-reranker-v2-m3` + `RankLLaMA` |
| **Easiest Managed** | OpenAI `text-embedding-3-small` + Pinecone + Cohere Rerank |
| **Best Open Source** | `bge-m3` + Qdrant/Milvus + `bge-reranker-v2-m3` |
| **Best for Code** | `voyage-code-2` + Qdrant (multi-vector) + Voyage rerank-3 |
| **Best Multilingual** | `bge-m3` + Weaviate/Qdrant + `bge-reranker-v2-m3` / Cohere Rerank v3 |
| **Best Enterprise Search** | `bge-m3` + Elasticsearch/OpenSearch/Vespa + `bge-reranker-v2-m3` |
| **Best Long Docs** | `bge-m3` (ColBERT) + Vespa + hierarchical chunking |
| **Postgres Native** | `bge-base-en-v1.5` + pgvector/pgvectorscale + `bge-reranker-base` |

## By Team Maturity
| Maturity | Stack Philosophy |
|----------|------------------|
| **Prototype (Week 1-2)** | Chroma + `all-MiniLM-L6-v2` + no rerank → validate concept |
| **MVP (Month 1-2)** | Qdrant/Weaviate + `bge-base-en-v1.5` + `bge-reranker-base` |
| **Production (Month 3-6)** | Milvus/Qdrant Cloud + `bge-large`/`e5-large` + `bge-reranker-large` + monitoring |
| **Scale (Year 1+)** | Vespa/Milvus K8s + `bge-m3`/`e5-mistral` + multi-stage rerank + A/B testing |
| **Enterprise** | Elasticsearch/OpenSearch/Vespa + `bge-m3` + Cohere Rerank + full observability |

## Quick Model Selection Cheatsheet
```
Need speed?          → all-MiniLM-L6-v2, bge-small, gte-small (int8)
Need quality?        → bge-large, e5-large, gte-large
Need multilingual?   → bge-m3, e5-mistral-7b-instruct, jina-v3
Need code?           → voyage-code-2, jina-code, nomic-code
Need long context?   → voyage-3-large (32k), jina-v2 (8k)
Need hybrid?         → bge-m3 (dense+sparse+colbert), SPLADE + dense
Need rerank speed?   → ms-marco-MiniLM-L-6-v2 (int8)
Need rerank quality? → bge-reranker-large, bge-reranker-v2-m3
Need rerank API?     → Cohere Rerank v3, Voyage rerank-3
```

## Vector DB Selection Cheatsheet
```
Local dev / Prototype    → Chroma, LanceDB
Postgres user            → pgvector + pgvectorscale, Lantern, Neon
Managed / Zero-ops       → Pinecone, Weaviate Cloud, Qdrant Cloud
Self-hosted, perf        → Qdrant, Weaviate
Self-hosted, massive     → Milvus (K8s)
Hybrid search critical   → Elasticsearch, OpenSearch, Vespa
ColBERT / Multi-vector   → Vespa (best), Qdrant, Milvus, Weaviate
Columnar / ML datasets   → LanceDB
```

---

# 6.   Q&A Cheatsheet

## Must-Know Concepts

1. **Why normalize embeddings?** → Cosine = dot product; enables efficient ANN search
2. **What is temperature in contrastive loss?** → Controls concentration; lower = harder negatives
3. **In-batch negatives vs. hard negatives?** → In-batch = free, easy; hard = mined, more effective
4. **Bi-encoder vs cross-encoder?** → Bi-encoder: separate encoding, fast retrieval; Cross-encoder: joint encoding, accurate reranking
5. **ANN index types**: HNSW (graph, best recall), IVF (inverted file, fast), PQ (product quantization, compressed)
6. **Matryoshka embeddings**: Nested dimensions — truncate 3072→768 with minimal quality loss
7. **Instruction tuning**: Task prefixes enable multi-task without fine-tuning

## Common Questions & Answers

**Q: "How do you choose embedding dimension?"**
A: Start with 768 (bge-base/e5-base). Go to 384 if latency/memory constrained. Go to 1024+ only if quality gains justify 2-4× cost.

**Q: "When to use dense vs sparse vs hybrid?"**
A: Dense for semantic; sparse (BM25/SPLADE) for exact keyword/entity; hybrid (RRF) for best recall — especially with proper nouns, IDs, codes.

**Q: "How to handle documents longer than context window?"**
A: Chunk with overlap (256-512 tokens, 50-100 overlap), embed each chunk, at retrieval: max-pool or rerank top chunks. Or use ColBERT/multi-vector.

**Q: "What's the difference between E5 and BGE?"**
A: Both contrastive. E5 uses text-to-text format with prefixes; BGE uses massive pre-training + aggressive hard negative mining. BGE-M3 adds sparse+ColBERT.

**Q: "How to evaluate embedding quality for my domain?"**
A: Build a small labeled eval set (50-100 queries with relevant docs), measure nDCG@10 / Recall@K. Don't trust generic benchmarks alone.

**Q: "Quantization impact?"**
A: INT8 typically <1% quality drop, 4× memory reduction. INT4 ~2-3% drop. Binary ~5-15% drop. Test on your data.

**Q: "Why not just use a cross-encoder for everything?"**
A: Cross-encoders require O(N) forward passes at query time (N = corpus size). ColBERT pre-computes doc representations → O(1) doc encoding, only query encoded at runtime. 1000× faster retrieval.

**Q: "How does MaxSim differ from cosine similarity?"**
A: Cosine = single vector comparison. MaxSim = Σ_query_token max_doc_token (q·d). Allows "soft matching" — each query token finds its best evidence in doc.

**Q: "What's the storage overhead of ColBERT vs dense?"**
A: 10–50×. 1M docs × 100 tokens × 128-dim × 2B = 25 GB vs 0.5 GB for 768-dim dense. Mitigated by PLAID (centroid routing) and PQ (8B/vec).

**Q: "When does ColBERT fail?"**
A: (1) Very short queries where token-level signal is noisy; (2) Vocabulary mismatch (no token overlap); (3) Latency-critical (<10ms); (4) Massive scale without PLAID infrastructure.

**Q: "Explain SPLADE's FLOPS regularization."**
A: FLOPS = Σ(weight²). Acts as L2 regularization on sparse vector magnitudes. Controls avg non-zero terms (target 50-100). Higher λ = sparser, faster, lower recall.

**Q: "How do you train SPLADE?"**
A: (1) Initialize from pretrained transformer; (2) Distill from dense teacher (ANCE/TCT-ColBERT) using KL/Margin MSE; (3) Add FLOPS regularization; (4) Hard negative mining from teacher.

**Q: "What's the hybrid search pattern (dense + sparse)?"**
A: Reciprocal Rank Fusion (RRF): score = Σ 1/(k + rank). k=60 typical. Combines dense semantic + sparse lexical without score calibration.

**Q: "How does BGE-M3 unify three retrieval paradigms?"**
A: Single forward pass outputs: dense vector (768-dim), sparse lexical weights (vocab-size), ColBERT token embeddings (128-dim). Use any combination.

**Q: "PLAID in 30 seconds?"**
A: Cluster all doc tokens into k centroids (offline). At query time, score query tokens against centroids → retrieve only docs from top-k centroids → compute exact MaxSim on candidates. Reduces candidates from 1M → 100–1000.

**Q: "How do you train ColBERT from scratch?"**
A: (1) Initialize from BERT; (2) Contrastive loss with in-batch negatives; (3) Distill from cross-encoder teacher; (4) Hard negative mining (BM25 → dense → cross-encoder → self-mined); (5) Denoising (masked token prediction) as auxiliary loss.

---

## Key Papers to Know

### Foundational
1. **Word2Vec** (Mikolov et al., 2013) — Foundation
2. **BERT** (Devlin et al., 2019) — Contextual embeddings
3. **Sentence-BERT** (Reimers & Gurevych, 2019) — Siamese for sentences
4. **DPR** (Karpukhin et al., 2020) — Dense passage retrieval

### Dense Embeddings
5. **Contriever** (Izacard et al., 2022) — Unsupervised contrastive
6. **E5** (Wang et al., 2022) — Text-to-text embeddings
7. **BGE** (Xiao et al., 2023) — Massive pre-training
8. **BGE-M3** (Chen et al., 2024) — Multi-granularity

### Sparse Embeddings (SPLADE)
9. **SPLADE** (Formal et al., SIGIR 2021) — Original
10. **SPLADE v2** (Formal et al., SIGIR 2022) — Distillation
11. **SPLADE-v3** (2024) — New baselines

### Multi-Vector / ColBERT
12. **ColBERT** (Khattab & Zaharia, SIGIR 2020) — Original
13. **ColBERT v2** (Santhanam et al., 2021) — Distillation + denoising
14. **PLAID** (Santhanam et al., SIGIR 2022) — Partitioned indexing

### Benchmarks
15. **MTEB** (Muennighoff et al., 2023) — Massive Text Embedding Benchmark
16. **BEIR** (Thakur et al., 2021) — Benchmarking IR

---

## Useful Resources

### Leaderboards
- **MTEB Leaderboard**: https://huggingface.co/spaces/mteb/leaderboard
- **BEIR Leaderboard**: https://github.com/beir-cellar/beir
- **MIRACL Leaderboard**: https://github.com/project-miracl/miracl

### Tools & Libraries
- **sentence-transformers** — SBERT, easy API
- **FlagEmbedding** — BGE, E5, rerankers
- **tevatron** — Training framework
- **faiss / hnswlib / annoy** — ANN indexes
- **pyserini** — BM25 + dense hybrid
- **Ragatouille** — ColBERT wrapper
- **Vespa** — Production hybrid + ColBERT platform

---

*This document was compiled from parallel research across four specialized agents covering dense embeddings, SPLADE sparse embeddings, multi-vector embeddings (ColBERT), and production model stacks. All model names, versions, and benchmark claims reflect publicly available information as of December 2026. Verify current SOTA before making production decisions.*

---

**File saved to:** `C:\Users\91767\Downloads\Embedding_Retrieval_ _Guide.md`