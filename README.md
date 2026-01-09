# Week 9 — Day 1: Embeddings & Representation

## Goal
Understand and implement foundational embedding methods that show up everywhere in NLP/retrieval:
- co-occurrence matrices
- PMI / PPMI
- low-rank embeddings via SVD
- skip-gram with negative sampling (Word2Vec-style)

## Outcome
By the end you will be able to:
- Build a word vocabulary from a corpus and handle OOV
- Construct a co-occurrence matrix with a configurable context window
- Compute PPMI and explain why it helps
- Produce dense word embeddings from PPMI via truncated SVD
- Train a tiny skip-gram negative-sampling model in NumPy
- Evaluate embeddings with cosine similarity + small analogy tests

## How to Start
Open:
- `embed_student_lab.ipynb`

Run cells top-to-bottom.

## Lab Rules
- Offline-only.
- No hardcoded outputs.
- Deterministic RNG.
- Use `check()` to enforce invariants.

## Out of Scope
- Full GloVe optimization
- Contextual embeddings (ELMo/BERT)
- Large-scale training tricks (subsampling, dynamic windows)

## Dataset + Why
We use a small built-in corpus (handwritten sentences) to keep everything runnable offline.

---

## Sections / Tasks

### 0 — Tokenization + Vocabulary
- Tokenize sentences
- Build a vocabulary with `min_count` and an `UNK` token

### 1 — Co-occurrence
- Build `C[i, j]` counts for (target, context)
- Verify symmetry options and window-size effects

### 2 — PMI / PPMI
- Implement PMI and positive PMI (PPMI)
- Discuss why raw co-occurrence is biased toward frequent words

### 3 — SVD embeddings
- Compute embeddings `E = U_k * sqrt(S_k)` from PPMI
- Evaluate with cosine similarity (nearest neighbors)

### 4 — Skip-gram with Negative Sampling
- Create (center, context) training pairs
- Implement negative sampling distribution
- Train embeddings with NumPy SGD

### 5 — Evaluation
- Similarity queries
- Tiny analogy checks (e.g., `king - man + woman ≈ queen` in toy corpora)

---

## Checkpoint Questions
1. Why does PMI downweight frequent words?
2. What are the tradeoffs between SVD embeddings and skip-gram embeddings?
3. What does negative sampling approximate?
4. Why is cosine similarity typically used with embeddings?

## Interview Angles / Gotchas
- Leakage: building vocab on test vs train.
- Numerical stability in PMI (log(0)).
- Memory: co-occurrence is sparse in real systems.
- Embedding evaluation is tricky; nearest neighbors can be misleading.

## Submission Expectations
- Completed notebook
- Short answers to checkpoint questions

## Stretch Problems
- Add subsampling of frequent words.
- Try different context windows and compare neighbors.
- Implement a simple document embedding by averaging word vectors and run retrieval.
