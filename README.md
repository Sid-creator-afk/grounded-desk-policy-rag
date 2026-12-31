# Grounded Desk — Policy Question Answering

A retrieval-augmented question answering portfolio project for a fictional support desk. **Python standard library + BM25** retrieves relevant sections from local policy documents. The default offline answer mode extracts evidence directly and cites its source. An optional OpenAI-compatible Chat Completions generator can synthesize an answer from only the retrieved context.

The policies are synthetic. No actual employer, customer or private records are included.

## Quick start (Python 3.10+)

```bash
python rag.py ask "How long do I have to return an unopened item?"
python rag.py ask "How do I escalate a security incident?"
python rag.py ask "what is the weather in London?"
python rag.py evaluate
python -m unittest discover -s tests -v
```

No internet or API key is required for defaults. The terminal output provides source IDs and headings. The third example demonstrates abstention on an unrelated question.

## Data flow

```text
Synthetic policy Markdown
       -> heading-based chunking / stable source IDs
       -> tokenization + BM25 ranking
       -> top-k eligible chunks with relevance threshold
       -> extractive answer (default) OR optional prompted LLM
       -> sources, or abstain if evidence insufficient
```

### Optional generative mode (not necessary to run the demo)

Set credentials in the environment; never commit them.

```bash
export RAG_API_KEY="<your-own-key>"
export RAG_MODEL="<model-you-have-access-to>"
# Only set this if you trust another OpenAI-compatible HTTPS endpoint:
# export RAG_API_BASE="https://api.openai.com/v1"
python rag.py ask --generate "Can a partially used item be returned?"
```

This mode sends the question and retrieved snippets to the configured provider. Use only policies you are authorized to share. It asks the model to cite retrieved chunk IDs, rejects unknown/missing citations, and falls back to evidence-only output when citations are invalid. Citation checks do **not** prove that the model's statements are entailed by the source. Generation is optional and requires a real endpoint; local evaluation measures **retrieval**, not hallucination rates or generation accuracy.

### Why BM25?
For a small, vocabulary-aligned support corpus, sparse keyword ranking is transparent, cheap and easy to debug. It gives greater weight to rare query terms and normalizes repeated terms by document length. Unlike semantic embeddings, it can miss paraphrases with little lexical overlap. A next feature would be hybrid dense retrieval with a reranker and calibrated abstention threshold.

### Evaluation and tests
`eval_questions.json` contains pre-labelled answerable and out-of-scope examples. The evaluation prints hit@k for answerable questions and abstention accuracy for out-of-scope inputs; it is a small smoke evaluation, not a benchmark. Tests check chunk IDs, expected retrieval, no-evidence abstention, citation validation and reproducible mini evaluation.

### Interview walkthrough
1. Show the source policies, explain how stable chunk IDs map to headings, and run a policy question.
2. Change retrieval top-k, demonstrate an unrelated query abstains, and explain threshold precision/recall tradeoffs.
3. Add a new heading to a policy document plus a new labelled question; rerun tests and compare the results.
4. Discuss the optional generation input, prompt-injection risk from retrieved text, evidence-only fallback and why citation presence alone is not verification.
5. Production extension: embeddings + vector DB, access-aware retrieval, chunking experiments, automated evals, tracing, token budgets and redaction. None of these are represented as already implemented.

### Portfolio integrity
This educational implementation was AI-assisted. Review and run it, demonstrate how the algorithm works and add your own feature before calling it your work. Do not claim it is a deployed commercial assistant or that you have verified a live LLM without actually testing it.

## Contents
- `rag.py` — search, answer, optional generation, evaluation CLI
- `policies/` — fictional source documents
- `eval_questions.json` — reference retrieval labels
- `tests/` — local tests
- `.github/workflows/ci.yml` — proposed GitHub Actions test automation
