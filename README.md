# Evidence-Grounded Answer Evaluation

## Motivation

Learners and teachers should be able to practice with quiz questions and find answers grounded in the material they are studying.

## Current scope

The verifier indexes PDFs in PostgreSQL and preserves formulas alongside text, with PDF page and section references. The CLI provides two modes:

- **Quiz** generates one question from the selected PDFs.
- **AnswerFinder** answers one question using evidence from active, ready PDF versions in PostgreSQL.

## Path ahead

Build a chatbot with separate Quiz and AnswerFinder modes that reuse the existing retrieval, question generation, and answering logic.

## Index and publish a PDF

Place a PDF you want to index in the local `source_truth/` directory. Ingestion stages a build and writes a Markdown reconstruction under `outputs/reconstructed/` for review.

```bash
.venv/bin/python -m oqm_verifier ingest Evaluation_of_RAG.pdf
```

Review the reconstruction, then enter the document version ID printed by ingestion to mark that version active and ready.

```bash
read -r -p "Approved document version ID: " version_id
.venv/bin/python -m oqm_verifier publish "$version_id"
```

## AnswerFinder

Give the command a question. It searches every active `READY` version in PostgreSQL and prints a source-grounded answer or an insufficient-evidence message. Add `--cost` to display the estimated API cost.

```bash
.venv/bin/python -m oqm_verifier answer "What does faithfulness measure in RAG evaluation?" --cost
```

## Quiz

Give the command a topic and list the PDFs after a single `--pdf` option. The prototype asks one question based on the selected PDFs.

```bash
.venv/bin/python -m oqm_verifier quiz "RAG evaluation" --pdf Evaluation_of_RAG.pdf Self_RAG.pdf
```
