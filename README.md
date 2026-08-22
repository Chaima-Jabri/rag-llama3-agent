# 🧠 LangChain LLaMA3 PDF QA Agent

A lightweight app that lets you ask natural-language questions about any PDF document using **LLaMA 3**, **LangChain**, **FAISS**, and **Gradio**.

---

## 📌 Features

- 🔍 Loads and processes any PDF
- 📎 Splits content into manageable chunks
- 🧠 Embeds documents using HuggingFace
- 💬 Answers your questions with LLaMA 3 via Ollama
- 🔗 Powered by LangChain’s RetrievalQA and agent tools
- 🖥️ Easy-to-use Gradio interface

---

## 🚀 Quickstart

1. Pull the model with [Ollama](https://ollama.com) (needs to be running locally):
   ```bash
   ollama pull llama3
   ```
2. Install deps:
   ```bash
   pip install -r requirements.txt
   ```
3. Drop your PDF in `data/` and point `PDF_PATH` in `app/config.py` at it (defaults to the sample paper already in there).
4. Run it:
   ```bash
   python main.py
   ```
   Opens a Gradio UI where you can ask questions about the doc.

Chunk size, overlap, embedding model, and LLM model are all in `app/config.py` instead of scattered across files — change them there.

---

## 🩹 Known limitations

- **Chunk boundaries are dumb.** `RecursiveCharacterTextSplitter` splits on character count, not on document structure. If a sentence, table row, or list item straddles a chunk boundary, you get half-context on each side and the retriever has to get lucky to stitch it back together.
- **Structured docs (tables, multi-column layouts, references sections) retrieve badly.** PyPDFLoader flattens everything to plain text per page, so table columns get interleaved and section headers lose their visual separation from body text. Ask a question that depends on table structure and you'll usually get garbage chunks back.
- **No retrieval quality check before the LLM answers** (well, `main.py` now bails early if retrieval comes back completely empty, but a *low-relevance-but-nonempty* result still gets sent to the model, which will happily answer from irrelevant context instead of saying "I don't know").
- **Single-page source doc.** The sample PDF (`data/2507.23751v1-1.pdf`) is a 1-page excerpt of an 18-page paper. Most out-of-scope questions about the full paper will retrieve something anyway (FAISS always returns `k` nearest chunks even if none are actually relevant) — that's most of the reason `eval.py` exists.

---

## 🧪 Evaluation

`eval.py` runs a small fixed set of test questions through the pipeline and checks whether the retrieved chunks actually have anything to do with the question — not just whether the LLM produced an answer.

Relevance is scored with basic keyword overlap between the question and each retrieved chunk (see `word_overlap` in `eval.py`) — no extra embedding calls needed since it's just checking retrieval sanity, not doing semantic scoring. Anything below `RELEVANCE_THRESHOLD` (in `app/config.py`) gets flagged and logged as a **low confidence retrieval**, meaning: the model answered, but the chunks it was given probably didn't support that answer.

Run it:
```bash
python eval.py
```

This writes `eval_results.json` with, per question: the answer, the relevance score, how many chunks came back, and a preview of each chunk. Check the console output for `low confidence retrieval` warnings, or just grep the JSON for `"low_confidence": true`.

It's a sanity check, not a benchmark — good for catching regressions when you change chunk size/overlap or swap the embedding model, not for proving accuracy.
