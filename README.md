# Campus FAQ RAG chatbot

A Streamlit chatbot for an original 20-row FAQ dataset about Northfield, a fictional college. Answers come from individual dataset records and cite the source row. The data is provided for demonstration and can be reused.

## Run locally

Use Python 3.11 or 3.12. The first run downloads about 3.3 GB of model weights. Inference runs on CPU and needs neither an API key nor a hosted LLM account.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

```bash
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Try *When does the campus library open?* and *What is the annual tuition fee?*

## How it works

1. **Load and clean.** Pandas reads the CSV or a JSON array of records, trims whitespace, removes incomplete rows, and drops duplicate question/answer pairs. Unique record IDs identify the citations.
2. **Embed and index.** Sentence Transformers embeds each question and answer as one record. FAISS searches L2-normalized vectors with inner product to obtain cosine similarity.
3. **Retrieve and check relevance.** The question embedding retrieves the top four rows. An MS MARCO cross-encoder scores each question against the retrieved answer text. Only rows with cosine similarity of at least 0.30 and a relevance logit of at least −3.0 reach the generator. These cutoffs are calibrated to the sample data. If the question names a weekday or weekend, the answer must explicitly cover that day or period.
4. **Generate.** Hugging Face Transformers runs Qwen2.5-1.5B-Instruct locally and asks it to select one row ID, or refuse, given only the question and eligible rows.
5. **Validate and display.** A returned ID must be in the eligible set. The chatbot renders the answer directly from that row and shows the citation and similarity score. When no eligible row is selected, it says “I could not find this information in the provided dataset.”

This is single-record QA. Conversation history is visible in the UI, and each question is retrieved independently. The exact source text prevents invented wording. A model can still select a related row that fails to answer the question, so the test report checks source relevance as well as answer text.

To try your own dataset, point the `RAG_DATASET_PATH` environment variable at a UTF-8 CSV or JSON file containing `id`, `topic`, `question`, and `answer`. Use unique IDs such as `FAQ-01`. For offline use after download, local model directories can be configured with `RAG_EMBEDDING_MODEL`, `RAG_RELEVANCE_MODEL`, and `RAG_GENERATION_MODEL`.

## Offline tests

With NumPy and pandas installed, run this from the repository root:

```bash
python -m unittest discover -b
```

These tests check FAQ imports, schedule matching, citation selection and report scoring without downloading model weights. The `-b` flag hides output from passing tests, including a deliberately incorrect citation used to check the scoring logic.

## Evaluation

The full evaluation runs the actual models and overwrites `evaluation/test_report.md`. To add cases, edit [cases.csv](evaluation/cases.csv). For example:

```csv
category,question,expected_source
Factual,What are the library opening hours?,FAQ-01
Unsupported,What is the annual tuition fee?,
```

Keep the trailing comma when you expect a refusal. An empty source field means the chatbot should decline to answer. A missing field stops the run before model loading.

A retrieval hit means the expected FAQ appeared among the top four results. A correct answer also requires the exact answer text and the correct citation. If retrieval succeeds but the answer fails, compare the expected and actual source IDs in the report.

Run `python evaluate.py` to reproduce the [test report](evaluation/test_report.md) against the bundled FAQ dataset. Cases cover factual lookup, paraphrased lookup, unrelated questions, and unsupported questions about topics present in the dataset.

## Screenshots

- [Answer with its dataset citation](screenshots/01-grounded-answer.png)
- [Refusal for an unsupported question](screenshots/02-unsupported-question.png)

## Models

- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for sentence embeddings
- [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) for evidence relevance
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) for answer selection
