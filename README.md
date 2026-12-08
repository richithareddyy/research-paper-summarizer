# Research Paper Summarizer

You’re reading a paper and want a quick overview before working through the details, or you have a question about a section you just read. This Streamlit app takes a PDF, pasted text, or DOI/arXiv link and lets you generate summaries, ask follow-up questions, and export notes. The paper’s extracted text stays available while you read the model’s answers, along with any figures and tables found in a PDF. The app’s page title is “Advanced Research Paper Summarizer.”

**Python · Streamlit · Gemini · PyMuPDF**

**App:** https://researchpapersummerizer-3bmsmrmm7glsxfeavslfb6.streamlit.app/ (hosted on Streamlit Community Cloud; after a period without visitors it may ask you to wake it)

PyMuPDF extracts the paper’s contents, and Gemini generates summaries, analyses, answers, comparisons, and study aids. Key terms, citation formatting, and charts are computed without the model. This is a reading aid: generated explanations still need checking against the paper.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Setup notes: [Local run notes in GUIDE](GUIDE.md#local-run-notes).

## What’s included

- **Input:** a PDF, pasted text, a DOI or arXiv ID/URL, or several PDFs to compare.
- **Reading:** five summary styles; methodology, literature-context, future-research, and practical-application analyses; follow-up questions; and chat whose quoted evidence is checked against the paper.
- **Extraction:** figures, tables, references, TF-IDF key terms, citations by year, and a viewer for the extracted text (page by page for PDFs).
- **Study and reuse:** a glossary, flashcards (CSV), APA/MLA/BibTeX citations, and multi-paper comparisons (full, methodology, or results).
- **Export and history:** Markdown, PDF, and JSON exports once you have generated something, and the last 10 papers you generated something for in the session.

Code layout, model input and where your data goes: [Code layout and model input](GUIDE.md#code-layout-and-model-input) · [Where your data goes](GUIDE.md#where-your-data-goes)

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m eval.run --model mock-oracle
```

The tests use a fake Gemini client and make no API calls. `eval/` contains 18 questions over three synthetic papers and one CC BY 4.0 paper (LLaMA, arXiv:2302.13971v1, downloaded on first use). Extraction preserved 12 of the 14 labelled evidence spans; of the two it lost, one was on a scanned page and was flagged, and one was a fraction and was not. The LLaMA labels were drafted with an LLM-based assistant and have not been independently validated. Mock runs check the scoring only; no evaluation has been run with a real model, so there are no accuracy figures.

## Main limits

- There is no text recognition (OCR).
- DOI lookup may return only an abstract, or nothing when neither an open PDF nor an abstract is available.
- A matched quote shows the text is in the paper, not that the answer is right.

Full list: [Limitations and checks](GUIDE.md#limitations-and-checks)

[Configuration, workflow, and technical notes](GUIDE.md)
