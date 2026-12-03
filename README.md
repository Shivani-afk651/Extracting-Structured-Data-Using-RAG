# Extracting-Structured-Data-Using-RAG
AI-powered PDF workspace using RAG, Gemini embeddings, and NumPy cosine similarity to extract structured invoice tables and page-cited Q&amp;A into Excel/CSV.
# 📄 PDF AI Studio — Structured Data Extraction using RAG

An intelligent document workspace built with **Python**, **Streamlit**, and the **Google Gemini API** that transforms unstructured PDFs and invoices into structured, analytics-ready Excel and CSV datasets using **Retrieval-Augmented Generation (RAG)**.

---

## ✨ Key Features

* **Grounded Document Q&A (`Ask PDF`):** Retrieves relevant passages using semantic vector search and generates answers strictly grounded in the uploaded PDF with page citations, additional general context, and adjustable explanation levels (*Very simple*, *Simple*, *Detailed*).
* **Automated Invoice Extraction:** Parses multi-page vendor invoices into structured tables using LLM **JSON-mode** outputs, runs automated mathematical reconciliation (`Subtotal + Tax == Grand Total`), and flags discrepancies (`OK` vs `CHECK`).
* **Custom Field Extraction:** Extracts user-defined fields (single record or multi-row tables) into clean DataFrames without guessing missing values.
* **Analytics-Ready Excel & CSV Export:** Exports multi-sheet `.xlsx` workbooks (`Invoices` summary tab + `Line items` detail tab) formatted with `openpyxl` auto-sizing and frozen headers for immediate visualization in Excel, Power BI, or Tableau.
* **MD5 Local Caching:** Fingerprints uploaded PDFs using MD5 hashing (`hashlib`) and caches parsed chunks and vector indices locally (`pickle`) to eliminate redundant API calls and speed up repeat queries.

---

## 🛠️ Tech Stack

* **Frontend / UI:** Streamlit (Custom Dark Theme CSS)
* **LLM & Embeddings:** Google GenAI SDK (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
* **PDF Parsing:** `pdfplumber`
* **Vector Math & Retrieval:** `NumPy` (Cosine Similarity with $\ge 0.35$ relevance threshold)
* **Data Manipulation & Export:** `Pandas`, `OpenPyXL`

---

## ⚙️ Architecture Workflow

1. **Ingestion & Chunking:** `pdfplumber` extracts text page-by-page and splits it into overlapping ~1,500-character chunks (150-character overlap) to preserve context across boundaries.
2. **Fingerprinting & Caching:** Generates an MD5 hash of the PDF bytes to cache parsed chunks and vector embeddings locally.
3. **Semantic Retrieval:** Converts user queries into vectors and computes NumPy cosine similarity against document vectors, filtering out chunks below the `0.35` relevance threshold to prevent hallucinations.
4. **Structured Generation & Validation:** Uses Gemini JSON-mode to extract invoice headers and line items, validates totals mathematically, and exports structured tables.

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/pdf-ai-studio.git](https://github.com/your-username/pdf-ai-studio.git)
cd pdf-ai-studio
