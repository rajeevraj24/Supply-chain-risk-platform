
🤖 Autonomous Supply Chain Risk & Compliance Agent

A full-stack multi-modal supply chain risk management web application built with **FastAPI**, **Streamlit**, **XGBoost**, **PyTorch (ResNet-18)**, **Qdrant**, and **Groq LLM** (`openai/gpt-oss-120b`) for shipment delay scoring, port congestion analysis, and SLA contract clause retrieval.

🏗️ Architecture

```text
supply-chain-risk-platform/
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI entrypoint (/, /assess-risk)
│   ├── agent.py               # 🤖 Orchestrates ML, Vision, RAG & recommendations
│   ├── schemas.py             # Pydantic request/response models
│   ├── ml_model.py            # 🧠 XGBoost tabular delay predictor + scaler handling
│   ├── dl_vision.py           # 👁️ PyTorch ResNet-18 port congestion scorer
│   ├── rag_engine.py          # 📚 Qdrant vector store + SentenceTransformer retrieval
│   └── xgb_supply_model.json  # Saved XGBoost classifier
├── data/
│   ├── supply_chain_data.csv  # Tabular training dataset
│   ├── contracts/
│   │   └── contract_sample.txt
│   └── sample_images/
├── qdrant_storage/            # Local Qdrant persistence (gitignored)
├── frontend.py                # 🧑‍💻 Streamlit UI, image uploader/remover & chat
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes secrets, venv/, caches & local DB
└── README.md                  # This file

```

## ⚡ Quick Start

### 📋 Prerequisites

* Python 3.10+
* `pip`
* A `GROQ_API_KEY`

### 💻 Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create a .env file in the project root
# GROQ_API_KEY="your_groq_api_key"
# BACKEND_URL="[http://127.0.0.1:8000](http://127.0.0.1:8000)"

# 3. Start the FastAPI backend (Terminal 1)
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# 4. Start the Streamlit frontend (Terminal 2)
streamlit run frontend.py

```

* Backend API docs: `http://127.0.0.1:8000/docs`
* Frontend UI: `http://localhost:8501`

## ✨ Features

### 📊 Multi-Modal Risk Scoring

* 🧠 **XGBoost Tabular Engine:** Predicts shipment delay probability from lead time, historical delay rate, order value, port congestion index, and supplier credit score.
* 👁️ **PyTorch Vision Engine:** Scores port imagery congestion using `ResNet-18` with safe handling for missing or removed images.
* 📚 **Qdrant RAG Retrieval:** Indexes vendor contract clauses with `all-MiniLM-L6-v2` and retrieves relevant SLA penalties dynamically.

### 🧑‍💻 Streamlit Console & Contract Intelligence

* 🎛️ **Interactive Controls:** Sliders for shipment/risk parameters, port image upload + **Remove Port Image** reset, and **Run Risk Assessment API**.
* 🧑‍⚖️ **Contract & Document Analysis:** Upload PDF/TXT vendor contracts to extract SLA penalties and late-delivery risks via Groq LLM.

## 🚀 Deployment Notes

1. Push the repository to GitHub (confirm `.env`, `venv/`, and `qdrant_storage/` are not tracked).
2. Host the FastAPI backend (`uvicorn app.main:app --host 0.0.0.0 --port $PORT`) and Streamlit frontend separately, setting `GROQ_API_KEY` and `BACKEND_URL` in environment variables.

## 📁 File Guide

| File | Purpose |
| --- | --- |
| `app/main.py` | FastAPI app exposing `/` and `POST /assess-risk` |
| `app/agent.py` | 🤖 Coordinates ML, Vision, and RAG evaluation and recommendations |
| `app/schemas.py` | Request/response schemas (`ShipmentRequest`, `RiskAssessmentResponse`) |
| `app/ml_model.py` | 🧠 Loads/trains XGBoost model and applies feature scaling |
| `app/dl_vision.py` | 👁️ PyTorch ResNet-18 visual congestion scoring |
| `app/rag_engine.py` | 📚 Qdrant collection setup and semantic SLA clause retrieval |
| `frontend.py` | 🧑‍💻 Streamlit UI, sidebar controls, image removal, and chat client |

