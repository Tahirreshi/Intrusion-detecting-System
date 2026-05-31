# 🛡️ AI-Powered IoT & Network Intrusion Detection System (IDS)

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Framework](https://img.shields.io/badge/Framework-Flask-lightgrey?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![AI Engine](https://img.shields.io/badge/AI-Groq%20%7C%20Llama%203.1-red?logo=meta&logoColor=white)](https://groq.com)
[![RAG Pipeline](https://img.shields.io/badge/RAG-Sentence--Transformers-green)](https://huggingface.co/sentence-transformers)

An advanced, production-grade cybersecurity intelligence dashboard and Network Intrusion Detection System (IDS). This system integrates hybrid machine learning classification models, offline semantic search for threat intelligence (RAG), and real-time LLM-based alert explanations powered by Groq.

---

## 🌟 Key Features

- **Hybrid Detection Engine**:
  - **Supervised Machine Learning**: Utilizes a trained Random Forest Classifier to identify specific, known attack vectors with high precision.
  - **Unsupervised Anomaly Detection**: Falls back to an Isolation Forest algorithm for zero-day threat discovery on numeric network features.
  - **Label-Based Classification**: Directly maps verified test dataset classes.
- **Retrieval-Augmented Generation (RAG) Threat Intel**:
  - Integrates an offline vector index powered by `sentence-transformers/all-MiniLM-L6-v2`.
  - Searches a customizable JSON security knowledge base for threat signatures and indicators.
- **Parallelized AI Explanations**:
  - Automatically queries the Groq API (`llama-3.1-8b-instant`) in parallel using a `ThreadPoolExecutor` to explain detected threat events.
  - Provides risk levels, incident root cause explanations, indicators, and mitigation guidelines.
- **Cybersecurity SOC Chatbot**:
  - A real-time conversational agent capable of answering complex security analysis queries using RAG context.
- **Live Traffic Simulator**:
  - Generates realistic normal network logs as well as DDoS, Port Scan, and Brute Force attack traffic to test and evaluate the detection pipeline.
- **Interactive Security Dashboard**:
  - Built with a modern glassmorphic theme.
  - Features dynamic charts (risk distribution, threat severity ratios, attack categories), detailed tabular logs, alert notifications, and a threat signature manager.

---

## 📁 Repository Structure

```text
Project_Intrusion_Detecting_System/
├── app.py                     # Main Flask application and API endpoints
├── requirements.txt           # Python dependencies
├── .env.example               # Template environment configuration file
├── model/                     # Pre-trained ML models & scaler artifacts
│   ├── model.pkl              # Random Forest classifier
│   ├── scaler.pkl             # StandardScaler artifact
│   └── columns.pkl            # Expected feature columns for predictions
├── templates/                 # Glassmorphic UI templates
│   ├── index.html             # Initial dataset upload landing page
│   └── dashboard.html         # Rich cybersecurity analysis panel
└── utils/                     # Core computational utilities
    ├── detect.py              # ML classification & anomaly detection logic
    ├── preprocess.py          # Data cleaning & normalization routines
    ├── feature_mapper.py      # Dynamic feature matching for CSV/ARFF data
    ├── load_data.py           # Multi-format parser (CSV & ARFF)
    ├── train_model.py         # Pipeline script to train the Random Forest model
    ├── rag.py                 # Semantic Search & Vector Embeddings index
    ├── groq_ai.py             # Groq LLM API integration interface
    └── knowledge_base.json    # Threat signatures & mitigations dataset
```

---

## ⚙️ Installation & Setup

### 1. Clone & Navigate to Workspace
```bash
git clone https://github.com/Tahirreshi/Project_Intrusion_Detecting_System.git
cd Project_Intrusion_Detecting_System
```

### 2. Configure Environment Variables
Copy the template configuration file and enter your Groq API key:
```bash
cp .env.example .env
```
Open `.env` in a text editor and update:
```env
GROQ_API_KEY=your_actual_groq_api_key_here
```

### 3. Set Up Virtual Environment & Dependencies
It is highly recommended to use a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Run the Application
Start the local development server:
```bash
python app.py
```
Open your browser and navigate to `http://127.0.5.1:5001`.

---

## 🚀 Usage Guide

1. **Upload Dataset**: Upload a `.csv` or `.arff` network trace dataset on the homepage.
2. **Analysis Dashboard**: Check detection metrics, threat level indicators, charts, and detailed threat logs.
3. **AI Threat Explanations**: View the "AI Incident Summary" panel where the Llama 3 models breakdown the root causes of the highest-risk alerts.
4. **Interactive Chat**: Use the chatbot widget to ask queries like *"What should I do if a DDoS attack occurs?"* or *"Explain the indicators of brute force."*
5. **Simulate Live Traffic**: Click the **Simulate Live Traffic** action to generate synthetic anomalies and observe real-time classification changes.
6. **Add Custom Signatures**: Use the Signature Manager form to input new threat categories, descriptions, and indicators which are instantly vectorized and searchable by the RAG system.

---

## 🛠️ Tech Stack & Libraries

- **Backend**: Flask
- **Data Engineering**: Pandas, NumPy, SciPy
- **AI & Embeddings**: sentence-transformers (`all-MiniLM-L6-v2`), scikit-learn (`IsolationForest`, `RandomForestClassifier`), joblib
- **GenAI Interface**: Groq SDK (`llama-3.1-8b-instant`)
- **Frontend**: HTML5, Vanilla CSS (Glassmorphism design), Chart.js (Visualization)
