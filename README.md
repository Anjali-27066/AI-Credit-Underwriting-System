# AI Credit Underwriting System

An AI-powered credit underwriting application built with Python and Streamlit to evaluate loan applications using machine learning, document verification, and automated decision workflows.

## Overview

The system collects applicant and loan information, extracts details from uploaded documents using OCR, evaluates credit risk using a machine learning model, and generates an underwriting decision. It also includes a loan policy chatbot powered by Retrieval-Augmented Generation (RAG).

## Features

- **Loan Application:** Collect applicant details, income, employment information, CIBIL score, loan amount, and loan tenure.
- **Document Processing:** Extract text from uploaded PDF and image documents using Tesseract OCR.
- **Document Verification:** Compare extracted information against applicant-provided details and flag mismatches for review.
- **Credit Risk Prediction:** Use a trained Gradient Boosting model to predict credit risk.
- **Automated Decision Workflow:** Process verification, risk assessment, and decision stages using LangGraph.
- **Loan Policy Chatbot:** Retrieve relevant loan policy information using embeddings and FAISS vector search.
- **EMI Calculator:** Calculate estimated monthly loan installments.
- **Interactive Dashboard:** Display applicant verification, risk assessment, and decision results.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| UI | Streamlit |
| Machine Learning | Scikit-learn, Gradient Boosting |
| AI Workflow | LangChain, LangGraph |
| Vector Search | FAISS |
| Document OCR | Tesseract, Pytesseract |
| PDF Processing | pdf2image, Poppler |
| Data Processing | Pandas, NumPy |

## System Workflow

1. Enter applicant and loan details.
2. Upload supporting documents.
3. Extract document text using OCR.
4. Verify applicant information against extracted details.
5. Predict credit risk using the trained ML model.
6. Process the results through the LangGraph underwriting workflow.
7. Display the final decision and supporting information.
8. Use the loan policy chatbot to query policy documents.

## Project Structure

```text
AI-Credit-Underwriting-System/
│
├── app.py
├── train_model.py
├── create_faiss.py
├── rag_helper.py
├── underwriting_graph.py
├── credit_model.pkl
├── feature_columns.pkl
├── loan_policies.txt
├── loan_faiss/
│   ├── index.faiss
│   └── index.pkl
├── requirements.txt
├── packages.txt
└── .gitignore
```

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Anjali-27066/AI-Credit-Underwriting-System.git
cd AI-Credit-Underwriting-System
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install OCR dependencies

Install Tesseract OCR and Poppler for PDF text extraction. Configure their executable paths according to your operating system.

### 5. Run the application

```bash
streamlit run app.py
```

## Disclaimer

This project is developed for educational and demonstration purposes. Credit risk predictions and underwriting decisions are simulated and should not be used as the sole basis for real-world financial decisions.

## Future Improvements

- Deploy the application to a cloud platform.
- Improve model evaluation and validation.
- Add explainability for credit risk predictions.
- Enhance document verification and fraud detection.
- Improve handling of OCR errors and low-confidence extractions.
