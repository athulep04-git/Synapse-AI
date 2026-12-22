# Synapse AI

**An Integrated AI Platform for Document Intelligence, Natural Language Processing, Retrieval-Augmented Generation and Computer Vision.**

Synapse AI is a Streamlit-based application that brings together four AI Engineering mini-projects into a single platform. It demonstrates the practical implementation of OCR, Machine Learning, Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), and Computer Vision.

## Features

### 1. Smart Document Reader
- Upload PDF documents and images.
- Extract text using Tesseract and EasyOCR.
- Apply OpenCV-based image preprocessing.
- Compare OCR results across two preprocessing pipelines.
- Extract important information and fields from documents.

### 2. Customer Feedback Intelligence
- Analyze customer feedback sentiment.
- Classify feedback into different categories.
- Use a Transformer-based sentiment analysis model.
- Use a trained Machine Learning model for category prediction.
- Analyze individual feedback and process CSV files in batches.

### 3. Intelligent Document QA Assistant
- Upload PDF and text documents.
- Split documents into smaller text chunks.
- Generate semantic embeddings.
- Retrieve relevant information using FAISS semantic search or BM25 keyword search.
- Generate context-based answers using a question-answering model.

### 4. Smart Object Detection
- Upload images or capture images using a camera.
- Apply OpenCV image preprocessing.
- Perform contour-based detection.
- Detect objects using YOLOv8.
- Display annotated images, detected object counts and inference time.

## Technology Stack

- **Programming Language:** Python
- **Application Framework:** Streamlit
- **Computer Vision:** OpenCV, YOLOv8
- **OCR:** Tesseract, EasyOCR
- **Machine Learning:** Scikit-learn
- **Deep Learning & NLP:** PyTorch, Transformers, Hugging Face
- **RAG:** Sentence Transformers, FAISS, BM25
- **Document Processing:** PyMuPDF
- **Data Processing:** NumPy, Pandas

## Project Structure

```text
Synapse_AI/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── pages/
│   ├── 1_Smart_Document_Reader.py
│   ├── 2_Customer_Feedback.py
│   ├── 3_Intelligent_Document_QA.py
│   └── 4_Smart_Object_Detection.py
│
├── modules/
│   ├── document/
│   ├── feedback/
│   ├── rag/
│   └── vision/
│
├── models/
│   ├── feedback/
│   └── vision/
│
├── data/
└── results/
```

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Tesseract OCR installed on your system

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Synapse_AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Tesseract OCR

Install Tesseract OCR and ensure its executable path matches the path configured in `config.py`.

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Notes

- The application is configured to use CPU execution for compatibility and stability.
- Some Hugging Face models may be downloaded automatically during the first run.
- Tesseract OCR must be installed separately.
- Required trained model files are stored in the `models/` directory.
- Avoid committing private documents, personal data or sensitive information to the repository.

## Project Status

Synapse AI is a consolidated implementation of four AI Engineering mini-projects within a single Streamlit application.

Future development will focus on improving integration between the modules, enhancing usability and expanding the platform's AI capabilities.

## Author

Developed as an AI Engineering mini-project.