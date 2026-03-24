# 📈 Financial News Summarizer

An advanced Natural Language Processing (NLP) web application built with Streamlit that provides both **Extractive** and **Abstractive** summarization for financial articles, earnings reports, and contract snippets.

## ✨ Features

- **Abstractive Summarization**: Uses Deep Learning (`facebook/bart-large-cnn` model via Hugging Face Transformers) to comprehend text and rewrite it into a short, concise executive summary.
- **Extractive Summarization**: Uses a classical NLP approach (TF-IDF & PageRank algorithm, similar to Bloomberg style sentence ranking) to extract the most critical sentences directly from the original text.
- **Interactive UI**: Clean, modern Streamlit interface with customizable settings (e.g., dynamically adjust the number of extracted sentences).
- **Document Metrics**: Compares word counts between the original document and the final summary, dynamically displaying the overall text reduction percentage.

## 🛠️ Technology Stack

- **Frontend/UI**: [Streamlit](https://streamlit.io/)
- **Deep Learning/NLP Models**: [PyTorch](https://pytorch.org/), [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- **Text Processing & Graph Algorithms**: [NLTK](https://www.nltk.org/), [Scikit-Learn](https://scikit-learn.org/), [NetworkX](https://networkx.org/)

## 🚀 Getting Started

### Prerequisites

Make sure you have Python 3.8+ installed. It is highly recommended to use a virtual environment.

### 1. Clone the repository

```bash
git clone https://github.com/kavinkumar-77/Financial-News-Summarizer.git
cd Financial-News-Summarizer
```

### 2. Create and activate a Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

Install the required libraries to run the pipeline:
```bash
pip install streamlit torch transformers nltk scikit-learn networkx
```

### 4. Run the Application

```bash
streamlit run app.py
```
> **Note:** The first time you run the application, it will download the necessary Hugging Face model (`bart-large-cnn`) and NLTK 'punkt' dataset, which may take a few moments depending on your internet connection.

## 🧠 How it Works

1. **Input text**: Paste your financial documents or long articles into the provided text area.
2. **Select Method**:
   - **Extractive**: Ranks sentences based on semantic similarity (Cosine Similarity on TF-IDF vectors) and uses a graph-based PageRank structure to extract the most relevant sentences.
   - **Abstractive**: Passes the text into a fine-tuned Transformer model generation pipeline to produce novel, human-like summaries.
3. **Generate**: Click the "Generate Executive Summary" button to run the NLP pipeline and view the AI analysis.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to fork the repository and submit a pull request.
