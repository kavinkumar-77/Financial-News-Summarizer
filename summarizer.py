import torch
from transformers import pipeline
import nltk
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

# Download the sentence splitter package
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

class FinancialSummarizer:
    def __init__(self):
        # 1. Load the Abstractive Deep Learning Model
        self.model_name = "facebook/bart-large-cnn"
        print(f"Initializing {self.model_name}...")
        device = 0 if torch.cuda.is_available() else -1
        self.summarizer = pipeline("text-generation", model=self.model_name, device=device)

    def abstractive_summary(self, text):
        """Generates a summary by rewriting the text (Deep Learning)."""
        result = self.summarizer(text, max_new_tokens=150, min_new_tokens=40, do_sample=False)
        return result[0]['generated_text']

    def extractive_summary(self, text, num_sentences=3):
        """Generates a summary by ranking and extracting the most important existing sentences."""
        # Split text into sentences
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text

        # Convert sentences to TF-IDF vectors (Semantic representation)
        vectorizer = TfidfVectorizer(stop_words='english')
        sentence_vectors = vectorizer.fit_transform(sentences)

        # Calculate semantic similarity between all sentences
        similarity_matrix = cosine_similarity(sentence_vectors)

        # Use PageRank algorithm to rank sentences (TextRank)
        nx_graph = nx.from_numpy_array(similarity_matrix)
        scores = nx.pagerank(nx_graph)

        # Sort sentences by their score and pick the top ones
        ranked_sentences = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
        
        # Re-order the top sentences chronologically
        top_sentences = [ranked_sentences[i][1] for i in range(num_sentences)]
        return " ".join(top_sentences)

if __name__ == "__main__":
    engine = FinancialSummarizer()
    print("Engine loaded successfully with both Abstractive and Extractive methods!")