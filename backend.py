from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import re
from fuzzywuzzy import fuzz
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json

nltk.download('stopwords', quiet=True)
app = Flask(__name__)
CORS(app)

# Load pre-trained AI detector (e.g., OpenAI detector fine-tune; replace with HuggingFace model)
tokenizer = AutoTokenizer.from_pretrained('roberta-base-openai-detector')
model = AutoModelForSequenceClassification.from_pretrained('roberta-base-openai-detector')

# AIDS domain keywords for relevance check (expand as needed)
AIDS_KEYWORDS = [
    'HIV', 'AIDS', 'antiretroviral', 'CD4 count', 'viral load', 'PrEP', 'PEP',
    'opportunistic infections', 'stigma', 'transmission', 'pandemic'
]

# Sample database of known sources/plagiarized snippets (in production, use DB like SQLite/PostgreSQL)
KNOWN_SOURCES = [
    "HIV treatment involves antiretroviral therapy (ART) to suppress viral load.",
    "AIDS is the advanced stage of HIV infection."
]

stop_words = set(stopwords.words('english'))

def calculate_perplexity(text):
    """AI detection: Low perplexity indicates AI-generated (predictable)."""
    # Simplified perplexity using token log probs (use full GPT for prod)
    tokens = tokenizer(text, return_tensors='pt')
    outputs = model(**tokens, output_hidden_states=True)
    perplexity = torch.exp(-torch.mean(outputs.logits))
    return perplexity.item()

def calculate_burstiness(text):
    """AI detection: Low burstiness (sentence variation) flags AI."""
    sentences = re.split(r'[.!?]+', text)
    perplexities = [calculate_perplexity(sent) for sent in sentences if sent.strip()]
    if len(perplexities) < 2:
        return 0.0
    variance = np.var(perplexities)
    return variance  # High variance = human-like burstiness

def check_plagiarism(text):
    """Fuzzy similarity against known sources."""
    vectorizer = TfidfVectorizer(stop_words=list(stop_words))
    tfidf_matrix = vectorizer.fit_transform([text] + KNOWN_SOURCES)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
    max_sim = max(similarities) if similarities.size > 0 else 0
    return max_sim > 0.8  # Threshold for flag

def validate_citations(text):
    """Check for proper citations (APA/MLA style regex)."""
    citation_pattern = r'\[\d+\]|\(\s*[A-Za-z]?\.?[A-Za-z]+\s*,?\s*\d{4}\)'
    citations = re.findall(citation_pattern, text)
    missing_cites = len(re.findall(r'\b(cite|source|according to|research shows)\b', text.lower())) > 0 and len(citations) == 0
    return {'has_citations': bool(citations), 'issues': missing_cites}

def aids_domain_relevance(text):
    """Score relevance to AIDS domain."""
    words = re.findall(r'\b\w+\b', text.lower())
    keyword_hits = sum(1 for word in words if word in AIDS_KEYWORDS)
    total_words = len(words)
    return (keyword_hits / total_words) if total_words > 0 else 0

@app.route('/analyze', methods=['POST'])
def analyze_content():
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    # Compute metrics
    perplexity = calculate_perplexity(text)
    burstiness = calculate_burstiness(text)
    is_ai = perplexity < 10.0 and burstiness < 5.0  # Tunable thresholds [web:3]
    plagiarized = check_plagiarism(text)
    citations = validate_citations(text)
    relevance = aids_domain_relevance(text)
    
    result = {
        'ai_probability': float(perplexity / 20),  # Normalize 0-1
        'is_ai_generated': is_ai,
        'plagiarism_detected': plagiarized,
        'citation_status': citations,
        'aids_relevance_score': relevance * 100,  # Percentage
        'recommendation': 'Verify sources manually' if plagiarized or not citations['has_citations'] else 'Authentic'
    }
    
    return jsonify(result)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'Backend ready for AIDS content verification'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
