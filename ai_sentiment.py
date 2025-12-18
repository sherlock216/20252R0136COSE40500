# Simple sentiment analysis using Hugging Face Transformers

from transformers import pipeline

# Load sentiment-analysis pipeline
classifier = pipeline('sentiment-analysis')
