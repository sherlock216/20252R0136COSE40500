# Simple sentiment analysis using Hugging Face Transformers

from transformers import pipeline

# Load sentiment-analysis pipeline
classifier = pipeline('sentiment-analysis')

# Example text
text = "I love using AI to solve problems."

# Get sentiment
result = classifier(text)