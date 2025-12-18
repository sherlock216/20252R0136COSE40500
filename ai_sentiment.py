# Simple sentiment analysis using Hugging Face Transformers

from transformers import pipeline
import matplotlib.pyplot as plt

# Load sentiment-analysis pipeline
classifier = pipeline('sentiment-analysis')

# Example text
text = "I love using AI to solve problems."

# Get sentiment
result = classifier(text)

print(f"Text: {text}\nSentiment: {result[0]['label']} (score: {result[0]['score']:.2f})")

example_texts = [
	"I love using AI to solve problems!",
	"This is the worst experience ever.",
	"The movie was okay, not great but not bad either.",
	"Absolutely fantastic service!",
	"I am not happy with the results."
]

