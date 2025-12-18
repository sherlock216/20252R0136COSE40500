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

scores = []
labels = []
for t in example_texts:
	r = result if t == text else classifier(t)
	scores.append(r[0]['score'] if r[0]['label'] == 'POSITIVE' else -r[0]['score'])
	labels.append(t[:30] + ("..." if len(t) > 30 else ""))

plt.figure(figsize=(8, 4))
plt.barh(labels, scores, color=['green' if s > 0 else 'red' for s in scores])
plt.xlabel('Sentiment Score (positive/negative)')
plt.title('Sentiment Analysis of Example Texts')
plt.tight_layout()
plt.show()

# Save sentiment results to a file
with open('sentiment_results.txt', 'w', encoding='utf-8') as f:
	f.write('Text\tSentiment\tScore\n')
	for t, s in zip(example_texts, scores):
		sentiment = 'POSITIVE' if s > 0 else 'NEGATIVE'
		f.write(f'{t}\t{sentiment}\t{abs(s):.2f}\n')