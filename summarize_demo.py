from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# A much longer text
text = """
Artificial Intelligence is rapidly transforming the world. It allows machines and software to perform tasks
that usually require human intelligence, such as problem solving, understanding language, and recognizing images.
AI is now being applied in healthcare to help doctors diagnose diseases faster and more accurately,
in finance to detect fraud and manage investments, in education to personalize learning,
and in government to make services more efficient. However, AI also raises important ethical concerns,
such as job loss, bias in decision making, and privacy issues.
"""

summary = summarizer(text, max_length=50, min_length=15, do_sample=False)
print("Original:", text)
print("Summary:", summary[0]['summary_text'])
