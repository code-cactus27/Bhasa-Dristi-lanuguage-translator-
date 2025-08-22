from transformers import MarianMTModel, MarianTokenizer, pipeline
import torch

# ---- Summarizer (optional for long text) ----
# Comment out if you don't want summarization
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
    min_length=5,
    max_length=30,
    do_sample=False,
    device=-1  # force CPU
)

def summarize_text(text):
    summary = summarizer(text, max_length=30, min_length=5, do_sample=False)
    return summary[0]["summary_text"]

# ---- Translator (English → Hindi) ----
model_name = "Helsinki-NLP/opus-mt-en-hi"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name, torch_dtype=torch.float32).to("cpu")

def translate(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True).to("cpu")
    translated_tokens = model.generate(**inputs)
    return tokenizer.decode(translated_tokens[0], skip_special_tokens=True)

# ---- Main test ----
if __name__ == "__main__":
    english_text = input("Enter English text: ")
    print("\n📌 Original English Text:\n", english_text)

    # ✅ Skip summarization for short text (<10 words)
    if len(english_text.split()) < 10:
        summary = english_text
    else:
        summary = summarize_text(english_text)
        print("\n📄 English Summary:\n", summary)

    hindi_translation = translate(summary)
    print("\n🌐 Hindi Translation:\n", hindi_translation)
