from transformers import MarianMTModel, MarianTokenizer, pipeline

# ---- Summarizer ----
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
    min_length=5,
    max_length=30,
    do_sample=False
)

def summarize_text(text):
    summary = summarizer(text, max_length=30, min_length=5, do_sample=False)
    return summary[0]["summary_text"]

# ---- Translator (English → Hindi) ----
import torch

# Force model to load on CPU with real tensors
model = MarianMTModel.from_pretrained(model_name, torch_dtype=torch.float32).to("cpu")

def translate(text):
    tokens = tokenizer(text, return_tensors="pt", padding=True).to("cpu")
    translated = model.generate(**tokens)
    return tokenizer.decode(translated[0], skip_special_tokens=True)

# ---- Main test ----
if __name__ == "__main__":
    english_text = input("Enter English text: ").strip()
    print("\n📌 Original English Text:\n", english_text)

    if len(english_text.split()) > 12:   # ✅ summarization only for long text
        summary = summarize_text(english_text)
        print("\n📄 Summary in English:\n", summary)
        hindi_translation = translate(summary)
    else:
        print("\n📄 Skipping summarization (text too short).")
        hindi_translation = translate(english_text)

    print("\n🌐 Hindi Translation:\n", hindi_translation)
