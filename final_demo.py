from transformers import MarianMTModel, MarianTokenizer, pipeline
from gtts import gTTS
from playsound import playsound

# 1. Translation (English → Hindi)
def translate_text(text):
    model_name = "Helsinki-NLP/opus-mt-en-hi"
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)

    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    translated = model.generate(**inputs)
    return tokenizer.decode(translated[0], skip_special_tokens=True)

# 2. Summarization (English)
def summarize_text(text):
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    summary = summarizer(text, max_length=50, min_length=10, do_sample=False)
    return summary[0]['summary_text']

# 3. Text-to-Speech (Hindi)
def speak(text, lang="hi"):
    tts = gTTS(text=text, lang=lang)
    filename = "output.mp3"
    tts.save(filename)
    playsound(filename)

# -------- MAIN --------
if __name__ == "__main__":
    text = """Artificial Intelligence is transforming many industries.
              It enables machines to learn, reason, and make decisions.
              From healthcare to finance, AI applications are improving efficiency."""
    
    print("\nOriginal English Text:\n", text)

    summary = summarize_text(text)
    print("\nSummary in English:\n", summary)

    translated = translate_text(summary)
    print("\nTranslated Summary in Hindi:\n", translated)

    print("\n🔊 Speaking Hindi Summary...")
    speak(translated, lang="hi")
