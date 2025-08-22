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
    filename = "user_output.mp3"
    tts.save(filename)
    playsound(filename)

# -------- MAIN --------
if __name__ == "__main__":
    print("\n📝 Welcome to Bhasha Drishti - User Input Demo")
    
    # Ask for user input
    text = input("\n✍️ Please type/paste your English text:\n")

    print("\n📌 Original English Text:\n", text)

    # Decide whether to summarize or not
    word_count = len(text.split())
    if word_count < 30:
        summary = text  # no summarization, keep original
        print("\n📄 Skipping summarization (text too short).")
    else:
        summary = summarize_text(text)
        print("\n📄 Summary in English:\n", summary)

    # Translate
    translated = translate_text(summary)
    print("\n🌐 Translated Text in Hindi:\n", translated)

    # Speak
    print("\n🔊 Speaking Hindi Text...")
    speak(translated, lang="hi")
