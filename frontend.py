import streamlit as st
from gtts import gTTS
from transformers import MarianMTModel, MarianTokenizer

# --- Page Config ---
st.set_page_config(
    page_title="Bhasha Drishti",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for styling ---
st.markdown(
    """
    <style>
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        height: 40px;
        width: 150px;
        border-radius: 10px;
        border: none;
        font-size: 16px;
        font-weight: bold;
    }
    .stTextArea>div>div>textarea {
        font-size: 16px;
    }
    .stExpanderHeader {
        font-weight: bold;
        color: #4CAF50;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Title and Instructions ---
st.title("🌐 Bhasha Drishti - English to Hindi Translator")
st.write("Translate English text into Hindi with optional summarization for long texts. Paste your text or upload a file.")

# --- Translator ---
model_name = "Helsinki-NLP/opus-mt-en-hi"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name).to("cpu")

# --- Input Section ---
user_input = st.text_area("Enter English text here:", height=150)

# Optional file upload
uploaded_file = st.file_uploader("Or upload a text file (.txt)", type=["txt"])
if uploaded_file is not None:
    user_input = uploaded_file.read().decode("utf-8")

st.markdown("---")

if st.button("Translate"):
    if user_input.strip() != "":
        # Decide if summarization is needed
        if len(user_input.split()) < 10:
            summary = user_input
            st.info("Text too short, skipping summarization.")
        else:
            # For CPU, skip actual summarization
            summary = user_input  

        # Translation
        inputs = tokenizer(summary, return_tensors="pt", padding=True).to("cpu")
        model = model.to("cpu")
        translated_tokens = model.generate(**inputs)
        translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)

        # --- Display Outputs in Cards ---
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📌 Original Text")
            st.write(user_input)

            if summary != user_input:
                with st.expander("📄 English Summary"):
                    st.write(summary)

        with col2:
            st.markdown("### 🌐 Hindi Translation")
            st.write(translated_text)

            # Text-to-Speech
            tts = gTTS(translated_text, lang="hi")
            audio_file = "output.mp3"
            tts.save(audio_file)
            st.audio(audio_file, format="audio/mp3")

            # Download button
            with open(audio_file, "rb") as f:
                st.download_button(
                    label="⬇️ Download Audio",
                    data=f,
                    file_name="translation.mp3",
                    mime="audio/mp3"
                )
    else:
        st.warning("⚠️ Please enter some text!")

st.markdown("---")
st.write("Made with ❤️ using Streamlit & Transformers")
