import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle


MODEL_PATH = "next_model.h5"        
TOKENIZER_PATH = "tokenizer.pickle"



@st.cache_resource
def load_model_and_tokenizer():

    model = tf.keras.models.load_model(MODEL_PATH)
    input_len = model.input_shape[1]

    # Load tokenizer
    with open(TOKENIZER_PATH, "rb") as handle:
        tokenizer = pickle.load(handle)

    return model, tokenizer, input_len


model, tokenizer, MODEL_INPUT_LEN = load_model_and_tokenizer()


def predict_next_word(text: str) -> str:
    """Return a single next-word prediction for the given text."""
    text = text.strip()
    if not text:
        return ""

    seq = tokenizer.texts_to_sequences([text])[0]

    if len(seq) == 0:
        return ""

    seq = pad_sequences(
        [seq],
        maxlen=MODEL_INPUT_LEN,   
        padding="pre",
        truncating="pre"
    )

    probs = model.predict(seq, verbose=0)
    predicted_id = int(np.argmax(probs, axis=-1)[0])
    return tokenizer.index_word.get(predicted_id, "")




st.title("⚡ Real-time Next Word Prediction (GenAI)")
st.write("Start typing a sentence and the model will suggest the next word.")

user_input = st.text_input(
    "Type here:",
    placeholder="Example: i'm From"
)

next_word = predict_next_word(user_input)

if user_input and next_word:
    st.markdown(f"### 🔮 Predicted next word: **`{next_word}`**")
elif user_input and not next_word:
    st.warning("Model couldn't predict a word for this input (maybe unknown tokens).")
else:
    st.info("Start typing to see predictions.")