"""Streamlit web interface. Run with: streamlit run app.py"""
import streamlit as st

from chatbot import MAX_LENGTH, Chatbot

st.set_page_config(page_title="Intelligent AI Chatbot", page_icon="💬")


@st.cache_resource
def load_bot():
    return Chatbot()


st.title("Intelligent AI Chatbot")
st.caption("An intent-based chatbot built with Python, NLP and machine learning.")

with st.sidebar:
    st.header("About")
    st.write("Ask about study, exams, Python, programming, AI, technology, "
             "science facts, healthy habits or jokes.")
    st.info("My knowledge is limited to my training data. "
            "I am not a general-purpose LLM.")
    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []

try:
    bot = load_bot()
except Exception as error:
    st.error(f"Could not load the chatbot. Run python train_model.py ({error})")
    st.stop()

st.session_state.setdefault("messages", [])

message = st.chat_input("Type your message", max_chars=MAX_LENGTH)
if message:
    result = bot.get_response(message)
    note = f"Confidence: {result['confidence']:.0%}" if result["confidence"] else ""
    st.session_state.messages += [("user", message, ""),
                                  ("assistant", result["reply"], note)]

for role, text, note in st.session_state.messages:
    with st.chat_message(role):
        st.text(text)
        if note:
            st.caption(note)
