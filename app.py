import string
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- FAQ DATA ----------------
faqs = {
    "what is codalpha": "CodAlpha is a platform that provides internships and training programs for students.",
    "how can i apply for internship": "You can apply for the internship through the official CodAlpha website.",
    "is codalpha internship paid": "Some internships are paid and some are unpaid depending on the role.",
    "what is the duration of internship": "The internship usually lasts between 1 to 3 months.",
    "do i get certificate": "Yes, you will receive a certificate after successful completion."
}

questions = list(faqs.keys())
answers = list(faqs.values())

# -------------- PREPROCESSING --------------
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

# -------------- CHATBOT LOGIC --------------
def get_response(user_input):
    user_input = preprocess(user_input)

    greetings = ["hi", "hello", "hey"]
    if user_input in greetings:
        return "Hello 👋 How can I help you today?"

    user_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vector, faq_vectors)
    index = np.argmax(similarity)

    if similarity[0][index] < 0.2:
        return "I'm not fully sure about that 🤔 Can you rephrase your question?"

    return answers[index]

# -------------- STREAMLIT UI --------------
st.title("🤖 AI Conversational FAQ Chatbot")

# Session memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("You:", key="input")

if st.button("Send"):
    if user_input:
        bot_response = get_response(user_input)

        st.session_state.chat_history.append(("You", user_input))
        st.session_state.chat_history.append(("Bot", bot_response))

# Display conversation
for sender, message in st.session_state.chat_history:
    if sender == "You":
        st.markdown(f"**🧑 You:** {message}")
    else:
        st.markdown(f"**🤖 Bot:** {message}")
