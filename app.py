```python
import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---------------- Page Config ----------------
st.set_page_config(page_title="MLBot", page_icon="🤖", layout="centered")

# ---------------- Theme Toggle ----------------
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

toggle = st.toggle("🌙 Dark Mode", value=True)

if toggle:
    st.session_state.theme = "dark"
    bg_color = "#0E1117"
    user_color = "#2B313E"
    bot_color = "#1A1F2B"
    text_color = "white"
else:
    st.session_state.theme = "light"
    bg_color = "#FFFFFF"
    user_color = "#DCF8C6"
    bot_color = "#F1F0F0"
    text_color = "black"

# ---------------- Custom Chat CSS ----------------
st.markdown(
    f"""
<style>

.chat-container {{
    padding-bottom: 100px;
}}

.user-bubble {{
    background-color: {user_color};
    color: {text_color};
    padding: 12px 16px;
    border-radius: 18px;
    margin: 6px 0;
    max-width: 75%;
    margin-left: auto;
}}

.bot-bubble {{
    background-color: {bot_color};
    color: {text_color};
    padding: 12px 16px;
    border-radius: 18px;
    margin: 6px 0;
    max-width: 75%;
}}

.avatar {{
    font-size: 22px;
    margin-right: 10px;
}}

.message-row {{
    display: flex;
    align-items: flex-start;
}}

.user-row {{
    justify-content: flex-end;
}}

</style>
""",
    unsafe_allow_html=True,
)

# ---------------- Header ----------------
st.title("🤖 MLBot")
st.caption("Your friendly Machine Learning assistant")

# ---------------- Load Dataset ----------------
@st.cache_data
def load_data():
    data = pd.read_csv("MLBot_dataset.csv", encoding="latin1")
    data["Questions"] = data["Questions"].str.strip()
    data["Answers"] = data["Answers"].str.strip()
    return data["Questions"].tolist(), data["Answers"].tolist()

Questions, Answers = load_data()

# ---------------- Load Model ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ---------------- FAISS Index ----------------
@st.cache_resource
def create_index():
    embeddings = model.encode(Questions)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index

index = create_index()

# ---------------- Chatbot Logic ----------------
def chatbot(query):
    query_embedding = model.encode([query])
    D, I = index.search(query_embedding, k=1)
    similarity_score = D[0][0]

    if similarity_score > 1.5:
        return "Hmm 🤔 I'm not sure about that yet, but I'll definitely try to learn about it!"

    return Answers[I[0][0]]

# ---------------- Session State ----------------
if "name" not in st.session_state:
    st.session_state.name = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# First bot message
if not st.session_state.messages:
    st.session_state.messages.append(
        {"role": "assistant", "content": "Hi! What's your name?"}
    )

# ---------------- Display Messages ----------------
for msg in st.session_state.messages:

    if msg["role"] == "user":
        st.markdown(
            f"""
            <div class="message-row user-row">
                <div class="user-bubble">{msg['content']}</div>
                <div class="avatar">🧑</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:
        st.markdown(
            f"""
            <div class="message-row">
                <div class="avatar">🤖</div>
                <div class="bot-bubble">{msg['content']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------- User Input ----------------
user_input = st.chat_input("Type your message here...")

if user_input:

    st.session_state.messages.append({"role": "user", "content": user_input})

    if st.session_state.name is None:
        st.session_state.name = user_input
        bot_response = f"Nice to meet you, {st.session_state.name}! 😊 You can ask me anything about Machine Learning now."
    else:
        bot_response = chatbot(user_input)

    st.session_state.messages.append(
        {"role": "assistant", "content": bot_response}
    )

    st.rerun()
```
