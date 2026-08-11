# 🤖 MLBot — Machine Learning Q&A Chatbot

<p align="center">
  <img src="interface.jpg" alt="MLBot Interface" width="900"/>
</p>

<p align="center">
  <b>An intelligent Machine Learning Q&A chatbot powered by Semantic Search, Sentence Transformers and FAISS.</b>
</p>

<p align="center">
  <a href="https://machinelearningbot.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit-red?style=for-the-badge" alt="Live Demo">
  </a>
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-green?style=for-the-badge" alt="FAISS">
  <img src="https://img.shields.io/badge/NLP-Semantic%20Search-purple?style=for-the-badge" alt="NLP">
</p>

---

## 🌟 About The Project

**MLBot** is an intelligent Machine Learning question-answering chatbot designed to understand user questions using **semantic similarity** rather than relying only on exact keyword matching.

The project uses a collection of **3,413 Machine Learning questions and answers** as its knowledge base. User questions are converted into numerical embeddings using the **`all-MiniLM-L6-v2` Sentence Transformer model**, and **FAISS** is used to efficiently search for the most semantically similar question.

The system then retrieves the corresponding answer from the knowledge base.

> 💡 **Ask a Machine Learning question → Convert it into an embedding → Search similar questions → Retrieve the best answer.**

---

## 🚀 Live Demo

### 👉 Try MLBot Online

**[Launch MLBot 🚀](https://machinelearningbot.streamlit.app/)**

No installation required — simply open the application and start asking Machine Learning questions.

---

## 🖥️ Interface

The Streamlit interface provides a simple and interactive way to communicate with MLBot.

<p align="center">
  <img src="interface.jpg" alt="MLBot Streamlit Interface" width="900"/>
</p>

---

## 🧠 How MLBot Works

The complete pipeline can be summarized as:

```text
                 User Question
                       │
                       ▼
              ┌─────────────────┐
              │  Text Input     │
              └────────┬────────┘
                       │
                       ▼
          ┌─────────────────────────┐
          │ Sentence Transformer    │
          │   all-MiniLM-L6-v2      │
          └────────────┬────────────┘
                       │
                       ▼
              384-Dimensional
                  Embedding
                       │
                       ▼
             ┌────────────────┐
             │  FAISS Index   │
             │ Vector Search  │
             └───────┬────────┘
                     │
                     ▼
            Most Similar Question
                     │
                     ▼
             Corresponding Answer
                     │
                     ▼
                  🤖 MLBot
```

---

## ⚙️ Technology Stack

| Technology                   | Purpose                       |
| ---------------------------- | ----------------------------- |
| 🐍 **Python**                | Core programming language     |
| 🧠 **Sentence Transformers** | Generate semantic embeddings  |
| 🔎 **FAISS**                 | Fast vector similarity search |
| 📊 **Pandas**                | Dataset handling              |
| 🔢 **NumPy**                 | Numerical operations          |
| 🤗 **Transformers**          | NLP model ecosystem           |
| 🔥 **PyTorch**               | Deep learning backend         |
| 🎈 **Streamlit**             | Interactive web application   |

---

## 📊 Dataset

The chatbot uses a Machine Learning Q&A dataset containing:

* **3,413** question-answer pairs
* `Questions` column
* `Answers` column

Example questions include:

```text
What is machine learning?

How does machine learning differ from traditional programming?

What are the main types of machine learning?

What is supervised learning?

What is unsupervised learning?
```

## The dataset is loaded using Pandas and basic text cleaning is performed before generating embeddings.

## 🔬 NLP & Semantic Search

Instead of comparing questions using simple string matching, MLBot converts each question into a numerical representation.

The project uses:

```text
all-MiniLM-L6-v2
```

The model converts the questions into **384-dimensional embeddings**.
For example:

```text
"What is machine learning?"
```

and

```text
"Can you explain machine learning?"
```

may use different words but have similar meanings.

Semantic embeddings allow MLBot to recognize this similarity.

---

## 🔎 FAISS Vector Search

After generating embeddings for the complete dataset, MLBot creates a FAISS vector index.

```python
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))
```

The resulting index contains **3,413 vectors** representing the questions in the knowledge base.

When a user asks a question:

1. The question is converted into an embedding.
2. FAISS searches the vector database.
3. The closest question is identified.
4. The corresponding answer is returned.

---

## 🧩 Chatbot Logic

MLBot searches for the closest question using FAISS:

```python
query_embedding = model.encode([question])

D, I = index.search(query_embedding, k=1)

similarity_score = D[0][0]
```

A similarity threshold is also used to handle questions that are considered too far from the existing knowledge base.

If MLBot cannot find a sufficiently similar question, it responds with:

> 🤔 I'm not sure about that yet, but I'll definitely try to learn about it!

This makes the chatbot more robust instead of forcing an unrelated answer.

---

## ✨ Key Features

* 🤖 Machine Learning focused chatbot
* 🧠 Semantic question understanding
* 🔎 FAISS-powered vector search
* ⚡ Fast similarity-based retrieval
* 📚 3,413 Q&A knowledge base
* 🔢 384-dimensional sentence embeddings
* 💬 Interactive Streamlit interface
* 🎯 Similarity threshold for unknown questions
* 🌐 Live Streamlit deployment

---

## 📁 Project Structure

```text
MLBot/
│
├── 📄 README.md
├── 🖼️ interface.jpg
├── 🐍 app.py
├── 📓 MLBot.ipynb
├── 📊 MLBot_dataset.csv
├── 📄 requirements.txt
│
└── 📁 other project files
```

> Your exact filenames can be adjusted according to the files currently present in your repository.

---

## 🛠️ Run Locally

### 1️⃣ Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

Or install the main libraries manually:

```bash
pip install sentence-transformers
pip install faiss-cpu
pip install pandas
pip install numpy
pip install transformers
pip install torch
pip install streamlit
```

The project uses these core libraries for embeddings, vector search, data processing and the application.

### 3️⃣ Run the Streamlit application

```bash
streamlit run app.py
```

The application should then open in your browser.

---

## 📈 Project Pipeline

```text
Dataset
   ↓
Data Cleaning
   ↓
Question / Answer Extraction
   ↓
Sentence Transformer
   ↓
Generate Embeddings
   ↓
384-Dimensional Vectors
   ↓
FAISS Vector Database
   ↓
User Question
   ↓
Semantic Similarity Search
   ↓
Best Matching Question
   ↓
Retrieve Answer
   ↓
Display Response
```

---

## 🎯 What I Learned

Building MLBot helped me understand how different components of modern NLP systems work together:

* Natural Language Processing
* Text preprocessing
* Sentence embeddings
* Transformer-based models
* Vector databases
* Similarity search
* FAISS indexing
* Information retrieval
* Streamlit deployment
* Building an end-to-end ML application

---

## 🔮 Future Improvements

Some possible improvements for future versions:

* [ ] Add conversation memory
* [ ] Improve answer ranking using multiple retrieved results
* [ ] Add a larger Machine Learning knowledge base
* [ ] Add voice input/output
* [ ] Add conversation history
* [ ] Add user feedback for incorrect answers
* [ ] Experiment with different embedding models
* [ ] Add RAG with an LLM for more detailed answers
* [ ] Improve UI animations and personalization

---

## 📌 Project Status

🟢 **Live & Deployed**

MLBot is currently deployed as a Streamlit application and can be accessed online.

### 🚀 Live Application

**[machinelearningbot.streamlit.app](https://machinelearningbot.streamlit.app/)**

---

## 👨‍💻 Author

### **Mayank Sharma**

 **Data Scientist | Machine Learning Enthusiast | Python Developer**

<p align="center">

⭐ If you found this project interesting, consider giving the repository a star!

</p>

---

<p align="center">
  <b>Built with Python 🐍 • NLP 🧠 • FAISS 🔎 • Streamlit 🎈</b>
</p>

<p align="center">
  <i>Turning Machine Learning concepts into an interactive conversation 🤖</i>
</p>
