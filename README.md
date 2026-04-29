# 🎥 Multi-Modal Video Search Engine (RAG-based)

A multi-modal AI system that enables semantic search across video content using both **audio transcripts** and **visual frames**.

---

## 🚀 Features

- 🔊 Speech-to-text transcription using Whisper  
- 🖼️ Frame extraction and image captioning using BLIP  
- 🧠 Semantic search using embeddings (Sentence Transformers)  
- ⚡ Fast similarity search with FAISS  
- 🔍 Supports both text queries and visual context queries  

---

## 🧠 How It Works

1. Extract audio from video  
2. Convert speech to text using Whisper  
3. Extract frames from video at intervals  
4. Generate captions for frames using a Vision-Language model  
5. Convert text + captions into embeddings  
6. Store embeddings in FAISS vector database  
7. Perform semantic search based on user queries  

---

## 🛠️ Tech Stack

- Python  
- Whisper (Speech-to-Text)  
- OpenCV (Frame Extraction)  
- Transformers (BLIP Model)  
- Sentence Transformers (Embeddings)  
- FAISS (Vector Search)  

---

## ▶️ How to Run

```bash
pip install faster-whisper faiss-cpu sentence-transformers moviepy opencv-python transformers pillow
python main.py

# Example Queries
what is artificial intelligence
person explaining something
robot scene
presentation