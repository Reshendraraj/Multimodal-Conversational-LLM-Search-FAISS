Multimodal Conversational LLM + Search + FAISS Memory
-----------------------------------------------------
A Streamlit-based application that combines a conversational AI assistant with web search capabilities, image text extraction, FAISS-based memory, and dedicated weather API integration for context-aware responses.
Large Language Model (LLM) for intelligent responses (gemma3:latest via Ollama).

Web Search for up-to-date information (DuckDuckGo).

Image Understanding using OCR (pytesseract) to extract text from uploaded images.

FAISS Vector Database to store and retrieve past image analyses for short-term memory and fast context retrieval.

Features
--------
Conversational AI: Powered by Ollama's Gemma3 model for natural language understanding and generation
Web Search Integration: Uses DuckDuckGo search to retrieve real-time information
Weather API Integration: Direct integration with WeatherAPI.com for accurate, real-time weather data
Image Processing: Enhanced text extraction from images using Tesseract OCR with preprocessing
Multimodal Embeddings: Utilizes DC1LEX/nomic-embed-text-v1.5-multimodal for text and image embeddings
Persistent Memory System: FAISS vector store with disk persistence to remember previous interactions
Conversation History: Full conversation history with timestamps and export capabilities

Installation
------------
1.Clone this repository
2.Install the required dependencies:pip install streamlit langchain-ollama langchain-community pytesseract faiss-cpu pillow numpy requests
3.Install Tesseract OCR:

4.On Ubuntu: sudo apt install tesseract-ocr
On macOS: brew install tesseract
On Windows: Download from GitHub

ollama pull gemma3:latest
ollama pull DC1LEX/nomic-embed-text-v1.5-multimodal:latest
5.Get a free API key from WeatherAPI.com for accurate weather data
Usage
-----
1.Run the application
streamlit run app.py
