import streamlit as st
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchRun
from functools import lru_cache
import re
from PIL import Image, ImageEnhance, ImageFilter
import io
import pytesseract
import faiss
import numpy as np
import pickle
import os
import json
from datetime import datetime
import requests
from typing import Optional

# Configuration
FAISS_INDEX_PATH = "faiss_index.bin"
METADATA_STORE_PATH = "metadata_store.pkl"
CONVERSATION_HISTORY_PATH = "conversation_history.json"
# Get a free API key from https://www.weatherapi.com/
WEATHER_API_KEY = os.environ.get("WEATHER_API_KEY", "your_weather_api_key_here")

# Initialize models globally
search_tool = DuckDuckGoSearchRun()
llm = ChatOllama(model="gemma3:latest", temperature=0)
image_embedding_model = OllamaEmbeddings(model="DC1LEX/nomic-embed-text-v1.5-multimodal:latest")

# Initialize or load FAISS index and metadata
def initialize_faiss():
    embedding_dim = 768
    
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_STORE_PATH):
        index = faiss.read_index(FAISS_INDEX_PATH)
        with open(METADATA_STORE_PATH, 'rb') as f:
            metadata_store = pickle.load(f)
        st.sidebar.info(f"Loaded existing FAISS index with {index.ntotal} vectors")
    else:
        index = faiss.IndexFlatL2(embedding_dim)
        metadata_store = []
        st.sidebar.info("Created new FAISS index")
    
    return index, metadata_store

index, metadata_store = initialize_faiss()

# Load conversation history
def load_conversation_history():
    if os.path.exists(CONVERSATION_HISTORY_PATH):
        try:
            with open(CONVERSATION_HISTORY_PATH, 'r') as f:
                return json.load(f)
        except:
            return []
    return []

def save_conversation_history(history):
    with open(CONVERSATION_HISTORY_PATH, 'w') as f:
        json.dump(history, f)

# Cache search results
@lru_cache(maxsize=128)
def cached_search(query: str) -> str:
    return search_tool.invoke(query)

# Get weather data from a dedicated weather API
def get_weather_from_api(location: str) -> Optional[str]:
    """Fetch weather data from WeatherAPI"""
    if WEATHER_API_KEY == "your_weather_api_key_here":
        return None  # No API key configured
    
    try:
        url = f"http://api.weatherapi.com/v1/current.json?key={WEATHER_API_KEY}&q={location}&aqi=no"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if 'current' in data:
            current = data['current']
            return (f"Weather in {location}: {current['temp_c']}°C, "
                   f"{current['condition']['text']}, "
                   f"Humidity: {current['humidity']}%, "
                   f"Wind: {current['wind_kph']} km/h")
    except Exception as e:
        st.sidebar.error(f"Weather API error: {str(e)}")
    
    return None

# Extract clean content from LLM response
def extract_clean_response(llm_response):
    if hasattr(llm_response, 'content'):
        return llm_response.content
    elif isinstance(llm_response, str):
        return llm_response
    else:
        return str(llm_response)

# Improved weather extraction using multiple sources
def extract_weather_info(search_result, location: str = None):
    # First try to get data from dedicated weather API
    if location:
        api_weather = get_weather_from_api(location)
        if api_weather:
            return api_weather
    
    # Fall back to search result parsing if API fails or isn't configured
    patterns = [
        r'(-?\d{1,2}\s?°?[cC])',
        r'(-?\d{1,2}\s?°?[fF])',
        r'temperature.*?(-?\d{1,2})',
        r'(\d{1,2})\s*degrees',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, search_result, re.IGNORECASE)
        if match:
            return f"Temperature: {match.group(0).strip()}"
    
    weather_terms = ['sunny', 'cloudy', 'rain', 'snow', 'windy', 'clear', 'fog', 'storm']
    found_terms = []
    
    for term in weather_terms:
        if term in search_result.lower():
            found_terms.append(term)
    
    if found_terms:
        return f"Weather conditions: {', '.join(found_terms)}"
    
    return "No clear weather information found. Try a more specific location or check a weather website directly."

# Enhanced image preprocessing
def preprocess_image(image):
    image = image.convert('L')
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(2.0)
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(2.0)
    image = image.filter(ImageFilter.MedianFilter(size=3))
    return image

# Improved text extraction from images
def extract_text_from_image(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes))
        processed_image = preprocess_image(image)
        
        configs = [
            '--psm 6',
            '--psm 7', 
            '--psm 8',
            '--psm 13',
        ]
        
        best_text = ""
        for config in configs:
            text = pytesseract.image_to_string(processed_image, config=config)
            if text.strip() and len(text.strip()) > len(best_text.strip()):
                best_text = text
        
        if best_text.strip():
            return best_text.strip()
        else:
            text = pytesseract.image_to_string(processed_image)
            return text.strip() if text.strip() else "No text found in image after processing."
            
    except Exception as e:
        return f"Error during OCR: {str(e)}"

def embed_text(text):
    return image_embedding_model.embed_documents([text])[0]

def query_faiss(query_embedding, top_k=3):
    if index.ntotal == 0:
        return []
    query_vector = np.array([query_embedding]).astype('float32')
    D, I = index.search(query_vector, top_k)
    results = [metadata_store[i] for i in I[0] if i != -1 and i < len(metadata_store)]
    return results

def save_faiss_data():
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(METADATA_STORE_PATH, 'wb') as f:
        pickle.dump(metadata_store, f)

def run_llm_with_tools(prompt_text, image_text=None):
    search_result = cached_search(prompt_text)
    weather_info = extract_weather_info(search_result, prompt_text)

    context = ""
    if image_text and image_text != "No text found in image after processing.":
        try:
            image_embedding = embed_text(image_text)
            index.add(np.array([image_embedding]).astype('float32'))
            metadata_store.append({
                "prompt": prompt_text, 
                "image_text": image_text,
                "timestamp": datetime.now().isoformat()
            })
            save_faiss_data()

            retrieved = query_faiss(image_embedding, top_k=3)
            if retrieved:
                context += "\n[Relevant Past Entries]:\n"
                for i, entry in enumerate(retrieved):
                    context += f"{i+1}. Prompt: {entry['prompt']}\n   Image Text: {entry['image_text'][:100]}...\n"
        except Exception as e:
            st.error(f"Error processing image embedding: {e}")

    full_prompt = (
        f"User asked: {prompt_text}\n\n"
        f"[Web Search Results]: {search_result[:500]}...\n\n"
        f"[Weather Info]: {weather_info}\n\n"
        f"{context}\n"
    )

    if image_text and image_text != "No text found in image after processing.":
        full_prompt += f"[Extracted Text from Image]: {image_text}\n\n"

    full_prompt += "Provide a concise and accurate answer based on the available information."

    try:
        llm_response = llm.invoke(full_prompt)
        # Extract only the clean content from the response
        return extract_clean_response(llm_response)
    except Exception as e:
        return f"Error generating response: {str(e)}"

# Streamlit App
def main():
    st.set_page_config(page_title="⚡ Enhanced Multimodal Conversational LLM", layout="centered")
    st.title("⚡ Enhanced Conversational LLM + Search Assistant")
    
    st.sidebar.header("Settings")
    
    # Weather API configuration
    st.sidebar.subheader("Weather API Configuration")
    api_key = st.sidebar.text_input("Weather API Key", value=WEATHER_API_KEY, type="password")
    if api_key != WEATHER_API_KEY:
        os.environ["WEATHER_API_KEY"] = api_key
        st.sidebar.success("API key updated!")
    
    if st.sidebar.button("Clear Conversation History"):
        if os.path.exists(CONVERSATION_HISTORY_PATH):
            os.remove(CONVERSATION_HISTORY_PATH)
        st.session_state.conversation = []
        st.sidebar.success("Conversation history cleared!")
    
    if st.sidebar.button("Reset FAISS Memory"):
        global index, metadata_store
        index = faiss.IndexFlatL2(768)
        metadata_store = []
        if os.path.exists(FAISS_INDEX_PATH):
            os.remove(FAISS_INDEX_PATH)
        if os.path.exists(METADATA_STORE_PATH):
            os.remove(METADATA_STORE_PATH)
        st.sidebar.success("FAISS memory reset!")

    st.write("Ask questions or upload images. Previous image analyses are stored for context retrieval.")

    if "conversation" not in st.session_state:
        st.session_state.conversation = load_conversation_history()

    user_input = st.text_area("Enter your question here:", height=150)
    uploaded_image = st.file_uploader("Upload an image (png, jpg, jpeg)", type=['png', 'jpg', 'jpeg'])

    if st.button("Send"):
        if not user_input.strip() and not uploaded_image:
            st.warning("Please provide a question or upload an image.")
        else:
            with st.spinner("Processing..."):
                try:
                    image_text = None
                    if uploaded_image:
                        image_bytes = uploaded_image.read()
                        image_text = extract_text_from_image(image_bytes)
                        if image_text:
                            st.info(f"Extracted text from image: {image_text[:200]}...")

                    response = run_llm_with_tools(user_input, image_text)

                    st.session_state.conversation.append({
                        "user": user_input,
                        "image_text": image_text,
                        "llm": response,
                        "timestamp": datetime.now().isoformat()
                    })
                    
                    save_conversation_history(st.session_state.conversation)

                except Exception as e:
                    st.error(f"An error occurred: {e}")

    # Display conversation history
    if st.session_state.conversation:
        st.subheader("Conversation History")
        for i, turn in enumerate(reversed(st.session_state.conversation)):
            with st.expander(f"Conversation {len(st.session_state.conversation)-i} - {turn['timestamp'][:10]}"):
                st.markdown(f"**You:** {turn['user']}")
                if turn['image_text']:
                    st.markdown(f"**Extracted Text from Image:** {turn['image_text']}")
                st.markdown(f"**Assistant:** {turn['llm']}")
                
    # Display FAISS memory stats
    st.sidebar.subheader("Memory Statistics")
    st.sidebar.write(f"FAISS vectors stored: {index.ntotal}")
    st.sidebar.write(f"Conversation history items: {len(st.session_state.conversation)}")

if __name__ == "__main__":
    main()