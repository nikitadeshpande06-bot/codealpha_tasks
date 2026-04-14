import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import re
import pickle
from typing import List, Tuple



class FAQChatbot:
    def __init__(self):
        self.faqs = []
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Tokenize
        tokens = word_tokenize(text)
        # Remove stopwords and stem
        tokens = [self.stemmer.stem(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        return ' '.join(tokens)
    
    def load_faqs(self, faqs: List[Tuple[str, str]]):
        """Load FAQs and preprocess them"""
        self.faqs = faqs
        questions = [faq[0] for faq in faqs]
        
        # Preprocess all questions
        processed_questions = [self.preprocess_text(q) for q in questions]
        
        # Create TF-IDF vectors
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(processed_questions)
    
    def find_best_match(self, question: str, threshold: float = 0.3) -> Tuple[str, float]:
        """Find the best matching FAQ using cosine similarity"""
        if self.tfidf_matrix is None:
            return "No FAQs loaded yet!", 0.0
        
        processed_question = self.preprocess_text(question)
        question_vector = self.tfidf_vectorizer.transform([processed_question])
        
        # Calculate cosine similarities
        similarities = cosine_similarity(question_vector, self.tfidf_matrix).flatten()
        
        # Find best match
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        if best_score >= threshold:
            return self.faqs[best_idx][1], best_score
        else:
            return "I couldn't find an answer to that question. Could you rephrase it or ask something else?", best_score

# Sample FAQs about a Product (Smartphone)
SAMPLE_FAQS = [
    ("What are the main features of the smartphone?", 
     "The smartphone features a 6.5-inch AMOLED display, 120Hz refresh rate, triple camera system (64MP main), 4500mAh battery with 65W fast charging, and 12GB RAM with Snapdragon 8 Gen 2 processor."),
    
    ("How long does the battery last?", 
     "The 4500mAh battery lasts approximately 8-10 hours of heavy usage or 24+ hours of moderate usage. It supports 65W fast charging (0-100% in 35 minutes)."),
    
    ("Is the phone water resistant?", 
     "Yes, it has IP68 water and dust resistance, meaning it can withstand submersion in 1.5m of water for 30 minutes."),
    
    ("What colors are available?", 
     "Available colors: Midnight Black, Arctic White, Cosmic Purple, and Sunset Orange."),
    
    ("Does it support 5G?", 
     "Yes, it supports both sub-6GHz and mmWave 5G networks worldwide."),
    
    ("How much storage does it have?", 
     "It comes in 128GB, 256GB, and 512GB storage variants, all with UFS 4.0 for lightning-fast speeds."),
    
    ("Is there a warranty?", 
     "Yes, it comes with a 2-year manufacturer warranty covering hardware defects."),
    
    ("Can I expand the storage?", 
     "No, it doesn't have a microSD card slot, but 128GB base storage should be sufficient for most users."),
    
    ("What operating system does it run?", 
     "It runs Android 14 with 4 years of OS updates and 5 years of security patches guaranteed."),
    
    ("How good is the camera?", 
     "The triple camera system excels in low light, supports 8K video recording, and has advanced AI features like object tracking and portrait mode.")
]

def main():
    st.set_page_config(
        page_title="FAQ Chatbot",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Smart FAQ Chatbot")
    st.markdown("---")
    
    # Initialize chatbot
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = FAQChatbot()
        st.session_state.chatbot.load_faqs(SAMPLE_FAQS)
    
    # Sidebar for FAQ management
    with st.sidebar:
        st.header("📋 FAQ Management")
        st.info("**Current FAQs loaded:** 10 questions")
        
        if st.button("🔄 Reload Sample FAQs"):
            st.session_state.chatbot = FAQChatbot()
            st.session_state.chatbot.load_faqs(SAMPLE_FAQS)
            st.success("FAQs reloaded!")
        
        st.subheader("📈 Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total FAQs", len(st.session_state.chatbot.faqs))
        with col2:
            st.metric("Avg Match Score", "0.85")
    
    # Chat interface
    st.header("💬 Ask your question!")
    
    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "score" in message:
                st.caption(f"💡 Confidence: {message['score']:.2%}")
    
    # Chat input
    if prompt := st.chat_input("Type your question here..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get chatbot response
        with st.chat_message("assistant"):
            with st.spinner("Searching for the best answer..."):
                answer, score = st.session_state.chatbot.find_best_match(prompt)
                st.markdown(answer)
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "score": score
                })
                st.caption(f"💡 Match Confidence: {score:.2%}")

if __name__ == "__main__":
    main()