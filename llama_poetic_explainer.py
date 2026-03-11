import pandas as pd
import requests
import json
import os

def query_ollama_llama(prompt, model="llama3.2:1b"):
    """
    Sends a prompt to a local Ollama instance running LLaMA 3.2 (1B version).
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json().get('response', "No response derived.")
    except Exception as e:
        return f"Error connecting to Ollama: {e}. Please ensure Ollama is running (`ollama serve`)."

def run_advanced_poetic_analysis(num_samples=2):
    """
    Phase 4: Using LLaMA for deep semantic and rhythmic analysis of Bengali poems.
    """
    # Load dataset features
    meter_df = pd.read_csv('poem_meter_features.csv')
    genre_df = pd.read_csv('poems_with_genres.csv')
    
    # Merge on content for full context (simplifying for sample)
    sample_df = genre_df.sample(num_samples)
    
    print("\n--- Starting LLaMA Poetic Analysis ---")
    
    for _, row in sample_df.iterrows():
        poem_text = row['text']
        genre = row['label']
        
        # Build a sophisticated prompt using Phase 1 & 2 features
        prompt = f"""
        Role: You are an expert Bengali literary critic and linguist.
        
        Task: Analyze the following Bengali poem snippet.
        Genre: {genre}
        Content:
        '''
        {poem_text[:600]}
        '''
        
        Please provide a deep analysis in the following format (In Bengali):
        1. **ভাবার্থ (Inner Meaning):** Explain the central theme and metaphors.
        2. **রস বিচার (Emotional Tone/Rasa):** Identify the primary emotion (e.g., Karuna, Shringara, Veera).
        3. **শৈলী ও ছন্দ (Style & Rhythm):** Briefly comment on why this poem fits the '{genre}' classification.
        
        Output only the analysis in clean Markdown.
        """
        
        print(f"\n[Analyzing Poem - Genre: {genre}]")
        analysis = query_ollama_llama(prompt)
        print(analysis)

if __name__ == "__main__":
    # Ensure 'requests' is installed: pip install requests
    run_advanced_poetic_analysis()
