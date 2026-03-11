import torch
from transformers import MT5ForConditionalGeneration, T5Tokenizer
import pandas as pd
import os

def run_poem_summarization(sample_size=5):
    """
    Using mT5-small for Zero-shot Abstractive Summarization of Bengali Poems.
    """
    model_name = "google/mt5-small"
    print(f"Loading {model_name}...")
    
    # Use T5Tokenizer for mT5 models as MT5Tokenizer is often just a alias or missing in some versions
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = MT5ForConditionalGeneration.from_pretrained(model_name)
    
    # Load some poems for testing
    df = pd.read_csv('poems_with_genres.csv').sample(sample_size)
    
    print("\n--- Generating Summaries (mT5 Zero-shot) ---")
    
    for i, row in df.iterrows():
        poem_text = row['text']
        genre = row['label']
        
        # Prepare the prompt for mT5 (multilingual context)
        # Prefixing with task description helps the transformer
        input_text = f"summarize: {poem_text[:1024]}" # Truncate to stay within T5 limit
        
        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
        
        # Generate summary
        summary_ids = model.generate(
            inputs["input_ids"], 
            max_length=150, 
            num_beams=4, 
            early_stopping=True,
            no_repeat_ngram_size=2
        )
        
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        
        print(f"\nOriginal Genre: {genre}")
        print(f"Poem Snippet: {poem_text[:100]}...")
        print(f"Generated Summary: {summary}")

if __name__ == "__main__":
    # Note: Requires 'sentencepiece' package for mT5
    run_poem_summarization()
