import os
import pandas as pd
import helper

DATASET_PATH = 'dataset'
CSV_OUTPUT = 'poems_with_genres.csv'

def prepare_genre_csv():
    print("Preparing genre classification dataset...")
    data = []
    poets = [p for p in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, p))]
    
    for poet in poets:
        poet_dir = os.path.join(DATASET_PATH, poet)
        poems = [p for p in os.listdir(poet_dir) if os.path.isdir(os.path.join(poet_dir, p))]
        
        for poem in poems:
            content_file = os.path.join(poet_dir, poem, f"{poem}.txt")
            class_file = os.path.join(poet_dir, poem, "CLASS.txt")
            
            if os.path.exists(content_file) and os.path.exists(class_file):
                content = helper.getStringFromFile(content_file)
                genre = helper.getStringFromFile(class_file).strip()
                if genre:
                    data.append({
                        'text': content,
                        'label': genre
                    })
    
    df = pd.DataFrame(data)
    # Check frequency of labels for filtering
    print(f"Total samples: {len(df)}")
    counts = df['label'].value_counts()
    print("\nGenre distribution (top 5):")
    print(counts.head(5))

    # Optional: Filter out rare genres for better training
    filtered_genres = counts[counts >= 50].index
    df_filtered = df[df['label'].isin(filtered_genres)]
    print(f"\nSamples after filtering genres with < 50 poems: {len(df_filtered)}")
    
    # Save for training
    df_filtered.to_csv(CSV_OUTPUT, index=False, encoding='utf-8')
    print(f"Data saved to {CSV_OUTPUT}")

if __name__ == "__main__":
    prepare_genre_csv()
