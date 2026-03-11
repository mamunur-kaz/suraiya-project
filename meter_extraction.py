import os
import csv
import helper

DATASET_PATH = 'dataset'
METER_STAT_CSV = 'poem_meter_features.csv'

def generate_meter_features():
    print("Extracting meter-based features for all poems...")
    poets = [p for p in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, p))]
    records = []
    
    for poet in poets:
        poet_dir = os.path.join(DATASET_PATH, poet)
        poems = [p for p in os.listdir(poet_dir) if os.path.isdir(os.path.join(poet_dir, p))]
        
        for poem in poems:
            poem_file = os.path.join(poet_dir, poem, f"{poem}.txt")
            if os.path.exists(poem_file):
                content = helper.getStringFromFile(poem_file)
                features = helper.extract_meter_features(content)
                features['poet'] = poet
                features['poem'] = poem
                records.append(features)

    if records:
        fieldnames = records[0].keys()
        with open(METER_STAT_CSV, 'w', encoding='utf-8', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        print(f"Extraction complete! Features saved to {METER_STAT_CSV}")

if __name__ == "__main__":
    generate_meter_features()
