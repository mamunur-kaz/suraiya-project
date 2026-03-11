from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from datasets import Dataset
import pandas as pd
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    return {"accuracy": acc, "f1": f1}

def train_banglabert_genre():
    # Load prepared dataset
    print("Loading dataset...")
    df = pd.read_csv('poems_with_genres.csv')
    
    # Encode labels
    le = LabelEncoder()
    df['label'] = le.fit_transform(df['label'])
    num_labels = len(le.classes_)
    
    print(f"Num Labels: {num_labels}")
    print(f"Classes: {le.classes_}")
    
    # Split data
    train_df, test_df = train_test_split(df, test_size=0.1, stratify=df['label'], random_state=42)
    
    model_name = "csebuetnlp/banglabert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

    # Convert to Hugging Face Dataset
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)

    # Load Model
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    # Training Arguments
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="steps", # Changed from epoch to steps
        eval_steps=5,         # Report accuracy every 5 steps
        learning_rate=2e-5,
        per_device_train_batch_size=4, # Small batch for CPU safety
        per_device_eval_batch_size=4,
        num_train_epochs=1, 
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        use_cpu=True 
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    print("Starting fine-tuning (this will take time on CPU)...")
    trainer.train()

if __name__ == "__main__":
    train_banglabert_genre()
