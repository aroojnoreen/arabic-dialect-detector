import os
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from dataset import ArabicDialectDataset, MODEL_NAME

# Optimized sequence length for CPU speed
MAX_LEN = 64

def compute_metrics(eval_pred):
    """Computes evaluation metrics during training."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def get_balanced_subsample(df, samples_per_class=800):
    """Samples a balanced subset across all dialects for fast CPU training."""
    subsampled_dfs = []
    for label in df['label'].unique():
        class_df = df[df['label'] == label]
        n_samples = min(len(class_df), samples_per_class)
        subsampled_dfs.append(class_df.sample(n=n_samples, random_state=42))
    return pd.concat(subsampled_dfs).sample(frac=1, random_state=42).reset_index(drop=True)

def train_model():
    print("--- 1. Loading Train & Validation Datasets ---")
    full_train_df = pd.read_csv('data/train.csv')
    val_df = pd.read_csv('data/val.csv')

    print(f"Full Train Dataset Size: {len(full_train_df)} rows")
    
    # Sub-sample train dataset for fast CPU execution (4,000 rows total: 800 per dialect)
    train_df = get_balanced_subsample(full_train_df, samples_per_class=800)
    print(f"Subsampled Train Dataset Size for CPU: {len(train_df)} rows (800 per dialect)")

    print("\n--- 2. Loading Tokenizer and Initializing PyTorch Datasets ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = ArabicDialectDataset(
        texts=train_df['cleaned_text'].values,
        labels=train_df['label'].values,
        tokenizer=tokenizer,
        max_len=MAX_LEN
    )

    val_dataset = ArabicDialectDataset(
        texts=val_df['cleaned_text'].values,
        labels=val_df['label'].values,
        tokenizer=tokenizer,
        max_len=MAX_LEN
    )

    print("\n--- 3. Downloading Pretrained MARBERTv2 Sequence Classifier ---")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=5  # EG, LY, LB, SD, MA
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training hardware device set to: {device.upper()}")

    print("\n--- 4. Setting Training Arguments ---")
    output_dir = "./models/marbert_dialect_model"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=25,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        use_cpu=(device == "cpu")
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    print("\n--- 5. Starting Model Training ---")
    trainer.train()

    print("\n--- 6. Saving Fine-Tuned Model & Tokenizer ---")
    final_model_path = "./models/best_arabic_dialect_model"
    model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"Model and tokenizer successfully saved to: {final_model_path}")

if __name__ == "__main__":
    train_model()