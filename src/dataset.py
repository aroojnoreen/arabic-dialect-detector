import json
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

MODEL_NAME = "UBC-NLP/MARBERTv2"
MAX_LEN = 128

class ArabicDialectDataset(torch.utils.data.Dataset):
    """PyTorch Dataset wrapper for Arabic Dialect tokens."""
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        # Tokenize text sequence
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def prepare_splits_and_tokenizer():
    print("--- 1. Loading Cleaned Dataset ---")
    df = pd.read_csv('data/cleaned_dataset.csv')

    # Save mapping JSON for later inference in GUI
    dialect_to_id = dict(zip(df['dialect'].unique(), [int(x) for x in df['label'].unique()]))
    id_to_dialect = {v: k for k, v in dialect_to_id.items()}
    
    with open('data/label_mapping.json', 'w', encoding='utf-8') as f:
        json.dump({'dialect_to_id': dialect_to_id, 'id_to_dialect': id_to_dialect}, f, ensure_ascii=False, indent=2)

    print("--- 2. Performing Stratified Train / Val / Test Split (80 / 10 / 10) ---")
    # Split into 80% train and 20% temp (val + test)
    train_df, temp_df = train_test_split(
        df, 
        test_size=0.20, 
        random_state=42, 
        stratify=df['label']
    )

    # Split 20% temp equally into 10% val and 10% test
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=0.50, 
        random_state=42, 
        stratify=temp_df['label']
    )

    print(f"Train size: {len(train_df)} rows")
    print(f"Validation size: {len(val_df)} rows")
    print(f"Test size: {len(test_df)} rows")

    # Save splits to disk
    train_df.to_csv('data/train.csv', index=False)
    val_df.to_csv('data/val.csv', index=False)
    test_df.to_csv('data/test.csv', index=False)

    print("\n--- 3. Downloading MARBERTv2 Tokenizer ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Tokenizer successfully downloaded and cached!")

if __name__ == "__main__":
    prepare_splits_and_tokenizer()