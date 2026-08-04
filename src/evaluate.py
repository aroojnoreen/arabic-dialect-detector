import json
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from dataset import ArabicDialectDataset, MAX_LEN

def evaluate_on_test_set():
    print("--- 1. Loading Saved Model, Tokenizer, and Mapping ---")
    model_path = "./models/best_arabic_dialect_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    # Read label mapping
    with open('data/label_mapping.json', 'r', encoding='utf-8') as f:
        mapping_data = json.load(f)
    id_to_dialect = {int(k): v for k, v in mapping_data['id_to_dialect'].items()}
    target_names = [id_to_dialect[i] for i in range(len(id_to_dialect))]

    print("\n--- 2. Loading Test Dataset ---")
    test_df = pd.read_csv('data/test.csv')
    
    # Check column names safely
    if 'label' not in test_df.columns and 'dialect' in test_df.columns:
        dialect_to_id = mapping_data['dialect_to_id']
        test_df['label'] = test_df['dialect'].map(dialect_to_id)

    # Take a 1,000 sample subset for rapid evaluation on CPU
    test_df_sample = test_df.sample(n=min(len(test_df), 1000), random_state=42).reset_index(drop=True)
    print(f"Running evaluation on {len(test_df_sample)} test samples...")

    test_dataset = ArabicDialectDataset(
        texts=test_df_sample['cleaned_text'].values,
        labels=test_df_sample['label'].values,
        tokenizer=tokenizer,
        max_len=64
    )

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)

    print("\n--- 3. Running Predictions ---")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n================ Classification Report ================")
    print(classification_report(all_labels, all_preds, target_names=target_names, digits=4))

    print("\n================ Confusion Matrix ================")
    cm = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    print(cm_df)

if __name__ == "__main__":
    evaluate_on_test_set()