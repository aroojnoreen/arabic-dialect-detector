import re
import pandas as pd
import pyarabic.araby as araby

def clean_arabic_text(text):
    if not isinstance(text, str):
        return ""

    # 1. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # 2. Remove Twitter handles (@user)
    text = re.sub(r'@\w+', '', text)

    # 3. Remove Arabic diacritics (Tashkeel)
    text = araby.strip_tashkeel(text)

    # 4. Remove Tatweel / Kashida (e.g., "جميييييل" -> elongation markers)
    text = araby.strip_tatweel(text)

    # 5. Remove non-Arabic characters and punctuation (keep Arabic letters & spaces)
    text = re.sub(r'[^\u0600-\u06FF\s]', '', text)

    # 6. Normalize multiple consecutive spaces to a single space
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def run_preprocessing():
    print("--- 1. Loading Merged Dataset ---")
    df = pd.read_csv('data/merged_dataset.csv')

    print("--- 2. Cleaning Text (Applying Arabic Normalization) ---")
    df['cleaned_text'] = df['text'].apply(clean_arabic_text)

    # Filter out any rows where cleaning resulted in an empty string
    initial_count = len(df)
    df = df[df['cleaned_text'].str.len() > 0].reset_index(drop=True)
    print(f"Removed {initial_count - len(df)} empty rows after cleaning.")

    print("\n--- 3. Mapping Dialect Labels to Numbers ---")
    # Define mapping dictionary
    dialect_to_id = {dialect: idx for idx, dialect in enumerate(df['dialect'].unique())}
    df['label'] = df['dialect'].map(dialect_to_id)

    print("Label Mapping:")
    for dialect, idx in dialect_to_id.items():
        print(f"  {dialect} -> {idx}")

    # Save cleaned dataset
    output_path = 'data/cleaned_dataset.csv'
    df.to_csv(output_path, index=False)
    print(f"\nPreprocessed dataset successfully saved to: {output_path}")

if __name__ == "__main__":
    run_preprocessing()