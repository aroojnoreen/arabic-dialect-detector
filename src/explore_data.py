import pandas as pd

def load_and_explore_data():
    print("--- 1. Loading Datasets ---")
    # Load raw text table and label table
    df_text = pd.read_csv('data/table1.csv')
    df_labels = pd.read_csv('data/table2.csv')
    
    print(f"Table 1 shape (Text): {df_text.shape}")
    print(f"Table 2 shape (Labels): {df_labels.shape}")

    print("\n--- 2. Merging Datasets on 'id' ---")
    # Merge both dataframes using the common 'id' column
    df = pd.merge(df_text, df_labels, on='id')
    print(f"Merged Dataset Shape: {df.shape}")

    print("\n--- 3. Dataset Head (First 5 Rows) ---")
    print(df.head())

    print("\n--- 4. Checking Missing Values & Duplicates ---")
    print(f"Missing values:\n{df.isnull().sum()}")
    print(f"Duplicate rows: {df.duplicated(subset=['text']).sum()}")

    print("\n--- 5. Dialect Class Distribution ---")
    class_counts = df['dialect'].value_counts()
    print(class_counts)
    print(f"\nTotal Unique Dialects: {len(class_counts)}")

    # Save merged raw data for preprocessing step
    merged_path = 'data/merged_dataset.csv'
    df.to_csv(merged_path, index=False)
    print(f"\nMerged dataset successfully saved to: {merged_path}")

if __name__ == "__main__":
    load_and_explore_data()