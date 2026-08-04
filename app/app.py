import sys
import os
import json
import torch
import torch.nn.functional as F
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Add parent directory to system path to import preprocess utility
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocess import clean_arabic_text

# Page Configuration
st.set_page_config(
    page_title="Arabic Dialect Detector",
    page_icon="🌍",
    layout="centered"
)

# Flag mapping for visual appeal
DIALECT_NAMES = {
    'EG': '🇪🇬 Egyptian (مصري)',
    'LY': '🇱🇾 Libyan (ليبي)',
    'LB': '🇱🇧 Lebanese (لبناني)',
    'SD': '🇸🇩 Sudanese (سوداني)',
    'MA': '🇲🇦 Moroccan (مغربي)'
}

@st.cache_resource
def load_model_and_tokenizer():
    """Cache model and tokenizer in memory for instant GUI responses."""
    model_path = "./models/best_arabic_dialect_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    with open('data/label_mapping.json', 'r', encoding='utf-8') as f:
        mapping_data = json.load(f)
        
    id_to_dialect = {int(k): v for k, v in mapping_data['id_to_dialect'].items()}
    return tokenizer, model, id_to_dialect

# Main App Layout
st.title("🌍 Arabic Dialect Detector")
st.markdown("Enter any Arabic sentence or tweet below to identify its regional dialect using **MARBERTv2**.")

try:
    tokenizer, model, id_to_dialect = load_model_and_tokenizer()
    st.success("MARBERTv2 Model Loaded Successfully!", icon="✅")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# User Input Text Area
user_input = st.text_area(
    "Arabic Text Input:",
    height=120,
    placeholder="أدخل النص العربي هنا... (مثال: شو عم تعمل اليوم؟ أو ازيك عامل ايه)"
)

if st.button("Detect Dialect", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some Arabic text first!")
    else:
        # Preprocess input text
        cleaned_text = clean_arabic_text(user_input)

        if not cleaned_text:
            st.warning("No valid Arabic text detected after cleaning.")
        else:
            # Tokenize input sequence
            inputs = tokenizer(
                cleaned_text,
                truncation=True,
                padding='max_length',
                max_length=64,
                return_tensors="pt"
            )

            # Perform inference
            with torch.no_grad():
                outputs = model(**inputs)
                probabilities = F.softmax(outputs.logits, dim=1)[0]
                pred_label_id = torch.argmax(probabilities).item()

            predicted_code = id_to_dialect[pred_label_id]
            predicted_dialect = DIALECT_NAMES.get(predicted_code, predicted_code)
            confidence = probabilities[pred_label_id].item() * 100

            st.markdown("---")
            st.subheader("Prediction Result:")
            st.success(f"**Predicted Dialect:** {predicted_dialect}")
            st.info(f"**Confidence Score:** {confidence:.2f}%")

            st.markdown("### Dialect Probability Breakdown:")
            for idx, prob in enumerate(probabilities):
                code = id_to_dialect[idx]
                name = DIALECT_NAMES.get(code, code)
                st.progress(float(prob), text=f"{name}: {prob.item() * 100:.2f}%")