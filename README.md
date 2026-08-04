# 🌍 Arabic Dialect Detector using MARBERTv2

An end-to-end Deep Learning and Natural Language Processing (NLP) system built with **PyTorch**, **Hugging Face Transformers**, and **Streamlit** to automatically identify 5 regional Arabic dialects from text input.

## 📌 Features
- **State-of-the-Art Architecture**: Fine-tuned `UBC-NLP/MARBERTv2` pre-trained transformer model.
- **Dialects Supported**:
  - 🇪🇬 Egyptian (`EG`)
  - 🇱🇾 Libyan (`LY`)
  - 🇱🇧 Lebanese (`LB`)
  - 🇸🇩 Sudanese (`SD`)
  - 🇲🇦 Moroccan (`MA`)
- **Arabic Text Normalization**: Automated removal of Tashkeel (diacritics), Tatweel, URLs, handles, and noise using `PyArabic`.
- **Interactive Web GUI**: Real-time confidence scores and dialect probability breakdowns built with **Streamlit**.

---

## 📁 Directory Structure
```text
arabic-dialect-detector/
├── app/
│   └── app.py              # Streamlit Web GUI Application
├── data/                   # Dataset directory (CSV files)
├── models/                 # Fine-tuned model directory
├── src/
│   ├── preprocess.py       # Text cleaning & label encoding module
│   ├── dataset.py          # PyTorch dataset & tokenizer handler
│   ├── train.py            # MARBERTv2 fine-tuning script
│   ├── evaluate.py         # Evaluation metrics & Confusion Matrix
│   └── predict.py          # Terminal CLI inference script
├── requirements.txt        # Project dependencies
└── README.md               # Portfolio documentation