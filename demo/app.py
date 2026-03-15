import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

model_path = "models/checkpoint-750"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)

device = 0 if torch.cuda.is_available() else -1

ner_pipeline = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple",
    device=device
)

st.title("Medical Named Entity Recognition")

st.write("Detect **Diseases** and **Chemicals/Drugs** from biomedical text.")

text = st.text_area("Enter medical text")

if st.button("Detect Entities"):

    results = ner_pipeline(text)

    if len(results) == 0:
        st.write("No entities detected.")

    for r in results:
        st.write(f"**{r['word']}** → {r['entity_group']} (score {r['score']:.2f})")