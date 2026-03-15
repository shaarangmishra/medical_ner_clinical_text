import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline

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
text = input("Enter medical text: ")

results = ner_pipeline(text)

print("\nDetected entities:\n")

for r in results:
    print(f"{r['word']} -> {r['entity_group']} ({r['score']:.2f})")