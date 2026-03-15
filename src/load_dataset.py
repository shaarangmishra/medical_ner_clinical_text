from datasets import load_dataset

# Load BC5CDR biomedical NER dataset
dataset = load_dataset("bigbio/bc5cdr", trust_remote_code=True)

print(dataset)

print("\nExample training sample:\n")
print(dataset["train"][0])