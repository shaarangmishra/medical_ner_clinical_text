from datasets import load_dataset, Dataset
import pandas as pd

dataset = load_dataset("bigbio/bc5cdr", trust_remote_code=True)

def tokenize(text):
    return text.split()

def create_bio(tokens, entities):

    labels = ["O"] * len(tokens)

    for entity in entities:

        entity_text = entity["text"][0]
        entity_type = entity["type"].upper()

        entity_tokens = entity_text.split()

        for i in range(len(tokens)):
            if tokens[i:i+len(entity_tokens)] == entity_tokens:

                labels[i] = f"B-{entity_type}"

                for j in range(1, len(entity_tokens)):
                    labels[i+j] = f"I-{entity_type}"

    return labels


def convert_split(split):

    rows = []

    for example in dataset[split]:

        for passage in example["passages"]:

            text = passage["text"]
            entities = passage["entities"]

            tokens = tokenize(text)
            labels = create_bio(tokens, entities)

            rows.append({
                "tokens": tokens,
                "labels": labels
            })

    return Dataset.from_pandas(pd.DataFrame(rows))


train_dataset = convert_split("train")
val_dataset = convert_split("validation")
test_dataset = convert_split("test")

print(train_dataset[0])