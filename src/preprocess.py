from datasets import load_dataset

dataset = load_dataset("bigbio/bc5cdr", trust_remote_code=True)

sample = dataset["train"][0]

for passage in sample["passages"]:
    
    print("\nTEXT:\n")
    print(passage["text"])
    
    print("\nENTITIES:\n")
    for entity in passage["entities"]:
        print(entity["text"], "->", entity["type"])