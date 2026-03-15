# Medical Named Entity Recognition (NER) using BioBERT

## Overview

This project implements a Medical Named Entity Recognition (NER) system to extract biomedical entities such as Diseases and Chemicals from clinical or biomedical text.

The model is built using a Transformer-based architecture (BioBERT) and trained on the BC5CDR biomedical dataset. A simple Streamlit web interface is provided to demonstrate real-time entity detection.

## Features

* Biomedical entity extraction (Disease & Chemical)
* Transformer based NER using BioBERT
* GPU accelerated training with PyTorch
* Streamlit web demo for interactive predictions
* End-to-end machine learning pipeline


## Dataset

This project uses the BC5CDR, a widely used biomedical dataset containing annotated chemical and disease entities from PubMed abstracts.

Dataset characteristics:

* Biomedical research abstracts
* Annotated chemical and disease entities
* Standard benchmark for biomedical NER research

## Model

The system fine-tunes BioBERT for token classification.

BioBERT is a domain-specific BERT model trained on biomedical literature.

Pipeline:

Raw biomedical text
↓
Tokenization
↓
BIO entity labeling
↓
BioBERT fine tuning
↓
Named Entity Recognition



## Project Structure

medical_ner_clinical_text
│
├── demo
│   └── app.py                # Streamlit UI
│
├── src
│   ├── load_dataset.py
│   ├── preprocess.py
│   ├── create_ner_dataset.py
│   ├── train_ner_model.py
│   └── predict_entities.py
│
├── models                    # trained model checkpoints
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

git clone https://github.com/shaarangmishra/medical_ner_clinical_text.git
cd medical_ner_clinical_text

Create environment:

python -m venv venv
venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## Training

Run the training script:

python src/train_ner_model.py


The model will fine-tune BioBERT on the biomedical NER dataset.

## Running Inference

You can test entity extraction using:

python src/predict_entities.py

## Web Demo

Launch the Streamlit interface:

streamlit run demo/app.py

Enter biomedical text and the model will detect entities interactively.

## Example

Input:

Aspirin reduces inflammation and fever

Output:

Aspirin → CHEMICAL
fever → DISEASE

## Technologies Used

* Python
* PyTorch
* HuggingFace Transformers
* Streamlit
* Biomedical NLP datasets

## Future Improvements

* Train on the full BC5CDR dataset
* Improve tokenization alignment
* Add evaluation metrics (precision, recall, F1)
* Deploy model using a REST API

