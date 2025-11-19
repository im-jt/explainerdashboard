import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
import numpy as np

from explainerdashboard import ExplainerDashboard
from explainerdashboard.deep_explainers import TextClassificationExplainer, TextGenerationExplainer
from explainerdashboard.dashboard_components import TextClassificationComponent, TextGenerationComponent
import dash_bootstrap_components as dbc
from dash import html

def main():
    # --- Text Classification (DistilBERT) ---
    print("Loading DistilBERT...")
    class_model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    class_tokenizer = AutoTokenizer.from_pretrained(class_model_name)
    class_model = AutoModelForSequenceClassification.from_pretrained(class_model_name)
    
    class_names = ["NEGATIVE", "POSITIVE"]
    
    class_explainer = TextClassificationExplainer(
        model=class_model,
        tokenizer=class_tokenizer,
        class_names=class_names,
        framework="pytorch"
    )
    
    class_component = TextClassificationComponent(
        class_explainer, 
        title="Sentiment Analysis", 
        name="sentiment"
    )

    # --- Text Generation (GPT-2) ---
    print("Loading GPT-2...")
    gen_model_name = "gpt2"
    gen_tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
    gen_model = AutoModelForCausalLM.from_pretrained(gen_model_name)
    
    gen_explainer = TextGenerationExplainer(
        model=gen_model,
        tokenizer=gen_tokenizer,
        framework="pytorch"
    )
    
    gen_component = TextGenerationComponent(
        gen_explainer,
        title="Text Generation",
        name="generation"
    )
    
    # --- Dashboard ---
    print("Starting Dashboard...")
    # We can pass a list of components to create tabs automatically
    db = ExplainerDashboard(
        class_explainer,
        [class_component, gen_component], 
        title="Deep NLP Explainer", 
        port=8051
    )
    db.run()

if __name__ == '__main__':
    main()
