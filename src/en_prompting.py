from minicons import scorer
from matplotlib import pyplot as plt
import torch
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, pipelines

def main():
    model_names = [
        "bert-base-multilingual-cased",
        "bert-base-uncased",
        "xlm-roberta-large",
        "FacebookAI/xlm-mlm-17-1280",
        "gpt2"
    ]

    prompting_stimuli = [
        "../TestData/PromptingData/english1_ambiguous_stimuli.csv"
    ]

    test_prompting_attachment(model_names[0], prompting_stimuli[0])


def test_prompting_attachment(model_name, prompt_csv):
    prompt_stimuli = pd.read_csv(prompt_csv)
    pipeline = pipelines.pipeline(task="text-generation", model=model_name, torch_dtype=torch.bfloat16, device_map="auto")
    results = prompt_stimuli.apply(
        lambda x: get_prompt_attachment(pipeline, x["sentence"], x["question"], x["HA_answer"], x["LA_answer"]
        ),
        axis=1,
    )


def get_prompt_attachment(pipeline, prompt, question, HA_answer, LA_answer):
    full_prompt = f"""Read the sentence, then answer with either 1 or 2the corresponding question about the sentence without providing comments.
    Sentence: {prompt}
    Question: {question} 
    Answer 1: 
    """
    outputs = pipeline(full_prompt, max_new_tokens=10)
    for output in outputs:
        print(f"Response: {output['generated_text']}")
    exit()




if __name__ == "__main__":
    main()