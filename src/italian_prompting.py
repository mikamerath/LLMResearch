from minicons import scorer
from matplotlib import pyplot as plt
import torch
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, pipelines

def main():
    model_names = [
        "LorenzoDeMattei/GePpeTto",
        "m-polignano-uniba/bert_uncased_L-12_H-768_A-12_italian_alb3rt0",
        "bert-base-multilingual-cased",
        "xlm-roberta-large",
        "FacebookAI/xlm-mlm-17-1280",
        "Musixmatch/umberto-commoncrawl-cased-v1"
    ]

    prompting_stimuli = [
        "../TestData/PromptingData/italian_ambiguous_stimuli.csv"
    ]


    test_prompting_attachment(model_names[0], prompting_stimuli[0])


def test_prompting_attachment(model_name, prompt_csv):
    prompt_stimuli = pd.read_csv(prompt_csv)
    results = prompt_stimuli.copy(deep=True)
    pipeline = pipelines.pipeline(task="text-generation", model=model_name, torch_dtype=torch.bfloat16, device_map="auto")
    results["response"] = prompt_stimuli.apply(
        lambda x: get_prompt_attachment(pipeline, x["sentence"], x["question"], x["HA_answer"], x["LA_answer"]
        ),
        axis=1,
    )

    results.to_csv(f"../ItPromptingData/{get_model_name(model_name)}_results.csv", mode="w", index=False)


def get_prompt_attachment(pipeline, prompt, question, HA_answer, LA_answer):
    full_prompt = f"""Leggi la frase, quindi rispondi alla domanda corrispondente sulla frase senza fornire commenti.
    frase: {prompt}
    domanda: {question}
    """
    outputs = pipeline(full_prompt, max_new_tokens=20)
    for output in outputs:
        print(f"Response: {output['generated_text']}\n\n")
    exit()

    return outputs[0]["generated_text"]


def get_model_name(full_model_name):
    if "/" not in full_model_name:
        return full_model_name
    else:
        return full_model_name.split("/", 1)[1]


if __name__ == "__main__":
    main()