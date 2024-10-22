from minicons import scorer
from matplotlib import pyplot as plt
import torch
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    plot_names = [
        "Perceptual Verb\nSurprisals",
        "Perceptual Verb Surprisals\nfor Human HA",
        "Perceptual Surprisals\nfor Human LA",
        "Nonperceptual Verb\nSurprisals",
        "Nonperceptual Surprisals\nfor Human HA",
        "Nonperceptual Surprisals\nfor Human LA",
    ]

    model_names = [
        "LorenzoDeMattei/GePpeTto",
        "m-polignano-uniba/bert_uncased_L-12_H-768_A-12_italian_alb3rt0",
        # # "gsarti/it5-base",
        "bert-base-multilingual-cased",
        "xlm-roberta-large",
        "FacebookAI/xlm-mlm-17-1280",
    ]

    for model_name in model_names:
        results = run_tests(model_name)
        results = split_results(results)


def run_tests(model_name):
    llm_model = AutoModelForCausalLM.from_pretrained(model_name, return_dict=True)
    llm_model_tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = scorer.IncrementalLMScorer(
        llm_model, tokenizer=llm_model_tokenizer, device="cpu"
    )

    italian_stimuli = pd.read_csv("../TestData/italian_stimuli.csv")
    italian_stimuli = italian_stimuli[["sentence", "verb", "attachment"]]

    results = italian_stimuli.copy(deep=True)
    results = results.rename({"attachment": "human_attachment"}, axis=1)
    results["surprisal"] = italian_stimuli.apply(
        lambda x: get_attachment_surprisals(
            model.token_score(x["sentence"], surprisal=True, base_two=True)
        ),
        axis=1,
    )

    surprisals = []
    rows = results.iterrows()
    for (i, row1), (j, row2) in zip(rows, rows):
        if row1["surprisal"] > row2["surprisal"]:
            if "vano" in row1["sentence"]:
                surprisals += ["HA"] * 2
            else:
                surprisals += ["LA"] * 2
        else:
            if "vano" in row1["sentence"]:
                surprisals += ["LA"] * 2
            else:
                surprisals += ["HA"] * 2

    results_model_name = get_model_name(model_name)
    results["llm_surprisal"] = surprisals
    results.to_csv(f"../ResultsData/{results_model_name}_results.csv", index=False)
    return results


def get_model_name(full_model_name):
    if "/" not in full_model_name:
        return full_model_name
    else:
        return full_model_name.split("/", 1)[1]


# Order of the returned list is:
# 0. All perceptual verb sentence rows
# 1. All nonperceptual verb sentence rows
# 2. Perceptual verb sentence rows with LA
# 3. Perceptual verb sentence rows with HA
# 4. Nonperceptual verb sentence rows with LA
# 5. Nonperceptual verb sentence rows with HA


def split_results(df):
    print(df.head())
    perceptual_df = df[df["verb"] == "percep"]
    nonperceptual_df = df[df["verb"] == "nonpercep"]
    perceptual_la_df = perceptual_df[perceptual_df["human_attachment"] == "LA"]
    perceptual_ha_df = perceptual_df[perceptual_df["human_attachment"] == "HA"]
    nonperceptual_la_df = nonperceptual_df[nonperceptual_df["human_attachment"] == "LA"]
    nonperceptual_ha_df = nonperceptual_df[nonperceptual_df["human_attachment"] == "HA"]

    return [
        perceptual_df,
        nonperceptual_df,
        perceptual_la_df,
        perceptual_ha_df,
        nonperceptual_la_df,
        nonperceptual_ha_df,
    ]


# Returns True if va has a higher surprisal and False if vano has a higher surprisal
def get_attachment_surprisals(logprobs):
    # print(logprobs)
    found_che = False
    for i, prob in enumerate(logprobs[0]):
        if prob[0] == "che":
            found_che = True
        if "va" in prob[0] and found_che:
            return prob[1]
        elif "vano" in prob[0] and found_che:
            return prob[1]


if __name__ == "__main__":
    main()
