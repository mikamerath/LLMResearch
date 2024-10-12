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
        "Perceptual Surpfirsals\nfor Human LA",
        "Nonperceptual Verb\nSurprisals",
        "Nonperceptual Surprisals\nfor Human HA",
        "Nonperceptual Surprisals\nfor Human LA",
    ]

    model_names = [
        "LorenzoDeMattei/GePpeTto",
        "m-polignano-uniba/bert_uncased_L-12_H-768_A-12_italian_alb3rt0",
        "gsarti/it5-base",
    ]

    results = run_tests()
    results = split_results(results)
    plot_surprisals(results, plot_names)


def run_tests():
    geppetto = AutoModelForCausalLM.from_pretrained(
        "LorenzoDeMattei/GePpeTto", return_dict=True
    )
    geppetto_tokenizer = AutoTokenizer.from_pretrained(
        "LorenzoDeMattei/GePpeTto", use_fast=True
    )
    model = scorer.IncrementalLMScorer(
        geppetto, tokenizer=geppetto_tokenizer, device="cpu"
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

    results["llm_surprisal"] = surprisals
    results.to_csv("../ResultsData/geppetto_results.csv", index=False)
    return results


def split_results(df):
    perceptual_df = df[df["verb"] == "percep"]
    perceptual_ha_df = perceptual_df[perceptual_df["human_attachment"] == "HA"]
    perceptual_la_df = perceptual_df[perceptual_df["human_attachment"] == "LA"]
    nonperceptual_df = df[df["verb"] == "nonpercep"]
    nonperceptual_ha_df = nonperceptual_df[nonperceptual_df["human_attachment"] == "HA"]
    nonperceptual_la_df = nonperceptual_df[nonperceptual_df["human_attachment"] == "LA"]

    return [
        perceptual_df,
        perceptual_ha_df,
        perceptual_la_df,
        nonperceptual_df,
        nonperceptual_ha_df,
        nonperceptual_la_df,
    ]


def plot_surprisals(dfs, plot_titles):
    row = 0
    col = 0
    fig, ax = plt.subplots(nrows=2, ncols=3, figsize=(10, 10))
    for df, plot_name in zip(dfs, plot_titles):
        surprisals = df["surprisal"].tolist()
        ax[row, col].set_title(plot_name)
        ax[row, col].boxplot(surprisals)
        col += 1
        if col == 3:
            col = 0
            row += 1
    plt.tight_layout()
    plt.show()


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
