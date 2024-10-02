from minicons import scorer
import torch
import numpy as np
import pandas as pd

from transformers import AutoModelForCausalLM, AutoTokenizer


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
    run_tests()
