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
    results["geppetto_attachment"] = italian_stimuli.apply(
        lambda x: (
            "LA"
            if model.token_score(x["sentence"], surprisal=True, base_two=True)
            else "HA"
        ),
        axis=1,
    )

    results.to_csv("../ResultsData/geppeto_results.csv", index=False)


# Returns True if va has a higher surprisal and False if vano has a higher surprisal
def compare_surprisals(logprobs):
    for i, prob in enumerate(logprobs[0]):
        if prob[0] == "va":
            if prob[1] > logprobs[0][i][1]:
                return True
            else:
                return False


if __name__ == "__main__":
    run_tests()
