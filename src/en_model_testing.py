from minicons import scorer
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    model_names = [
        # "bert-base-multilingual-cased",
        # "bert-base-uncased",
        # "xlm-roberta-large",
        # "FacebookAI/xlm-mlm-17-1280",
        "gpt2"
    ]

    for model_name in model_names:
        # For English experiment 1
        print(model_name)
        results = run_tests(model_name, "../TestData/english_stimuli_1.csv")

        # For English experiment 2
        # results = run_tests(model_name, "../TestData/english_stimuli_2.csv")
        # results = split_results(results)


def run_tests(model_name, model_stimuli):
    llm_model = AutoModelForCausalLM.from_pretrained(model_name, return_dict=True)
    llm_model_tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = scorer.IncrementalLMScorer(
        llm_model, tokenizer=llm_model_tokenizer, device="cpu"
    )

    english_stimuli = pd.read_csv(model_stimuli)
    # For English experiment 1
    english_stimuli = english_stimuli[["sentence", "verb", "human_attachment", "set"]]
    # For English experiment 2
    # english_stimuli = english_stimuli[["sentence", "clause", "human_attachment", "set"]]

    results = english_stimuli.copy(deep=True)
    results["surprisal"] = english_stimuli.apply(
        lambda x: get_attachment_surprisals(
            model.token_score(x["sentence"], surprisal=True, base_two=True)
        ),
        axis=1,
    )

    surprisals = []
    print(results)
    rows = results.iterrows()
    for (i, row1), (j, row2) in zip(rows, rows):
        if row1["surprisal"] > row2["surprisal"]:
            if "were" in row1["sentence"]:
                surprisals += ["HA"] * 2
            else:
                surprisals += ["LA"] * 2
        else:
            if "were" in row1["sentence"]:
                surprisals += ["LA"] * 2
            else:
                surprisals += ["HA"] * 2

    results_model_name = get_model_name(model_name)
    results["llm_attachment"] = surprisals
    # English experiment 1
    results.to_csv(f"../ResultsDataEN/{results_model_name}_results.csv", index=False)
    # English experiment 2
    # results.to_csv(f"../ResultsDataEN2/{results_model_name}_results.csv", index=False)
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


def split_results_scs(df):
    rc_df = df[df["clause"] == "RC"]
    sc_df = df[df["clause"] == "SC"]
    rc_la_df = rc_df[rc_df["human_attachment"] == "LA"]
    rc_ha_df = rc_df[rc_df["human_attachment"] == "HA"]
    sc_la_df = sc_df[sc_df["human_attachment"] == "LA"]
    sc_ha_df = sc_df[sc_df["human_attachment"] == "HA"]

    return [sc_df, rc_df, sc_la_df, sc_ha_df, rc_la_df, rc_ha_df]


# Returns surprisal value of 
def get_attachment_surprisals(logprobs):
    found_that = False
    for i, prob in enumerate(logprobs[0]):
        if "that" in prob[0]:
            print("Found that")
            found_that = True
        if "was" in prob[0] and found_that:
            return prob[1]
        elif "were" in prob[0] and found_that:
            return prob[1]


if __name__ == "__main__":
    main()
