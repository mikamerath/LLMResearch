import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from minicons import scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

from attachment_preference_plotting import get_surprisal_differences

def get_matrix_verbs(df):
    verbs = []
    sentence = df["sentence"]
    for thing in sentence.to_list():
        sentence = thing.split(" ")
        verbs.append(sentence[1])

    return verbs[::2]



def main():
    model_names = [
        "gePpeTto",
        "bert_uncased_L-12_H-768_A-12_italian_alb3rt0",
        "bert-base-multilingual-cased",
        "xlm-roberta-large",
        "xlm-mlm-17-1280",
        "umberto-commoncrawl-cased-v1"
    ]

    for model_name in model_names:
        ita_results = pd.read_csv(f"../ResultsDataITA/{model_name}_results.csv")

        # Filter out surprisals of 0
        if model_name == "xlm-mlm-17-1280":
            surprisal_results = get_surprisal_differences(ita_results)
            matrix_verbs = get_matrix_verbs(ita_results)
            condition = ["percep", "nonpercep"] * 21
            condition_set = [x for x in range(1,25) for _ in range(2)]
            condition_set = [x for x in condition_set if x != 7 and x != 15 and x != 19]
        else:
            surprisal_results = get_surprisal_differences(ita_results)
            matrix_verbs = get_matrix_verbs(ita_results)
            condition = ["percep", "nonpercep"] * 24
            condition_set = [x for x in range(1,25) for _ in range(2)]


        ita_results = pd.DataFrame({"surprisal": surprisal_results,
                                   "condition": condition,
                                   "verb": matrix_verbs,
                                   "set": condition_set})


        min_surprisal = int(ita_results["surprisal"].min())
        max_surprisal = int(ita_results["surprisal"].max() + 1)

        grouped = ita_results.groupby('set')
        rowlength = 4
        fig, axs = plt.subplots(figsize=(10,10), 
                            nrows=6, ncols=rowlength,     # fix as above
                            gridspec_kw=dict(hspace=0.8)) # Much control of gridspec

        targets = zip(grouped.groups.keys(), axs.flatten())
        for i, (key, ax) in enumerate(targets):
            group = grouped.get_group(key)
            xs = [0.25, 0.75]
            ys = group["surprisal"]
            verbs = group["verb"].to_list()
            ax.scatter(x=xs, y=ys)
            ax.set_xticks([0, 0.25, 0.75, 1], ["", verbs[0], verbs[1], ""])
            ax.set_yticks(np.arange(min_surprisal - 5, max_surprisal + 5, int((max_surprisal + 3 - min_surprisal) / 3)))
            ax.set_title(f'set={group["set"].to_list()[0]}')

        fig.suptitle(f"(HA - LA) surprisal for disambiguating verb by set for model: {model_name}")
        plt.show()




if __name__ == "__main__":
    main()