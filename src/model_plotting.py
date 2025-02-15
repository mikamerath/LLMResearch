import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from en_model_testing import split_results, split_results_scs

import os


# Order of the returned list is:
# 0. All perceptual verb sentence rows
# 1. Perceptual verb sentence rows with HA
# 2. Perceptual verb sentence rows with LA
# 3. All nonperceptual verb sentence rows
# 4. Nonperceptual verb sentence rows with HA
# 5. Nonperceptual verb sentence rows with LA


def main():
    # for file in os.listdir("../ResultsData"):
    #     data_df = pd.read_csv("../ResultsData/" + file)
    #     print(file)
    #     all_split_results = split_results(data_df)

    #     plot_comparison_surprisals(
    #         all_split_results,
    #         f"Surprisal Values for Perceptual (P) and Nonperceptual (N) Verbs\n for {file[:-12]} Model",
    #     )

    # Experiment 1
    # for file in os.listdir("../ResultsDataEN"):
    #     data_df = pd.read_csv("../ResultsDataEN/" + file)
    #     print(file)
    #     all_split_results = split_results(data_df)

    #     plot_comparison_surprisals(
    #         all_split_results,
    #         f"English stimuli surprisal values for\n{file[:-12]} Model for English experiment 1",
    #     )

    # Experiment 2
    # for file in os.listdir("../ResultsDataEN2"):
    #     data_df = pd.read_csv("../ResultsDataEN2/" + file)
    #     print(file)
    #     all_split_results = split_results_scs(data_df)

    #     plot_comparison_surprisals(
    #         all_split_results,
    #         f"English stimuli surprisal values for\n{file[:-12]} Model for English experiment 2",
    #     )

    return 0


def run_model_analysis(df1, df2):
    first = df1["surprisal"].to_list()
    first = [x for x in first if str(x) != "nan"]
    second = df2["surprisal"].to_list()
    second = [x for x in second if str(x) != "nan"]

    t_statistic, p_value = stats.ttest_rel(first, second)
    print(f"t statistic: {t_statistic}\n p value: {p_value}\n\n")


def plot_comparison_surprisals(all_dfs, plot_title):
    # HA_surprisals = HA_df["surprisal"].tolist()
    # LA_surprisals = LA_df["surprisal"].tolist()
    percep_and_nonpercep_surprisals = all_dfs[:2]
    other_surprisals = all_dfs[-4:]
    combined = []
    for df in percep_and_nonpercep_surprisals:
        df_list = df["surprisal"].tolist()
        df_list = [x for x in df_list if str(x) != "nan"]
        combined.append(df_list)

    split_combined = []
    for df in other_surprisals:
        df_list = df["surprisal"].tolist()
        df_list = [x for x in df_list if str(x) != "nan"]
        print(len(df_list))
        split_combined.append(df_list)

    # The surprisals for xlm-mlm-17 have nans, should investigate this
    # HA_surprisals = [x for x in HA_surprisals if str(x) != "nan"]
    # LA_surprisals = [x for x in LA_surprisals if str(x) != "nan"]

    split_initial_positions = [0.3, 0.67, 1.35, 1.72]

    split_plot_positions = [
        [pos] * len(split_combined[0]) for pos in split_initial_positions
    ]
    fig, ax = plt.subplots()
    ax.boxplot(split_combined, positions=split_initial_positions)
    plt.scatter(
        x=split_plot_positions,
        y=split_combined,
        facecolors="red",
        edgecolors="red",
        s=15,
    )
    # Italian and English experiment 1 x label
    ax.set_xticklabels(
        [
            "P LA",
            "P HA",
            "N LA",
            "N HA",
        ]
    )

    # Engish experiment 2 x label
    # ax.set_xticklabels(
    #     [
    #         "RC-only LA",
    #         "RC-only HA",
    #         "SC LA",
    #         "SC HA",
    #     ]
    # )

    # Italian and English experiment 1 x label
    ax.set_xlabel(
        "Perceptual (P) vs nonperceptual (N) verb sentences with either HA or LA"
    )

    # English experiment 2 x label
    # ax.set_xlabel("RC-only vs SC sentences with either HA or LA")

    ax.set_ylabel("Surprisal value for disambiguating verb (was/were)")
    ax.set_title(plot_title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
