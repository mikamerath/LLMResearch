import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import os


def main():
    # Italian Experiment HA % Plotting
    for file in os.listdir("../ResultsData"):
        data_df = pd.read_csv("../ResultsData/" + file)
        percep, nonpercep = get_surprisal_percents_verb_type(data_df)
        print(file)
        print(sorted(get_surprisal_differences(data_df[data_df["verb"] == "percep"])))
        plot_attachment_percentages(percep, nonpercep, file[:-12])
    exit()

    # for file in os.listdir("../ResultsDataEN"):
    #     data_df = pd.read_csv("../ResultsDataEN/" + file)
    #     sc, rc = get_surprisal_percents_verb_type(data_df)
    #     print(sorted(get_surprisal_differences(data_df)))
    #     plot_attachment_percentages_noun_type(sc, rc, file[:-12])

    # for file in os.listdir("../ResultsDataEN2"):
    #     data_df = pd.read_csv("../ResultsDataEN2/" + file)
    #     sc, rc = get_surprisal_percents_noun_type(data_df)
    #     plot_attachment_percentages_noun_type(sc, rc, file[:-12])


def get_surprisal_differences(df):
    surprisal_differences = []
    rows = df.iterrows()
    for (_, row1), (_, row2) in zip(rows, rows):
        surprisal_differences.append(row1["surprisal"] - row2["surprisal"])

    return surprisal_differences


def get_surprisal_percents_verb_type(df):
    perceptual_df = df[df["verb"] == "percep"]
    nonperceptual_df = df[df["verb"] == "nonpercep"]

    perceptual_percentages = dict(
        perceptual_df["llm_attachment"].value_counts(normalize=True)
    )
    nonperceptual_percentages = dict(
        nonperceptual_df["llm_attachment"].value_counts(normalize=True)
    )

    return perceptual_percentages["LA"], nonperceptual_percentages["LA"]


def get_surprisal_percents_noun_type(df):
    SC_df = df[df["clause"] == "SC"]
    RC_df = df[df["clause"] == "RC"]

    sc_percentages = dict(SC_df["llm_attachment"].value_counts(normalize=True))
    rc_percentages = dict(RC_df["llm_attachment"].value_counts(normalize=True))

    return sc_percentages["LA"], rc_percentages["LA"]


def plot_attachment_percentages(
    percep_la_percentage, nonpercep_la_percentage, model_name
):
    categories = ["Perceptual", "Nonperceptual"]
    attachment_vals = [
        1 - percep_la_percentage,
        1 - nonpercep_la_percentage,
    ]

    positions = np.arange(len(attachment_vals))
    width = 0.9

    bars = plt.bar(positions - width / 2, attachment_vals, width)
    for item in bars[::2]:
        item.set_color("orange")

    la_preference_legend = mpatches.Patch(color="blue", label="NonPerceptual HA %")
    ha_preference_legend = mpatches.Patch(color="orange", label="Perceptual HA %")

    plt.xticks(positions - width / 2, categories)
    plt.yticks(np.arange(0, 1.1, step=0.1))
    plt.ylabel("HA Preference %")
    plt.xlabel("Verb Type")
    plt.title(f"HA Preference Percentage for\n{model_name}")

    plt.legend(handles=[ha_preference_legend, la_preference_legend])
    plt.show()


def plot_attachment_percentages_noun_type(
    percep_la_percentage, nonpercep_la_percentage, model_name
):
    print(percep_la_percentage)
    print(nonpercep_la_percentage)
    categories = ["SC Available", "RC Only"]
    attachment_vals = [
        1 - percep_la_percentage,
        1 - nonpercep_la_percentage,
    ]

    positions = np.arange(len(attachment_vals))
    width = 0.9

    bars = plt.bar(positions - width / 2, attachment_vals, width)
    for item in bars[::2]:
        item.set_color("orange")

    la_preference_legend = mpatches.Patch(color="blue", label="SC HA %")
    ha_preference_legend = mpatches.Patch(color="orange", label="RC-Only HA %")

    plt.xticks(positions - width / 2, categories)
    plt.yticks(np.arange(0, 1.1, step=0.1))
    plt.ylabel("HA Preference %")
    plt.xlabel("Noun Type")
    plt.title(f"HA Preference Percentage for\n{model_name}")

    plt.legend(handles=[la_preference_legend, ha_preference_legend])
    plt.show()


if __name__ == "__main__":
    main()
