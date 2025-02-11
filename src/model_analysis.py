import statsmodels.formula.api as smf
import pandas as pd

import os
import time

from en_model_testing import split_results, split_results_scs


def main():
    for file in os.listdir("../ResultsData"):
        data_df = pd.read_csv("../ResultsData/" + file)
        all_split_results = split_results(data_df)
        get_mixed_linear_effect(data_df)
        print(file)


def get_mixed_linear_effect(df):
    result_model = smf.mixedlm(
        "surprisal ~ clause * human_attachment", data=df, groups=df["set"]
    )
    fitted_model = result_model.fit()
    print(fitted_model.summary())


def get_attachment_counts(df):
    total_predictions = len(df)
    print(total_predictions)
    LA_preference_percep = df[(df["llm_surprisal"] == "LA") & (df["verb"] == "percep")]
    print(f"# P LA: {len(LA_preference_percep)}")

    HA_preference_percep = df[(df["llm_surprisal"] == "HA") & (df["verb"] == "percep")]
    print(f"# P HA: {len(HA_preference_percep)}")

    LA_preference_stative = df[
        (df["llm_surprisal"] == "LA") & (df["verb"] == "nonpercep")
    ]
    print(f"# S LA: {len(LA_preference_stative)}")

    HA_preference_stative = df[
        (df["llm_surprisal"] == "HA") & (df["verb"] == "nonpercep")
    ]
    print(f"# S HA: {len(HA_preference_stative)}")


if __name__ == "__main__":
    main()
