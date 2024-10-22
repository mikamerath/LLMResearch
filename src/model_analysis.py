import statsmodels.formula.api as smf
import pandas as pd

import os

from model_testing import split_results


def main():
    for file in os.listdir("../ResultsData"):
        data_df = pd.read_csv("../ResultsData/" + file)
        # all_split_results = split_results(data_df)
        # for result in all_split_results:
        get_mixed_linear_effect(data_df)


def get_mixed_linear_effect(df):
    result_model = smf.mixedlm(
        "surprisal ~ verb * human_attachment", data=df, groups=df["surprisal"]
    )
    fitted_model = result_model.fit()
    print(fitted_model.summary())


if __name__ == "__main__":
    main()
