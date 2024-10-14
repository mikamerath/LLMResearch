import pandas as pd
import numpy as np
from scipy import stats

from model_testing import split_results

import os


def main():
    for file in os.listdir("../ResultsData"):
        geppetto_frame = pd.read_csv("../ResultsData/" + file)
        all_split_results = split_results(geppetto_frame)
        print(file)
        run_model_analysis(all_split_results[0], all_split_results[3])
        run_model_analysis(all_split_results[1], all_split_results[4])
        run_model_analysis(all_split_results[2], all_split_results[5])
    return 0


def run_model_analysis(df1, df2):
    first = df1["surprisal"].to_list()
    first = [x for x in first if str(x) != "nan"]
    second = df2["surprisal"].to_list()
    second = [x for x in second if str(x) != "nan"]

    t_statistic, p_value = stats.ttest_rel(first, second)
    print(f"t statistic: {t_statistic}\n p value: {p_value}\n\n")


if __name__ == "__main__":
    main()
