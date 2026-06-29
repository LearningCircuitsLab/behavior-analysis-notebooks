import marimo

__generated_with = "0.23.6"
app = marimo.App()


@app.cell
def _():
    import lecilab_behavior_analysis.utils as utils
    import lecilab_behavior_analysis.df_transforms as dft
    import lecilab_behavior_analysis.plots as plots
    import lecilab_behavior_analysis.figure_maker as figure_maker
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    import time
    from IPython.display import clear_output


    return Path, clear_output, np, pd, plt, sns, time, utils


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read data from all sources
    """)
    return


@app.cell
def _(Path, clear_output, pd, time, utils):
    # Automatic data
    project = "visual_and_COT_data"
    animals=['ACV001', 'ACV002', 'ACV003', 'ACV004', 'ACV005', 'ACV006', 'ACV007', 'ACV008', 'ACV009', 'ACV010']
    df_list = []
    for mouse in animals:
        local_path = Path(utils.get_outpath()) / Path(project) / Path("sessions") / Path(mouse)
        df = pd.read_csv(local_path / Path(f'{mouse}.csv'), sep=";")
        # select only auditory easy
        df_list.append(df[df["current_training_stage"] == "TwoAFC_auditory_easy"])
        print(f"Loaded data for {mouse}.")
    # concatenate the dataframes
    df_a1 = pd.concat(df_list, ignore_index=True)
    clear_output(wait=True)
    time.sleep(.5)
    print("Data read successfully.")
    return (df_a1,)


@app.cell
def _(df_a1, pd):
    # keep only relevant columns
    df_a1c = df_a1[["session", "date", "trial", "subject", "correct"]]
    # add the cumulative number of trials per subject
    df_a1c["cumulative_trials"] = df_a1c.groupby("subject")["trial"].cumcount() + 1
    # add the day since the first session for each subject
    df_a1c["day"] = df_a1c.groupby("subject")["date"].transform(lambda x: (pd.to_datetime(x) - pd.to_datetime(x.min())).dt.days)
    return (df_a1c,)


@app.cell
def _(Path, clear_output, pd, time, utils):
    # NUO001 batch
    project2 = "COT_cannula_data"
    animals2 = ['NUO001', 'NUO002', 'NUO003', 'NUO004', 'NUO005', 'NUO006', 'NUO007', 'NUO008', 'NUO009', 'NUO010', 'NUO011', 'NUO012']
    df_list2 = []
    for mouse2 in animals2:
        local_path2 = Path(utils.get_outpath()) / Path(project2) / Path("sessions") / Path(mouse2)
        df2 = pd.read_csv(local_path2 / Path(f'{mouse2}.csv'), sep=";")
        # select only auditory easy
        df_list2.append(df2[df2["current_training_stage"] == "TwoAFC_auditory_easy"])
        print(f"Loaded data for {mouse2}.")
    # concatenate the dataframes
    df_a2 = pd.concat(df_list2, ignore_index=True)
    clear_output(wait=True)
    time.sleep(.5)
    print("Data read successfully.")
    return (df_a2,)


@app.cell
def _(df_a2, pd):
    # keep only relevant columns
    df_a2c = df_a2[["session", "date", "trial", "subject", "correct"]]
    # add the cumulative number of trials per subject
    df_a2c["cumulative_trials"] = df_a2c.groupby("subject")["trial"].cumcount() + 1
    # add the day since the first session for each subject
    df_a2c["day"] = df_a2c.groupby("subject")["date"].transform(lambda x: (pd.to_datetime(x) - pd.to_datetime(x.min())).dt.days)
    return (df_a2c,)


@app.cell
def _(Path, clear_output, pd, time, utils):
    # NUO058 batch
    project3 = "COT_cannula_GAD2_data"
    animals3 = ['NUO057', 'NUO058', 'NUO059', 'NUO060', 'NUO061', 'NUO062', 'NUO063', 'NUO064', 'NUO065']
    df_list3 = []
    for mouse3 in animals3:
        local_path3 = Path(utils.get_outpath()) / Path(project3) / Path("sessions") / Path(mouse3)
        df3 = pd.read_csv(local_path3 / Path(f'{mouse3}.csv'), sep=";")
        # select only auditory easy
        df_list3.append(df3[df3["current_training_stage"] == "TwoAFC_auditory_easy"])
        print(f"Loaded data for {mouse3}.")
    # concatenate the dataframes
    df_a3 = pd.concat(df_list3, ignore_index=True)
    clear_output(wait=True)
    time.sleep(.5)
    print("Data read successfully.")
    return (df_a3,)


@app.cell
def _(df_a3, pd):
    # keep only relevant columns
    df_a3c = df_a3[["session", "date", "trial", "subject", "correct"]]
    # add the cumulative number of trials per subject
    df_a3c["cumulative_trials"] = df_a3c.groupby("subject")["trial"].cumcount() + 1
    # add the day since the first session for each subject
    df_a3c["day"] = df_a3c.groupby("subject")["date"].transform(lambda x: (pd.to_datetime(x) - pd.to_datetime(x.min())).dt.days)
    return (df_a3c,)


@app.cell
def _(df_a3c, pd, plt, sns):
    # clean here the issues with the sound not working
    # plot a line for each subject within a batch to show how they are performing according to the date
    # calculate first the percent correct per day for each subject, then plot it
    # transform the date to year-month-day format and make it continuous
    df_test = df_a3c.copy()
    df_test["date"] = pd.to_datetime(df_test["date"]).dt.date
    df_summary = df_test.groupby(["date"]).agg(percent_correct=("correct", "mean")).reset_index()
    plt.figure(figsize=(14, 6))
    sns.lineplot(data=df_summary, x="date", y="percent_correct", markers=True)
    # add all points in the x axis as vertical lines to show the sessions
    for date in df_summary["date"]:
        plt.axvline(x=date, color="gray", linestyle="--", alpha=0.5)
    plt.xlabel("Date")
    plt.show()
    return


@app.cell
def _(df_a1c, df_a2c, df_a3c, pd):
    # remove data after the 1st of July for batch A1
    df_a1c["date"] = pd.to_datetime(df_a1c["date"])
    df_a1cc = df_a1c[df_a1c["date"] <= pd.to_datetime("2025-07-01")]
    # 10th of december for batch A2
    df_a2c["date"] = pd.to_datetime(df_a2c["date"])
    df_a2cc = df_a2c[df_a2c["date"] <= pd.to_datetime("2025-12-10")]
    # 24th of April for batch A3
    df_a3c["date"] = pd.to_datetime(df_a3c["date"])
    df_a3cc = df_a3c[df_a3c["date"] <= pd.to_datetime("2026-04-24")]
    return df_a1cc, df_a2cc, df_a3cc


@app.cell
def _(df_a1cc, df_a2cc, df_a3cc, pd):
    # concatenate all automatic dataframes, adding them a column to identify the batch
    df_a1cc["batch"] = "A1"
    df_a2cc["batch"] = "A2"
    df_a3cc["batch"] = "A3"
    df_auto = pd.concat([df_a1cc, df_a2cc, df_a3cc], ignore_index=True)
    # add the mode
    df_auto["mode"] = "automatic"
    return (df_auto,)


@app.cell
def _(df_auto):
    # drop session column
    df_auto.drop(columns=["session", "date", "trial"], inplace=True)
    return


@app.cell
def _(Path, pd, utils):
    # Manual data, from postdoc.
    df_cas = pd.read_csv(Path(utils.get_outpath()) / "postdoc_data" / "Chronic-lesions_dataframe.csv", index_col=0)
    df_6o = pd.read_csv(Path(utils.get_outpath()) / "postdoc_data" / "6OHDA_dataframe.csv", index_col=0)
    df_opto = pd.read_csv(Path(utils.get_outpath()) / "postdoc_data" / "Optoinhibition-through-learning_dataframe.csv", index_col=0)
    return df_6o, df_cas, df_opto


@app.cell
def _(df_6o, df_cas, df_opto, pd):
    # select relevant animals from the manual training
    df_casc = df_cas[df_cas.ExperimentalGroup.isin(["Control", "CortexBuffer"])]
    # keep only relevant columns
    df_casc = df_casc[["AnimalID", "FullSessionTime", "CumulativeTrialNumberByProtocol", "FirstPokeCorrect"]].copy()
    # calculate as above
    df_casc["day"] = df_casc.groupby("AnimalID")["FullSessionTime"].transform(lambda x: (pd.to_datetime(x) - pd.to_datetime(x.min())).dt.days)
    df_casc["batch"] = "Chronic lesions"

    df_6oc = df_6o[df_6o.ExperimentalGroup.isin(["Control", "CortexBuffer"])]
    df_6oc = df_6oc[["AnimalID", "FullSessionTime", "CumulativeTrialNumberByProtocol", "FirstPokeCorrect"]].copy()
    df_6oc["day"] = df_6oc.groupby("AnimalID")["FullSessionTime"].transform(lambda x: (pd.to_datetime(x) - pd.to_datetime(x.min())).dt.days)
    df_6oc["batch"] = "6OHDA"

    df_optoc = df_opto[["AnimalID", "FullSessionTime", "CumulativeTrialNumberByProtocol", "FirstPokeCorrect"]].copy()
    df_optoc["day"] = df_optoc.groupby("AnimalID")["FullSessionTime"].transform(lambda x: (pd.to_datetime(x) - pd.to_datetime(x.min())).dt.days)
    df_optoc["batch"] = "Optoinhibition"

    # merge them
    df_manual = pd.concat([df_casc, df_6oc, df_optoc], ignore_index=True)
    # add mode
    df_manual["mode"] = "manual"
    # rename columns to match the automatic dataframe
    df_manual.rename(columns={"AnimalID": "subject", "CumulativeTrialNumberByProtocol": "cumulative_trials", "FirstPokeCorrect": "correct"}, inplace=True)
    # drop FullSession Time column
    df_manual.drop(columns=["FullSessionTime"], inplace=True)
    return (df_manual,)


@app.cell
def _(df_manual):
    df_manual.head()
    return


@app.cell
def _():
    # save the dataframe to get it faster next time
    # df_ma = pd.concat([df_manual, df_auto], ignore_index=True)
    # df_ma.to_csv(Path(utils.get_outpath()) / "analyzed_dfs" / "manual_vs_automatic_training.csv", index=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Run analysis
    """)
    return


@app.cell
def _(Path, pd, utils):
    # read data
    df_ma = pd.read_csv(Path(utils.get_outpath()) / "analyzed_dfs" / "manual_vs_automatic_training.csv")
    # correct column a mix of 0s, 1s and Trues, Falses, unify
    df_ma["correct"] = df_ma["correct"].apply(lambda x: 1 if x in [1, 1.0, True, "1", "True", "1.0"] else 0)
    return (df_ma,)


@app.cell
def _(df_ma):
    df_ma
    return


@app.cell
def _(df_ma):
    # calculate, per animal, the average percent correct per day
    df_ma_summary = df_ma.groupby(["subject", "day", "mode", "batch"]).agg(percent_correct=("correct", "mean")).reset_index()
    return (df_ma_summary,)


@app.cell
def _(df_ma_summary, plt, sns):
    # make a plot of the learning curves for each batch, with day on the x axis and percent correct on the y axis, and a separate line for manual and automatic
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_ma_summary, x="day", y="percent_correct", hue="mode", style="batch", markers=True)
    plt.xlabel("Day")
    plt.ylabel("Percent Correct")
    plt.title("Learning Curves: Manual vs Automatic")
    plt.legend(title="Mode")
    plt.xlim(0, 20)
    plt.show()
    return


@app.cell
def _(df_ma, plt, sns):
    # do it by number of trials, making a rolling window every 100 trials
    df_ma["trial_bin"] = (df_ma["cumulative_trials"] // 100) * 100
    df_ma_summary_trials = df_ma.groupby(["subject", "trial_bin", "mode", "batch"]).agg(percent_correct=("correct", "mean")).reset_index()
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_ma_summary_trials, x="trial_bin", y="percent_correct", hue="mode", style="batch", markers=True)
    plt.xlabel("Cumulative Trials")
    plt.ylabel("Percent Correct")
    plt.title("Learning Curves by Cumulative Trials: Manual vs Automatic")
    plt.legend(title="Mode")
    plt.xlim(0, 5000)
    nuo9 = df_ma_summary_trials[df_ma_summary_trials["subject"] == "NUO001"]
    plt.plot(nuo9["trial_bin"], nuo9["percent_correct"], color="red")
    plt.show()
    return (df_ma_summary_trials,)


@app.cell
def _(df_ma_summary_trials, plt):
    # make a plot showing lines for each subject, with the color based on the mode
    plt.figure(figsize=(12, 6))
    color_map = {"manual": "blue", "automatic": "orange"}
    for subject in df_ma_summary_trials["subject"].unique():
        subject_data = df_ma_summary_trials[df_ma_summary_trials["subject"] == subject]
        mode = subject_data["mode"].iloc[0]
        plt.plot(subject_data["trial_bin"], subject_data["percent_correct"], label=subject, color=color_map[mode], alpha=0.2)
    plt.ylabel("Percent Correct (Rolling Mean)")
    plt.xlim(0, 5000)
    plt.show()
    return


@app.cell
def _(df_ma_summary_trials):
    df_ma_summary_trials.head()
    return


@app.cell
def _(np, pd):
    import scipy.optimize as opt

    # define this weibull y = A {1 – 2^ – [(x/L)^S]}
    def weibull_func(x, a, l, s):
        return 50 + a * (
            1 - 2 **(
                -(x / l) ** s)
        )


    def derivative_weibull_func(x, a, l, s):
        ln2 = np.log(2)
        term1 = a * ln2 * s
        term2 = (x ** (s - 1)) / (l ** s)
        term3 = 2 ** (-(x / l) ** s)

        return term1 * term2 * term3


    def get_df_of_behavior_model_by_animal(df_to_plot):

        ans_list = np.sort(df_to_plot.subject.unique())
        num_ans = len(ans_list)
        # create a diccionary to store the results, and lists to rescale the data
        fit_dir = {}
        xmeans_list = []
        xsd_list = []
        der_max_list = []
        sum_of_squared_errors_weibull = []
        sum_of_squared_errors_sigmoid = []
        mode_list = []
        batch_list = []

        # process data from all animals
        for counter, subject in enumerate(ans_list):
            df = df_to_plot[df_to_plot.subject == subject][
                [
                    "cumulative_trials",
                    "perf25",
                    "mode",
                    "batch",
                ]
            ].dropna()

            # define values
            xdata = np.array(df.cumulative_trials)
            ydata = np.array(df.perf25)

            # Define a cost function: here using the mean squared error
            def cost_func(x):
                return np.mean(
                    np.square(
                        weibull_func(xdata, x[0], x[1], x[2]) - ydata
                    )
                )

            # Set up a better initial guess based on expected range
            initial_guess = [50, 700, .5]  # Since x and y are scaled, start with values in normalized range
            bounds = ((0.1, 100), (0, 5000), (0.1, 5.0))  # Adjusted bounds to better reflect expected parameter range

            # Step 2: Perform the optimization on the normalized data using a different method ('Powell' or 'L-BFGS-B')
            res = opt.minimize(cost_func, initial_guess, method='Powell', bounds=bounds)

            # Calculate the maximum of the derivative function
            xs = np.arange(0, len(xdata), 1)
            # der_max = np.max(derivative_weibull_func(xs, *res.x))
            # der_max_list.append(der_max)
            weibull_values = weibull_func(xdata, *res.x)
            der_max_list.append(np.max(np.diff(weibull_values)))
            sum_of_squared_errors_weibull.append(np.sum((weibull_values - ydata) ** 2))

            # update dicctionary and lists
            fit_dir[subject] = res
            xmeans_list.append(xdata.mean())
            xsd_list.append(xdata.std())
            mode_list.append(df["mode"].unique()[0])
            batch_list.append(df.batch.unique()[0])


        # convert to dataframe
        fit_df = pd.DataFrame(
            {
                "subject": list(fit_dir.keys()),
                "a": [v.x[0] for k, v in fit_dir.items()],
                "l": [v.x[1] for k, v in fit_dir.items()],
                "s": [v.x[2] for k, v in fit_dir.items()],
                "max_of_der": der_max_list,
                "sum_of_squared_errors_weibull": sum_of_squared_errors_weibull,
                "mode": mode_list,
                "batch": batch_list
            }
        )
        # get the Experimental procedure
        # fit_df["mode"] = fit_df["subject"].apply(
        #     lambda x: df_to_plot[
        #         df_to_plot.subject == x
        #     ].mode.unique()[0]
        # )
        # fit_df["batch"] = fit_df["subject"].apply(
        #     lambda x: df_to_plot[
        #         df_to_plot.subject == x
        #     ].batch.unique()[0]
        # )

        return fit_df

    return get_df_of_behavior_model_by_animal, weibull_func


@app.cell
def _(df_ma):
    # calculate the performance as a rolling window of 50 trials
    df_ma["perf25"] = df_ma.groupby("subject")["correct"].transform(lambda x: x.rolling(window=100, min_periods=25).mean()) * 100
    return


@app.cell
def _(df_ma):
    df_ma[df_ma.subject == "CL-25"]["mode"]
    return


@app.cell
def _(df_ma, get_df_of_behavior_model_by_animal):
    fit_df = get_df_of_behavior_model_by_animal(df_ma)
    return (fit_df,)


@app.cell
def _(fit_df):
    fit_df
    return


@app.cell
def _(df_ma, fit_df, np, plt, weibull_func):
    # select an animal and plot its performance and the fitting overlaid
    nanimals = len(df_ma.subject.unique())

    fig, ax = plt.subplots(figsize=(15, 15), ncols = 7, nrows = 7, sharex=True, sharey=True)
    for i, animal in enumerate(df_ma.subject.unique()):
        plt.subplot(7, 7, i + 1)
        plt.scatter(df_ma[df_ma.subject == animal].cumulative_trials, df_ma[df_ma.subject == animal].perf25, label="Data", color="blue")
        x_fit = np.linspace(0, len(df_ma[df_ma.subject == animal]), 100)
        y_fit = weibull_func(x_fit, *fit_df[fit_df.subject == animal][["a", "l", "s"]].values[0])
        plt.plot(x_fit, y_fit, label="Weibull Fit", color="red")
        # plt.xlabel("Trials")
    # plt.ylabel("Percent Correct")
        plt.title(f" {animal}")
    # plt.legend()
    # plt.xlim(0, 5000)
    # plt.ylim(0, 100)
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(fit_df, plt, sns):
    # plot the distributions of the max_of_der according to the mode
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=fit_df, x="mode", y="max_of_der", showfliers=False)
    plt.show()
    return


@app.cell
def _(fit_df):
    # calculate the scaled variance of the max_of_der across batches
    variance_by_batch = fit_df.groupby("batch")["max_of_der"].var()
    scaled_variance_by_batch = variance_by_batch / variance_by_batch.sum()
    print(scaled_variance_by_batch)
    return


if __name__ == "__main__":
    app.run()
