from preprocessing import Preprocessing
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tabulate import tabulate
import numpy as np
from sklearn.preprocessing import StandardScaler
import pandas as pd
import os


# Analysis class
class Analysis(Preprocessing):
    def __init__(self):
        super().__init__()

        # directory for saved plots
        self.directory_saved_plots = "saved_plots"

    def table_analysis(self):
        """
        create table for analysis
        """
        dict_analysis_file = {"name": [], "number_of_unit": [], "shape": []}
        dict_analysis_unit = {}

        for path_csv_file in self.path_csv_files:

            # df
            df = pd.read_csv(path_csv_file)

            # name of csv file
            name_file = path_csv_file.split("/")[-1].split(".")[0]
            dict_analysis_file["name"].append(name_file)

            # shape
            dict_analysis_file["shape"].append(df.shape)

            # number of unit and number instance of each unit
            if name_file.startswith("RUL"):
                dict_analysis_file["number_of_unit"].append(len(df))
                dict_analysis_unit[name_file] = df.iloc[:, 0].tolist()

            else:
                dict_analysis_file["number_of_unit"].append(df.iloc[:, 0].nunique())
                unit, count = np.unique(df.iloc[:, 0], return_counts=True)
                dict_analysis_unit[name_file] = count.tolist()

        # append to have all same len values for dict_analysis_unit
        max_len_values_dict_unit = max([len(i) for i in dict_analysis_unit.values()])
        dict_analysis_unit["1unit"] = list(range(1, max_len_values_dict_unit + 1))
        for k, v in dict_analysis_unit.items():
            dict_analysis_unit[k] = v + [None] * (max_len_values_dict_unit - len(v))
        dict_analysis_unit = {
            k: dict_analysis_unit[k] for k in sorted(dict_analysis_unit.keys())
        }

        # create tabular
        tabular_file = tabulate(tabular_data=dict_analysis_file, headers="keys")
        tabular_unit = tabulate(tabular_data=dict_analysis_unit, headers="keys")

        return tabular_file, tabular_unit

    def load_visualize_df(
        self, name_subset, type_data, engine, feature=None, normalize=False
    ):
        """
        load the ts given name_subset, type_data, engine, feature, normalize
        """
        # load data csv train
        path_train_csv = os.path.join(
            self.path_cmapss_directory, f"train_{name_subset}.csv"
        )
        df_train = pd.read_csv(path_train_csv).astype(float)

        # load data csv test
        path_test_csv = os.path.join(
            self.path_cmapss_directory, f"test_{name_subset}.csv"
        )
        df_test = pd.read_csv(path_test_csv).astype(float)

        # normalize
        if normalize:
            scaler = StandardScaler()
            df_train.iloc[:, 2:] = scaler.fit_transform(df_train.iloc[:, 2:])
            df_test.iloc[:, 2:] = scaler.transform(df_test.iloc[:, 2:])

        # check if train or test
        df = df_train if type_data == "train" else df_test

        # # check if plot single or multiple engine
        if engine not in [None, "all"]:
            indices_engine = np.where(df.iloc[:, 0] == engine)[0]
            df = df.iloc[indices_engine, 2:]
            df = df.iloc[:, [feature - 2]] if feature not in [None, "all"] else df

        # load RUL_name_subset.csv only for test, for train rul = 0
        if type_data == "train":
            rul = 0
        else:
            path_rul_test = os.path.join(
                self.path_cmapss_directory, f"RUL_{name_subset}.csv"
            )
            df_rul = pd.read_csv(path_rul_test)
            rul = df_rul.iloc[int(engine) - 1, 0] if engine is not None else None

        return df, rul

    def plot_visualize_feature_histogram(
        self, name_subset, type_data, engine, normalize=False, save=False
    ):
        """
        plot the histogram of each feature
        """
        # load df_engine
        df_engine, rul = self.load_visualize_df(
            name_subset=name_subset,
            type_data=type_data,
            engine=engine,
            feature=None,
            normalize=normalize,
        )

        # plot the histogram
        rows, cols = 4, 6
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=df_engine.columns)

        # Add a histogram for each feature
        for i, col in enumerate(df_engine.columns):
            r = i // cols + 1  # row index
            c = i % cols + 1  # col index
            fig.add_trace(
                go.Histogram(x=df_engine[col], name=col, showlegend=False), row=r, col=c
            )

        # title for the plot
        title = f"Subset {name_subset}, engine {engine}, feature all, normalize {normalize}, n_cycle {len(df_engine)}, RUL {rul}"

        # add layout
        fig.update_layout(
            height=1200,
            width=1800,
            title_text=title,
            template="plotly_white",
        )

        # show the fig or save
        if save:
            path_name_file = self.create_name(
                mother_directory=self.path_data_directory,
                childrend_directory=self.directory_saved_plots,
                end=self.end_png,
                name_subset=name_subset,
                type_data=type_data,
                engine=engine,
                normalize=normalize,
            )
            fig.write_image(path_name_file)
        else:
            fig.show()

        return fig

    def plot_visulize_one_unit(
        self, name_subset, type_data, engine, feature=None, normalize=False, save=False
    ):
        """
        plot ts given name_subset, type_data, engine, feature, normalize
        """
        # load df_engine
        df_engine, rul = self.load_visualize_df(
            name_subset=name_subset,
            type_data=type_data,
            engine=engine,
            feature=feature,
            normalize=normalize,
        )

        # plot the image
        fig = go.Figure()
        cycle = list(range(len(df_engine)))

        for f, c in enumerate(df_engine.columns):
            value = df_engine[c]
            fig.add_trace(
                go.Scatter(
                    x=cycle,
                    y=value,
                    mode="markers",
                    name=f"Feature {c}",
                    showlegend=True,
                )
            )

        # RUL
        feature = "all" if feature == None else feature

        # add layout
        title = f"Subset {name_subset}, engine {engine}, feature {feature}, normalize {normalize}, n_cycle {len(cycle)}, RUL {rul}"

        fig.update_layout(
            title=title,
            width=1200,
            height=600,
            xaxis_title="Cycle",
            yaxis_title="Value",
            legend_title="Feature",
            template="plotly_white",
        )

        # check constant column
        column_constant = df_engine.columns[df_engine.nunique() == 1]
        print("Constant columns:", list(column_constant))

        # show the image or save
        if save:
            path_name_file = self.create_name(
                mother_directory=self.path_data_directory,
                childrend_directory=self.directory_saved_plots,
                end=self.end_png,
                name_subset=name_subset,
                type_data=type_data,
                engine=engine,
                normalize=normalize,
                feature=feature,
            )
            fig.write_image(path_name_file)
        else:
            fig.show()

        return fig

    def plotly_all_engines_all_feature(
        self,
        path_name_file: str,
        df: pd.DataFrame,
        xaxis: str,
    ):
        """
        plotly to plot all engines and all features, optional
        """

        # features and engines
        features = df.columns[2:]
        engines = df.iloc[:, 0].unique()

        # plot the subplot
        rows, cols = 4, 6
        subplot_titles = [f"Feature {f}" for f in features]
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=subplot_titles)

        # feature loop
        for i, f in enumerate(features):
            r = i // cols + 1
            c = i % cols + 1

            # engine loop
            for e in engines:

                # find the indices of the engine
                indices_engine = np.where(df.iloc[:, 0] == e)[0]
                df_f_e = df.loc[indices_engine, f]

                # Show legend only once per engine
                show_legend = bool(i == 0) if xaxis == "cycle" else False

                # plot the timeseries for all units and a feature
                xaxis_value = (
                    list(range(len(df_f_e)))
                    if xaxis == "cycle"
                    else np.flip(list(range(len(df_f_e))), axis=0)
                )
                color = "black" if xaxis == "RUL" else None
                fig.add_trace(
                    go.Scatter(
                        x=xaxis_value,
                        y=df_f_e.values,
                        mode="markers",
                        name=f"Engine {int(e)}" if show_legend else None,
                        legendgroup=f"engine_{int(e)}",
                        text=[f"Engine {int(e)}"] * len(df_f_e),
                        hovertemplate="Engine %{text}<br>Cycle: %{x}<br>Value: %{y}<extra></extra>",
                        showlegend=show_legend,
                        marker=dict(size=2, color=color),
                    ),
                    row=r,
                    col=c,
                )

            # tile and fig size
            title = f"Subset {name_subset}, feature all, normalize {normalize}"
            fig.update_layout(
                height=1200,
                width=1600,
                title_text=title,
                yaxis_title="Value",
                legend_title="Engine",
                template="plotly_white",
            )

            # reverse x-axis for all subplots if xaxis == 'RUL'
            if xaxis == "RUL":
                for i in range(len(features)):
                    axis_name = f"xaxis{i+1}" if i > 0 else "xaxis"
                    fig["layout"][axis_name]["autorange"] = "reversed"
                fig.update_xaxes(title_text="RUL", row=rows, col=cols)

        # save the image
        fig.write_image(path_name_file)
        print(f"your plot is saved under {path_name_file}")

        return path_name_file

    def plot_visualize_all_engines_all_feature(
        self, name_subset, type_data, normalize=False, xaxis="cycle"
    ):
        """
        plot all the unit and all feature in one subplots, quy style
        """
        # get the path of the image
        path_name_file = self.create_name(
            mother_directory=self.path_data_directory,
            childrend_directory=self.directory_saved_plots,
            end=self.end_png,
            name_subset=name_subset,
            type_data=type_data,
            normalize=normalize,
            xasis=xaxis,
        )

        # check if exist:
        if os.path.exists(path_name_file):
            print(f"your plot is saved under {path_name_file}")
            return path_name_file

        else:
            # load df_engine
            df, rul = self.load_visualize_df(
                name_subset=name_subset,
                type_data=type_data,
                engine=None,
                feature=None,
                normalize=normalize,
            )

            # plot the image quy style
            self.plotly_all_engines_all_feature(
                path_name_file=path_name_file,
                df=df,
                xaxis=xaxis,
            )

            return path_name_file

    def plot_rul_right_same_color(
        self,
    ):
        """
        plot the RUL for all engines for every feature same color
        """
        # get the path of the image
        path_name_file = self.create_name(
            mother_directory=self.path_data_directory,
            childrend_directory=self.directory_saved_plots,
            end=self.end_png,
            name_subset=name_subset,
            type_data=type_data,
            normalize=normalize,
            xasis="rul",
        )

        # check if exist:
        if os.path.exists(path_name_file):
            print(f"your plot is saved under {path_name_file}")
            return path_name_file

        else:
            # load df_engine
            df, rul = self.load_visualize_df(
                name_subset=name_subset,
                type_data=type_data,
                engine=None,
                feature=None,
                normalize=normalize,
            )

            # features and engines
            features = df.columns[2:]
            engines = df.iloc[:, 0].unique()

            # plot the subplot
            rows, cols = 4, 6
            subplot_titles = [f"Feature {f}" for f in features]
            fig = make_subplots(rows=rows, cols=cols, subplot_titles=subplot_titles)

            # feature loop
            for i, f in enumerate(features):
                r = i // cols + 1
                c = i % cols + 1

                # engine loop
                for e in engines:

                    # find the indices of the engine
                    indices_engine = np.where(df.iloc[:, 0] == e)[0]
                    df_f_e = df.loc[indices_engine, f]

                    # Show legend only once per engine
                    show_legend = bool(i == 0)

                    # plot the timeseries for all units and a feature
                    cycle = list(range(len(df_f_e)))
                    fig.add_trace(
                        go.Scatter(
                            x=cycle,
                            y=df_f_e.values,
                            mode="markers",
                            name=f"Engine {int(e)}" if show_legend else None,
                            legendgroup=f"engine_{int(e)}",
                            text=[f"Engine {int(e)}"] * len(df_f_e),
                            hovertemplate="Engine %{text}<br>Cycle: %{x}<br>Value: %{y}<extra></extra>",
                            showlegend=show_legend,
                            marker=dict(size=2),
                        ),
                        row=r,
                        col=c,
                    )

                # tile and fig size
                title = f"Subset {name_subset}, feature all, normalize {normalize}"
                fig.update_layout(
                    height=1200,
                    width=1600,
                    title_text=title,
                    xaxis_title="Cycle",
                    yaxis_title="Value",
                    legend_title="Engine",
                    template="plotly_white",
                )

            # save the image
            fig.write_image(path_name_file)
            print(f"your plot is saved under {path_name_file}")

            return path_name_file


if __name__ == "__main__":
    print("start this code")

    analyxix = Analysis()

    # text_to_csv = analyxix.text_to_csv()

    # plot_ts = analyxix.plot_visulize_one_unit(
    #     name_subset="FD004", type_data="test", engine=248, feature=None, normalize=True
    # )

    # plot_histogram = analyxix.plot_visualize_feature_histogram(
    #     name_subset="FD001", type_data="train", engine=1, normalize=True
    # )

    print("start this code anaaa")

    name_subset = analyxix.name_subsets
    type_data = analyxix.type_data
    normalize = [True, False]

    for s in name_subset:
        for t in type_data:
            for n in normalize:
                plot_visualize_all_unit_all_feature = (
                    analyxix.plot_visualize_all_engines_all_feature(
                        name_subset=s,
                        type_data=t,
                        normalize=n,
                        xaxis="RUL",
                    )
                )
    # plot_visualize_all_unit_all_feature = analyxix.plot_visualize_all_unit_all_feature(
    #     name_subset=name_subset, type_data=type_data, normalize=True, save=True
    # )

    print("hello")
