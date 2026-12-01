"""Exploratory tables and plots of the raw CMAPSS data.

Run ``python -m data.analysis`` from the repository root to draw the overview
plots of all subsets into ``data/saved_plots``.
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

from .preprocessing import Preprocessing


class Analysis(Preprocessing):
    """Summary tables and plotly figures of the raw (not windowed) data."""

    def __init__(self):
        super().__init__()
        self.path_saved_plots = os.path.join(self.path_data_directory, "saved_plots")

    def table_analysis(self):
        """Summarize every file and the number of cycles per engine.

        Returns:
            Tuple ``(tabular_file, tabular_unit)`` of formatted tables: one row
            per file (number of engines, shape) and one column per file (cycles
            per engine, or the true RUL for the RUL files).
        """
        info_file = {"name": [], "number_of_unit": [], "shape": []}
        info_unit = {}

        for path_csv in self.path_csv_files:
            df = pd.read_csv(path_csv)
            name_file = os.path.splitext(os.path.basename(path_csv))[0]
            info_file["name"].append(name_file)
            info_file["shape"].append(df.shape)

            # RUL files hold one value per engine, the others one row per cycle
            if name_file.startswith("RUL"):
                info_file["number_of_unit"].append(len(df))
                info_unit[name_file] = df.iloc[:, 0].tolist()
            else:
                info_file["number_of_unit"].append(df.iloc[:, 0].nunique())
                _, counts = np.unique(df.iloc[:, 0], return_counts=True)
                info_unit[name_file] = counts.tolist()

        # pad the columns to equal length, engine number as first column
        n_rows = max(len(values) for values in info_unit.values())
        info_unit["1unit"] = list(range(1, n_rows + 1))
        info_unit = {
            key: info_unit[key] + [None] * (n_rows - len(info_unit[key]))
            for key in sorted(info_unit)
        }

        return (
            tabulate(info_file, headers="keys"),
            tabulate(info_unit, headers="keys"),
        )

    def load_visualize_df(
        self, name_subset, type_data, engine=None, feature=None, normalize=False
    ):
        """Load the raw data of one subset for plotting.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            type_data: ``"train"`` or ``"test"``.
            engine: Engine id; ``None`` or ``"all"`` keeps every engine and column.
            feature: Column number (2-25) to keep for a single engine; ``None``
                or ``"all"`` keeps every feature.
            normalize: Standardize the features with train statistics.

        Returns:
            Tuple ``(df, rul)``. For a single engine ``df`` holds only feature
            columns. ``rul`` is 0 for train data, the true RUL of the engine for
            test data, or the whole RUL data frame when no engine is selected.
        """
        df_train = pd.read_csv(self.path_csv("train", name_subset)).astype(float)
        df_test = pd.read_csv(self.path_csv("test", name_subset)).astype(float)

        if normalize:
            scaler = StandardScaler()
            df_train.iloc[:, 2:] = scaler.fit_transform(df_train.iloc[:, 2:])
            df_test.iloc[:, 2:] = scaler.transform(df_test.iloc[:, 2:])
        df = df_train if type_data == "train" else df_test

        # keep one engine and optionally one feature
        all_engines = engine in (None, "all")
        if not all_engines:
            df = df[df.iloc[:, 0] == engine].iloc[:, 2:]
            if feature not in (None, "all"):
                df = df.iloc[:, [feature - 2]]

        # the test series end before failure, the train series at failure
        if type_data == "train":
            rul = 0
        else:
            df_rul = pd.read_csv(self.path_csv("RUL", name_subset))
            rul = df_rul if all_engines else df_rul.iloc[int(engine) - 1, 0]

        return df, rul

    def path_plot(self, **parts):
        """Return the png path in ``saved_plots`` named ``key_value`` for each part."""
        name = "_".join(f"{key}_{value}" for key, value in parts.items())
        return os.path.join(self.path_saved_plots, f"{name}.png")

    def show_or_save(self, fig, save, path_plot):
        """Write ``fig`` to ``path_plot`` if ``save``, else show it."""
        if save:
            os.makedirs(self.path_saved_plots, exist_ok=True)
            fig.write_image(path_plot)
        else:
            fig.show()

    def plot_feature_histogram(
        self, name_subset, type_data, engine, normalize=False, save=False
    ):
        """Plot a histogram of every feature of one engine.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            type_data: ``"train"`` or ``"test"``.
            engine: Engine id.
            normalize: Standardize the features with train statistics.
            save: Write a png to ``saved_plots`` instead of showing the figure.

        Returns:
            The plotly figure.
        """
        df_engine, rul = self.load_visualize_df(
            name_subset, type_data, engine, normalize=normalize
        )

        rows, cols = 4, 6
        fig = make_subplots(
            rows=rows, cols=cols, subplot_titles=list(df_engine.columns)
        )
        for i, column in enumerate(df_engine.columns):
            fig.add_trace(
                go.Histogram(x=df_engine[column], name=column, showlegend=False),
                row=i // cols + 1,
                col=i % cols + 1,
            )

        fig.update_layout(
            title_text=(
                f"Subset {name_subset}, engine {engine}, feature all, normalize "
                f"{normalize}, n_cycle {len(df_engine)}, RUL {rul}"
            ),
            height=1200,
            width=1800,
            template="plotly_white",
        )

        path_plot = self.path_plot(
            plot="histogram",
            name_subset=name_subset,
            type_data=type_data,
            engine=engine,
            normalize=normalize,
        )
        self.show_or_save(fig, save, path_plot)
        return fig

    def plot_one_engine(
        self, name_subset, type_data, engine, feature=None, normalize=False, save=False
    ):
        """Plot the features of one engine over its cycles.

        Also prints the columns that are constant for this engine.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            type_data: ``"train"`` or ``"test"``.
            engine: Engine id.
            feature: Column number (2-25) to plot; ``None`` or ``"all"`` plots all.
            normalize: Standardize the features with train statistics.
            save: Write a png to ``saved_plots`` instead of showing the figure.

        Returns:
            The plotly figure.
        """
        df_engine, rul = self.load_visualize_df(
            name_subset, type_data, engine, feature, normalize
        )
        cycles = np.arange(len(df_engine))

        fig = go.Figure()
        for column in df_engine.columns:
            fig.add_trace(
                go.Scatter(
                    x=cycles,
                    y=df_engine[column],
                    mode="markers",
                    name=f"Feature {column}",
                )
            )

        feature = "all" if feature is None else feature
        fig.update_layout(
            title=(
                f"Subset {name_subset}, engine {engine}, feature {feature}, normalize "
                f"{normalize}, n_cycle {len(cycles)}, RUL {rul}"
            ),
            width=1200,
            height=600,
            xaxis_title="Cycle",
            yaxis_title="Value",
            legend_title="Feature",
            template="plotly_white",
        )
        print("Constant columns:", list(df_engine.columns[df_engine.nunique() == 1]))

        path_plot = self.path_plot(
            plot="engine",
            name_subset=name_subset,
            type_data=type_data,
            engine=engine,
            feature=feature,
            normalize=normalize,
        )
        self.show_or_save(fig, save, path_plot)
        return fig

    def figure_all_engines_all_features(self, name_subset, type_data, normalize, xaxis):
        """Build a grid with one subplot per feature and one trace per engine.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            type_data: ``"train"`` or ``"test"``.
            normalize: Standardize the features with train statistics.
            xaxis: ``"cycle"`` (cycles since start) or ``"RUL"`` (cycles until
                failure, drawn reversed so that failure is on the right).

        Returns:
            The plotly figure.
        """
        df, rul = self.load_visualize_df(name_subset, type_data, normalize=normalize)
        features = df.columns[2:]
        engine_column = df.iloc[:, 0].to_numpy()

        rows, cols = 4, 6
        fig = make_subplots(
            rows=rows, cols=cols, subplot_titles=[f"Feature {f}" for f in features]
        )

        for i, feature in enumerate(features):
            for engine in pd.unique(engine_column):
                values = df.loc[engine_column == engine, feature].to_numpy()
                cycles = np.arange(len(values))

                # RUL axis: cycles until failure, test series end at their true RUL
                if xaxis == "RUL":
                    x = cycles[::-1]
                    if type_data == "test":
                        x = x + rul.iloc[int(engine) - 1, 0]
                else:
                    x = cycles

                show_legend = i == 0 and xaxis == "cycle"
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=values,
                        mode="markers",
                        name=f"Engine {int(engine)}" if show_legend else None,
                        legendgroup=f"engine_{int(engine)}",
                        text=[str(int(engine))] * len(values),
                        hovertemplate="Engine %{text}<br>Cycle: %{x}<br>Value: %{y}<extra></extra>",
                        showlegend=show_legend,
                        marker=dict(size=2, color="blue" if xaxis == "RUL" else None),
                    ),
                    row=i // cols + 1,
                    col=i % cols + 1,
                )

        fig.update_layout(
            height=1200,
            width=1600,
            title_text=f"Subset {name_subset}, type {type_data}, feature all, normalize {normalize}",
            yaxis_title="Value",
            legend_title="Engine",
            template="plotly_white",
        )
        if xaxis == "RUL":
            fig.update_xaxes(autorange="reversed")
            fig.update_xaxes(title_text="RUL", row=rows, col=cols)

        return fig

    def plot_all_engines_all_features(
        self, name_subset, type_data, normalize=False, xaxis="cycle"
    ):
        """Save the all-engines grid as png, drawing it only if it is missing.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            type_data: ``"train"`` or ``"test"``.
            normalize: Standardize the features with train statistics.
            xaxis: ``"cycle"`` or ``"RUL"``.

        Returns:
            Path of the png file.
        """
        # "xasis" matches the names of the plots already stored in saved_plots/
        path_plot = self.path_plot(
            name_subset=name_subset,
            type_data=type_data,
            normalize=normalize,
            xasis=xaxis,
        )
        if not os.path.exists(path_plot):
            fig = self.figure_all_engines_all_features(
                name_subset, type_data, normalize, xaxis
            )
            self.show_or_save(fig, True, path_plot)

        print(f"your plot is saved under {path_plot}")
        return path_plot


if __name__ == "__main__":
    analysis = Analysis()
    for name_subset in analysis.name_subsets:
        for type_data in analysis.type_data:
            for normalize in (True, False):
                for xaxis in ("cycle", "RUL"):
                    analysis.plot_all_engines_all_features(
                        name_subset, type_data, normalize, xaxis
                    )
