"""Summary tables and Plotly figures of the raw (not windowed) CMAPSS data.

The Panel dashboard in ``data/visualize.py`` shows them in the browser:
``python -m data.visualize``.
"""

import math
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler

from .preprocessing import MAX_RUL, Preprocessing

# feature columns of the raw files: operational settings (2-4) and sensors
FEATURES = [str(column) for column in range(2, 26)]

# dots are colored by cycle or RUL from purple (low) to yellow (high); viridis
# is perceptually uniform, colorblind safe and colors RUL in models/plot_plotly.py
COLORSCALE = "Viridis"
# the selected engine above all engines, in a hue outside viridis that stays
# distinct from it for color blind viewers (orange does not, next to the green)
COLOR_ENGINE = "#ec4647"
# histogram bars
COLOR_BARS = "#257de0"

# subplots per row of the feature grids and height of one row in px
GRID_COLS = 6
ROW_HEIGHT = 260


class Analysis(Preprocessing):
    """Summary tables and Plotly figures of the raw data."""

    def table_analysis(self):
        """Summarize every file and the number of cycles per engine.

        Returns:
            Tuple ``(df_file, df_unit)`` of data frames: one row per file
            (number of engines, shape) and one column per file (cycles per
            engine, or the true RUL for the RUL files), indexed by engine.
        """
        info_file = {"name": [], "number_of_unit": [], "shape": []}
        info_unit = {}

        for path_csv in self.path_csv_files:
            df = pd.read_csv(path_csv)
            name_file = os.path.splitext(os.path.basename(path_csv))[0]
            info_file["name"].append(name_file)
            info_file["shape"].append(str(df.shape))

            # RUL files hold one value per engine, the others one row per cycle
            if name_file.startswith("RUL"):
                info_file["number_of_unit"].append(len(df))
                info_unit[name_file] = df.iloc[:, 0].to_numpy()
            else:
                info_file["number_of_unit"].append(df.iloc[:, 0].nunique())
                info_unit[name_file] = np.unique(df.iloc[:, 0], return_counts=True)[1]

        # columns of unequal length, padded with <NA>
        df_unit = pd.DataFrame(
            {key: pd.Series(info_unit[key], dtype="Int64") for key in sorted(info_unit)}
        )
        df_unit.index = pd.RangeIndex(1, len(df_unit) + 1, name="unit")
        return pd.DataFrame(info_file), df_unit

    @lru_cache(maxsize=None)
    def load_visualize_df(self, name_subset, type_data, normalize=False):
        """Load the raw data of one subset for plotting (cached, do not modify).

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            type_data: ``"train"`` or ``"test"``.
            normalize: Standardize the features with train statistics.

        Returns:
            Data frame with the engine id ``engine``, the cycle index ``cycle``
            (0 at the first cycle), the cycles until failure ``RUL`` and the
            feature columns ``FEATURES``. Train series end at failure (RUL 0),
            test series end at the true RUL of the engine.
        """
        df_train = pd.read_csv(self.path_csv("train", name_subset)).astype(float)
        df_test = pd.read_csv(self.path_csv("test", name_subset)).astype(float)

        if normalize:
            scaler = StandardScaler()
            df_train.iloc[:, 2:] = scaler.fit_transform(df_train.iloc[:, 2:])
            df_test.iloc[:, 2:] = scaler.transform(df_test.iloc[:, 2:])
        df = df_train if type_data == "train" else df_test

        engine = df.iloc[:, 0].astype(int)
        rul = df.groupby(engine).cumcount(ascending=False)
        if type_data == "test":
            rul_last = pd.read_csv(self.path_csv("RUL", name_subset)).iloc[:, 0]
            rul = rul + rul_last.to_numpy()[engine - 1]

        df_info = pd.DataFrame(
            {"engine": engine, "cycle": df.groupby(engine).cumcount(), "RUL": rul}
        )
        return pd.concat([df_info, df[FEATURES]], axis=1)

    def engine_df(self, name_subset, type_data, engine, normalize=False):
        """Return the rows of one engine from ``load_visualize_df``."""
        df = self.load_visualize_df(name_subset, type_data, normalize)
        return df[df["engine"] == engine]

    def constant_features(self, name_subset, type_data, engine):
        """Return the features that do not change over the cycles of one engine."""
        df_engine = self.engine_df(name_subset, type_data, engine)
        return [column for column in FEATURES if df_engine[column].nunique() == 1]

    @staticmethod
    def feature_grid(feature, title):
        """Build an empty grid with one subplot per feature.

        Args:
            feature: Column number (2-25) or ``"all"`` for every feature.
            title: Figure title.

        Returns:
            Tuple ``(fig, features, positions)`` with the ``(row, col)`` of the
            subplot of each feature.
        """
        features = FEATURES if feature in (None, "all") else [str(feature)]
        cols = min(len(features), GRID_COLS)
        rows = math.ceil(len(features) / cols)
        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=[f"Feature {f}" for f in features],
            horizontal_spacing=0.04,
            vertical_spacing=0.08,
        )
        fig.update_layout(
            title_text=title,
            height=max(500, 100 + rows * ROW_HEIGHT),
            template="plotly_white",
            legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom"),
        )
        positions = [(i // cols + 1, i % cols + 1) for i in range(len(features))]
        return fig, features, positions

    def figure_series(
        self,
        name_subset,
        type_data,
        engine,
        feature="all",
        normalize=False,
        xaxis="cycle",
        color="RUL",
        all_engines=False,
    ):
        """Plot the features of one engine over its cycles, one subplot each.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            type_data: ``"train"`` or ``"test"``.
            engine: Engine id.
            feature: Column number (2-25) or ``"all"``.
            normalize: Standardize the features with train statistics.
            xaxis: ``"cycle"`` (cycles since start) or ``"RUL"`` (cycles until
                failure, drawn reversed so that failure is on the right).
            color: Color the dots by ``"cycle"`` or ``"RUL"``, with a colorbar.
                The RUL scale ends at ``MAX_RUL``, the cap of the RUL labels.
            all_engines: Color every engine of the subset instead, and draw the
                selected engine above them in one hue.

        Returns:
            The plotly figure.
        """
        df = self.load_visualize_df(name_subset, type_data, normalize)
        df_engine = df[df["engine"] == engine]
        title = (
            f"Subset {name_subset}, {type_data}, engine {engine}: "
            f"{len(df_engine)} cycles, RUL at the last cycle "
            f"{df_engine['RUL'].iloc[-1]}, normalize {normalize}"
        )
        fig, features, positions = self.feature_grid(feature, title)
        labels = {"cycle": "Cycle", "RUL": "RUL"}

        # one color scale for all subplots, its colorbar drawn once
        if color == "RUL":
            ticks = list(range(0, MAX_RUL + 1, 25))
            ticktext = [str(t) for t in ticks[:-1]] + [f"≥{MAX_RUL}"]
            colorbar = dict(title="RUL", tickvals=ticks, ticktext=ticktext)
            cmax = MAX_RUL
        else:
            colorbar = dict(title="Cycle")
            cmax = int(df["cycle"].max())
        # fixed height at the top, so that it is in view next to the first row
        colorbar.update(lenmode="pixels", len=300, y=1, yanchor="top")
        scale = dict(colorscale=COLORSCALE, cmin=0, cmax=cmax, colorbar=colorbar)

        def hover(engine_text, color_text):
            """Hover label; the color value is left out when it is the x value."""
            color_line = "" if color == xaxis else f"{labels[color]} {color_text}<br>"
            return (
                f"Engine {engine_text}<br>{labels[xaxis]} %{{x}}<br>{color_line}"
                "Value %{y:.4g}<extra></extra>"
            )

        # WebGL keeps the up to ~54k points per subplot responsive; markers,
        # not lines: FD002 and FD004 jump between operating conditions
        df_colored = df if all_engines else df_engine
        for i, (column, (row, col)) in enumerate(zip(features, positions)):
            fig.add_trace(
                go.Scattergl(
                    x=df_colored[xaxis].to_numpy(np.int32),
                    y=df_colored[column].to_numpy(np.float32),
                    customdata=df_colored["engine"].to_numpy(np.int32),
                    mode="markers",
                    name="All engines" if all_engines else f"Engine {engine}",
                    legendgroup="colored",
                    showlegend=all_engines and i == 0,
                    marker=dict(
                        size=3 if all_engines else 5,
                        opacity=0.5 if all_engines else 1,
                        color=df_colored[color].to_numpy(np.int32),
                        showscale=i == 0,
                        **scale,
                    ),
                    hovertemplate=hover("%{customdata}", "%{marker.color}"),
                ),
                row=row,
                col=col,
            )
            # WebGL traces are drawn in order, so the engine lies above the rest
            if all_engines:
                fig.add_trace(
                    go.Scattergl(
                        x=df_engine[xaxis],
                        y=df_engine[column],
                        customdata=df_engine[color],
                        mode="markers",
                        name=f"Engine {engine}",
                        legendgroup="engine",
                        showlegend=i == 0,
                        marker=dict(size=5, color=COLOR_ENGINE),
                        hovertemplate=hover(engine, "%{customdata}"),
                    ),
                    row=row,
                    col=col,
                )

        fig.update_xaxes(title_text=labels[xaxis], row=positions[-1][0])
        if xaxis == "RUL":
            fig.update_xaxes(autorange="reversed")
        return fig

    def figure_histogram(
        self, name_subset, type_data, engine, feature="all", normalize=False
    ):
        """Plot a histogram of every feature of one engine.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            type_data: ``"train"`` or ``"test"``.
            engine: Engine id.
            feature: Column number (2-25) or ``"all"``.
            normalize: Standardize the features with train statistics.

        Returns:
            The plotly figure.
        """
        df_engine = self.engine_df(name_subset, type_data, engine, normalize)
        title = f"Distribution over the cycles, subset {name_subset}, {type_data}, engine {engine}"
        fig, features, positions = self.feature_grid(feature, title)

        for column, (row, col) in zip(features, positions):
            fig.add_trace(
                go.Histogram(
                    x=df_engine[column],
                    showlegend=False,
                    marker=dict(color=COLOR_BARS),
                    hovertemplate="Value %{x}<br>Cycles %{y}<extra></extra>",
                ),
                row=row,
                col=col,
            )

        fig.update_layout(bargap=0.1)
        fig.update_xaxes(title_text="Value", row=positions[-1][0])
        fig.update_yaxes(title_text="Cycles", col=1)
        return fig
