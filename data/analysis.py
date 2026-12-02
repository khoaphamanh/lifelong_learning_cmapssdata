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

from .preprocessing import Preprocessing

# feature columns of the raw files: operational settings (2-4) and sensors
FEATURES = [str(column) for column in range(2, 26)]

# the selected engine in one hue; all other engines are too many to tell apart
# by color, so they share a neutral context color and the hover names them
COLOR_ENGINE = "#257de0"
COLOR_CONTEXT = "#8a8a8a"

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
            all_engines: Also draw every engine of the subset behind it.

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
        label = "Cycle" if xaxis == "cycle" else "RUL"

        for i, (column, (row, col)) in enumerate(zip(features, positions)):
            # WebGL keeps the up to ~54k points per subplot responsive
            if all_engines:
                fig.add_trace(
                    go.Scattergl(
                        x=df[xaxis].to_numpy(np.int32),
                        y=df[column].to_numpy(np.float32),
                        customdata=df["engine"].to_numpy(np.int32),
                        mode="markers",
                        name="All engines",
                        legendgroup="all",
                        showlegend=i == 0,
                        marker=dict(size=3, color=COLOR_CONTEXT, opacity=0.3),
                        hovertemplate=(
                            f"Engine %{{customdata}}<br>{label} %{{x}}<br>"
                            "Value %{y:.4g}<extra></extra>"
                        ),
                    ),
                    row=row,
                    col=col,
                )
            # markers, not lines: FD002 and FD004 jump between operating
            # conditions; WebGL too, so that it is drawn above all engines
            fig.add_trace(
                go.Scattergl(
                    x=df_engine[xaxis],
                    y=df_engine[column],
                    mode="markers",
                    name=f"Engine {engine}",
                    legendgroup="engine",
                    showlegend=all_engines and i == 0,
                    marker=dict(size=5, color=COLOR_ENGINE),
                    hovertemplate=(
                        f"Engine {engine}<br>{label} %{{x}}<br>"
                        "Value %{y:.4g}<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )

        fig.update_xaxes(title_text=label, row=positions[-1][0])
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
                    marker=dict(color=COLOR_ENGINE),
                    hovertemplate="Value %{x}<br>Cycles %{y}<extra></extra>",
                ),
                row=row,
                col=col,
            )

        fig.update_layout(bargap=0.1)
        fig.update_xaxes(title_text="Value", row=positions[-1][0])
        fig.update_yaxes(title_text="Cycles", col=1)
        return fig
