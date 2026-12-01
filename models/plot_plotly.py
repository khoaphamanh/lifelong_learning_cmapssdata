"""Plotly figures of the training curves, RUL predictions and latent space.

The plot functions take ``EpochResult`` objects from ``models.train``.
"""

import io
import os

import numpy as np
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots

from data.preprocessing import MAX_RUL

# marker symbols, cycled over the engines
MARKERS = [
    "circle",
    "circle-open",
    "cross",
    "diamond",
    "diamond-open",
    "square",
    "square-open",
    "x",
]

# (loss name, subplot title) of the loss figure, row by row
LOSS_SUBPLOTS = [
    ("combined", "Loss Combined"),
    ("regression", "Loss MAE"),
    ("rmse", "Loss RMSE"),
    ("reconstruction", "Loss Reconstruction"),
    ("kl", "Loss KL"),
    ("vae", "Loss VAE"),
]


class PlotPlotly:
    """Figure helpers used during training.

    Args:
        path_plots_directory: Directory that ``save_plot`` writes html files to.
    """

    def __init__(self, path_plots_directory):
        self.path_plots_directory = path_plots_directory
        self.height = 1000
        self.width = 1400

    def save_plot(self, fig, name_plot):
        """Write ``fig`` as ``<name_plot>.html`` to the plots directory."""
        os.makedirs(self.path_plots_directory, exist_ok=True)
        fig.write_html(os.path.join(self.path_plots_directory, f"{name_plot}.html"))

    @staticmethod
    def to_image(fig):
        """Render ``fig`` to a PIL image (needs kaleido)."""
        return Image.open(io.BytesIO(fig.to_image(format="png")))

    @staticmethod
    def index_within_engine(engines):
        """Number the samples of each engine in order of appearance.

        Example: engines [0, 0, 0, 1, 1, 2] -> [0, 1, 2, 0, 1, 0].
        """
        index = np.zeros_like(engines)
        for engine in np.unique(engines):
            positions = np.where(engines == engine)[0]
            index[positions] = np.arange(len(positions))
        return index

    def plot_loss_train_test(self, history, cv):
        """Plot the per-epoch losses of the train and evaluation data.

        Args:
            history: ``{"train": ..., "test": ..., "test_final": ...}``, each
                mapping a loss name to its per-epoch values. The final-test
                RMSE is drawn in the RMSE panel when it is not empty.
            cv: Label the evaluation data as validation.

        Returns:
            The plotly figure.
        """
        name_eval = "Val" if cv else "Test"
        fig = make_subplots(
            rows=2, cols=3, subplot_titles=[t for _, t in LOSS_SUBPLOTS]
        )

        for i, (name, _) in enumerate(LOSS_SUBPLOTS):
            row, col = i // 3 + 1, i % 3 + 1
            traces = [
                ("Train", "blue", history["train"][name]),
                (name_eval, "red", history["test"][name]),
            ]
            if name == "rmse" and history["test_final"]["rmse"]:
                traces.append(("Test Final", "orange", history["test_final"]["rmse"]))

            for label, color, values in traces:
                fig.add_trace(
                    go.Scatter(
                        x=np.arange(len(values)),
                        y=values,
                        mode="lines+markers",
                        name=label,
                        legendgroup=label,
                        line=dict(color=color),
                        marker=dict(symbol=MARKERS[0], color=color),
                        showlegend=(row, col) == (1, 1) or label == "Test Final",
                    ),
                    row=row,
                    col=col,
                )

        fig.update_layout(
            title_text=f"Loss Train and {name_eval}",
            height=self.height,
            width=self.width,
            showlegend=True,
            template="plotly_white",
        )
        fig.update_xaxes(title_text="Epochs")
        fig.update_yaxes(title_text="Loss")
        return fig

    def add_rul_traces(self, fig, result, label, color, col):
        """Add predicted and true RUL of one ``EpochResult``, sorted by true RUL."""
        order = np.argsort(-result.y_true)
        engines = result.engines[order]
        y_true = result.y_true[order]
        y_pred = result.y_pred[order]
        x = np.arange(len(y_true))

        customdata = np.stack(
            [engines, self.index_within_engine(engines), y_true, y_pred],
            axis=-1,
            dtype=np.float32,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y_pred,
                mode="lines",
                name=f"RUL {label}",
                legendgroup=label,
                line=dict(color=color),
                customdata=customdata,
                hovertemplate=(
                    "Engine: %{customdata[0]:d}<br>"
                    "Index: %{customdata[1]:d}<br>"
                    "RUL True: %{customdata[2]:.2f}<br>"
                    "RUL Pred: %{customdata[3]:.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y_true,
                mode="lines",
                name="RUL True",
                legendgroup="RUL True",
                line=dict(color="black"),
                showlegend=col == 1,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )

    def plot_rul_prediction(self, train, test, cv, rmse_test_final=None):
        """Plot predicted and true RUL of every window, sorted by true RUL.

        Args:
            train: ``EpochResult`` of the train data.
            test: ``EpochResult`` of the test (or validation) data.
            cv: Label the evaluation data as validation.
            rmse_test_final: Final-test RMSE shown in the title.

        Returns:
            The plotly figure.
        """
        name_eval = "Val" if cv else "Test"
        fig = make_subplots(
            rows=1, cols=2, subplot_titles=["RUL train", f"RUL {name_eval.lower()}"]
        )
        self.add_rul_traces(fig, train, "Train", "blue", col=1)
        self.add_rul_traces(fig, test, name_eval, "red", col=2)

        title = (
            f"RUL Predictions, RMSE Train {train.losses['rmse']:.4f}, "
            f"RMSE {name_eval} {test.losses['rmse']:.4f}"
        )
        if rmse_test_final is not None:
            title += f", RMSE Final {rmse_test_final:.4f}"

        fig.update_layout(
            title_text=title,
            height=self.height,
            width=self.width,
            showlegend=True,
            template="plotly_white",
        )
        fig.update_xaxes(title_text="Index")
        fig.update_yaxes(title_text="RUL")
        return fig

    def add_z_traces(self, fig, result, label, row, compressed, color_true):
        """Add one scatter trace per engine with the latent vectors of a result."""
        z = result.z_compressed if compressed else result.z
        d_z = z.shape[1]
        color_values = result.y_true if color_true else result.y_pred

        for i, engine in enumerate(np.unique(result.engines)):
            mask = result.engines == engine

            # one shared colorbar, attached to the first engine
            marker = dict(
                size=5,
                color=color_values[mask],
                colorscale="Viridis",
                symbol=MARKERS[int(engine % len(MARKERS))],
                cmin=0,
                cmax=MAX_RUL,
                showscale=i == 0,
            )
            if i == 0:
                marker["colorbar"] = dict(
                    title="RUL", x=1.25, y=0.5, len=1.05, thickness=15
                )

            trace = dict(
                x=z[mask, 0],
                y=z[mask, 1],
                mode="markers",
                marker=marker,
                customdata=np.stack(
                    [result.engines[mask], result.y_true[mask], result.y_pred[mask]],
                    axis=-1,
                ),
                line=dict(color="black"),
                name=f"{label} Engine {int(engine)}",
            )
            hover_rul = "rul_true: %{customdata[1]}<br>rul_pred: %{customdata[2]}<extra></extra>"
            if d_z == 2:
                hover = "Engine: %{customdata[0]}<br>dim1: %{x}<br>dim2: %{y}<br>"
                fig.add_trace(
                    go.Scatter(**trace, hovertemplate=hover + hover_rul), row=row, col=1
                )
            elif d_z == 3:
                hover = "Engine: %{customdata[0]}<br>dim1: %{x}<br>dim2: %{y}<br>dim3: %{z}<br>"
                fig.add_trace(
                    go.Scatter3d(
                        **trace, z=z[mask, 2], hovertemplate=hover + hover_rul
                    ),
                    row=row,
                    col=1,
                )

    def plot_z_train_test(self, train, test, cv, compressed=False, color_true=True):
        """Scatter the latent vectors of train and test data, one trace per engine.

        Only 2- and 3-dimensional latent spaces are drawn.

        Args:
            train: ``EpochResult`` of the train data.
            test: ``EpochResult`` of the test (or validation) data.
            cv: Label the evaluation data as validation.
            compressed: Plot ``z`` after the optional tanh instead of the raw ``z``.
            color_true: Color by the true RUL instead of the predicted RUL.

        Returns:
            The plotly figure.
        """
        name_eval = "Val" if cv else "Test"
        scatter_type = "scatter" if train.z.shape[1] == 2 else "scatter3d"
        fig = make_subplots(
            rows=2,
            cols=1,
            specs=[[{"type": scatter_type}], [{"type": scatter_type}]],
            subplot_titles=("Train z", f"{name_eval} z"),
        )
        self.add_z_traces(fig, train, "Train", 1, compressed, color_true)
        self.add_z_traces(fig, test, name_eval, 2, compressed, color_true)

        fig.update_layout(
            title_text="z_" if compressed else "z",
            height=self.height,
            width=self.width,
            showlegend=True,
            template="plotly_white",
        )
        return fig
