import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


class PlotPlotly:
    def __init__(self):

        self.markers = [
            "circle",
            "circle-open",
            "cross",
            "diamond",
            "diamond-open",
            "square",
            "square-open",
            "x",
        ]

    def plot_loss_train_test_single_trace(
        self, fig, list_loss_train, list_loss_test, row, col
    ):
        """
        Plot the loss train and test in single trace for a specific subplot (row, col).
        """
        # Plot Train Loss
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(list_loss_train)),
                y=list_loss_train,
                mode="lines+markers",
                name="Train",
                legendgroup="Train",
                line=dict(color="blue"),
                marker=dict(symbol=self.markers[0], color="blue"),
                showlegend=True if col == 1 and row == 1 else False,
            ),
            row=row,
            col=col,
        )

        # Plot Test Loss
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(list_loss_test)),
                y=list_loss_test,
                mode="lines+markers",
                name="Test",
                legendgroup="Test",
                line=dict(color="red"),
                marker=dict(symbol=self.markers[0], color="red"),
                showlegend=True if col == 1 and row == 1 else False,
            ),
            row=row,
            col=col,
        )
        return fig

    def plot_loss_train_test(
        self,
        list_loss_combined_train,
        list_loss_combined_test,
        list_loss_regression_train,
        list_loss_regression_test,
        list_loss_rmse_train,
        list_loss_rmse_test,
        list_loss_vae_train,
        list_loss_vae_test,
        list_loss_reconstruction_train,
        list_loss_reconstruction_test,
        list_loss_kl_train,
        list_loss_kl_test,
    ):
        """
        plot the loss train and test
        """
        # create subplots
        fig = make_subplots(
            rows=2,
            cols=3,
            subplot_titles=[
                "Loss Combined",
                "Loss MAE",
                "Loss RMSE",
                "Loss Reconstruction",
                "Loss KL",
                "Loss VAE",
            ],
        )

        # plot regression loss
        fig = self.plot_loss_train_test_single_trace(
            fig,
            list_loss_combined_train,
            list_loss_combined_test,
            row=1,
            col=1,
        )
        fig = self.plot_loss_train_test_single_trace(
            fig,
            list_loss_regression_train,
            list_loss_regression_test,
            row=1,
            col=2,
        )
        fig = self.plot_loss_train_test_single_trace(
            fig,
            list_loss_rmse_train,
            list_loss_rmse_test,
            row=1,
            col=3,
        )

        # plot vae loss
        fig = self.plot_loss_train_test_single_trace(
            fig,
            list_loss_reconstruction_train,
            list_loss_reconstruction_test,
            row=2,
            col=1,
        )
        fig = self.plot_loss_train_test_single_trace(
            fig,
            list_loss_kl_train,
            list_loss_kl_test,
            row=2,
            col=2,
        )

        fig = self.plot_loss_train_test_single_trace(
            fig,
            list_loss_vae_train,
            list_loss_vae_test,
            row=2,
            col=3,
        )

        # Update layout
        fig.update_layout(
            title_text="Loss Train and Test",
            height=800,
            showlegend=True,  # Ensure legend is shown
        )
        fig.update_xaxes(title_text="Epochs")
        fig.update_yaxes(title_text="Loss")
        fig.update_xaxes(title_text="Epochs")
        fig.update_yaxes(title_text="Loss")

        return fig

    def plot_z_train_test_single_trace(
        self, fig, d_z, array_engines, array_y_pred, array_y_true, array_z, row, col
    ):
        """
        Plot the z latent space for train and test in single trace.
        """
        # engines
        engines = np.unique(array_engines)

        # define the mode, colorscale position, lines based on d_z
        mode = "markers"
        colorscale = "Viridis"
        line = dict(color="black")
        x_colorbar = 1.15
        y_colorbar = 0.5
        len_colorbar = 1.05
        thickness_colorbar = 15
        titel_colorbar = "RUL"
        cmin = 0
        cmax = 125

        # plot all engines in the same fig trace
        for eng in engines:
            # indices of each engine
            indices_engines = np.where(array_engines == eng)[0]

            # indexing
            array_engines_eng = array_engines[indices_engines]
            array_y_pred_eng = array_y_pred[indices_engines]
            array_y_true_eng = array_y_true[indices_engines]
            array_z_eng = array_z[indices_engines]

            # create the scatter plot
            customdata = np.stack(
                [array_engines_eng, array_y_true_eng, array_y_pred_eng], axis=-1
            )
            kind_data = "Train" if row == 1 else "Test"
            name = f"{kind_data} Engine {int(eng)}"
            x = array_z_eng[:, 0]
            y = array_z_eng[:, 1]
            z = array_z_eng[:, 2] if d_z == 3 else None

            # Add to fig trace
            if d_z == 3:
                fig.add_trace(
                    go.Scatter3d(
                        x=x,
                        y=y,
                        z=z,
                        mode=mode,
                        marker=dict(
                            size=5,
                            color=array_y_pred_eng,
                            colorscale=colorscale,
                            symbol=self.markers[int(eng % len(self.markers))],
                            cmin=cmin,
                            cmax=cmax,
                            colorbar=dict(
                                title=titel_colorbar,
                                x=x_colorbar,
                                y=y_colorbar,
                                len=len_colorbar,
                                thickness=thickness_colorbar,
                            ),
                        ),
                        customdata=customdata,
                        line=line,
                        name=name,
                        hovertemplate="Engine: %{customdata[0]}<br>dim1: %{x}<br>dim2: %{y}<br>dim3: %{z}<br>rul_true: %{customdata[1]}<br>rul_pred: %{customdata[2]}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
            elif d_z == 2:
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode=mode,
                        marker=dict(
                            size=5,
                            color=array_y_pred_eng,
                            colorscale=colorscale,
                            symbol=self.markers[int(eng % len(self.markers))],
                            cmin=cmin,
                            cmax=cmax,
                            colorbar=dict(
                                title=titel_colorbar,
                                x=x_colorbar,
                                y=y_colorbar,
                                len=len_colorbar,
                                thickness=thickness_colorbar,
                            ),
                        ),
                        customdata=customdata,
                        line=line,
                        name=name,
                        hovertemplate="Engine: %{customdata[0]}<br>dim1: %{x}<br>dim2: %{y}<br>rul_true: %{customdata[1]}<br>rul_pred: %{customdata[2]}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )

    def plot_z_train_test(
        self,
        d_z,
        array_engines_train,
        array_y_pred_train,
        array_y_true_train,
        array_z_train,
        array_engines_test,
        array_y_pred_test,
        array_y_true_test,
        array_z_test,
    ):
        """
        plot the z latent space for train and test
        """
        # create subplots
        scatter = "scatter" if d_z == 2 else "scatter3d"
        fig = make_subplots(
            rows=2,
            cols=1,
            specs=[[{"type": scatter}], [{"type": scatter}]],
            subplot_titles=("Train z", "Test z"),
        )

        # add trace
        self.plot_z_train_test_single_trace(
            fig=fig,
            d_z=d_z,
            array_engines=array_engines_train,
            array_y_pred=array_y_pred_train,
            array_y_true=array_y_true_train,
            array_z=array_z_train,
            row=1,
            col=1,
        )
        self.plot_z_train_test_single_trace(
            fig=fig,
            d_z=d_z,
            array_engines=array_engines_test,
            array_y_pred=array_y_pred_test,
            array_y_true=array_y_true_test,
            array_z=array_z_test,
            row=2,
            col=1,
        )

        return fig
