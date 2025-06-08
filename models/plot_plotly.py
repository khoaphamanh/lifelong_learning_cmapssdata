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
        self, fig, list_loss_train, list_loss_test, row, col, list_loss_final_test=None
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

        # plot final test
        if list_loss_final_test is not None:
            fig.add_trace(
                go.Scatter(
                    x=np.arange(len(list_loss_final_test)),
                    y=list_loss_final_test,
                    mode="lines+markers",
                    name="Test Final",
                    legendgroup="Test Final",
                    line=dict(color="orange"),
                    marker=dict(symbol=self.markers[0], color="orange"),
                    showlegend=True if col == 1 and row == 3 else False,
                ),
                row=row,
                col=col,
            )

        return fig

    def plot_rul_prediction_single_trace(
        self,
        fig,
        array_y_pred_train,
        array_y_true_train,
        array_y_pred_test,
        array_y_true_test,
        col,
        row,
    ):
        """
        plot the single trace of the rul prediction with x is n_instances and y is rul true/pred
        """
        # sort the arrays with descending order of array true and sort the array pred like this order
        indices_desc = np.argsort(-array_y_true_train)
        array_y_true_train = array_y_true_train[indices_desc]
        array_y_pred_train = array_y_pred_train[indices_desc]

        indices_desc = np.argsort(-array_y_true_test)
        array_y_true_test = array_y_true_test[indices_desc]
        array_y_pred_test = array_y_pred_test[indices_desc]

        # plot rul train true
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(array_y_true_train)),
                y=array_y_true_train,
                mode="lines",
                name="RUL True",
                legendgroup="RUL True",
                line=dict(color="black"),
                showlegend=True if col == 4 and row == 1 else False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )

        # plot rul train pred
        customdata_train = np.stack([array_y_pred_train, array_y_true_train], axis=-1)
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(array_y_pred_train)),
                y=array_y_pred_train,
                mode="lines",
                name="RUL train",
                legendgroup="Train",
                line=dict(color="blue"),
                showlegend=True if col == 1 and row == 1 else False,
                customdata=customdata_train,
                hovertemplate=(
                    "Index: %{x}<br>"
                    "RUL True: %{customdata[1]:.2f}<br>"
                    "RUL Pred: %{customdata[0]:.2f}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

        # plot rul test true
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(array_y_true_test)),
                y=array_y_true_test,
                mode="lines",
                name="RUL True",
                legendgroup="RUL True",
                line=dict(color="black"),
                showlegend=True if col == 4 and row == 1 else False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )

        # plot rul train pred
        customdata_test = np.stack([array_y_pred_test, array_y_true_test], axis=-1)
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(array_y_pred_test)),
                y=array_y_pred_test,
                mode="lines",
                name="RUL test",
                legendgroup="Test",
                line=dict(color="red"),
                showlegend=True if col == 1 and row == 1 else False,
                customdata=customdata_test,
                hovertemplate=(
                    "Index: %{x}<br>"
                    "RUL True: %{customdata[1]:.2f}<br>"
                    "RUL Pred: %{customdata[0]:.2f}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

    def plot_loss_train_test(
        self,
        list_loss_combined_train,
        list_loss_combined_test,
        list_loss_regression_train,
        list_loss_regression_test,
        list_loss_rmse_train,
        list_loss_rmse_test,
        list_loss_rmse_final_test,
        list_loss_vae_train,
        list_loss_vae_test,
        list_loss_reconstruction_train,
        list_loss_reconstruction_test,
        list_loss_kl_train,
        list_loss_kl_test,
        array_y_pred_train,
        array_y_true_train,
        array_y_pred_test,
        array_y_true_test,
    ):
        """
        plot the loss train and test
        """
        # create subplots
        fig = make_subplots(
            rows=2,
            cols=4,
            subplot_titles=[
                "Loss Combined",
                "Loss MAE",
                "Loss RMSE",
                "RUL Train",
                "Loss Reconstruction",
                "Loss KL",
                "Loss VAE",
                "RUL Test",
            ],
        )

        # plot regression loss
        self.plot_loss_train_test_single_trace(
            fig,
            list_loss_combined_train,
            list_loss_combined_test,
            row=1,
            col=1,
        )
        self.plot_loss_train_test_single_trace(
            fig,
            list_loss_regression_train,
            list_loss_regression_test,
            row=1,
            col=2,
        )
        self.plot_loss_train_test_single_trace(
            fig,
            list_loss_rmse_train,
            list_loss_rmse_test,
            row=1,
            col=3,
            list_loss_final_test=list_loss_rmse_final_test,
        )

        self.plot_rul_prediction_single_trace(
            fig=fig,
            array_y_pred_train=array_y_pred_train,
            array_y_true_train=array_y_true_train,
            array_y_pred_test=array_y_pred_test,
            array_y_true_test=array_y_true_test,
            col=4,
            row=1,
        )

        # plot vae loss
        self.plot_loss_train_test_single_trace(
            fig,
            list_loss_reconstruction_train,
            list_loss_reconstruction_test,
            row=2,
            col=1,
        )
        self.plot_loss_train_test_single_trace(
            fig,
            list_loss_kl_train,
            list_loss_kl_test,
            row=2,
            col=2,
        )

        self.plot_loss_train_test_single_trace(
            fig,
            list_loss_vae_train,
            list_loss_vae_test,
            row=2,
            col=3,
        )

        self.plot_rul_prediction_single_trace(
            fig=fig,
            array_y_pred_train=array_y_pred_train,
            array_y_true_train=array_y_true_train,
            array_y_pred_test=array_y_pred_test,
            array_y_true_test=array_y_true_test,
            col=4,
            row=2,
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
