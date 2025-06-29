import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import os
from PIL import Image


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

        self.path_models_directory = os.path.dirname(os.path.abspath(__file__))
        self.path_plots_directory = os.path.join(self.path_models_directory, "plots")
        os.makedirs(self.path_plots_directory, exist_ok=True)

        self.height = 1000
        self.width = 1400

    def count_and_indexing_engines(self, array_engines):
        """
        count and indexing from array engines
        array_engines = [0,0,0,0,1,1,1,2,2]
        count_index = [0 1 2 3 0 1 2 0 1]
        """
        count_index = np.zeros_like(array_engines)

        for val in np.unique(array_engines):
            indices = np.where(array_engines == val)[0]
            count_index[indices] = np.arange(len(indices))

        return count_index

    def save_plot(self, fig, name_plot):
        """
        save the plot in plot directory
        """
        # path plot
        path_plot = os.path.join(self.path_plots_directory, f"{name_plot}.html")
        fig.write_html(path_plot)

    def convert_plotly_to_png(self, fig, name_subset):
        """
        plotly to png and load the image
        """
        # save the image
        path_image = os.path.join(
            self.path_plots_directory, f"{name_subset}_figure.png"
        )
        fig.write_image(path_image)

        # load the image
        fig = Image.open(path_image)

        # remove the local image
        if os.path.exists(path_image):
            os.remove(path_image)

        return fig

    def rmse(self, y_true, y_pred):
        """
        calculate the root mean square error
        """
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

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
                    showlegend=True,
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
        list_loss_rmse_final_test,
        list_loss_vae_train,
        list_loss_vae_test,
        list_loss_reconstruction_train,
        list_loss_reconstruction_test,
        list_loss_kl_train,
        list_loss_kl_test,
        cv,
        name_subset,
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

        # Update layout
        title_text = "Loss Train and Test" if not cv else "Loss Train and Val"
        fig.update_layout(
            title_text=title_text,
            height=self.height,
            width=self.width,
            showlegend=True,
            template="plotly_white",
        )
        fig.update_xaxes(title_text="Epochs")
        fig.update_yaxes(title_text="Loss")

        # png format for cv
        if cv:
            fig = self.convert_plotly_to_png(fig=fig, name_subset=name_subset)

        return fig

    def plot_rul_prediction_single_trace(
        self,
        fig,
        array_engines,
        array_y_pred,
        array_y_true,
        type,
        col,
        row,
    ):
        """
        plot the single trace of the rul prediction with x is n_instances and y is rul true/pred
        """
        # sort the arrays with descending order of array true and sort the array pred like this order
        indices_desc = np.argsort(-array_y_true)
        array_y_true = array_y_true[indices_desc]
        array_y_pred = array_y_pred[indices_desc]

        # array engines and
        array_engines = array_engines[indices_desc]
        count_indexing = self.count_and_indexing_engines(array_engines=array_engines)

        # color
        color_pred = "blue" if type == "Train" else "red"

        # plot rul train pred
        customdata = np.stack(
            [array_engines, count_indexing, array_y_true, array_y_pred],
            axis=-1,
            dtype=np.float32,
        )

        fig.add_trace(
            go.Scatter(
                x=np.arange(len(array_y_pred)),
                y=array_y_pred,
                mode="lines",
                name=f"RUL {type}",
                legendgroup=type,
                line=dict(color=color_pred),
                showlegend=True,
                customdata=customdata,
                hovertemplate=(
                    "Engine: %{customdata[0]:d}<br>"
                    "Index: %{customdata[1]:d}<br>"
                    "RUL True: %{customdata[2]:.2f}<br>"
                    "RUL Pred: %{customdata[3]:.2f}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

        # plot rul train true
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(array_y_true)),
                y=array_y_true,
                mode="lines",
                name="RUL True",
                legendgroup="RUL True",
                line=dict(color="black"),
                showlegend=True if col == 1 and row == 1 else False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )

    def plot_rul_prediction(
        self,
        array_y_pred_train,
        array_y_true_train,
        array_y_pred_test,
        array_y_true_test,
        array_engines_train,
        array_engines_test,
        cv,
        loss_rmse_total_train,
        loss_rmse_total_test,
        name_subset,
        loss_rmse_total_final_test=None,
    ):
        """
        plot the rul true and prediction
        """
        # create subplots
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                ["RUL train", "RUL test"] if not cv else ["RUL train", "RUL val"]
            ),
        )

        self.plot_rul_prediction_single_trace(
            fig=fig,
            array_engines=array_engines_train,
            array_y_pred=array_y_pred_train,
            array_y_true=array_y_true_train,
            type="Train",
            row=1,
            col=1,
        )

        self.plot_rul_prediction_single_trace(
            fig=fig,
            array_engines=array_engines_test,
            array_y_pred=array_y_pred_test,
            array_y_true=array_y_true_test,
            type="Test",
            row=1,
            col=2,
        )

        # Update layout
        if not cv:
            titel = f"RUL Predictions, RMSE Train {loss_rmse_total_train:.4f}, RMSE Test {loss_rmse_total_test:.4f}, RMSE Final {loss_rmse_total_final_test:.4f}"
        else:
            titel = f"RUL Predictions, RMSE Train {loss_rmse_total_train:.4f}, RMSE Val {loss_rmse_total_test:.4f}"

        fig.update_layout(
            title_text=titel,
            height=self.height,
            width=self.width,
            showlegend=True,
            template="plotly_white",
        )
        fig.update_xaxes(title_text="Index")
        fig.update_yaxes(title_text="RUL")

        # png format for cv
        if cv:
            fig = self.convert_plotly_to_png(fig=fig, name_subset=name_subset)

        return fig

    def plot_z_train_test_single_trace(
        self,
        fig,
        d_z,
        array_engines,
        array_y_pred,
        array_y_true,
        array_z,
        row,
        col,
        value_color_true=True,
    ):
        """
        Plot the z latent space for train and test in single trace.
        """
        # engines
        engines = np.unique(array_engines)

        # define settings
        mode = "markers"
        colorscale = "Viridis"
        line = dict(color="black")
        x_colorbar = 1.25
        y_colorbar = 0.5
        len_colorbar = 1.05
        thickness_colorbar = 15
        titel_colorbar = "RUL"
        cmin = 0
        cmax = 125

        # plot all engines in the same fig trace
        for i, eng in enumerate(engines):

            # indices of each engine
            indices_engines = np.where(array_engines == eng)[0]

            # data selection
            array_engines_eng = array_engines[indices_engines]
            array_y_pred_eng = array_y_pred[indices_engines]
            array_y_true_eng = array_y_true[indices_engines]
            array_z_eng = array_z[indices_engines]

            # scatter data
            customdata = np.stack(
                [array_engines_eng, array_y_true_eng, array_y_pred_eng], axis=-1
            )
            kind_data = "Train" if row == 1 else "Test"
            name = f"{kind_data} Engine {int(eng)}"
            x = array_z_eng[:, 0]
            y = array_z_eng[:, 1]
            z = array_z_eng[:, 2] if d_z == 3 else None

            # one colorbar only for first engine
            show_colorbar = i == 0
            value_color = array_y_true_eng if value_color_true else array_y_pred_eng
            marker = dict(
                size=5,
                color=value_color,
                colorscale=colorscale,
                symbol=self.markers[int(eng % len(self.markers))],
                cmin=cmin,
                cmax=cmax,
                showscale=show_colorbar,
            )

            if show_colorbar:
                marker["colorbar"] = dict(
                    title=titel_colorbar,
                    x=x_colorbar,
                    y=y_colorbar,
                    len=len_colorbar,
                    thickness=thickness_colorbar,
                )

            if d_z == 3:
                fig.add_trace(
                    go.Scatter3d(
                        x=x,
                        y=y,
                        z=z,
                        mode=mode,
                        marker=marker,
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
                        marker=marker,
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
        cv,
        value_color_true,
        name_subset,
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
            subplot_titles=("Train z", "Test z") if not cv else ("Train z", "Val z"),
        )

        # add trace
        self.plot_z_train_test_single_trace(
            fig=fig,
            d_z=d_z,
            array_engines=array_engines_train,
            array_y_pred=array_y_pred_train,
            array_y_true=array_y_true_train,
            array_z=array_z_train,
            value_color_true=value_color_true,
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
            value_color_true=value_color_true,
            row=2,
            col=1,
        )

        # Update layout
        fig.update_layout(
            title_text="z",
            height=self.height,
            width=self.width,
            showlegend=True,
            template="plotly_white",
        )

        # png format for cv
        if cv:
            fig = self.convert_plotly_to_png(fig=fig, name_subset=name_subset)

        return fig
