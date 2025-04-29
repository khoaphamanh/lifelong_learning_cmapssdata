from transformers_model import Encoder
import torch
import torch.nn as nn
import numpy as np
import os
import random
from torch.utils.data import DataLoader
from train import LifeLongLearningCMAPSS
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class VisualizeEmnbedding(LifeLongLearningCMAPSS):
    def __init__(self, name_subset):
        super().__init__(name_subset)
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

    def visualize_embedding(self, name_model):
        """
        visualize the embeddings
        """
        # path model
        path_model = os.path.join(
            self.path_models_directory, self.directory_pretrained_models, name_model
        )

        # load state dict
        load_file = torch.load(path_model)
        dictionary_model = load_file["dictionary_model"]
        state_dict = load_file["state_dict"]

        # prepair before training
        window_size = dictionary_model["window_size"]
        hop_size = dictionary_model["hop_size"]
        normalize_x = dictionary_model["normalize_x"]
        normalize_y = dictionary_model["normalize_y"]
        batch_size = dictionary_model["batch_size"]
        d_model = dictionary_model["d_model"]
        num_heads = dictionary_model["num_heads"]
        d_ff = dictionary_model["d_ff"]
        p_drop = dictionary_model["p_drop"]
        n_layers = dictionary_model["n_layers"]
        d_regressor = dictionary_model["d_regressor"]
        d_out_embedding = dictionary_model["d_out_embedding"]
        lr = dictionary_model["lr"]
        epochs = dictionary_model["epochs"]

        dataloader_train, dataloader_test, model, dictionary_model = (
            self.prepair_before_training(
                window_size=window_size,
                hop_size=hop_size,
                normalize_x=normalize_x,
                normalize_y=normalize_y,
                batch_size=batch_size,
                num_heads=num_heads,
                d_ff=d_ff,
                p_drop=p_drop,
                n_layers=n_layers,
                d_regressor=d_regressor,
                d_out_embedding=d_out_embedding,
                lr=lr,
                epochs=epochs,
            )
        )
        model.load_state_dict(state_dict=state_dict)

        # loss and optimizer
        loss = nn.L1Loss()
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)

        # return the arrays in evaluation mode for train data
        (
            array_engines_train,
            array_y_pred_train,
            array_y_true_train,
            array_embedding_train,
        ) = self.iteration_loop(
            model=model,
            dataloader=dataloader_train,
            loss=loss,
            optimizer=optimizer,
            ep=None,
            dictionary_model=dictionary_model,
            training_mode=False,
            return_arrays=True,
            print_out=True,
            kind_data="train",
        )

        # return the arrays in evaluation mode for test data
        (
            array_engines_test,
            array_y_pred_test,
            array_y_true_test,
            array_embedding_test,
        ) = self.iteration_loop(
            model=model,
            dataloader=dataloader_test,
            loss=loss,
            optimizer=optimizer,
            ep=None,
            dictionary_model=dictionary_model,
            training_mode=False,
            return_arrays=True,
            print_out=True,
            kind_data="test",
        )

        # visualize with plotly
        fig = self.visualize_with_plotly(
            d_out_embedding=d_out_embedding,
            array_engines_train=array_engines_train,
            array_y_pred_train=array_y_pred_train,
            array_y_true_train=array_y_true_train,
            array_embedding_train=array_embedding_train,
            array_engines_test=array_engines_test,
            array_y_pred_test=array_y_pred_test,
            array_y_true_test=array_y_true_test,
            array_embedding_test=array_embedding_test,
        )

        fig.show()

    def single_trace(
        self,
        d_out_embedding,
        array_engines,
        array_y_pred,
        array_y_true,
        array_embedding,
        fig,
        row,
        col,
    ):
        """
        Visualize for one fig trace
        """
        # engines
        engines = np.unique(array_engines)

        # plot all engines in the same fig trace
        for eng in engines:
            # indices of each engine
            indices_engines = np.where(array_engines == eng)[0]

            # indexing
            array_engines_eng = array_engines[indices_engines]
            array_y_pred_eng = np.round(array_y_pred[indices_engines])
            array_y_true_eng = np.round(array_y_true[indices_engines])
            array_embedding_eng = array_embedding[indices_engines]

            # Define legend group
            legend_group = f"Engine {int(eng)}"
            mode = "markers"
            colorscale = "Viridis"
            line = dict(color="black")
            showscale = False
            customdata = np.stack(
                [array_engines_eng, array_y_true_eng, array_y_pred_eng], axis=-1
            )
            name = f"Engine {int(eng)}"
            x = array_embedding_eng[:, 0]
            y = array_embedding_eng[:, 1]
            z = array_embedding_eng[:, 2] if d_out_embedding == 3 else None

            # For the first trace of each engine, add to the legend
            if row == 1 and col == 1:  # Add legend only for first row and first column
                show_legend = True
            else:
                show_legend = False

            # Add to fig trace
            if d_out_embedding == 3:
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
                            showscale=showscale,
                        ),
                        customdata=customdata,
                        line=line,
                        legendgroup=legend_group,
                        name=name,
                        showlegend=show_legend,
                        hovertemplate="Engine: %{customdata[0]}<br>dim1: %{x}<br>dim2: %{y}<br>dim3: %{z}<br>rul_true: %{customdata[1]}<br>rul_pred: %{customdata[2]}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
            elif d_out_embedding == 2:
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
                            showscale=showscale,
                        ),
                        customdata=customdata,
                        line=line,
                        legendgroup=legend_group,
                        name=name,
                        showlegend=show_legend,
                        hovertemplate="Engine: %{customdata[0]}<br>dim1: %{x}<br>dim2: %{y}<br>rul_true: %{customdata[1]}<br>rul_pred: %{customdata[2]}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )

    def visualize_with_plotly(
        self,
        d_out_embedding,
        array_engines_train,
        array_y_pred_train,
        array_y_true_train,
        array_embedding_train,
        array_engines_test,
        array_y_pred_test,
        array_y_true_test,
        array_embedding_test,
    ):
        """
        visualize for 2 plots train and test
        """
        # Create 2x1 subplot (2 rows, 1 column) for 3D plots
        scatter = "scatter" if d_out_embedding == 2 else "scatter3d"
        fig = make_subplots(
            rows=2,
            cols=1,
            specs=[[{"type": scatter}], [{"type": scatter}]],
            subplot_titles=("Train Embedding", "Test Embedding"),
        )

        # add trace
        self.single_trace(
            d_out_embedding=d_out_embedding,
            array_engines=array_engines_train,
            array_y_pred=array_y_pred_train,
            array_y_true=array_y_true_train,
            array_embedding=array_embedding_train,
            row=1,
            col=1,
            fig=fig,
        )
        self.single_trace(
            d_out_embedding=d_out_embedding,
            array_engines=array_engines_test,
            array_y_pred=array_y_pred_test,
            array_y_true=array_y_true_test,
            array_embedding=array_embedding_test,
            row=2,
            col=1,
            fig=fig,
        )

        # Update layout with axis labels, titles, and size
        axis = (
            dict(xaxis_title="Dim 1", yaxis_title="Dim 2", zaxis_title="Dim 3")
            if d_out_embedding == 3
            else dict(xaxis_title="Dim 1", yaxis_title="Dim 2")
        )
        fig.update_layout(
            title="Embedding plot train and test data",
            scene=axis,
            scene2=axis,
            template="plotly_white",
            height=900,
            width=1000,
            showlegend=True,
            title_x=0.5,
            # legend=dict(
            #     x=0.8,  # Move the legend to the right to avoid overlapping with colorbar
            #     y=1.95,
            #     # traceorder="normal",
            #     # bgcolor="rgba(255, 255, 255, 0)",
            #     # bordercolor="Black",
            #     # borderwidth=1,
            # ),
            # coloraxis=dict(
            #     colorscale="Viridis",  # Define the color scale
            #     colorbar=dict(
            #         title="Predicted RUL",  # Optional title for the colorbar
            #         tickmode="array",  # Set ticks based on provided tickvals and ticktext
            #         x=1.05,  # Position colorbar to the right of the plot
            #         y=0.5,  # Center it vertically
            #         len=0.7,  # Set the length of the colorbar
            #         thickness=15,  # Set the thickness of the colorbar
            #     ),
            # ),
        )

        return fig


if __name__ == "__main__":
    torch.manual_seed(1998)

    name_subset = "FD001"
    name_model = "window_size_30_hop_size_1_normalize_x_True_normalize_y_False_batch_size_256_d_model_14_num_heads_2_d_ff_16_p_drop_0.1_n_layers_1_d_regressor_1_d_out_embedding_2_lr_0.001_epochs_36.pth"
    vis_emb = VisualizeEmnbedding(name_subset=name_subset)

    v_e = vis_emb.visualize_embedding(name_model=name_model)
