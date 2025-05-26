from transformers_model import TransformerVAE
import torch
import torch.nn as nn
import numpy as np
import sys
import os
import random
from torch.utils.data import DataLoader
from torchinfo import summary
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# add path from data preprocessing in data directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.preprocessing import Preprocessing


class LifeLongLearningCMAPSS(Preprocessing):
    def __init__(self, name_subset):
        super().__init__()
        self.name_subset = name_subset

        # path model directory
        self.path_models_directory = os.path.dirname(os.path.abspath(__file__))
        self.directory_pretrained_models = "pretrained_models"

        # marker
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

    def load_data(
        self, window_size=30, hop_size=1, normalize_x=False, normalize_y=False
    ):
        """
        load data in TensorDataset format
        """
        (
            dataset_train,
            dataset_test,
            self.n_windows_pro_train_engines,
            self.scaler_train,
            self.scaler_test,
        ) = self.load_data_tensor(
            name_subset=self.name_subset,
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            normalize_y=normalize_y,
        )

        return dataset_train, dataset_test

    def load_model(
        self,
        seq_length,
        d_model,
        num_heads,
        d_ff,
        p_drop,
        n_layers,
        d_regressor,
        d_z,
    ):
        """
        transformer model for regression
        """
        model = TransformerVAE(
            seq_length=seq_length,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers,
            d_regressor=d_regressor,
            d_z=d_z,
        )

        return model

    def dictionary_hyperparameters(self, **kwargs):
        """
        return the hyperparameters as dictionary
        """
        return kwargs

    def save_model(self, path_model, state_dict, dictionnary_model):
        """
        save the model
        """
        # dictionary so save
        saved_file = {
            "dictionary_model": dictionnary_model,
            "state_dict": state_dict,
        }
        torch.save(saved_file, path_model)
        print("model state dict saved at", path_model)

    def rmse(self, y_true, y_pred):
        """
        calculate the root mean square error
        """
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    def iteration_loop(
        self,
        model: TransformerVAE,
        dataloader,
        loss,
        optimizer,
        ep,
        dictionary_model,
        lamda=-0.5,
        training_mode=True,
        print_out=False,
        kind_data="train",
        regression=True,
    ):
        """
        iteration loop in each epoch in training mode or evaluation mode
        """
        # loss = nn.L1Loss(reduction="sum")cc
        if training_mode:
            model.train()
            mode = torch.enable_grad()

        else:
            model.eval()
            mode = torch.no_grad()

        with mode:
            # loss total
            loss_regression_total = 0
            loss_reconstruction_total = 0
            loss_kl_total = 0
            loss_vae_total = 0

            # saved array
            d_z = dictionary_model["d_z"]
            batch_size = dictionary_model["batch_size"]
            ep = 0 if ep is None else ep
            n_instances = dictionary_model[f"n_instances_{kind_data}"]
            array_engines = np.empty(shape=(n_instances))
            array_y_true = np.empty(shape=(n_instances))
            array_y_pred = np.empty(shape=(n_instances))
            array_z = np.empty(shape=(n_instances, d_z))

            for iter_mode, (X, y) in enumerate(dataloader):

                # engines
                engines = X[:, 0, 0]
                X = X[:, :, 1:]

                # forward pass
                X_, y_pred, z, mean, log_var = model(X)

                # calculate the loss
                if regression:
                    loss_this_batch = loss(y_pred, y)
                    loss_regression_total = (
                        loss_regression_total + loss_this_batch.item()
                    )
                else:
                    loss_reconstruction = loss(X_, X)
                    loss_kl = torch.sum(1 + log_var - mean**2 - torch.exp(log_var))
                    loss_this_batch = loss_reconstruction + lamda * loss_kl
                    loss_vae_total = loss_vae_total + loss_this_batch.item()
                    loss_reconstruction_total = (
                        loss_reconstruction_total + loss_reconstruction.item()
                    )
                    loss_kl_total = loss_kl_total + loss_kl.item()

                # train if in training mode:
                if training_mode:
                    # zero grad
                    optimizer.zero_grad()

                    # backward
                    loss_this_batch.backward()

                    # update weights
                    optimizer.step()

                # indexing to array
                array_engines[
                    iter_mode * batch_size : iter_mode * batch_size + len(X)
                ] = engines.detach().numpy()
                array_y_pred[
                    iter_mode * batch_size : iter_mode * batch_size + len(X)
                ] = y_pred.detach().numpy()
                array_y_true[
                    iter_mode * batch_size : iter_mode * batch_size + len(X)
                ] = y.detach().numpy()
                array_z[iter_mode * batch_size : iter_mode * batch_size + len(X)] = (
                    z.detach().numpy()
                )

            # calculate the mean loss normalize
            if regression:
                loss_regression_total = loss_regression_total / len(dataloader)
                loss_rmse_total = self.rmse(array_y_true, array_y_pred)
            else:
                loss_vae_total = loss_vae_total / len(dataloader)
                loss_reconstruction_total = loss_reconstruction_total / len(dataloader)
                loss_kl_total = loss_kl_total / len(dataloader)
                loss_regression_total = np.abs(array_y_pred - array_y_true).mean()
                loss_rmse_total = self.rmse(array_y_true, array_y_pred)

            # print out
            if print_out:
                # report the loss
                if regression:
                    print(
                        f"Epoch {ep:<3} | {kind_data:<5} | Loss: {loss_regression_total:>8.4f} | RMSE: {loss_rmse_total:>8.4f}"
                    )
                    if not training_mode:
                        print()
                else:
                    print(
                        f"Epoch {ep:<3} | {kind_data} | Loss: {loss_vae_total:>8.4f} | Reconstruction: {loss_reconstruction_total:>8.4f} | KL: {loss_kl_total:>8.4f}"
                    )
                    print(
                        f"Epoch {ep:<3} | {kind_data:<5} | Loss: {loss_regression_total:>8.4f} | RMSE: {loss_rmse_total:>8.4f}"
                    )
                    if not training_mode:
                        print()

        return (
            array_engines,
            array_y_pred,
            array_y_true,
            array_z,
            loss_regression_total,
            loss_rmse_total,
            loss_vae_total,
            loss_reconstruction_total,
            loss_kl_total,
        )

    def prepair_before_training(
        self,
        window_size=30,
        hop_size=1,
        normalize_x=True,
        normalize_y=False,
        batch_size=256,
        num_heads=2,
        d_ff=16,
        p_drop=0.1,
        n_layers=1,
        d_regressor=1,
        d_z=8,
        lr=0.001,
        epochs=20,
    ):
        """
        load data and model before training
        """

        # load dataset
        dataset_train, dataset_test = self.load_data(
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            normalize_y=normalize_y,
        )

        # dataloader
        dataloader_train = DataLoader(
            dataset=dataset_train, batch_size=batch_size, shuffle=True
        )
        dataloader_test = DataLoader(
            dataset=dataset_test, batch_size=batch_size, shuffle=True
        )

        # load model transformer
        d_model = dataloader_train.dataset.tensors[0].shape[-1] - 1
        model = self.load_model(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers,
            d_regressor=d_regressor,
            seq_length=window_size,
            d_z=d_z,
        )
        summary(model)

        # hyperparameters
        hyperparameters = self.dictionary_hyperparameters(
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            normalize_y=normalize_y,
            batch_size=batch_size,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers,
            d_regressor=d_regressor,
            lr=lr,
            d_z=d_z,
            epochs=epochs,
        )

        # data configuration
        configurations_data = self.dictionary_hyperparameters(
            n_instances_train=len(dataset_train),
            n_instances_test=len(dataset_test),
            n_iterations_train=len(dataloader_train),
            n_iterations_test=len(dataloader_test),
        )

        # model configuration
        name_model = self.create_name(
            mother_directory=self.path_models_directory,
            childrend_directory=self.directory_pretrained_models,
            end=self.end_pth,
            **hyperparameters,
        )

        all_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        configurations_model = self.dictionary_hyperparameters(
            all_params=all_params,
            trainable_params=trainable_params,
            name_model=name_model,
        )

        # concat all dictionary
        dictionary_model = {
            **hyperparameters,
            **configurations_model,
            **configurations_data,
        }

        return (dataloader_train, dataloader_test, model, dictionary_model)

    def regression(
        self,
        window_size=30,
        hop_size=1,
        normalize_x=True,
        normalize_y=False,
        batch_size=256,
        num_heads=2,
        d_ff=16,
        p_drop=0.1,
        n_layers=1,
        d_regressor=1,
        d_z=8,
        lr=0.001,
        lamda=-0.5,
        epochs=20,
    ):
        """
        regression
        """
        # prepair before training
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
                lr=lr,
                epochs=epochs,
                d_z=d_z,
            )
        )

        # loss and optimizer
        loss_MAE = nn.L1Loss()
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)
        # training loop:
        print(f"Task: Regression")

        # init the saved lists
        # lists loss regression
        list_loss_regression_train = []
        list_loss_rmse_train = []

        list_loss_regression_test = []
        list_loss_rmse_test = []

        # lists loss vae
        list_loss_vae_train = []
        list_loss_reconstruction_train = []
        list_loss_kl_train = []

        list_loss_vae_test = []
        list_loss_reconstruction_test = []
        list_loss_kl_test = []

        for ep in range(epochs):

            # training mode
            (
                array_engines_train_regression,
                array_y_pred_train_regression,
                array_y_true_train_regression,
                array_z_train_regression,
                loss_regression_total_train_regression,
                loss_rmse_total_train_regression,
                _,
                _,
                _,
            ) = self.iteration_loop(
                model=model,
                dataloader=dataloader_train,
                loss=loss_MAE,
                optimizer=optimizer,
                ep=ep,
                dictionary_model=dictionary_model,
                lamda=lamda,
                training_mode=True,
                print_out=True,
                kind_data="train",
                regression=True,
            )

            # eval mode
            (
                array_engines_test_regression,
                array_y_pred_test_regression,
                array_y_true_test_regression,
                array_z_test_regression,
                loss_regression_total_test_regression,
                loss_rmse_total_test_regression,
                _,
                _,
                _,
            ) = self.iteration_loop(
                model=model,
                dataloader=dataloader_test,
                loss=loss_MAE,
                optimizer=optimizer,
                ep=ep,
                dictionary_model=dictionary_model,
                lamda=lamda,
                training_mode=False,
                print_out=True,
                kind_data="test",
                regression=True,
            )

            # append the loss to the lists
            list_loss_regression_train.append(loss_regression_total_train_regression)
            list_loss_rmse_train.append(loss_rmse_total_train_regression)
            list_loss_regression_test.append(loss_regression_total_test_regression)
            list_loss_rmse_test.append(loss_rmse_total_test_regression)

        self.plot_z_train_test(
            d_z=d_z,
            array_engines_train=array_engines_train_regression,
            array_y_pred_train=array_y_pred_train_regression,
            array_y_true_train=array_y_true_train_regression,
            array_z_train=array_z_train_regression,
            array_engines_test=array_engines_test_regression,
            array_y_pred_test=array_y_pred_test_regression,
            array_y_true_test=array_y_true_test_regression,
            array_z_test=array_z_test_regression,
        )

        print(f"Task: Reconstruction")
        for ep in range(epochs):

            # training mode
            (
                array_engines_train_vae,
                array_y_pred_train_vae,
                array_y_true_train_vae,
                array_z_train_vae,
                _,
                _,
                loss_vae_total_train_vae,
                loss_reconstruction_total_train_vae,
                loss_kl_total_train_vae,
            ) = self.iteration_loop(
                model=model,
                dataloader=dataloader_train,
                loss=loss_MAE,
                optimizer=optimizer,
                ep=ep,
                dictionary_model=dictionary_model,
                lamda=lamda,
                training_mode=True,
                print_out=True,
                kind_data="train",
                regression=False,
            )

            # eval mode
            (
                array_engines_test_vae,
                array_y_pred_test_vae,
                array_y_true_test_vae,
                array_z_test_vae,
                _,
                _,
                loss_vae_total_test_vae,
                loss_reconstruction_total_test_vae,
                loss_kl_total_test_vae,
            ) = self.iteration_loop(
                model=model,
                dataloader=dataloader_test,
                loss=loss_MAE,
                optimizer=optimizer,
                ep=ep,
                dictionary_model=dictionary_model,
                lamda=lamda,
                training_mode=False,
                print_out=True,
                kind_data="test",
                regression=False,
            )

            # append the loss to the lists
            list_loss_vae_train.append(loss_vae_total_train_vae)
            list_loss_reconstruction_train.append(loss_reconstruction_total_train_vae)
            list_loss_kl_train.append(loss_kl_total_train_vae)
            list_loss_vae_test.append(loss_vae_total_test_vae)
            list_loss_reconstruction_test.append(loss_reconstruction_total_test_vae)
            list_loss_kl_test.append(loss_kl_total_test_vae)

        self.plot_z_train_test(
            d_z=d_z,
            array_engines_train=array_engines_train_vae,
            array_y_pred_train=array_y_pred_train_vae,
            array_y_true_train=array_y_true_train_vae,
            array_z_train=array_z_train_vae,
            array_engines_test=array_engines_test_vae,
            array_y_pred_test=array_y_pred_test_vae,
            array_y_true_test=array_y_true_test_vae,
            array_z_test=array_z_test_vae,
        )
        # save the model
        name_model = dictionary_model["name_model"]
        state_dict = model.state_dict()
        self.save_model(
            path_model=name_model,
            state_dict=state_dict,
            dictionnary_model=dictionary_model,
        )

        self.plot_loss_train_test(
            list_loss_regression_train=list_loss_regression_train,
            list_loss_regression_test=list_loss_regression_test,
            list_loss_rmse_train=list_loss_rmse_train,
            list_loss_rmse_test=list_loss_rmse_test,
            list_loss_vae_train=list_loss_vae_train,
            list_loss_vae_test=list_loss_vae_test,
            list_loss_reconstruction_train=list_loss_reconstruction_train,
            list_loss_reconstruction_test=list_loss_reconstruction_test,
            list_loss_kl_train=list_loss_kl_train,
            list_loss_kl_test=list_loss_kl_test,
        )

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
                "Loss MAE",
                "Loss RMSE",
                "",
                "Loss Reconstruction",
                "Loss KL",
                "Loss VAE",
            ],
        )

        # plot regression loss
        fig = self.plot_loss_train_test_single_trace(
            fig,
            list_loss_regression_train,
            list_loss_regression_test,
            row=1,
            col=1,
        )
        fig = self.plot_loss_train_test_single_trace(
            fig,
            list_loss_rmse_train,
            list_loss_rmse_test,
            row=1,
            col=2,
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

        # show the figure
        fig.show()

    def plot_z_train_test_single_trace(
        self, fig, d_z, array_engines, array_y_pred, array_y_true, array_z, row, col
    ):
        """
        Plot the z latent space for train and test in single trace.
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
            array_z_eng = array_z[indices_engines]

            # create the scatter plot
            mode = "markers"
            colorscale = "Viridis"
            line = dict(color="black")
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
                            # colorbar=dict(title="RUL Pred"),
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
                            # colorbar=dict(title="RUL Pred"),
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

        fig.show()


if __name__ == "__main__":
    torch.manual_seed(1998)

    # hyperparameters
    name_subset = "FD001"
    window_size = 30
    hop_size = 1
    normalize_x = True
    normalize_y = False
    batch_size = 256
    num_heads = 2
    d_ff = 16
    p_drop = 0.1
    d_regressor = 1
    n_layers = 1
    d_z = 2
    lr = 0.001
    lamda = -0.5
    epochs = 5

    lllc = LifeLongLearningCMAPSS(name_subset=name_subset)
    lllc.regression(
        window_size=window_size,
        hop_size=hop_size,
        normalize_x=normalize_x,
        normalize_y=normalize_y,
        batch_size=batch_size,
        num_heads=num_heads,
        d_ff=d_ff,
        p_drop=p_drop,
        n_layers=n_layers,
        lr=lr,
        d_z=d_z,
        lamda=lamda,
        epochs=epochs,
    )
