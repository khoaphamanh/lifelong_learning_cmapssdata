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
            n_instances = dictionary_model[f"n_instances_{kind_data}"]
            array_engines = np.empty(shape=(n_instances))
            array_y_true = np.empty(shape=(n_instances))
            array_y_pred = np.empty(shape=(n_instances))
            array_embedding = np.empty(shape=(n_instances, d_z))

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
                array_embedding[
                    iter_mode * batch_size : iter_mode * batch_size + len(X)
                ] = z.detach().numpy()

            # calculate the mean loss normalize
            if regression:
                loss_regression_total = loss_regression_total / len(dataloader)
            else:
                loss_vae_total = loss_vae_total / len(dataloader)
                loss_reconstruction_total = loss_reconstruction_total / len(dataloader)
                loss_kl_total = loss_kl_total / len(dataloader)

            # calculate rmse loss
            if regression:
                loss_rmse_total = self.rmse(array_y_true, array_y_pred)
            else:
                loss_rmse_total = 0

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
                    if not training_mode:
                        print()

        return (
            array_engines,
            array_y_pred,
            array_y_true,
            array_embedding,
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
        # # training loop:
        # print(f"Task: Regression")

        for ep in range(epochs):

            # training mode
            self.iteration_loop(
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
            self.iteration_loop(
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

        print(f"Task: Reconstruction")
        for ep in range(epochs):

            # training mode
            self.iteration_loop(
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
            self.iteration_loop(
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

        # save the model
        # name_model = dictionary_model["name_model"]
        # state_dict = model.state_dict()
        # self.save_model(
        #     path_model=name_model,
        #     state_dict=state_dict,
        #     dictionnary_model=dictionary_model,
        # )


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
    d_z = 128
    lr = 0.001
    lamda = -0.5
    epochs = 36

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
