from transformers_model import Encoder
import torch
import torch.nn as nn
import numpy as np
import sys
import os
import random
from torch.utils.data import DataLoader
from torchinfo import summary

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

    def load_model_regression(
        self,
        d_model,
        num_heads,
        d_ff,
        p_drop,
        n_layers,
        d_out_embedding,
        d_regressor,
        seq_length,
    ):
        """
        transformer model for regression
        """
        model = Encoder(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers,
            d_out_embedding=d_out_embedding,
            d_regressor=d_regressor,
            seq_length=seq_length,
        )

        return model

    def loss_unnormalize(
        self, array_y_scaled, array_y_pred_scaled, array_engines, scaler, loss
    ):
        """
        inverse transform
        """
        # array original
        array_y = []
        array_y_pred = []

        scaler = scaler[self.name_subset]
        for a_y_s, a_y_p_s, eng in zip(
            array_y_scaled, array_y_pred_scaled, array_engines
        ):

            # scaler for this engine
            scaler_eng = scaler[int(eng) - 1]

            # inverse transform
            y = scaler_eng.inverse_transform(np.array([[a_y_s]]))[0][0]
            y_pred = scaler_eng.inverse_transform(np.array([[a_y_p_s]]))[0][0]

            # append to array
            array_y.append(y)
            array_y_pred.append(y_pred)

        # convert to tensor
        array_y = torch.tensor(array_y, dtype=torch.float32)
        array_y_pred = torch.tensor(array_y_pred, dtype=torch.float32)

        # calculate the loss
        loss_y = loss(array_y, array_y_pred)

        return loss_y.item()

    def dictionary_hyperparameters(self, **kwargs):
        """
        return the hyperparameters as dictionary
        """
        return kwargs

    def save_model(self, path_model, state_dict):
        """
        save the model
        """
        torch.save(state_dict, path_model)

    def visualize_embedding(
        self,
    ):
        """
        visualize the embeddings
        """

    def iteration_loop(
        self,
        model,
        dataloader,
        loss,
        optimizer,
        ep,
        configurations,
        training_mode=True,
        print_out=False,
    ):
        """
        iteration loop in each epoch in training mode or evaluation mode
        """
        if training_mode:
            model.train()
            mode = torch.enable_grad()
            n_instances = configurations["n_instances_train"]
        else:
            model.eval()
            mode = torch.no_grad()
            n_instances = configurations["n_instances_test"]

        with mode:
            # loss total
            loss_total = 0

            # saved array
            array_engines = np.empty(shape=(n_instances))
            array_y_true = np.empty(shape=(n_instances))
            array_y_pred = np.empty(shape=(n_instances))

            for iter_mode, (X, y) in enumerate(dataloader):

                # engines
                engines = X[:, 0, 0]
                X = X[:, :, 1:]

                # forward pass
                y_pred = model(X)

                # calculate the loss
                loss_this_batch = loss(y_pred, y)
                loss_total = loss_total + loss_this_batch.item()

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

            # calculate the mean loss normalize
            loss_total = loss_total / len(dataloader)

            # print out
            if print_out:

                # report the loss
                if training_mode:
                    kind = "Train"
                    print(f"Epoch {ep}")
                    print(f"{kind} Loss: {loss_total:.4f} | ", end="")
                else:
                    kind = "Test"
                    print(f"{kind} Loss: {loss_total:.4f}")
                    print()

        return array_engines, array_y_pred, array_y_true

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
        d_out_embedding=3,
        lr=0.001,
        epochs=20,
    ):
        """
        regression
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
        print("d_model:", d_model)
        model = self.load_model_regression(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers,
            d_out_embedding=d_out_embedding,
            d_regressor=d_regressor,
            seq_length=window_size,
        )
        summary(model)

        # hyperparameters
        hyperparameters = self.dictionary_hyperparameters(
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

        # loss
        loss = nn.L1Loss()
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)

        # training loop:
        for ep in range(epochs):

            # training mode
            self.iteration_loop(
                model=model,
                dataloader=dataloader_train,
                loss=loss,
                optimizer=optimizer,
                ep=ep,
                configurations=configurations_data,
                training_mode=True,
                print_out=True,
            )

            # eval mode
            self.iteration_loop(
                model=model,
                dataloader=dataloader_test,
                loss=loss,
                optimizer=optimizer,
                ep=ep,
                configurations=configurations_data,
                training_mode=False,
                print_out=True,
            )

        # save the model
        self.save_model(path_model=name_model, state_dict=model.state_dict())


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
    d_out_embedding = 2
    n_layers = 1
    lr = 0.001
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
        epochs=epochs,
    )
