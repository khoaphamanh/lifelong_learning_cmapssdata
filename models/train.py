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

    def load_data(self, window_size=30, hop_size=1, normalize=False):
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
            normalize=normalize,
        )

        return dataset_train, dataset_test

    def load_model_regression(
        self, d_model, num_heads, d_ff, p_drop, n_layers, d_output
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
            d_output=d_output,
        )

        return model

    def regression(
        self,
        window_size=30,
        hop_size=1,
        normalize=True,
        batch_size=256,
        num_heads=2,
        d_ff=16,
        p_drop=0.1,
        n_layers=1,
        lr=0.001,
        epochs=20,
    ):
        """
        regression
        """
        # load dataset
        dataloader_train, dataset_test = self.load_data(
            window_size=window_size, hop_size=hop_size, normalize=normalize
        )

        # dataloader
        dataloader_train = DataLoader(
            dataset=dataloader_train, batch_size=batch_size, shuffle=True
        )
        dataloader_test = DataLoader(
            dataset=dataset_test, batch_size=batch_size, shuffle=True
        )

        # load model transformer
        d_output_regression = 1
        d_model = dataloader_train.dataset.tensors[0].shape[-1] - 1
        print("d_model:", d_model)
        model = self.load_model_regression(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers,
            d_output=d_output_regression,
        )
        summary(model)

        # loss
        loss = nn.MSELoss()
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)

        # training loop:
        for ep in range(epochs):
            loss_train = 0
            loss_test = 0
            model.train()
            for X_train, y_train in dataloader_train:
                # print("X_train shape:", X_train.shape)
                engines_train = X_train[:, :, 0]
                X_train = X_train[:, :, 1:]
                # print("X_train shape:", X_train.shape)

                # forward pass
                y_train_pred = model(X_train)

                # calculate the loss
                loss_train_this_batch = loss(y_train_pred, y_train)
                loss_train = loss_train + loss_train_this_batch.item()

                # zero grad
                optimizer.zero_grad()

                # backward
                loss_train_this_batch.backward()

                # update weights
                optimizer.step()

            model.eval()
            with torch.no_grad():
                for X_test, y_test in dataloader_test:

                    engines_test = X_test[:, :, 0]
                    X_test = X_test[:, :, 1:]

                    # forward pass
                    y_test_pred = model(X_test)

                    # calculate the loss
                    loss_test_this_batch = loss(y_test_pred, y_test)
                    loss_test = loss_test + loss_test_this_batch.item()

            # calculate the mean loss
            loss_train = loss_train / len(dataloader_train)
            loss_test = loss_test / len(dataloader_test)

            # report the loss
            print(
                f"Epoch {ep}, Train Loss: {loss_train:.4f} | Test Loss: {loss_test:.4f}"
            )


if __name__ == "__main__":
    torch.manual_seed(1998)

    # hyperparameters
    name_subset = "FD001"
    window_size = 30
    hop_size = 1
    normalize = True
    batch_size = 256
    num_heads = 2
    d_ff = 16
    p_drop = 0.1
    n_layers = 1
    lr = 0.001
    epochs = 100

    lllc = LifeLongLearningCMAPSS(name_subset=name_subset)
    lllc.regression(
        window_size=window_size,
        hop_size=hop_size,
        normalize=normalize,
        batch_size=batch_size,
        num_heads=num_heads,
        d_ff=d_ff,
        p_drop=p_drop,
        n_layers=n_layers,
        lr=lr,
        epochs=epochs,
    )
