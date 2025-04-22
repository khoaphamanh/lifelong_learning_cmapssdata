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
        self, d_model, num_heads, d_ff, p_drop, n_layers, d_output, seq_length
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
        dataset_train, dataset_test = self.load_data(
            window_size=window_size, hop_size=hop_size, normalize=normalize
        )

        # dataloader
        dataloader_train = DataLoader(
            dataset=dataset_train, batch_size=batch_size, shuffle=True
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
            seq_length=window_size,
        )
        summary(model)

        # loss
        loss = nn.L1Loss()
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)

        # training loop:
        for ep in range(epochs):

            # losses
            loss_train = 0
            loss_test = 0

            # array
            array_engines_train = np.empty(shape=(len(dataset_train)))
            array_y_train_scaled = np.empty(shape=(len(dataset_train)))
            array_y_train_pred_scaled = np.empty(shape=(len(dataset_train)))
            # print("array_y_train_pred_scaled shape:", array_y_train_pred_scaled.shape)

            array_engines_test = np.empty(shape=(len(dataset_test)))
            array_y_test_scaled = np.empty(shape=(len(dataset_test)))
            array_y_test_pred_scaled = np.empty(shape=(len(dataset_test)))

            model.train()
            for iter_train, (X_train, y_train) in enumerate(dataloader_train):
                # print("X_train shape:", X_train)
                engines_train = X_train[:, 0, 0]
                # print("engines_train:", engines_train)
                # print("engines_train shape:", engines_train.shape)
                X_train = X_train[:, :, 1:]
                # print("X_train shape:", X_train.shape)
                # print(y_train.shape)
                # forward pass
                y_train_pred = model(X_train)
                # print("y_train_pred shape:", y_train_pred.shape)

                # calculate the loss
                loss_train_this_batch = loss(y_train_pred, y_train)
                loss_train = loss_train + loss_train_this_batch.item()

                # zero grad
                optimizer.zero_grad()

                # backward
                loss_train_this_batch.backward()

                # update weights
                optimizer.step()

                # append to array
                array_engines_train[
                    iter_train * batch_size : iter_train * batch_size + len(X_train)
                ] = engines_train.detach().numpy()
                array_y_train_pred_scaled[
                    iter_train * batch_size : iter_train * batch_size + len(X_train)
                ] = y_train_pred.detach().numpy()
                array_y_train_scaled[
                    iter_train * batch_size : iter_train * batch_size + len(X_train)
                ] = y_train.detach().numpy()

            model.eval()
            with torch.no_grad():
                for iter_test, (X_test, y_test) in enumerate(dataloader_test):

                    engines_test = X_test[:, 0, 0]
                    X_test = X_test[:, :, 1:]

                    # forward pass
                    y_test_pred = model(X_test)

                    # calculate the loss
                    loss_test_this_batch = loss(y_test_pred, y_test)
                    loss_test = loss_test + loss_test_this_batch.item()

                    # append to array
                    array_engines_test[
                        iter_test * batch_size : iter_test * batch_size + len(X_test)
                    ] = engines_test.detach().numpy()
                    array_y_test_pred_scaled[
                        iter_test * batch_size : iter_test * batch_size + len(X_test)
                    ] = y_test_pred.detach().numpy()
                    array_y_test_scaled[
                        iter_test * batch_size : iter_test * batch_size + len(X_test)
                    ] = y_test.detach().numpy()

            # calculate the mean loss normalize
            loss_train = loss_train / len(dataloader_train)
            loss_test = loss_test / len(dataloader_test)

            # calculate original loss
            loss_train_unnormalize = self.loss_unnormalize(
                array_y_scaled=array_y_train_scaled,
                array_y_pred_scaled=array_y_train_pred_scaled,
                array_engines=array_engines_train,
                scaler=self.scaler_train,
                loss=loss,
            )
            loss_test_unnormalize = self.loss_unnormalize(
                array_y_scaled=array_y_test_scaled,
                array_y_pred_scaled=array_y_test_pred_scaled,
                array_engines=array_engines_test,
                scaler=self.scaler_test,
                loss=loss,
            )

            # report the loss
            print(f"Epoch {ep}")
            print(
                f"Train Loss scaled: {loss_train:.4f} | Test Loss scaled: {loss_test:.4f}"
            )
            print(
                f"Train Loss: {loss_train_unnormalize:.4f} | Test Loss: {loss_test_unnormalize:.4f}"
            )
            print()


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
