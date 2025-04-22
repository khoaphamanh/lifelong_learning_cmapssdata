from transformers_model import Encoder
import torch
import torch.nn as nn
import numpy as np
import sys
import os
import random
from torch.utils.data import DataLoader

# add path from data preprocessing in data directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.preprocessing import DataPreprocessing


class LifeLongLearningCMAPSS(DataPreprocessing):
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
    ):
        """
        regression
        """
        # load dataset
        train_data, test_data = self.load_data(
            window_size=window_size, hop_size=hop_size, normalize=normalize
        )

        # dataloader
        dataloader_train = DataLoader(
            dataset=train_data, batch_size=batch_size, shuffle=True
        )
        dataloader_test = DataLoader(
            dataset=test_data, batch_size=batch_size, shuffle=True
        )

        # load model transformer
        d_output_regression = 1
        d_model = dataloader_train.dataset.tensors[0].shape[1]
        model = self.load_model_regression(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers,
            d_output=d_output_regression,
        )
