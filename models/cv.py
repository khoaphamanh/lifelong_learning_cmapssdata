import torch
import torch.nn as nn
import numpy as np
import sys
import os
from torch.utils.data import Subset, DataLoader
from sklearn.model_selection import KFold
from train import LifeLongLearningCMAPSS
import wandb
from torchinfo import summary


class CrossValidation(LifeLongLearningCMAPSS):
    def __init__(self, name_subset):
        super().__init__(name_subset)

    def cross_validation(
        self,
        project=None,
        window_size=30,
        hop_size=1,
        normalize_x=True,
        normalize_y=False,
        batch_size=256,
        num_heads=2,
        d_ff=16,
        p_drop=0.1,
        n_layers_encoder=1,
        n_layers_decoder=1,
        compress_value_layer=False,
        embeding_extended=None,
        d_regressor=1,
        d_z=8,
        lr=0.001,
        lamda_vae=1,
        lamda_combine=1,
        epochs=20,
        focus=None,
        n_splits=5,
        trial=None,
        cv=True,
        save_plot=False,
    ):
        """
        cross validation
        """

        # init kfold
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)

        # load dataset
        dataset_train, _, _ = self.load_data(
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            normalize_y=normalize_y,
        )

        # list val
        list_loss_regression_total_val = []
        list_loss_reconstruction_total_val = []
        list_loss_kl_total_val = []

        # loop through the splits
        for index_split, (indices_train, indices_val) in enumerate(
            kf.split(list(range(len(dataset_train))))
        ):

            # create subset based on indices train and indices val
            dataset_train = Subset(dataset_train, indices_train)
            dataset_val = Subset(dataset_train, indices_val)

            # regression_and_reconstruct
            (
                loss_regression_total_val,
                loss_reconstruction_total_val,
                loss_kl_total_val,
            ) = self.regression_and_reconstruct(
                project=project,
                dataset_train=dataset_train,
                dataset_test=dataset_val,
                dataset_test_final=None,
                window_size=window_size,
                hop_size=hop_size,
                normalize_x=normalize_x,
                normalize_y=normalize_y,
                batch_size=batch_size,
                num_heads=num_heads,
                d_ff=d_ff,
                p_drop=p_drop,
                n_layers_encoder=n_layers_encoder,
                n_layers_decoder=n_layers_decoder,
                embeding_extended=embeding_extended,
                compress_value_layer=compress_value_layer,
                d_regressor=d_regressor,
                lr=lr,
                d_z=d_z,
                lamda_vae=lamda_vae,
                lamda_combine=lamda_combine,
                epochs=epochs,
                focus=focus,
                save_plot=save_plot,
                cv=cv,
                index_split=index_split,
                n_splits=n_splits,
                trial=trial,
            )

            # append to lists
            list_loss_regression_total_val.append(loss_regression_total_val)
            list_loss_reconstruction_total_val.append(loss_reconstruction_total_val)
            list_loss_kl_total_val.append(loss_kl_total_val)

        # calcualate the mean
        loss_regression_total_val = np.mean(list_loss_regression_total_val)
        loss_reconstruction_total_val = np.mean(list_loss_reconstruction_total_val)
        loss_kl_total_val = np.mean(list_loss_kl_total_val)

        return (
            loss_regression_total_val,
            loss_reconstruction_total_val,
            loss_kl_total_val,
        )
