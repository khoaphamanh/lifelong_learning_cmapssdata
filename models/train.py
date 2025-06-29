from transformers_model import TransformerVAE
import torch
import torch.nn as nn
import numpy as np
import sys
import os
from torch.utils.data import DataLoader, Subset
from torchinfo import summary
from plot_plotly import PlotPlotly
import wandb
import optuna

# add path from data preprocessing in data directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.preprocessing import Preprocessing


class LifeLongLearningCMAPSS(Preprocessing, PlotPlotly):
    def __init__(self, name_subset):
        Preprocessing.__init__(self)
        PlotPlotly.__init__(self)
        self.name_subset = name_subset

        # path model directory
        self.path_models_directory = os.path.dirname(os.path.abspath(__file__))
        self.directory_pretrained_models = "pretrained_models"

        # path of the name file
        self.path_pretrained_models_name_subset = os.path.join(
            self.path_models_directory,
            self.directory_pretrained_models,
            self.name_subset,
        )
        os.makedirs(self.path_pretrained_models_name_subset, exist_ok=True)

        # device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            self.name_gpu = torch.cuda.get_device_name(0)
            self.n_gpus = torch.cuda.device_count()
            self.vram = (
                torch.cuda.get_device_properties(0).total_memory / 1024 / 1024 / 1024
            )
        else:
            self.name_gpu = None
            self.n_gpus = None
            self.vram = None

    def load_data(
        self,
        window_size=30,
        hop_size=1,
        normalize_x=False,
        indices_train=None,
        indices_val=None,
    ):
        """
        load data in TensorDataset format
        """
        # load X and y
        (
            X_train,
            X_test,
            y_train,
            y_test,
            X_test_final,
            y_test_final,
            indices_train,
            indices_val,
        ) = self.windowing(
            name_subset=self.name_subset,
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            indices_train=indices_train,
            indices_val=indices_val,
        )

        # load data in tensor format
        dataset_train = self.load_data_tensor(X=X_train, y=y_train)
        dataset_test = self.load_data_tensor(X=X_test, y=y_test)
        dataset_test_final = self.load_data_tensor(X=X_test_final, y=y_test_final)

        return (
            dataset_train,
            dataset_test,
            dataset_test_final,
            indices_train,
            indices_val,
        )

    def load_model(
        self,
        seq_length,
        compress_value_layer,
        embeding_extended,
        d_model,
        num_heads,
        d_ff,
        p_drop,
        n_layers_encoder,
        n_layers_decoder,
        d_regressor,
        d_z,
    ):
        """
        transformer model for regression
        """
        model = TransformerVAE(
            compress_value_layer=compress_value_layer,
            embedding_extended=embeding_extended,
            seq_length=seq_length,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers_encoder=n_layers_encoder,
            n_layers_decoder=n_layers_decoder,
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

    def create_name(self, end, **kwargs):
        """
        create name of the the plot with format html
        """
        # Create parts like "key_value" for each item in kwargs
        cv = kwargs["cv"]

        # if cv
        if cv:
            trial = kwargs["trial"]
            trial_number = trial.number
            index_split = kwargs["index_split"]
            parts = [f"trial_{trial_number}", f"index_split_{index_split}"]
        else:
            parts = ["final_model"]

        # Join all parts with an underscore
        name = "_".join(parts)

        # Add .html at the end
        name_file = f"{name}.{end}"

        # path of the pretrained model
        path = os.path.join(
            self.path_pretrained_models_name_subset,
            name_file,
        )

        return path

    def iteration_loop(
        self,
        model: TransformerVAE,
        dataloader,
        optimizer,
        ep,
        dictionary_model,
        lamda_combine=0.5,
        lamda_vae=-0.5,
        training_mode=True,
        print_out=False,
        kind_data="train",
        focus=None,
    ):
        """
        iteration loop in each epoch in training mode or evaluation mode
        """
        loss = nn.L1Loss()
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
            loss_combined_total = 0

            # hyperparameters
            d_z = dictionary_model["d_z"]
            batch_size = dictionary_model["batch_size"]
            ep = 0 if ep is None else ep
            n_instances = dictionary_model[f"n_instances_{kind_data}"]
            cv = dictionary_model["cv"]
            trial = dictionary_model["trial"]
            epochs = dictionary_model["epochs"]
            index_split = dictionary_model["index_split"]

            # saved array
            array_engines = np.empty(shape=(n_instances))
            array_y_true = np.empty(shape=(n_instances))
            array_y_pred = np.empty(shape=(n_instances))
            array_z = np.empty(shape=(n_instances, d_z))
            array_z_ = np.empty(shape=(n_instances, d_z))

            for iter_mode, (X, y) in enumerate(dataloader):

                # engines
                engines = y[:, 0]
                y = y[:, 1]

                # to device
                X = X.to(self.device)
                y = y.to(self.device)

                # forward pass
                X_, y_pred, z, z_, mean, log_var = model(X)

                # calculate the loss regression
                loss_regression_this_batch = loss(y_pred, y)
                loss_regression_total = (
                    loss_regression_total + loss_regression_this_batch.item()
                )

                # calculate the loss vae
                loss_reconstruction_this_batch = loss(X_, X)
                loss_reconstruction_total = (
                    loss_reconstruction_total + loss_reconstruction_this_batch.item()
                )

                loss_kl_this_batch = -0.5 * torch.sum(
                    1 + log_var - mean**2 - torch.exp(log_var)
                )
                loss_kl_total = loss_kl_total + loss_kl_this_batch.item()

                loss_vae_this_batch = (
                    loss_reconstruction_this_batch + lamda_vae * loss_kl_this_batch
                )

                # calculate the loss vae
                loss_vae_total = loss_vae_total + loss_vae_this_batch.item()

                # focus on regression or vae
                if focus == "reg":
                    loss_vae_this_batch = 0
                    loss_vae_total = 0
                elif focus == "vae":
                    loss_regression_this_batch = 0
                    loss_regression_total = 0

                # calculate loss combined
                loss_combined_this_batch = (
                    lamda_combine * loss_regression_this_batch + loss_vae_this_batch
                )
                loss_combined_total = (
                    loss_combined_total + loss_combined_this_batch.item()
                )

                # train if in training mode:
                if training_mode:

                    # zero grad
                    optimizer.zero_grad()

                    # backward
                    loss_combined_this_batch.backward()

                    # update weights
                    optimizer.step()

                # indexing to array
                array_engines[
                    iter_mode * batch_size : iter_mode * batch_size + len(X)
                ] = (engines.detach().cpu().numpy())
                array_y_pred[
                    iter_mode * batch_size : iter_mode * batch_size + len(X)
                ] = (y_pred.detach().cpu().numpy())
                array_y_true[
                    iter_mode * batch_size : iter_mode * batch_size + len(X)
                ] = (y.detach().cpu().numpy())
                array_z[iter_mode * batch_size : iter_mode * batch_size + len(X)] = (
                    z.detach().cpu().numpy()
                )
                array_z_[iter_mode * batch_size : iter_mode * batch_size + len(X)] = (
                    z_.detach().cpu().numpy()
                )

            # calculate the mean loss normalize
            loss_regression_total = loss_regression_total / len(dataloader)
            loss_rmse_total = self.rmse(array_y_true, array_y_pred)

            loss_vae_total = loss_vae_total / len(dataloader)
            loss_reconstruction_total = loss_reconstruction_total / len(dataloader)
            loss_kl_total = loss_kl_total / len(dataloader)

            loss_combined_total = loss_combined_total / len(dataloader)

            # report the loss to wandb
            if wandb.run is not None:
                kind_data = "val" if kind_data == "test" and cv else kind_data
                log_dict = {
                    f"{kind_data}/loss_combined": loss_combined_total,
                    f"{kind_data}/loss_regression": loss_regression_total,
                    f"{kind_data}/loss_rmse": loss_rmse_total,
                    f"{kind_data}/loss_vae": loss_vae_total,
                    f"{kind_data}/loss_reconstruction": loss_reconstruction_total,
                    f"{kind_data}/loss_kl": loss_kl_total,
                }

                if wandb.run is not None:
                    wandb.log(log_dict, step=ep)

            # prunning
            if cv and training_mode == True and focus == "reg":
                trial.report(loss_regression_total, step=epochs * index_split + ep)
                if trial.should_prune() or np.isnan(loss_regression_total):
                    print(
                        f"trial {trial.number} prunned at split {index_split} epoch {ep} with loss {loss_regression_total:.4f}"
                    )

                    # finish the wandb run
                    wandb.finish()

                    raise optuna.exceptions.TrialPruned()

            # report the loss
            if print_out:
                # report the loss
                print(
                    f"Epoch {ep:<3} | {kind_data:<10} | Loss: {loss_combined_total:>8.4f} | MAE: {loss_regression_total:>8.4f} | RMSE: {loss_rmse_total:>8.4f} | VAE: {loss_vae_total:>8.4f} | Res: {loss_reconstruction_total:>8.4f} | KL: {loss_kl_total:>8.4f}"
                )
                if kind_data == "test_final":
                    print()

        return (
            array_engines,
            array_y_pred,
            array_y_true,
            array_z,
            array_z_,
            loss_combined_total,
            loss_regression_total,
            loss_rmse_total,
            loss_vae_total,
            loss_reconstruction_total,
            loss_kl_total,
        )

    def prepair_before_training(
        self,
        dataset_train,
        dataset_test,
        dataset_test_final,
        d_model,
        model,
        window_size=30,
        hop_size=1,
        normalize_x=True,
        indices_train=None,
        indices_val=None,
        batch_size=256,
        num_heads=2,
        d_ff=16,
        p_drop=0.1,
        n_layers_encoder=1,
        n_layers_decoder=1,
        compress_value_layer=False,
        embeding_extended=None,
        d_regressor=1,
        lamda_vae=1,
        lamda_combine=1,
        d_z=8,
        lr=0.001,
        wd=0.001,
        epochs=20,
        cv=False,
        focus=None,
        index_split=None,
        n_splits=None,
        trial=None,
    ):
        """
        load data and model before training
        """

        # hyperparameters
        hyperparameters = self.dictionary_hyperparameters(
            name_subset=self.name_subset,
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            batch_size=batch_size,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers_encoder=n_layers_encoder,
            n_layers_decoder=n_layers_decoder,
            compress_value_layer=compress_value_layer,
            embeding_extended=embeding_extended,
            d_regressor=d_regressor,
            lamda_vae=lamda_vae,
            lamda_combine=lamda_combine,
            lr=lr,
            wd=wd,
            d_z=d_z,
            epochs=epochs,
            cv=cv,
            focus=focus,
            index_split=index_split,
            n_splits=n_splits,
            trial=trial,
            trial_number=None if not cv else trial.number,
        )

        # data configuration
        n_iterations_train = np.ceil(len(dataset_train) / batch_size)
        n_iterations_test = np.ceil(len(dataset_test) / batch_size)
        n_iterations_test_final = np.ceil(len(dataset_test_final) / batch_size)
        configurations_data = self.dictionary_hyperparameters(
            indices_train=indices_train,
            indices_val=indices_val,
            n_instances_train=len(dataset_train),
            n_instances_test=len(dataset_test),
            n_instances_test_final=len(dataset_test_final),
            n_iterations_train=n_iterations_train,
            n_iterations_test=n_iterations_test,
            n_iterations_test_final=n_iterations_test_final,
        )

        # model configuration
        name_model = self.create_name(
            end=self.end_pth,
            **hyperparameters,
        )

        all_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        configurations_model = self.dictionary_hyperparameters(
            all_params=all_params,
            trainable_params=trainable_params,
            name_model=name_model,
            device=self.device,
            name_gpu=self.name_gpu,
            vram=self.vram,
            n_gpus=self.n_gpus,
        )

        # concat all dictionary
        dictionary_model = {
            **hyperparameters,
            **configurations_model,
            **configurations_data,
        }

        return dictionary_model

    def regression_and_reconstruct(
        self,
        dataset_train,
        dataset_test,
        dataset_test_final,
        project=None,
        window_size=30,
        hop_size=1,
        normalize_x=True,
        indices_train=None,
        indices_val=None,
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
        wd=0.0001,
        lamda_vae=1,
        lamda_combine=1,
        epochs=20,
        print_out=False,
        cv=False,
        index_split=None,
        n_splits=None,
        trial=None,
        focus=None,
        save_plot=False,
    ):
        """
        regression
        """

        # check if cv, if not load all data
        if not cv:

            # load dataset
            (
                dataset_train,
                dataset_test,
                dataset_test_final,
                indices_train,
                indices_val,
            ) = self.load_data(
                window_size=window_size,
                hop_size=hop_size,
                normalize_x=normalize_x,
            )

        # load model
        d_model = dataset_train.tensors[0].shape[-1]

        model = self.load_model(
            compress_value_layer=compress_value_layer,
            embeding_extended=embeding_extended,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers_encoder=n_layers_encoder,
            n_layers_decoder=n_layers_decoder,
            d_regressor=d_regressor,
            seq_length=window_size,
            d_z=d_z,
        )
        if not cv:
            summary(model)

        # dataloader
        dataloader_train = DataLoader(
            dataset=dataset_train, batch_size=batch_size, shuffle=True
        )
        dataloader_test = DataLoader(
            dataset=dataset_test, batch_size=batch_size, shuffle=True
        )
        dataloader_test_final = (
            DataLoader(dataset=dataset_test_final, batch_size=batch_size, shuffle=True)
            if not cv
            else None
        )

        # prepair before training
        dictionary_model = self.prepair_before_training(
            dataset_train=dataset_train,
            dataset_test=dataset_test,
            dataset_test_final=dataset_test_final,
            model=model,
            d_model=d_model,
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            indices_train=indices_train,
            indices_val=indices_val,
            batch_size=batch_size,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers_encoder=n_layers_encoder,
            n_layers_decoder=n_layers_decoder,
            compress_value_layer=compress_value_layer,
            embeding_extended=embeding_extended,
            d_regressor=d_regressor,
            lamda_vae=lamda_vae,
            lamda_combine=lamda_combine,
            lr=lr,
            wd=wd,
            epochs=epochs,
            focus=focus,
            d_z=d_z,
            cv=cv,
            index_split=index_split,
            n_splits=n_splits,
            trial=trial,
        )
        # print out the dictionary model
        for key, value in dictionary_model.items():
            print(f"{key}: {value}")

        # init wandb
        if project is not None:
            name_run = (
                f"trial_{trial.number}_split_{index_split}" if cv else f"trial_final"
            )
            wandb.init(
                project=project,
                name=name_run,
                config={"hyperparameters_and_configuations": dictionary_model},
                settings=wandb.Settings(code_dir=self.path_mother_directory),
            )
            wandb.run.log_code(self.path_mother_directory)

        # model to device
        model = model.to(self.device)

        # ptimizer
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=wd)

        # init the saved lists
        list_loss_combined_train = []
        list_loss_combined_test = []

        list_loss_regression_train = []
        list_loss_regression_test = []

        list_loss_rmse_train = []
        list_loss_rmse_test = []

        list_loss_vae_train = []
        list_loss_vae_test = []

        list_loss_reconstruction_train = []
        list_loss_reconstruction_test = []

        list_loss_kl_train = []
        list_loss_kl_test = []

        list_loss_rmse_final_test = []

        # epoch loop
        for ep in range(epochs):

            # training mode
            (
                array_engines_train,
                array_y_pred_train,
                array_y_true_train,
                array_z_train,
                array_z__train,
                loss_combined_total_train,
                loss_regression_total_train,
                loss_rmse_total_train,
                loss_vae_total_train,
                loss_reconstruction_total_train,
                loss_kl_total_train,
            ) = self.iteration_loop(
                model=model,
                dataloader=dataloader_train,
                optimizer=optimizer,
                ep=ep,
                dictionary_model=dictionary_model,
                lamda_vae=lamda_vae,
                lamda_combine=lamda_combine,
                training_mode=True,
                print_out=print_out,
                kind_data="train",
                focus=focus,
            )

            # eval mode
            (
                array_engines_test,
                array_y_pred_test,
                array_y_true_test,
                array_z_test,
                array_z__test,
                loss_combined_total_test,
                loss_regression_total_test,
                loss_rmse_total_test,
                loss_vae_total_test,
                loss_reconstruction_total_test,
                loss_kl_total_test,
            ) = self.iteration_loop(
                model=model,
                dataloader=dataloader_test,
                optimizer=optimizer,
                ep=ep,
                dictionary_model=dictionary_model,
                lamda_vae=lamda_vae,
                lamda_combine=lamda_combine,
                training_mode=False,
                print_out=print_out,
                kind_data="test",
                focus=focus,
            )

            # test final
            if not cv:
                (
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    loss_rmse_total_final_test,
                    _,
                    _,
                    _,
                ) = self.iteration_loop(
                    model=model,
                    dataloader=dataloader_test_final,
                    optimizer=optimizer,
                    ep=ep,
                    dictionary_model=dictionary_model,
                    lamda_vae=lamda_vae,
                    lamda_combine=lamda_combine,
                    training_mode=False,
                    print_out=print_out,
                    kind_data="test_final",
                    focus=focus,
                )
            else:
                loss_rmse_total_final_test = None

            # append the loss to the lists
            list_loss_combined_train.append(loss_combined_total_train)
            list_loss_combined_test.append(loss_combined_total_test)

            list_loss_regression_train.append(loss_regression_total_train)
            list_loss_regression_test.append(loss_regression_total_test)

            list_loss_rmse_train.append(loss_rmse_total_train)
            list_loss_rmse_test.append(loss_rmse_total_test)

            list_loss_vae_train.append(loss_vae_total_train)
            list_loss_vae_test.append(loss_vae_total_test)

            list_loss_reconstruction_train.append(loss_reconstruction_total_train)
            list_loss_reconstruction_test.append(loss_reconstruction_total_test)

            list_loss_kl_train.append(loss_kl_total_train)
            list_loss_kl_test.append(loss_kl_total_test)

            if not cv:
                list_loss_rmse_final_test.append(loss_rmse_total_final_test)

            # report the z, z_, rul_prediction
            # plot z
            fig_z_pred = self.plot_z_train_test(
                d_z=d_z,
                array_engines_train=array_engines_train,
                array_y_pred_train=array_y_pred_train,
                array_y_true_train=array_y_true_train,
                array_z_train=array_z_train,
                array_engines_test=array_engines_test,
                array_y_pred_test=array_y_pred_test,
                array_y_true_test=array_y_true_test,
                array_z_test=array_z_test,
                cv=cv,
                name_subset=self.name_subset,
                value_color_true=False,
            )
            fig_z_true = self.plot_z_train_test(
                d_z=d_z,
                array_engines_train=array_engines_train,
                array_y_pred_train=array_y_pred_train,
                array_y_true_train=array_y_true_train,
                array_z_train=array_z_train,
                array_engines_test=array_engines_test,
                array_y_pred_test=array_y_pred_test,
                array_y_true_test=array_y_true_test,
                array_z_test=array_z_test,
                cv=cv,
                name_subset=self.name_subset,
                value_color_true=True,
            )

            # plot z_
            fig_z__pred = self.plot_z_train_test(
                d_z=d_z,
                array_engines_train=array_engines_train,
                array_y_pred_train=array_y_pred_train,
                array_y_true_train=array_y_true_train,
                array_z_train=array_z__train,
                array_engines_test=array_engines_test,
                array_y_pred_test=array_y_pred_test,
                array_y_true_test=array_y_true_test,
                array_z_test=array_z__test,
                cv=cv,
                name_subset=self.name_subset,
                value_color_true=False,
            )

            fig_z__true = self.plot_z_train_test(
                d_z=d_z,
                array_engines_train=array_engines_train,
                array_y_pred_train=array_y_pred_train,
                array_y_true_train=array_y_true_train,
                array_z_train=array_z__train,
                array_engines_test=array_engines_test,
                array_y_pred_test=array_y_pred_test,
                array_y_true_test=array_y_true_test,
                array_z_test=array_z__test,
                cv=cv,
                name_subset=self.name_subset,
                value_color_true=True,
            )

            # plot rul predictions
            fig_rul_prediction = self.plot_rul_prediction(
                array_y_pred_train=array_y_pred_train,
                array_y_true_train=array_y_true_train,
                array_y_pred_test=array_y_pred_test,
                array_y_true_test=array_y_true_test,
                array_engines_train=array_engines_train,
                array_engines_test=array_engines_test,
                cv=cv,
                loss_rmse_total_train=loss_rmse_total_train,
                loss_rmse_total_test=loss_rmse_total_test,
                loss_rmse_total_final_test=loss_rmse_total_final_test,
                name_subset=self.name_subset,
            )

            if wandb.run is not None:
                log_dict_plot = {
                    "fig/z_value_color_pred": (
                        wandb.Image(fig_z_pred) if cv else wandb.Plotly(fig_z_pred)
                    ),
                    "fig/z_value_color_true": (
                        wandb.Image(fig_z_true) if cv else wandb.Plotly(fig_z_true)
                    ),
                    "fig/z__value_color_pred": (
                        wandb.Image(fig_z__pred) if cv else wandb.Plotly(fig_z__pred)
                    ),
                    "fig/z__value_color_true": (
                        wandb.Image(fig_z__true) if cv else wandb.Plotly(fig_z__true)
                    ),
                    "fig/rul_predictions": (
                        wandb.Image(fig_rul_prediction)
                        if cv
                        else wandb.Plotly(fig_rul_prediction)
                    ),
                }
                wandb.log(log_dict_plot, step=ep)

        # plot losses and rul prediction
        fig_loss = self.plot_loss_train_test(
            list_loss_combined_train=list_loss_combined_train,
            list_loss_combined_test=list_loss_combined_test,
            list_loss_regression_train=list_loss_regression_train,
            list_loss_regression_test=list_loss_regression_test,
            list_loss_rmse_train=list_loss_rmse_train,
            list_loss_rmse_test=list_loss_rmse_test,
            list_loss_rmse_final_test=list_loss_rmse_final_test,
            list_loss_vae_train=list_loss_vae_train,
            list_loss_vae_test=list_loss_vae_test,
            list_loss_reconstruction_train=list_loss_reconstruction_train,
            list_loss_reconstruction_test=list_loss_reconstruction_test,
            list_loss_kl_train=list_loss_kl_train,
            list_loss_kl_test=list_loss_kl_test,
            cv=cv,
            name_subset=self.name_subset,
        )
        if wandb.run is not None:
            wandb.log(
                {"fig/loss": wandb.Image(fig_loss) if cv else wandb.Plotly(fig_loss)}
            )

        if save_plot:
            self.save_plot(fig=fig_z_pred, name_plot="plot_z_pred")
            self.save_plot(fig=fig_z__pred, name_plot="plot_z__pred")
            self.save_plot(fig=fig_z_true, name_plot="plot_z_true")
            self.save_plot(fig=fig_z__true, name_plot="plot_z__true")
            self.save_plot(fig=fig_loss, name_plot="plot_loss_train_test")
            self.save_plot(fig=fig_rul_prediction, name_plot="plot_rul_prediction")

        # save the model
        name_model = dictionary_model["name_model"]
        state_dict = model.state_dict()
        self.save_model(
            path_model=name_model,
            state_dict=state_dict,
            dictionnary_model=dictionary_model,
        )

        # finish the run
        wandb.finish()

        return (
            loss_regression_total_test,
            loss_reconstruction_total_test,
            loss_kl_total_test,
        )


if __name__ == "__main__":
    torch.manual_seed(1998)

    # hyperparameters
    project = None  # "my-awesome-project_cho_academic222222222"
    name_subset = "FD001"
    dataset_train = None
    dataset_test = None
    dataset_test_final = None
    model = None
    window_size = 30
    hop_size = 1
    normalize_x = True
    indices_train = None
    indices_val = None
    batch_size = 256
    num_heads = 2
    d_ff = 16
    p_drop = 0.1
    d_regressor = 1
    n_layers_encoder = 2
    n_layers_decoder = 2
    compress_value_layer = True
    embeding_extended = 32
    d_z = 2
    lr = 0.001
    wd = 0.001
    lamda_vae = 1
    lamda_combine = 1
    epochs = 15
    print_out = True
    focus = "reg"  # "reg", "vae", or None
    cv = False
    save_plot = True
    index_split = None
    n_splits = None
    trial = None

    # init the class
    lllc = LifeLongLearningCMAPSS(name_subset=name_subset)
    lllc.regression_and_reconstruct(
        project=project,
        dataset_train=dataset_train,
        dataset_test=dataset_test,
        dataset_test_final=dataset_test_final,
        window_size=window_size,
        hop_size=hop_size,
        normalize_x=normalize_x,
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
        wd=wd,
        d_z=d_z,
        lamda_vae=lamda_vae,
        lamda_combine=lamda_combine,
        epochs=epochs,
        focus=focus,
        print_out=print_out,
        save_plot=save_plot,
        cv=cv,
        index_split=index_split,
        n_splits=n_splits,
        trial=trial,
    )
