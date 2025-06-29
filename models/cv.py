import torch
import torch.nn as nn
import numpy as np
import random
import os
from torch.utils.data import Subset
from train import LifeLongLearningCMAPSS
import optuna
import argparse
from functools import partial
from torchinfo import summary
from torch.utils.data import DataLoader


class CrossValidation(LifeLongLearningCMAPSS):
    def __init__(self, name_subset):
        super().__init__(name_subset)

    def cross_validation(
        self,
        project=None,
        window_size=30,
        hop_size=1,
        normalize_x=True,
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
        wd=0.001,
        lamda_vae=1,
        lamda_combine=1,
        epochs=20,
        print_out=False,
        focus=None,
        n_splits=5,
        trial=None,
        cv=True,
        save_plot=False,
    ):
        """
        cross validation
        """

        # list val
        list_loss_regression_total_val = []
        list_loss_reconstruction_total_val = []
        list_loss_kl_total_val = []

        # loop through the splits
        for index_split, (indices_train, indices_val) in enumerate(
            self.indices_cv(name_subset=self.name_subset, n_splits=n_splits)
        ):

            # create subset based on indices train and indices val
            (
                dataset_train,
                dataset_val,
                dataset_test_final,
                indices_train,
                indices_val,
            ) = self.load_data(
                window_size=window_size,
                hop_size=hop_size,
                normalize_x=normalize_x,
                indices_train=indices_train,
                indices_val=indices_val,
            )

            # regression_and_reconstruct
            (
                loss_regression_total_val,
                loss_reconstruction_total_val,
                loss_kl_total_val,
            ) = self.regression_and_reconstruct(
                project=project,
                dataset_train=dataset_train,
                dataset_test=dataset_val,
                dataset_test_final=dataset_test_final,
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
                embeding_extended=embeding_extended,
                compress_value_layer=compress_value_layer,
                d_regressor=d_regressor,
                lr=lr,
                wd=wd,
                d_z=d_z,
                lamda_vae=lamda_vae,
                lamda_combine=lamda_combine,
                epochs=epochs,
                print_out=print_out,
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


# multiple objective function
def objective(
    trial: optuna.trial.Trial,
    focus=None,
    name_subset="FD001",
):

    # tunned hyperparameters
    tuned_params = {
        # "d_ff": trial.suggest_int(name="d_ff", low=8, high=128, step=8),
        "p_drop": trial.suggest_float(name="p_drop", low=0.01, high=0.99, step=0.01),
        # "embeding_extended": trial.suggest_categorical(
        #     name="embeding_extended", choices=[16, 32, 64]
        # ),
        "lr": trial.suggest_float(name="lr", low=0.00001, high=0.5, log=True),
        "wd": trial.suggest_float(name="wd", low=0.00001, high=0.5, log=True),
    }

    # fixed hyperparamters
    fixed_params = {
        "project": f"cmapss_{name_subset}",
        "window_size": 30,
        "hop_size": 1,
        "normalize_x": True,
        "batch_size": 256,
        "d_regressor": 1,
        "epochs": 100,
        "cv": True,
        "n_splits": 5,
        "print_out": False,
        "save_plot": False,
        "focus": focus,
        "num_heads": 2,
        "n_layers_encoder": 2,
        "n_layers_decoder": 2,
        "compress_value_layer": True,
        "d_z": 2,
        "lamda_vae": 1,
        "lamda_combine": 1,
        "dff": 32,
        "embeding_extended": 16,
    }

    # Log fixed hyperparameters to the trial
    for key, value in fixed_params.items():
        trial.set_user_attr(key, value)

    fixed_params["trial"] = trial

    # init the class
    params = {**fixed_params, **tuned_params}
    cross_validation = CrossValidation(name_subset=name_subset)
    loss_regression_val, loss_reconstruction_val, loss_kl_val = (
        cross_validation.cross_validation(**params)
    )

    # return based on focus
    if focus == None:
        return (
            loss_regression_val,
            loss_reconstruction_val,
            loss_kl_val,
        )
    elif focus == "reg":
        return loss_regression_val
    elif focus == "vae":
        return (
            loss_reconstruction_val,
            loss_kl_val,
        )


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)  # Set CUDA seed
        torch.cuda.manual_seed_all(seed)  # If multi-GPU, set for all GPUs
        torch.backends.cudnn.deterministic = True  # Ensure deterministic behavior
        torch.backends.cudnn.benchmark = (
            False  # Disable CUDNN benchmarking for reproducibility
        )


class HyperparameterOptimization(CrossValidation):
    def __init__(
        self,
        name_subset,
        focus=None,
        n_trials=100,
    ):
        super().__init__(name_subset)

        # number of trials
        self.n_trials = n_trials
        self.focus = focus

        # path prerained model
        self.path_cv_name_data_directory = os.path.join(
            self.path_models_directory, self.directory_pretrained_models, name_subset
        )
        os.makedirs(self.path_cv_name_data_directory, exist_ok=True)

        # path database .db file
        self.db_hpo = "cv.db"
        self.path_db_hpo = os.path.join(self.path_cv_name_data_directory, self.db_hpo)
        self.path_db_hpo_sqlite = f"sqlite:///{self.path_db_hpo}"

        # path csv optuna
        self.path_csv_cv = os.path.join(
            self.path_cv_name_data_directory, f"cv_{name_subset}.csv"
        )

        # load sampler
        if focus in [None, "vae"]:
            sampler = optuna.samplers.NSGAIISampler(
                seed=self.seed,
            )
            directions = (
                ["minimize", "minimize", "minimize"]
                if focus == None
                else ["minimize", "minimize"]
            )
            direction = None

        elif focus == "reg":
            sampler = optuna.samplers.TPESampler(seed=self.seed)
            direction = "minimize"
            directions = None

        # load pruner
        prunner = optuna.pruners.MedianPruner(
            n_startup_trials=20,
            n_warmup_steps=10,
        )

        # load study
        study_name = f"cv_{name_subset}"
        self.study = optuna.create_study(
            directions=directions,
            direction=direction,
            study_name=study_name,
            storage=self.path_db_hpo_sqlite,
            load_if_exists=True,
            sampler=sampler,
            pruner=prunner,
        )

    def csv_study_export(
        self,
    ):
        """
        export db optuna to csv
        """
        # export db optuna to csv
        df_trials = self.study.trials_dataframe()
        df_trials.to_csv(self.path_csv_cv, index=False)

    def optimize(self):
        """
        optimize the HPO process
        """
        # objective partial
        objective_partial = partial(
            objective, focus=self.focus, name_subset=self.name_subset
        )

        # run trials if number of successed trials < n_trials
        complete_trials = self.study.get_trials(
            deepcopy=False,
            states=[optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED],
        )
        if len(complete_trials) < self.n_trials:

            # check if the last trial is failed
            if len(complete_trials) > 0 and self.study.trials[-1].state in [
                optuna.trial.TrialState.FAIL,
                optuna.trial.TrialState.RUNNING,
            ]:
                failed_trial_params = self.study.trials[-1].params
                self.study.enqueue_trial(failed_trial_params)

            # run trials
            self.study.optimize(objective_partial, n_trials=self.n_trials)

        # report the hpo process
        self.report_hpo()

    def final_evaluate(self):
        """
        apply the final test, k best model from cv to
        this code only for case focus reg
        """
        # best trial
        best_trial = self.study.best_trial
        best_hyperparameters = best_trial.params
        best_trial_number = best_trial.number

        # hyperparameters
        fix_hyperparameters = best_trial.user_attrs
        window_size = fix_hyperparameters["window_size"]
        hop_size = fix_hyperparameters["hop_size"]
        normalize_x = fix_hyperparameters["normalize_x"]
        batch_size = fix_hyperparameters["batch_size"]
        num_heads = fix_hyperparameters["num_heads"]
        p_drop = best_hyperparameters["p_drop"]
        n_layers_encoder = fix_hyperparameters["n_layers_encoder"]
        n_layers_decoder = fix_hyperparameters["n_layers_decoder"]
        compress_value_layer = fix_hyperparameters["compress_value_layer"]
        d_regressor = fix_hyperparameters["d_regressor"]
        d_z = fix_hyperparameters["d_z"]
        lamda_vae = fix_hyperparameters["lamda_vae"]
        lamda_combine = fix_hyperparameters["lamda_combine"]
        print_out = fix_hyperparameters["print_out"]
        focus = fix_hyperparameters["focus"]
        d_ff = fix_hyperparameters["d_ff"]
        embeding_extended = fix_hyperparameters["embeding_extended"]
        cv = False

        # get the path pretrained model
        best_pretrained_models = [
            i
            for i in os.listdir(self.path_pretrained_models_name_subset)
            if f"trial_{best_trial_number}" in i
        ]
        path_best_pretrained_models = [
            os.path.join(self.path_pretrained_models_name_subset, i)
            for i in best_pretrained_models
        ]

        # evalulate final test
        list_loss_rmse_final_test = []

        for path in path_best_pretrained_models:

            # load dictionary dict and state_dict
            saved_file = torch.load(path, map_location=self.device, weights_only=False)
            state_dict = saved_file["state_dict"]
            dictionary_model = saved_file["dictionary_model"]
            indices_train = dictionary_model["indices_train"]
            indices_val = dictionary_model["indices_val"]

            # load dataset
            (
                _,
                _,
                dataset_test_final,
                _,
                _,
            ) = self.load_data(
                window_size=window_size,
                hop_size=hop_size,
                normalize_x=normalize_x,
                indices_train=indices_train,
                indices_val=indices_val,
            )

            # dataloader test final
            dataloader_test_final = DataLoader(
                dataset=dataset_test_final, batch_size=batch_size, shuffle=True
            )

            # load model
            d_model = dataset_test_final.tensors[0].shape[-1]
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
            model = model.to(self.device)

            # load state dict to model
            model.load_state_dict(state_dict=state_dict)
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
                optimizer=None,
                ep=None,
                dictionary_model=dictionary_model,
                lamda_vae=lamda_vae,
                lamda_combine=lamda_combine,
                training_mode=False,
                print_out=print_out,
                kind_data="test_final",
                focus=focus,
            )

            # append to list
            list_loss_rmse_final_test.append(loss_rmse_total_final_test)

        return np.mean(list_loss_rmse_final_test)

    def final_training_testing(
        self,
    ):

        # best trial
        best_trial = self.study.best_trial
        best_hyperparameters = best_trial.params
        best_trial_number = best_trial.number

        # hyperparameters
        fix_hyperparameters = best_trial.user_attrs
        window_size = fix_hyperparameters["window_size"]
        hop_size = fix_hyperparameters["hop_size"]
        normalize_x = fix_hyperparameters["normalize_x"]
        batch_size = fix_hyperparameters["batch_size"]
        num_heads = fix_hyperparameters["num_heads"]
        d_ff = fix_hyperparameters["d_ff"]
        embeding_extended = fix_hyperparameters["embeding_extended"]
        p_drop = best_hyperparameters["p_drop"]
        n_layers_encoder = fix_hyperparameters["n_layers_encoder"]
        n_layers_decoder = fix_hyperparameters["n_layers_decoder"]
        compress_value_layer = fix_hyperparameters["compress_value_layer"]
        d_regressor = fix_hyperparameters["d_regressor"]
        d_z = fix_hyperparameters["d_z"]
        lamda_vae = fix_hyperparameters["lamda_vae"]
        lamda_combine = fix_hyperparameters["lamda_combine"]
        print_out = True
        focus = fix_hyperparameters["focus"]
        project = fix_hyperparameters["project"]
        epochs = fix_hyperparameters["epochs"]
        cv = False
        lr = best_hyperparameters["lr"]
        wd = best_hyperparameters["wd"]

        # retrain the model with the best hyperparameters
        (
            loss_regression_total_test,
            loss_reconstruction_total_test,
            loss_kl_total_test,
        ) = self.regression_and_reconstruct(
            project=project,
            dataset_train=None,
            dataset_test=None,
            dataset_test_final=None,
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            indices_train=None,
            indices_val=None,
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
            print_out=print_out,
            focus=focus,
            save_plot=False,
            cv=cv,
        )

        # return the loss
        return (
            loss_regression_total_test,
            loss_reconstruction_total_test,
            loss_kl_total_test,
        )

    def report_hpo(self):
        """
        report the best trials and hyperparameters
        """
        # export the csv
        self.csv_study_export()

        # Report summary
        print("=" * 80)
        print("Summary of HPO Trials:")
        print("=" * 80)
        total_trials = len(self.study.trials)
        completed_trials = len(
            [
                t
                for t in self.study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            ]
        )
        pruned_trials = len(
            [t for t in self.study.trials if t.state == optuna.trial.TrialState.PRUNED]
        )
        print(f"Total Trials     : {total_trials}")
        print(f"Completed Trials : {completed_trials}")
        print(f"Pruned Trials    : {pruned_trials}")
        print("=" * 80)

        # Report best hyperparameters
        print("Best Hyperparameters:")
        print("=" * 80)
        print("=" * 80)

        if self.focus in [None, "vae"]:
            for i, b_trial in enumerate(self.study.best_trials):
                print(f"\nPareto Trial #{i+1}")
                if self.focus is None:
                    print(
                        f"Regression Loss = {b_trial.values[0]:.4f}, "
                        f"Reconstruction Loss = {b_trial.values[1]:.4f}, "
                        f"KL Loss = {b_trial.values[2]:.4f}"
                    )
                else:
                    print(
                        f"Reconstruction Loss = {b_trial.values[0]:.4f}, "
                        f"KL Loss = {b_trial.values[1]:.4f}"
                    )

                print("Hyperparameters:")
                for key, value in b_trial.params.items():
                    print(f"  {key}: {value}")

                print()

            print(f"Number of Pareto optimal solutions: {len(self.study.best_trials)}")

        else:
            best_trial = self.study.best_trial
            print("Number", best_trial.number)
            print(f"Regression Loss: {best_trial.value:.4f}")
            print("Hyperparameters:")
            for key, value in best_trial.params.items():
                print(f"  {key}: {value}")

        loss_rmse_final_test = self.final_evaluate()
        print("loss_rmse_final_test:", loss_rmse_final_test)

        print("Final Training and Testing:")
        self.final_training_testing()

        print("=" * 80)
        print("=" * 80)


# run this script
if __name__ == "__main__":

    # argparse
    parser = argparse.ArgumentParser(description="Choose data name, to perform HPO")
    parser.add_argument(
        "-n",
        "--name_subset",
        type=int,
        help="choose data name between 1 or 2 or 3 or 4, default is 1",
        choices=[1, 2, 3, 4, "1", "2", "3", "4"],
        default=1,
    )

    parser.add_argument(
        "-f",
        "--focus",
        type=str,
        help="choose which loss to focus",
        choices=["none", "reg", "vae"],
        default="reg",
    )
    args = parser.parse_args()

    # choice of the namesubset
    if args.name_subset in ["1", 1]:
        name_subset = "FD001"
    elif args.name_subset in ["2", 2]:
        name_subset = "FD002"
    elif args.name_subset in ["3", 3]:
        name_subset = "FD003"
    elif args.name_subset in ["4", 4]:
        name_subset = "FD004"

    if args.focus == "none":
        focus = None
    else:
        focus = args.focus

    # name_subset = "FD003"
    print("name_subset:", name_subset)
    print("focus:", focus)

    # hpo
    n_trials = 100
    hpo = HyperparameterOptimization(
        name_subset=name_subset, focus=focus, n_trials=n_trials
    )
    set_random_seed(seed=hpo.seed)

    # perform the hpo
    hpo.optimize()

    # report the current best trials
    hpo.report_hpo()
