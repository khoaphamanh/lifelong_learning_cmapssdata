import torch
import torch.nn as nn
import numpy as np
import random
import os
from torch.utils.data import Subset
from sklearn.model_selection import KFold
from train import LifeLongLearningCMAPSS
import optuna
import argparse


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
            dataset_train_train = Subset(dataset_train, indices_train)
            dataset_val = Subset(dataset_train, indices_val)

            # regression_and_reconstruct
            (
                loss_regression_total_val,
                loss_reconstruction_total_val,
                loss_kl_total_val,
            ) = self.regression_and_reconstruct(
                project=project,
                dataset_train=dataset_train_train,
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
def objective(trial: optuna.trial.Trial):

    # hyperparameters
    num_heads = trial.suggest_categorical(name="num_heads", choices=[1, 2, 4, 8])
    d_ff = trial.suggest_int(name="d_ff", low=8, high=128, step=1)
    p_drop = trial.suggest_float(name="p_drop", low=0.00, high=0.99, step=0.01)
    n_layers_encoder = trial.suggest_int(name="n_layers_encoder", low=1, high=8, step=1)
    n_layers_decoder = trial.suggest_int(name="n_layers_decoder", low=1, high=8, step=1)
    compress_value_layer = trial.suggest_categorical(
        name="compress_value_layer", choices=[True, False]
    )
    embeding_extended = trial.suggest_categorical(
        name="embeding_extende", choices=[16, 32, 64, 128]
    )
    d_z = trial.suggest_int(name="d_z", low=2, high=3, step=1)
    lr = trial.suggest_float(name="lr", low=0.000001, high=0.1, log=True)
    wd = trial.suggest_float(name="wd", low=0.000001, high=0.1, log=True)
    lamda_vae = trial.suggest_float(name="lamda_vae", low=0.0, high=1000, step=0.01)
    lamda_combine = trial.suggest_float(
        name="lamda_combine", low=0.0, high=1000, step=0.01
    )

    # fix hyperparamters
    project = f"cmapss_{name_subset}"
    window_size = 30
    hop_size = 1
    normalize_x = True
    normalize_y = False
    batch_size = 256
    d_regressor = 1
    epochs = 100
    cv = True
    n_splits = 5
    focus = None
    save_plot = False
    print_out = False

    # init the class
    cross_validation = CrossValidation(name_subset=name_subset)
    loss_regression_val, loss_reconstruction_val, loss_kl_val = (
        cross_validation.cross_validation(
            project=project,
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
            wd=wd,
            d_z=d_z,
            lamda_vae=lamda_vae,
            lamda_combine=lamda_combine,
            epochs=epochs,
            print_out=print_out,
            focus=focus,
            save_plot=save_plot,
            cv=cv,
            n_splits=n_splits,
            trial=trial,
        )
    )

    return loss_regression_val, loss_reconstruction_val, loss_kl_val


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
    def __init__(self, name_subset, directions, population_size, n_trials):
        super().__init__(name_subset)

        # number of trials
        self.n_trials = n_trials

        # path prerained model
        self.path_cv_name_data_directory = os.path.join(
            self.path_models_directory, self.directory_pretrained_models, name_subset
        )
        os.makedirs(self.path_cv_name_data_directory, exist_ok=True)

        # path database .db file
        self.db_hpo = "cv.db"
        self.path_db_hpo = os.path.join(self.path_cv_name_data_directory, self.db_hpo)
        self.path_db_hpo_sqlite = f"sqlite:///{path_db_hpo}"

        # path csv optuna
        self.path_csv_cv = os.path.join(
            self.path_cv_name_data_directory, f"cv_{name_subset}.csv"
        )

        # create or load a exist study
        sampler = optuna.samplers.NSGAIISampler(
            seed=self.seed,
            population_size=population_size,
        )
        self.study_name = f"cv_{name_subset}"
        self.study = optuna.create_study(
            directions=directions,
            study_name=study_name,
            storage=self.path_db_hpo_sqlite,
            load_if_exists=True,
            sampler=sampler,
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
            self.study.optimize(objective, n_trials=self.n_trials)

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

        for i, trial in enumerate(self.study.best_trials):
            print(f"\nPareto Trial #{i+1}")
            print(
                f"Values: Regression Loss = {trial.values[0]:.4f}, "
                f"Reconstruction Loss = {trial.values[1]:.4f}, "
                f"KL Loss = {trial.values[2]:.4f}"
            )
            print("Hyperparameters:")
            for key, value in trial.params.items():
                print(f"  {key}: {value}")

        print("=" * 80)
        print(f"Number of Pareto optimal solutions: {len(self.study.best_trials)}")
        print("=" * 80)


# run this script
if __name__ == "__main__":

    # set the seed
    seed = 1998
    set_random_seed(seed=seed)

    # argparse
    parser = argparse.ArgumentParser(description="Choose data name, to perform HPO")
    parser.add_argument(
        "-n",
        "--name_subset",
        type=int,
        help="choose data name between 1 or 2 or 3 or 4, default is 1",
        choices=[1, 2, 3, 4],
        default=1,
    )
    args = parser.parse_args()

    # choice of the namesubset
    if args.name_subset == 1:
        name_subset = "FD001"
    elif args.name_subset == 2:
        name_subset = "FD002"
    elif args.name_subset == 3:
        name_subset = "FD003"
    elif args.name_subset == 4:
        name_subset = "FD004"

    print("name_subset:", name_subset)

    # path to sqlite database
    path_models_directory = os.path.dirname(os.path.abspath(__file__))
    path_cv_name_data_directory = os.path.join(
        path_models_directory, "pretrained_models", name_subset
    )
    os.makedirs(path_cv_name_data_directory, exist_ok=True)
    db_hpo = "cv.db"
    path_db_hpo = os.path.join(path_cv_name_data_directory, db_hpo)
    db_hpo_sqlite = f"sqlite:///{path_db_hpo}"

    # path csv optuna
    path_csv_cv = os.path.join(path_cv_name_data_directory, f"cv_{name_subset}.csv")

    # sampler, directions and pruner in optuna
    population_size = 50
    n_trials = 100
    directions = ["minimize", "minimize", "minimize"]
    sampler = optuna.samplers.NSGAIISampler(
        seed=seed,
        population_size=population_size,
    )

    # create or load a exist study
    study_name = f"cv_{name_subset}"
    study = optuna.create_study(
        directions=directions,
        study_name=study_name,
        storage=db_hpo_sqlite,
        load_if_exists=True,
        sampler=sampler,
    )

    # export db optuna to csv
    df_trials = study.trials_dataframe()
    df_trials.to_csv(path_csv_cv, index=False)

    # run trials if number of successed trials < n_trials
    complete_trials = study.get_trials(
        deepcopy=False,
        states=[optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED],
    )
    if len(complete_trials) < n_trials:

        # check if the last trial is failed
        if len(complete_trials) > 0 and study.trials[-1].state in [
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.RUNNING,
        ]:
            failed_trial_params = study.trials[-1].params
            study.enqueue_trial(failed_trial_params)

        # run trials
        study.optimize(objective, n_trials=n_trials)

    else:
        # Report best hyperparameters
        print("=" * 80)
        print("Best Hyperparameters:")
        print("=" * 80)

        for i, trial in enumerate(study.best_trials):
            print(f"\nPareto Trial #{i+1}")
            print(
                f"Values: Regression Loss = {trial.values[0]:.4f}, Reconstruction Loss = {trial.values[1]:.4f}, KL Loss = {trial.values[2]:.4f}"
            )
            print("Hyperparameters:")
            for key, value in trial.params.items():
                print(f"  {key}: {value}")

        print("=" * 80)
        print(f"Number of Pareto optimal solutions: {len(study.best_trials)}")
        print("=" * 80)
