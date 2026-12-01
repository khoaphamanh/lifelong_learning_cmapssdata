"""Cross-validation, Optuna hyperparameter search and final evaluation."""

import os
import random
import re
from dataclasses import asdict, fields, replace

import numpy as np
import optuna
import torch
from torch.utils.data import DataLoader

from .train import LifeLongLearningCMAPSS, TrainConfig

# hyperparameters sampled by Optuna; the other TrainConfig fields stay fixed
TUNED_PARAMS = ("p_drop", "lr", "wd")

# names of trial attributes written by older versions of this code
LEGACY_ATTRS = {
    "embeding_extended": "embedding_extended",
    "lamda_vae": "lambda_vae",
    "lamda_combine": "lambda_combine",
}

COMPLETE = optuna.trial.TrialState.COMPLETE
PRUNED = optuna.trial.TrialState.PRUNED


def set_random_seed(seed=42):
    """Seed Python, NumPy and PyTorch and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class CrossValidation(LifeLongLearningCMAPSS):
    """Engine-wise cross-validation on the train file of one subset."""

    def cross_validation(self, config, n_splits, trial, project=None):
        """Train one model per split and average the last-epoch validation losses.

        Args:
            config: ``TrainConfig`` of the trial.
            n_splits: Number of random engine-wise splits.
            trial: Optuna trial, used for checkpoint names and pruning.
            project: wandb project; ``None`` disables logging.

        Returns:
            Dict with the mean validation ``regression``, ``reconstruction`` and
            ``kl`` losses.
        """
        losses = {"regression": [], "reconstruction": [], "kl": []}
        splits = self.indices_cv(self.name_subset, n_splits)

        for index_split, (indices_train, indices_val) in enumerate(splits):
            datasets = self.load_data(config, indices_train, indices_val)
            result_val, _ = self.regression_and_reconstruct(
                config,
                datasets=datasets,
                indices_train=indices_train,
                indices_val=indices_val,
                project=project,
                trial=trial,
                index_split=index_split,
            )
            for name in losses:
                losses[name].append(result_val.losses[name])

        return {name: float(np.mean(values)) for name, values in losses.items()}


class HyperparameterOptimization(CrossValidation):
    """Optuna search over dropout, learning rate and weight decay.

    The study is stored in ``pretrained_models/<subset>/cv.db`` and resumed when
    the script is started again. With ``focus="reg"`` the mean validation MAE
    is minimized with TPE and median pruning. Otherwise NSGA-II minimizes
    several losses: regression, reconstruction and KL for ``focus=None``,
    reconstruction and KL for ``focus="vae"``.

    Args:
        name_subset: Subset name, e.g. ``"FD001"``.
        focus: ``"reg"``, ``"vae"`` or ``None``.
        n_trials: Number of finished (complete or pruned) trials to reach.
        epochs: Training epochs per split and for the final training.
        n_splits: Number of cross-validation splits.
        use_wandb: Log every run to wandb project ``cmapss_<subset>``.
        path_output: Root directory for the study, checkpoints and plots;
            defaults to the ``models`` directory.
    """

    def __init__(
        self,
        name_subset,
        focus="reg",
        n_trials=100,
        epochs=100,
        n_splits=5,
        use_wandb=True,
        path_output=None,
    ):
        super().__init__(name_subset, path_output)
        self.focus = focus
        self.n_trials = n_trials
        self.n_splits = n_splits
        self.project = f"cmapss_{name_subset}" if use_wandb else None
        self.base_config = TrainConfig(epochs=epochs, focus=focus)

        # study database and csv export
        self.path_db_hpo = os.path.join(self.path_pretrained_models, "cv.db")
        self.path_csv_cv = os.path.join(
            self.path_pretrained_models, f"cv_{name_subset}.csv"
        )

        # single objective for regression, multi-objective otherwise
        if focus == "reg":
            sampler = optuna.samplers.TPESampler(seed=self.seed)
            directions = ["minimize"]
        else:
            sampler = optuna.samplers.NSGAIISampler(seed=self.seed)
            directions = ["minimize"] * (3 if focus is None else 2)

        self.study = optuna.create_study(
            directions=directions,
            study_name=f"cv_{name_subset}",
            storage=f"sqlite:///{self.path_db_hpo}",
            load_if_exists=True,
            sampler=sampler,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=20, n_warmup_steps=10),
        )

    def objective(self, trial):
        """Cross-validate one sampled configuration.

        Returns:
            The validation loss(es) to minimize, depending on ``focus``.
        """
        config = replace(
            self.base_config,
            p_drop=trial.suggest_float("p_drop", 0.01, 0.99, step=0.01),
            lr=trial.suggest_float("lr", 1e-5, 0.5, log=True),
            wd=trial.suggest_float("wd", 1e-5, 0.5, log=True),
        )

        # store the fixed settings so the best trial can be rebuilt
        for key, value in asdict(self.base_config).items():
            if key not in TUNED_PARAMS:
                trial.set_user_attr(key, value)
        trial.set_user_attr("n_splits", self.n_splits)

        losses = self.cross_validation(config, self.n_splits, trial, self.project)
        if self.focus == "reg":
            return losses["regression"]
        if self.focus == "vae":
            return losses["reconstruction"], losses["kl"]
        return losses["regression"], losses["reconstruction"], losses["kl"]

    def optimize(self):
        """Run trials until ``n_trials`` trials are complete or pruned.

        A trial that was interrupted (still running or failed) is queued again
        with the same parameters.
        """
        n_finished = len(
            self.study.get_trials(deepcopy=False, states=(COMPLETE, PRUNED))
        )
        n_remaining = self.n_trials - n_finished
        if n_remaining <= 0:
            return

        trials = self.study.get_trials(deepcopy=False)
        if trials and trials[-1].state in (
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.RUNNING,
        ):
            self.study.enqueue_trial(trials[-1].params)

        self.study.optimize(self.objective, n_trials=n_remaining)

    def export_csv(self):
        """Write all trials of the study to ``cv_<subset>.csv``."""
        self.study.trials_dataframe().to_csv(self.path_csv_cv, index=False)

    def best_config(self):
        """Return the ``TrainConfig`` of the best trial (single objective only)."""
        best_trial = self.study.best_trial
        attrs = {
            LEGACY_ATTRS.get(key, key): value
            for key, value in best_trial.user_attrs.items()
        }
        names = {field.name for field in fields(TrainConfig)}
        params = {**attrs, **best_trial.params}
        return TrainConfig(
            **{key: value for key, value in params.items() if key in names}
        )

    def final_evaluate(self):
        """Evaluate the cv models of the best trial on the final-test windows.

        Each model is tested with the scaler of its own split.

        Returns:
            Mean RMSE over the checkpoints of the best trial.

        Raises:
            FileNotFoundError: If no checkpoint of the best trial exists.
        """
        config = self.best_config()

        # checkpoints trial_<n>_index_split_<k>.pth of the best trial, by split
        pattern = re.compile(
            rf"trial_{self.study.best_trial.number}_index_split_(\d+)\.pth"
        )
        matches = [
            pattern.fullmatch(name) for name in os.listdir(self.path_pretrained_models)
        ]
        names = [
            m.group(0)
            for m in sorted(filter(None, matches), key=lambda m: int(m.group(1)))
        ]
        if not names:
            raise FileNotFoundError(
                f"no checkpoint of trial {self.study.best_trial.number} in {self.path_pretrained_models}"
            )

        rmses = []
        for name in names:
            checkpoint = torch.load(
                os.path.join(self.path_pretrained_models, name),
                map_location=self.device,
                weights_only=False,
            )
            info = checkpoint["dictionary_model"]
            _, _, dataset_test_final = self.load_data(
                config, info["indices_train"], info["indices_val"]
            )
            loader = DataLoader(
                dataset_test_final, batch_size=config.batch_size, shuffle=True
            )

            model = self.load_model(config, dataset_test_final.tensors[0].shape[-1])
            model = model.to(self.device)
            model.load_state_dict(checkpoint["state_dict"])
            rmses.append(self.run_epoch(model, loader, config).losses["rmse"])

        return float(np.mean(rmses))

    def final_training_testing(self):
        """Retrain the best configuration on the full train file and test it.

        Returns:
            RMSE on the final-test windows after the last epoch.
        """
        _, result_test_final = self.regression_and_reconstruct(
            self.best_config(), project=self.project, print_out=True
        )
        return result_test_final.losses["rmse"]

    def report_hpo(self):
        """Export the study and print its best trial(s).

        With ``focus="reg"`` the best trial is also tested: its cv models on
        the final-test windows, then a model retrained on the full train file.
        """
        self.export_csv()
        states = [trial.state for trial in self.study.trials]

        print("=" * 80)
        print("Summary of HPO Trials:")
        print("=" * 80)
        print(f"Total Trials     : {len(states)}")
        print(f"Completed Trials : {states.count(COMPLETE)}")
        print(f"Pruned Trials    : {states.count(PRUNED)}")
        print("=" * 80)
        if COMPLETE not in states:
            print("No completed trial yet.")
            return

        print("Best Hyperparameters:")
        print("=" * 80)

        # multi-objective: print the Pareto front, no final test
        if self.focus != "reg":
            names = (
                ("Reconstruction", "KL")
                if self.focus == "vae"
                else ("Regression", "Reconstruction", "KL")
            )
            for i, trial in enumerate(self.study.best_trials, start=1):
                print(f"\nPareto Trial #{i}")
                print(
                    ", ".join(
                        f"{n} Loss = {v:.4f}" for n, v in zip(names, trial.values)
                    )
                )
                print("Hyperparameters:")
                for key, value in trial.params.items():
                    print(f"  {key}: {value}")
            print(
                f"\nNumber of Pareto optimal solutions: {len(self.study.best_trials)}"
            )
            return

        best_trial = self.study.best_trial
        print(f"Number: {best_trial.number}")
        print(f"Regression Loss: {best_trial.value:.4f}")
        print("Hyperparameters:")
        for key, value in best_trial.params.items():
            print(f"  {key}: {value}")
        print("=" * 80)

        print(f"Test final RMSE, mean of the cv models: {self.final_evaluate():.4f}")
        print("Final Training and Testing:")
        print(f"Test final RMSE, retrained model: {self.final_training_testing():.4f}")
        print("=" * 80)
