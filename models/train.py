"""Training and evaluation loop of the transformer VAE on one CMAPSS subset."""

import os
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import optuna
import torch
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader
from torchinfo import summary

from data.preprocessing import Preprocessing

from .plot_plotly import PlotPlotly
from .transformers_model import TransformerVAE

# losses reported after every pass over a data loader
LOSS_NAMES = ("combined", "regression", "rmse", "vae", "reconstruction", "kl")


@dataclass
class TrainConfig:
    """Hyperparameters of one training run.

    The defaults are the fixed settings of the hyperparameter search, in which
    ``p_drop``, ``lr`` and ``wd`` are tuned.

    Attributes:
        window_size: Cycles per window.
        hop_size: Step between two consecutive windows.
        normalize_x: Standardize the features with train statistics.
        batch_size: Batch size.
        num_heads: Number of attention heads.
        d_ff: Hidden size of the feed-forward networks.
        p_drop: Dropout probability.
        n_layers_encoder: Number of encoder layers.
        n_layers_decoder: Number of decoder layers.
        compress_value_layer: Apply tanh to the latent vector.
        embedding_extended: Feature size inside the transformer; ``None`` keeps
            the number of input features.
        d_z: Latent size.
        lr: Learning rate of Adam.
        wd: Weight decay of Adam.
        lambda_vae: Weight of the KL term in the VAE loss.
        lambda_combine: Weight of the regression loss in the combined loss.
        epochs: Number of training epochs.
        focus: Loss to optimize: ``"reg"`` (regression), ``"vae"``
            (reconstruction and KL) or ``None`` (both).
    """

    window_size: int = 30
    hop_size: int = 1
    normalize_x: bool = True
    batch_size: int = 256
    num_heads: int = 2
    d_ff: int = 32
    p_drop: float = 0.1
    n_layers_encoder: int = 2
    n_layers_decoder: int = 2
    compress_value_layer: bool = True
    embedding_extended: Optional[int] = 16
    d_z: int = 2
    lr: float = 0.001
    wd: float = 0.001
    lambda_vae: float = 1.0
    lambda_combine: float = 1.0
    epochs: int = 100
    focus: Optional[str] = "reg"


@dataclass
class EpochResult:
    """Outputs of one pass over a data loader.

    Attributes:
        engines: Engine id of every sample.
        y_true: True RUL of every sample.
        y_pred: Predicted RUL of every sample.
        z: Latent vector of every sample, shape (n_samples, d_z).
        z_compressed: Latent vector after the optional tanh.
        losses: Mean loss of the pass for every name in ``LOSS_NAMES``.
    """

    engines: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    z: np.ndarray
    z_compressed: np.ndarray
    losses: dict


class LifeLongLearningCMAPSS(Preprocessing, PlotPlotly):
    """Train and evaluate a ``TransformerVAE`` on one CMAPSS subset.

    Args:
        name_subset: Subset name, e.g. ``"FD001"``.
        path_output: Root directory for checkpoints
            (``pretrained_models/<subset>``) and html plots (``plots``);
            defaults to the ``models`` directory.
    """

    def __init__(self, name_subset, path_output=None):
        path_output = path_output or os.path.dirname(os.path.abspath(__file__))
        Preprocessing.__init__(self)
        PlotPlotly.__init__(self, os.path.join(path_output, "plots"))
        self.name_subset = name_subset

        # checkpoints of this subset
        self.path_pretrained_models = os.path.join(
            path_output, "pretrained_models", name_subset
        )
        os.makedirs(self.path_pretrained_models, exist_ok=True)

        # device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_info = {
            "device": str(self.device),
            "name_gpu": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "n_gpus": torch.cuda.device_count(),
        }

    def load_data(self, config, indices_train=None, indices_val=None):
        """Build the train, test (or validation) and final-test datasets.

        Every dataset yields ``(X, y)`` with ``X`` of shape (window_size,
        n_features) and ``y = [engine, RUL]``.

        Args:
            config: ``TrainConfig`` with the windowing settings.
            indices_train: Train rows of a cross-validation split.
            indices_val: Validation rows of a cross-validation split.

        Returns:
            Tuple ``(dataset_train, dataset_test, dataset_test_final)``.
        """
        X_train, X_test, y_train, y_test, X_test_final, y_test_final = self.windowing(
            self.name_subset,
            config.window_size,
            config.hop_size,
            config.normalize_x,
            indices_train,
            indices_val,
        )
        return (
            self.load_data_tensor(X_train, y_train),
            self.load_data_tensor(X_test, y_test),
            self.load_data_tensor(X_test_final, y_test_final),
        )

    @staticmethod
    def load_model(config, d_model):
        """Create a ``TransformerVAE`` for inputs with ``d_model`` features."""
        return TransformerVAE(
            seq_length=config.window_size,
            d_model=d_model,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            p_drop=config.p_drop,
            n_layers_encoder=config.n_layers_encoder,
            n_layers_decoder=config.n_layers_decoder,
            d_z=config.d_z,
            compress_value_layer=config.compress_value_layer,
            embedding_extended=config.embedding_extended,
        )

    def path_checkpoint(self, trial_number=None, index_split=None):
        """Return ``trial_<n>_index_split_<k>.pth`` in cv, else ``final_model.pth``."""
        if trial_number is None:
            name = "final_model"
        else:
            name = f"trial_{trial_number}_index_split_{index_split}"
        return os.path.join(self.path_pretrained_models, f"{name}.pth")

    @staticmethod
    def save_model(path_model, model, dictionary_model):
        """Save the state dict together with the run information."""
        torch.save(
            {"dictionary_model": dictionary_model, "state_dict": model.state_dict()},
            path_model,
        )
        print("model state dict saved at", path_model)

    @staticmethod
    def rmse(y_true, y_pred):
        """Root mean squared error."""
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    def run_epoch(self, model, dataloader, config, optimizer=None):
        """Run one pass over ``dataloader``; trains if an optimizer is given.

        Losses per batch: MAE for regression and reconstruction, the KL
        divergence summed over the batch, ``vae = reconstruction + lambda_vae *
        kl`` and ``combined = lambda_combine * regression + vae``. With
        ``focus="reg"`` the VAE part is left out of ``combined`` and reported
        as 0; with ``focus="vae"`` the regression part is. Reported losses are
        the mean over batches, the RMSE is computed over all samples.

        Args:
            model: The model.
            dataloader: Loader yielding ``(X, y)`` with ``y = [engine, RUL]``.
            config: ``TrainConfig`` with the loss weights and focus.
            optimizer: Optimizer for training; ``None`` evaluates.

        Returns:
            ``EpochResult`` of the pass.
        """
        training = optimizer is not None
        model.train(training)
        l1_loss = nn.L1Loss()

        sums = dict.fromkeys(
            ("combined", "regression", "vae", "reconstruction", "kl"), 0.0
        )
        outputs = {
            key: [] for key in ("engines", "y_true", "y_pred", "z", "z_compressed")
        }

        with torch.set_grad_enabled(training):
            for X, y in dataloader:
                engines, y = y[:, 0], y[:, 1]
                X, y = X.to(self.device), y.to(self.device)
                X_rec, y_pred, z, z_compressed, mean, log_var = model(X)

                # losses
                loss_regression = l1_loss(y_pred, y)
                loss_reconstruction = l1_loss(X_rec, X)
                loss_kl = -0.5 * torch.sum(1 + log_var - mean**2 - torch.exp(log_var))
                loss_vae = loss_reconstruction + config.lambda_vae * loss_kl
                if config.focus == "reg":
                    loss_combined = config.lambda_combine * loss_regression
                elif config.focus == "vae":
                    loss_combined = loss_vae
                else:
                    loss_combined = config.lambda_combine * loss_regression + loss_vae

                if training:
                    optimizer.zero_grad()
                    loss_combined.backward()
                    optimizer.step()

                # accumulate losses and per-sample outputs
                sums["combined"] += loss_combined.item()
                sums["regression"] += loss_regression.item()
                sums["vae"] += loss_vae.item()
                sums["reconstruction"] += loss_reconstruction.item()
                sums["kl"] += loss_kl.item()
                for key, value in zip(outputs, (engines, y, y_pred, z, z_compressed)):
                    outputs[key].append(value.detach().cpu().numpy())

        outputs = {
            key: np.concatenate(values).astype(np.float64)
            for key, values in outputs.items()
        }
        losses = {name: total / len(dataloader) for name, total in sums.items()}
        losses["rmse"] = self.rmse(outputs["y_true"], outputs["y_pred"])

        # the left-out part is reported as 0
        if config.focus == "reg":
            losses["vae"] = 0.0
        elif config.focus == "vae":
            losses["regression"] = 0.0

        return EpochResult(
            **outputs, losses={name: losses[name] for name in LOSS_NAMES}
        )

    @staticmethod
    def log_losses(result, kind_data, epoch, print_out):
        """Log the losses of one pass to wandb and optionally print them."""
        losses = result.losses
        if wandb.run is not None:
            wandb.log(
                {f"{kind_data}/loss_{name}": value for name, value in losses.items()},
                step=epoch,
            )
        if print_out:
            print(
                f"Epoch {epoch:<3} | {kind_data:<10} | Loss: {losses['combined']:>8.4f} "
                f"| MAE: {losses['regression']:>8.4f} | RMSE: {losses['rmse']:>8.4f} "
                f"| VAE: {losses['vae']:>8.4f} | Res: {losses['reconstruction']:>8.4f} "
                f"| KL: {losses['kl']:>8.4f}"
            )
            if kind_data == "test_final":
                print()

    def make_figures(self, results, cv):
        """Build the latent-space and RUL figures of one epoch.

        Args:
            results: ``EpochResult`` per data kind (``train``, ``test`` and,
                outside cross-validation, ``test_final``).
            cv: Label the evaluation data as validation.

        Returns:
            Dict mapping the wandb key suffix to the plotly figure.
        """
        train, test = results["train"], results["test"]
        rmse_test_final = results["test_final"].losses["rmse"] if not cv else None

        figures = {}
        for name_z, compressed in (("z", False), ("z_", True)):
            for name_color, color_true in (("pred", False), ("true", True)):
                figures[f"{name_z}_value_color_{name_color}"] = self.plot_z_train_test(
                    train, test, cv, compressed=compressed, color_true=color_true
                )
        figures["rul_predictions"] = self.plot_rul_prediction(
            train, test, cv, rmse_test_final
        )
        return figures

    @staticmethod
    def wandb_figure(fig, cv):
        """Wrap a figure for wandb: a png image in cv (lighter), else interactive."""
        return wandb.Image(PlotPlotly.to_image(fig)) if cv else wandb.Plotly(fig)

    def regression_and_reconstruct(
        self,
        config,
        datasets=None,
        indices_train=None,
        indices_val=None,
        project=None,
        trial=None,
        index_split=None,
        print_out=False,
        save_plot=False,
    ):
        """Train a model and evaluate it after every epoch.

        Without ``trial`` (final training) the full train file is used and the
        model is evaluated on the test data and on the final-test windows. With
        ``trial`` (cross-validation) the datasets of one split are passed in,
        the evaluation data is the validation split, and with ``focus="reg"``
        the trial is pruned on the train MAE.

        Args:
            config: ``TrainConfig`` of the run.
            datasets: ``(train, val, test_final)`` datasets of a cv split;
                ``None`` loads the full train/test split.
            indices_train: Train rows of the split, stored in the checkpoint.
            indices_val: Validation rows of the split, stored in the checkpoint.
            project: wandb project; ``None`` disables logging.
            trial: Optuna trial in cross-validation.
            index_split: Index of the cv split.
            print_out: Print the losses of every epoch.
            save_plot: Write the figures of the last epoch as html.

        Returns:
            Tuple ``(test, test_final)`` of ``EpochResult`` from the last epoch;
            ``test_final`` is ``None`` in cross-validation.

        Raises:
            optuna.TrialPruned: If the pruner stops the trial.
        """
        cv = trial is not None
        if datasets is None:
            datasets = self.load_data(config)
        dataset_train, dataset_test, dataset_test_final = datasets

        # model
        d_model = dataset_train.tensors[0].shape[-1]
        model = self.load_model(config, d_model)
        if not cv:
            summary(model)

        # data loaders, evaluated in the order train, test, test_final
        loaders = {
            "train": DataLoader(
                dataset_train, batch_size=config.batch_size, shuffle=True
            ),
            "test": DataLoader(
                dataset_test, batch_size=config.batch_size, shuffle=True
            ),
        }
        if not cv:
            loaders["test_final"] = DataLoader(
                dataset_test_final, batch_size=config.batch_size, shuffle=True
            )

        # run information, logged and stored in the checkpoint
        info = {
            "name_subset": self.name_subset,
            **asdict(config),
            "d_model": d_model,
            "trial_number": trial.number if cv else None,
            "index_split": index_split,
            "n_params": sum(p.numel() for p in model.parameters()),
            "n_instances_train": len(dataset_train),
            "n_instances_test": len(dataset_test),
            "n_instances_test_final": len(dataset_test_final),
            **self.device_info,
        }
        print(", ".join(f"{key}: {value}" for key, value in info.items()))

        if project is not None:
            wandb.init(
                project=project,
                name=(
                    f"trial_{trial.number}_split_{index_split}" if cv else "trial_final"
                ),
                config=info,
                settings=wandb.Settings(code_dir=self.path_mother_directory),
            )
            wandb.run.log_code(self.path_mother_directory)

        model = model.to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=config.lr, weight_decay=config.wd
        )
        history = {
            kind: {name: [] for name in LOSS_NAMES}
            for kind in ("train", "test", "test_final")
        }

        for epoch in range(config.epochs):
            results = {}
            for kind_data, loader in loaders.items():
                training = kind_data == "train"
                results[kind_data] = self.run_epoch(
                    model, loader, config, optimizer if training else None
                )
                kind_log = "val" if cv and kind_data == "test" else kind_data
                self.log_losses(results[kind_data], kind_log, epoch, print_out)

                # prune on the train MAE (single objective only)
                if training and cv and config.focus == "reg":
                    loss_train = results["train"].losses["regression"]
                    trial.report(loss_train, step=config.epochs * index_split + epoch)
                    if trial.should_prune() or np.isnan(loss_train):
                        print(
                            f"trial {trial.number} pruned at split {index_split} "
                            f"epoch {epoch} with loss {loss_train:.4f}"
                        )
                        wandb.finish()
                        raise optuna.TrialPruned()

            for kind_data, result in results.items():
                for name in LOSS_NAMES:
                    history[kind_data][name].append(result.losses[name])

            if wandb.run is not None:
                figures = self.make_figures(results, cv)
                wandb.log(
                    {
                        f"fig/{key}": self.wandb_figure(fig, cv)
                        for key, fig in figures.items()
                    },
                    step=epoch,
                )

        # loss curves and html export of the last epoch
        fig_loss = self.plot_loss_train_test(history, cv)
        if wandb.run is not None:
            wandb.log({"fig/loss": self.wandb_figure(fig_loss, cv)})
        if save_plot:
            for key, fig in {
                **self.make_figures(results, cv),
                "loss": fig_loss,
            }.items():
                self.save_plot(fig, f"plot_{key}")

        # checkpoint
        info.update(indices_train=indices_train, indices_val=indices_val)
        self.save_model(
            self.path_checkpoint(info["trial_number"], index_split), model, info
        )
        wandb.finish()

        return results["test"], results.get("test_final")
