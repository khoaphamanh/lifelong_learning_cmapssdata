"""Run the hyperparameter search and final evaluation on one CMAPSS subset.

Examples:
    python main.py -n 1 -f reg      # full run on FD001
    python main.py --smoke_test     # tiny CPU run to check the pipeline
"""

import argparse
import os
import tempfile

from models.cv import HyperparameterOptimization, set_random_seed


def parse_args(argv=None):
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(
        description="Hyperparameter search of the transformer VAE on CMAPSS."
    )
    parser.add_argument(
        "-n",
        "--name_subset",
        type=int,
        choices=[1, 2, 3, 4],
        default=1,
        help="subset FD00<n> (default: 1)",
    )
    parser.add_argument(
        "-f",
        "--focus",
        choices=["none", "reg", "vae"],
        default="reg",
        help="loss to optimize: reg = RUL regression, vae = reconstruction + KL, "
        "none = all of them (default: reg)",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=100,
        help="number of Optuna trials (default: 100)",
    )
    parser.add_argument(
        "--no_wandb", action="store_true", help="disable Weights & Biases logging"
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="2 trials, 2 splits, 1 epoch in a temporary directory, "
        "wandb offline; checks that the pipeline runs",
    )
    return parser.parse_args(argv)


def run(
    name_subset,
    focus,
    n_trials=100,
    epochs=100,
    n_splits=5,
    use_wandb=True,
    path_output=None,
):
    """Optimize the hyperparameters, then report and test the best trial."""
    hpo = HyperparameterOptimization(
        name_subset, focus, n_trials, epochs, n_splits, use_wandb, path_output
    )
    set_random_seed(seed=hpo.seed)
    hpo.optimize()
    hpo.report_hpo()


def main(argv=None):
    """Entry point."""
    args = parse_args(argv)
    name_subset = f"FD00{args.name_subset}"
    focus = None if args.focus == "none" else args.focus
    print("name_subset:", name_subset)
    print("focus:", focus)

    if not args.smoke_test:
        run(name_subset, focus, args.n_trials, use_wandb=not args.no_wandb)
        return

    # everything (study, checkpoints, wandb files) goes to a temporary directory
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path_output:
        os.environ.setdefault("WANDB_MODE", "offline")
        os.environ["WANDB_DIR"] = path_output
        run(
            name_subset,
            focus,
            n_trials=2,
            epochs=1,
            n_splits=2,
            use_wandb=not args.no_wandb,
            path_output=path_output,
        )
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
