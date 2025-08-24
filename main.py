from models.cv import HyperparameterOptimization, set_random_seed
import argparse


def main():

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


if __name__ == "__main__":
    main()
