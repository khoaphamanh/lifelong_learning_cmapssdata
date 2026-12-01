"""Loading, cleaning, windowing and splitting of the CMAPSS dataset."""

import os
import re

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset

from .download_data import download_cmapss

# operational settings (2-4) and sensors that are constant or only noise
DROPPED_COLUMNS = ["2", "3", "4", "5", "9", "10", "14", "20", "22", "23"]

# RUL cap: earlier cycles count as a healthy engine
MAX_RUL = 125


class Preprocessing:
    """Load the raw CMAPSS files and turn them into windowed datasets.

    Every subset (FD001-FD004) has a train file with run-to-failure series, a
    test file with truncated series and an RUL file with the true RUL at the end
    of each test series. Column 0 is the engine id, column 1 the cycle, the
    other columns are operational settings and sensors.
    """

    def __init__(self):
        self.seed = 1998
        self.name_data = "CMAPSSData"

        # paths
        self.path_data_directory = os.path.dirname(os.path.abspath(__file__))
        self.path_mother_directory = os.path.dirname(self.path_data_directory)
        self.path_cmapss_directory = os.path.join(
            self.path_data_directory, self.name_data
        )

        # download the data on first use
        if not os.path.exists(self.path_cmapss_directory):
            download_cmapss(self.path_cmapss_directory)

        # raw text files and their csv copies
        self.path_text_files = sorted(
            os.path.join(self.path_cmapss_directory, name)
            for name in os.listdir(self.path_cmapss_directory)
            if name.endswith(".txt") and not name.startswith("readme")
        )
        self.path_csv_files = [
            os.path.splitext(path)[0] + ".csv" for path in self.path_text_files
        ]

        # subset names such as FD001
        self.name_subsets = sorted(
            {
                re.search(r"_(FD\d+)\.", os.path.basename(path)).group(1)
                for path in self.path_text_files
            }
        )
        self.type_data = ["train", "test"]

        # convert the text files to csv once
        if not all(os.path.exists(path) for path in self.path_csv_files):
            self.text_to_csv()

    def text_to_csv(self):
        """Convert every whitespace-separated text file into a csv file."""
        for path_text, path_csv in zip(self.path_text_files, self.path_csv_files):
            pd.read_csv(path_text, sep=r"\s+", header=None).to_csv(
                path_csv, index=False
            )

    def path_csv(self, type_file, name_subset):
        """Return the csv path of a file.

        Args:
            type_file: ``"train"``, ``"test"`` or ``"RUL"``.
            name_subset: Subset name, e.g. ``"FD001"``.
        """
        return os.path.join(
            self.path_cmapss_directory, f"{type_file}_{name_subset}.csv"
        )

    def load_raw_df_data(self, name_subset):
        """Load the train, test and RUL data of one subset.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.

        Returns:
            Tuple ``(df_train, df_test, df_rul)``. Train and test keep the engine
            and cycle columns and drop ``DROPPED_COLUMNS``.
        """
        df_train = pd.read_csv(self.path_csv("train", name_subset)).astype(float)
        df_test = pd.read_csv(self.path_csv("test", name_subset)).astype(float)
        df_rul = pd.read_csv(self.path_csv("RUL", name_subset)).astype(float)

        return (
            df_train.drop(columns=DROPPED_COLUMNS),
            df_test.drop(columns=DROPPED_COLUMNS),
            df_rul,
        )

    @staticmethod
    def window_engine(features, window_size, hop_size):
        """Slide a window over the series of one engine.

        Series shorter than ``window_size`` are zero-padded at the start.

        Args:
            features: Array of shape (n_cycles, n_features).
            window_size: Cycles per window.
            hop_size: Step between the starts of two consecutive windows.

        Returns:
            Tuple ``(windows, ruls)`` of shapes (n_windows, window_size,
            n_features) and (n_windows,); ``ruls`` counts the cycles left after
            the end of each window.
        """
        n_missing = window_size - len(features)
        if n_missing > 0:
            features = np.vstack([np.zeros((n_missing, features.shape[1])), features])

        # (n_windows, n_features, window_size) -> (n_windows, window_size, n_features)
        windows = sliding_window_view(features, window_size, axis=0)[::hop_size]
        windows = windows.transpose(0, 2, 1)

        ends = np.arange(len(windows)) * hop_size + window_size
        return windows, len(features) - ends

    def window_data(self, data, window_size, hop_size, rul_end=None):
        """Window every engine of a data array.

        Args:
            data: Array with engine id, cycle and feature columns.
            window_size: Cycles per window.
            hop_size: Step between two consecutive windows.
            rul_end: True RUL at the end of each truncated test series, indexed
                by engine id - 1; ``None`` for run-to-failure data.

        Returns:
            Tuple ``(X, y, X_last, y_last)`` with all windows and with the last
            window of each engine. ``y`` has the columns [engine, RUL], the RUL
            is capped at ``MAX_RUL``.
        """
        X, y, X_last, y_last = [], [], [], []

        for engine in pd.unique(data[:, 0]):
            features = data[data[:, 0] == engine, 2:]
            windows, ruls = self.window_engine(features, window_size, hop_size)

            # shift by the RUL left at the end of a truncated test series
            if rul_end is not None:
                ruls = ruls + rul_end[int(engine) - 1]
            ruls = np.minimum(ruls, MAX_RUL)

            X.append(windows)
            y.append(np.column_stack([np.full(len(ruls), engine), ruls]))
            X_last.append(windows[-1])
            y_last.append([engine, ruls[-1]])

        return np.vstack(X), np.vstack(y), np.array(X_last), np.array(y_last)

    def windowing(
        self,
        name_subset,
        window_size=30,
        hop_size=1,
        normalize_x=False,
        indices_train=None,
        indices_val=None,
    ):
        """Create the windowed train, test and final-test arrays of a subset.

        Without indices the original train/test split is used. With
        ``indices_train`` and ``indices_val`` (rows of the train file) the
        validation rows take the place of the test data. The final-test data is
        always the last window of each engine in the test file. The feature
        scaler is fitted on the train rows only.

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            window_size: Cycles per window.
            hop_size: Step between two consecutive windows.
            normalize_x: Standardize the features.
            indices_train: Train rows of a cross-validation split.
            indices_val: Validation rows of a cross-validation split.

        Returns:
            Tuple ``(X_train, X_test, y_train, y_test, X_test_final,
            y_test_final)``; every ``y`` has the columns [engine, RUL].
        """
        df_train, df_test, df_rul = self.load_raw_df_data(name_subset)
        rul_end = df_rul.iloc[:, 0].to_numpy()

        # evaluation rows: validation rows in cross-validation, else the test file
        cv = indices_train is not None and indices_val is not None
        train = df_train.iloc[indices_train] if cv else df_train
        train = train.to_numpy(copy=True)
        test = df_test.to_numpy(copy=True)
        evaluation = df_train.iloc[indices_val].to_numpy(copy=True) if cv else test

        # standardize with statistics of the train rows only
        if normalize_x:
            scaler = StandardScaler().fit(train[:, 2:])
            train[:, 2:] = scaler.transform(train[:, 2:])
            test[:, 2:] = scaler.transform(test[:, 2:])
            if cv:
                evaluation[:, 2:] = scaler.transform(evaluation[:, 2:])

        X_train, y_train, _, _ = self.window_data(train, window_size, hop_size)
        if cv:
            X_test, y_test, _, _ = self.window_data(evaluation, window_size, hop_size)
            _, _, X_test_final, y_test_final = self.window_data(
                test, window_size, hop_size, rul_end
            )
        else:
            X_test, y_test, X_test_final, y_test_final = self.window_data(
                test, window_size, hop_size, rul_end
            )

        return X_train, X_test, y_train, y_test, X_test_final, y_test_final

    @staticmethod
    def load_data_tensor(X, y):
        """Wrap windows ``X`` and targets ``y`` into a float32 ``TensorDataset``."""
        return TensorDataset(
            torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        )

    def indices_cv(self, name_subset, n_splits):
        """Draw random engine-wise train/validation splits of the train file.

        Each split draws ``n_engines // n_splits`` validation engines with the
        global NumPy RNG, independently of the other splits, so an engine can be
        in the validation set of several splits (repeated random sub-sampling,
        not K-fold).

        Args:
            name_subset: Subset name, e.g. ``"FD001"``.
            n_splits: Number of splits.

        Returns:
            List of ``(indices_train, indices_val)`` row-index arrays.
        """
        df_train, _, _ = self.load_raw_df_data(name_subset)
        engine_column = df_train.iloc[:, 0].to_numpy()
        engines = pd.unique(engine_column)
        size_val = len(engines) // n_splits

        splits = []
        for _ in range(n_splits):
            engines_val = np.random.choice(engines, size=size_val, replace=False)
            is_val = np.isin(engine_column, engines_val)
            splits.append((np.where(~is_val)[0], np.where(is_val)[0]))

        return splits
