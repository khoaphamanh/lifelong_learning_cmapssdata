import pandas as pd
import os
import re
from tabulate import tabulate
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from torch.utils.data import TensorDataset
import torch


# Preprocessing class
class Preprocessing:
    def __init__(self):

        # seed and name data
        self.seed = 1998
        self.name_data = "CMAPSSData"

        # path
        self.path_data_directory = os.path.dirname(os.path.abspath(__file__))
        self.path_mother_directory = os.path.dirname(self.path_data_directory)
        self.path_cmapss_directory = os.path.join(
            self.path_data_directory, self.name_data
        )

        # check if data is downloaded
        if not os.path.exists(self.path_cmapss_directory):
            import download_data

        # path files
        self.path_text_files = sorted(
            [
                os.path.join(self.path_cmapss_directory, i)
                for i in os.listdir(self.path_cmapss_directory)
                if i.endswith(".txt") and not i.startswith("readme")
            ]
        )
        self.path_csv_files = [
            os.path.join(
                self.path_cmapss_directory, f"{i.split('/')[-1].split('.')[0]}.csv"
            )
            for i in self.path_text_files
        ]

        # data information
        self.name_subsets = sorted(
            list(
                {
                    re.search(r"_(.+)\.", i).group(1)
                    for i in os.listdir(self.path_cmapss_directory)
                    if "FD" in i
                }
            )
        )
        self.type_data = ["train", "test"]
        self.operational_setting_columns = ["2", "3", "4"]

        # ends
        self.end_png = "png"
        self.end_pth = "pth"

        # save file to csv
        if any([not os.path.exists(i) for i in self.path_csv_files]):
            self.text_to_csv()

    def text_to_csv(
        self,
    ):
        """
        convert from text file to csv
        """
        for path_text_file in self.path_text_files:

            # name text file
            name_text_file = path_text_file.split("/")[-1].split(".")[0]
            # print("name_text_file:", name_text_file)

            # convert to df
            df = pd.read_csv(path_text_file, sep=r"\s+", header=None)

            # save as csv
            path_csv_file = os.path.join(
                self.path_cmapss_directory, f"{name_text_file}.csv"
            )

            df.to_csv(path_csv_file, index=False)

    def column_constant(self):
        """
        find the column with constant values
        """
        # column constant dict
        column_constant_dict = {
            "FD001": self.operational_setting_columns
            + ["5", "9", "10", "14", "20", "22", "23"],
            "FD002": self.operational_setting_columns
            + ["5", "9", "10", "14", "20", "22", "23"],  # ["17", "23"],
            "FD003": self.operational_setting_columns
            + ["5", "9", "10", "14", "20", "22", "23"],
            "FD004": self.operational_setting_columns
            + ["5", "9", "10", "14", "20", "22", "23"],  # ["17", "23"],
        }

        return column_constant_dict

    def min_max_scaler_y(self, ruls: np.ndarray):
        """
        normalize the ruls with min max scaler.
        """
        # min max scaler
        scaler = MinMaxScaler()

        # range ruls
        range_ruls = np.array([np.max(ruls), 0]).reshape(-1, 1)
        scaler.fit(range_ruls)

        # normalize the ruls
        ruls = scaler.transform(ruls.reshape(-1, 1)).ravel()

        return ruls, scaler

    def load_raw_df_data(self, normalize_x=False):
        """
        load raw data and save in a dict (and normalize)
        """
        # data dict
        train_data = {}
        test_data = {}
        test_rul = {}

        # path of train, test and rul
        path_train_subset_csv = [i for i in self.path_csv_files if "train" in i]
        path_test_subset_csv = [i for i in self.path_csv_files if "test" in i]
        path_test_rul_csv = [i for i in self.path_csv_files if "RUL" in i]

        # loop through all path
        for train_csv, test_csv, rul_csv, name_subset in zip(
            path_train_subset_csv,
            path_test_subset_csv,
            path_test_rul_csv,
            self.name_subsets,
        ):
            # read csv
            df_raw_train = pd.read_csv(train_csv).astype(float)
            df_raw_test = pd.read_csv(test_csv).astype(float)
            df_rul = pd.read_csv(rul_csv).astype(float)

            # eliminate the constant columns
            columns_elim = self.column_constant()[name_subset]
            df_raw_train = df_raw_train.drop(columns=columns_elim)
            df_raw_test = df_raw_test.drop(columns=columns_elim)

            # normalize X
            if normalize_x:
                scaler = StandardScaler()
                df_raw_train.iloc[:, 2:] = scaler.fit_transform(
                    df_raw_train.iloc[:, 2:]
                )
                df_raw_test.iloc[:, 2:] = scaler.transform(df_raw_test.iloc[:, 2:])

            # save to dict
            train_data[name_subset] = df_raw_train
            test_data[name_subset] = df_raw_test
            test_rul[name_subset] = df_rul

        return train_data, test_data, test_rul

    def windowing(
        self, window_size=30, hop_size=1, normalize_x=False, normalize_y=False
    ):
        """
        windowing each engine
        """
        # windows dict
        X_train = {}
        y_train = {}
        X_test = {}
        y_test = {}
        X_test_final = {}
        y_test_final = {}

        n_windows_pro_train_engines = {}
        scaler_train = {}
        scaler_test = {}

        # load raw data df
        train_data, test_data, test_rul = self.load_raw_df_data(normalize_x=normalize_x)

        # windowing for each engine in train data
        data_list = [train_data, test_data]

        # loop for each data
        for idx_d, data_dict in enumerate(data_list):
            # loop for each subset
            for name_subset, df_data in data_dict.items():
                engines = df_data.iloc[:, 0].unique()

                # add keys as name subset to windows dict
                if idx_d == 0:
                    engines = df_data.iloc[:, 0].unique()
                    X_train[name_subset] = []
                    y_train[name_subset] = []
                    scaler_train[name_subset] = []
                    n_windows_pro_train_engines[name_subset] = []

                else:
                    X_test[name_subset] = []
                    y_test[name_subset] = []

                    X_test_final[name_subset] = []
                    y_test_final[name_subset] = []

                    scaler_test[name_subset] = []

                # loop for each engine (fix cho nay voi index 0 la )
                for eng in engines:
                    indices_engine = np.where(df_data.iloc[:, 0] == eng)[0]
                    df_engine = df_data.iloc[
                        indices_engine, [0] + list(range(2, df_data.shape[1]))
                    ]

                    # number of windows
                    n_rows = len(df_engine)

                    # padding if n_rows smaller than window size
                    if n_rows < window_size:
                        n_cols = df_engine.shape[1]
                        df_pad = pd.DataFrame(
                            [[0] * (n_cols)] * (window_size - n_rows),
                            columns=df_engine.columns,
                        )
                        df_engine = pd.concat([df_pad, df_engine], ignore_index=True)

                    # windowing and find the correspond rul
                    n_rows = len(df_engine)
                    n_windows = (n_rows - window_size) // hop_size + 1
                    windows = np.array(
                        [
                            df_engine.iloc[i * hop_size : i * hop_size + window_size, :]
                            for i in range(n_windows)
                        ]
                    )

                    ruls = np.array(
                        [
                            n_rows - (i * hop_size + window_size)
                            for i in range(n_windows)
                        ]
                    )

                    # ruls for test data
                    ruls = (
                        ruls + test_rul[name_subset].iloc[int(eng) - 1, 0]
                        if idx_d == 1
                        else ruls
                    )
                    ruls = np.minimum(ruls, 125)
                    scaler = None

                    # normalize y
                    if normalize_y:
                        ruls, scaler = self.min_max_scaler_y(ruls=ruls)

                    # append to dict for train data
                    if idx_d == 0:
                        X_train[name_subset].append(windows)
                        y_train[name_subset].append(ruls)
                        n_windows_pro_train_engines[name_subset].append(n_windows)
                        scaler_train[name_subset].append(scaler)

                    # append to dict for test data
                    else:
                        X_test[name_subset].append(windows)
                        y_test[name_subset].append(ruls)

                        X_test_final[name_subset].append(windows[-1])
                        y_test_final[name_subset].append(ruls[-1])

                        scaler_test[name_subset].append(scaler)

                # concatnate for all engines in a same subset in train data
                if idx_d == 0:
                    X_train[name_subset] = np.vstack(X_train[name_subset])
                    y_train[name_subset] = np.concatenate(y_train[name_subset])

                # concatnate for all engines in a same subset in train data
                else:
                    X_test[name_subset] = np.vstack(X_test[name_subset])
                    y_test[name_subset] = np.concatenate(y_test[name_subset])

                    X_test_final[name_subset] = np.array(X_test_final[name_subset])
                    y_test_final[name_subset] = np.array(y_test_final[name_subset])

        return (
            X_train,
            X_test,
            y_train,
            y_test,
            X_test_final,
            y_test_final,
            n_windows_pro_train_engines,
            scaler_train,
            scaler_test,
        )

    def load_data_tensor(
        self,
        name_subset,
        window_size=30,
        hop_size=1,
        normalize_x=False,
        normalize_y=False,
    ):
        """
        load raw data from function windowing and load_raw_df_data
        """
        # load X_train, X_test, y_train, y_test
        (
            X_train,
            X_test,
            y_train,
            y_test,
            X_test_final,
            y_test_final,
            n_windows_pro_train_engines,
            scaler_train,
            scaler_test,
        ) = self.windowing(
            window_size=window_size,
            hop_size=hop_size,
            normalize_x=normalize_x,
            normalize_y=normalize_y,
        )

        # indexing for subset
        X_train = torch.tensor(X_train[name_subset], dtype=torch.float32)
        y_train = torch.tensor(y_train[name_subset], dtype=torch.float32)

        X_test = torch.tensor(X_test[name_subset], dtype=torch.float32)
        y_test = torch.tensor(y_test[name_subset], dtype=torch.float32)

        X_test_final = torch.tensor(X_test_final[name_subset], dtype=torch.float32)
        y_test_final = torch.tensor(y_test_final[name_subset], dtype=torch.float32)

        # load to TensorDataset
        dataset_train = TensorDataset(X_train, y_train)
        dataset_test = TensorDataset(X_test, y_test)
        dataset_test_final = TensorDataset(X_test_final, y_test_final)

        return (
            dataset_train,
            dataset_test,
            dataset_test_final,
            n_windows_pro_train_engines,
            scaler_train,
            scaler_test,
        )

    def get_n_check_points_pro_engine(self, n_checkpoint, ratios_dict):
        """
        find the number of checkpoints based on number of windows in each engine
        """
        # number of checkpoints pro engine dict
        n_checkpoints_pro_engines_dict = {}

        # number of checkpoints per engine
        for name_subset, ratios in ratios_dict.items():

            # total ratios
            total_ratio = sum(ratios)

            # number of checkpoints per engine each subset
            n_checkpoints_pro_engines = np.floor(
                [(r / total_ratio * n_checkpoint) for r in ratios]
            )

            # save to dict
            n_checkpoints_pro_engines_dict[name_subset] = n_checkpoints_pro_engines

        return n_checkpoints_pro_engines_dict

    def create_name(self, mother_directory, childrend_directory, end, **kwargs):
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

        # path of the name file
        os.makedirs(os.path.join(mother_directory, childrend_directory), exist_ok=True)
        path_name_file = os.path.join(mother_directory, childrend_directory, name_file)

        return path_name_file


if __name__ == "__main__":

    from timeit import default_timer

    start = default_timer()
    preprocessing = Preprocessing()

    # text_to_csv = preprocessing.text_to_csv()
    # table_analysis = preprocessing.table_analysis()
    # plot_ts = preprocessing.plot_ts(
    #     name_subset="FD001", type_data="train", engine=1, feature=None, normalize=True
    # )

    # path_csv_file = preprocessing.path_csv_files
    # print("path_csv_file len:", len(path_csv_file))
    # print("print:", print)
    # print("path_csv_file:", path_csv_file)

    # column_constant = preprocessing.column_constant()
    # print("column_constant:", column_constant)

    # print("scaler:", scaler)

    load_raw_data = preprocessing.load_raw_df_data(normalize_x=True)
    # for i, j in load_raw_data[1].items():
    # print(i, j.shape)
    # print(j.head())

    (
        X_train,
        X_test,
        y_train,
        y_test,
        X_test_final,
        y_test_final,
        n_windows_pro_train_engines,
        scaler_train,
        scaler_test,
    ) = preprocessing.windowing(normalize_x=True, normalize_y=False)

    for i, j in X_train.items():
        print(i, j.shape)

    for i, j in y_train.items():
        print(i, j.shape)
    print()

    for i, j in X_test.items():
        print(i, j.shape)

    for i, j in y_test.items():
        print(i, j.shape)
    print()

    for i, j in X_test_final.items():
        print(i, j.shape)

    for i, j in y_test_final.items():
        print(i, j.shape)

    print()

    # unique_rul, count_rul = np.unique(j, return_counts=True)
    # print("unique_rul:", unique_rul)
    # print("max unique_rul:", np.max(unique_rul))
    # print("min unique_rul:", np.min(unique_rul))
    # print("count_rul", count_rul)

    # for i, j in n_windows_pro_train_engines.items():
    #     print(i, sum(j))
    # # for i in X_test["FD002"]:
    #     if np.any(i == 0):
    #         print(i)

    # a = X_test["FD002"][-1]
    # print("a:", a)
    # b = y_test["FD002"][-1]
    # print("b:", b)

    # b = y_test["FD004"]
    # print("b:", b)
    # n_checkpoints_pro_engines_dict = preprocessing.get_n_check_points_pro_engine(
    #     n_checkpoint=1000, ratios_dict=n_windows_pro_train_engines
    # )
    # for k, v in n_checkpoints_pro_engines_dict.items():
    #     print(k)
    #     print(v)
    #     print(sum(v))

    # train_dataset, test_dataset, _, _, _ = preprocessing.load_data_tensor(
    #     name_subset="FD001"
    # )

    end = default_timer()
    print(end - start)
