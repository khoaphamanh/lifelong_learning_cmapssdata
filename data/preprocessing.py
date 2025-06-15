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

    def load_raw_df_data(self, name_subset):
        """
        load raw data as data frame
        """

        # path of train, test and rul
        path_train_subset_csv = [
            i for i in self.path_csv_files if "train" in i and name_subset in i
        ][0]
        path_test_subset_csv = [
            i for i in self.path_csv_files if "test" in i and name_subset in i
        ][0]
        path_test_rul_csv = [
            i for i in self.path_csv_files if "RUL" in i and name_subset in i
        ][0]

        # read csv
        df_raw_train = pd.read_csv(path_train_subset_csv).astype(float)
        df_raw_test = pd.read_csv(path_test_subset_csv).astype(float)
        df_rul = pd.read_csv(path_test_rul_csv).astype(float)

        # eliminate the constant columns
        columns_elim = self.column_constant()[name_subset]
        df_raw_train = df_raw_train.drop(columns=columns_elim)
        df_raw_test = df_raw_test.drop(columns=columns_elim)

        return df_raw_train, df_raw_test, df_rul

    def windowing(
        self,
        name_subset,
        window_size=30,
        hop_size=1,
        normalize_x=False,
        indieces_train=None,
        indieces_val=None,
    ):
        """
        windowing each engine, scaler fit on train data and applied to test data.
        If indices train and val, val data is considered as "test data" and test final data is the last window of each engine in test data that applied scaled from train data.
        """
        # windows dict
        X_train = []
        y_train = []
        X_test = []
        y_test = []
        X_test_final = []
        y_test_final = []

        # load raw data df
        df_train_raw, df_test_raw, df_test_rul = self.load_raw_df_data(
            name_subset=name_subset
        )

        # indexing train and test data
        if indieces_train is not None and indieces_val is not None:

            # indexing for train and val data from train data
            print("indexing train val data")
            df_train_raw_original = df_train_raw
            df_test_raw_original = df_test_raw
            df_train_raw = df_train_raw_original.iloc[indieces_train, :]
            df_test_raw = df_train_raw_original.iloc[indieces_val, :]

        # windowing for each engine in train data
        list_df_data = (
            [df_train_raw, df_test_raw]
            if indieces_train is None and indieces_val is None
            else [df_train_raw, df_test_raw, df_test_raw_original]
        )

        # normalize x
        if normalize_x:
            # print("normalize train DATA")
            scaler = StandardScaler()
            df_train_raw.iloc[:, 2:] = scaler.fit_transform(df_train_raw.iloc[:, 2:])
            df_test_raw.iloc[:, 2:] = scaler.transform(df_test_raw.iloc[:, 2:])

            if indieces_val is not None and indieces_train is not None:
                # print("normalize test data")
                df_test_raw_original.iloc[:, 2:] = scaler.transform(
                    df_test_raw_original.iloc[:, 2:]
                )

        # loop through each data
        for idx_data, df_data in enumerate(list_df_data):

            # engines
            engines = df_data.iloc[:, 0].unique()

            # loop through each engines
            for eng in engines:

                # find the indices of the engines
                indices_engine = np.where(df_data.iloc[:, 0] == eng)[0]
                df_engine = df_data.iloc[
                    indices_engine, list(range(2, df_data.shape[1]))
                ]

                # number of windows
                n_rows = len(df_engine)

                # padding if n_rows smaller than window size
                if n_rows < window_size:
                    # print("padding", eng)
                    # print("idx_data", idx_data)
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

                # ruls and engs
                ruls = np.array(
                    [n_rows - (i * hop_size + window_size) for i in range(n_windows)]
                )
                # ruls for test data
                ruls = (
                    ruls + df_test_rul.iloc[int(eng) - 1, 0] if idx_data == 1 else ruls
                )
                ruls = np.minimum(ruls, 125)
                # print("ruls shape:", ruls.shape)s

                engs = [eng for _ in range(len(ruls))]
                y = np.column_stack((engs, ruls))

                # append to dict for train data
                if idx_data == 0:
                    # print("append train data")
                    X_train.append(windows)
                    y_train.append(y)

                # append to dict for test data
                elif idx_data == 1:
                    # if len(list_df_data) == 2:
                    #     print("append test data")
                    # elif len(list_df_data) == 3:
                    #     print("append val data")

                    X_test.append(windows)
                    y_test.append(y)

                    if indieces_val is None and indieces_train is None:

                        # print("append test final data scaler train, apply  test")
                        X_test_final.append(windows[-1])
                        y_test_final.append([eng, ruls[-1]])

                elif idx_data == 2:
                    # print("append test final data scaler train, apply on val and test")
                    X_test_final.append(windows[-1])
                    y_test_final.append([eng, ruls[-1]])

            # concatnate for all engines in a same subset in train data
            if idx_data == 0:

                X_train = np.vstack(X_train)
                y_train = np.vstack(y_train)

            # concatnate for all engines in a same subset in train data
            elif idx_data == 1:
                X_test = np.vstack(X_test)
                y_test = np.vstack(y_test)

                if indieces_val is None and indieces_train is None:
                    print(
                        "append test final data scaler train, apply on test 12331231313213123123"
                    )
                    X_test_final = np.array(X_test_final)
                    y_test_final = np.array(y_test_final)

            elif idx_data == 2:
                print(
                    "append test final data scaler train, apply on val and test 123213123131322131232131321"
                )
                X_test_final = np.array(X_test_final)
                y_test_final = np.array(y_test_final)

        return (
            X_train,
            X_test,
            y_train,
            y_test,
            X_test_final,
            y_test_final,
        )

    # def load_data_tensor(
    #     self,
    #     X_train,
    #     y_train,
    # ):
    #     """
    #     load raw data from function windowing and load_raw_df_data
    #     """
    #     # load X_train, X_test, y_train, y_test
    #     (
    #         X_train,
    #         X_test,
    #         y_train,
    #         y_test,
    #         X_test_final,
    #         y_test_final,
    #     ) = self.windowing(
    #         name_subset=name_subset,
    #         window_size=window_size,
    #         hop_size=hop_size,
    #         normalize_x=normalize_x,
    #     )

    #     # indexing for subset
    #     X_train = torch.tensor(X_train, dtype=torch.float32)
    #     y_train = torch.tensor(y_train, dtype=torch.float32)

    #     X_test = torch.tensor(X_test, dtype=torch.float32)
    #     y_test = torch.tensor(y_test, dtype=torch.float32)

    #     X_test_final = torch.tensor(X_test_final, dtype=torch.float32)
    #     y_test_final = torch.tensor(y_test_final, dtype=torch.float32)

    #     # load to TensorDataset
    #     dataset_train = TensorDataset(X_train, y_train)
    #     dataset_test = TensorDataset(X_test, y_test)
    #     dataset_test_final = TensorDataset(X_test_final, y_test_final)

    #     return (
    #         dataset_train,
    #         dataset_test,
    #         dataset_test_final,
    #     )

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

    def indices_cv(self, name_subset, k):
        """
        generate indices for k-fold cross-validation based on unique engines
        """
        # load raw data df
        df_train_raw, _, _ = self.load_raw_df_data(name_subset=name_subset)

        # engines
        engines = df_train_raw.iloc[:, 0].unique()
        # engines = list(range(0, 10))
        n_engines = len(engines)

        # indices for k-fold cross-validation
        size_val = n_engines // k
        indices_train_val = []

        for _ in range(k):
            engines_val = np.random.choice(engines, size=size_val, replace=False)
            indices_val = np.where(np.isin(df_train_raw.iloc[:, 0], engines_val))[0]

            engines_train = np.setdiff1d(engines, engines_val, assume_unique=True)
            indices_train = np.where(np.isin(df_train_raw.iloc[:, 0], engines_train))[0]

            # append indieces to list
            indices_train_val.append((indices_train, indices_val))

        return indices_train_val


if __name__ == "__main__":

    from timeit import default_timer

    start = default_timer()
    preprocessing = Preprocessing()

    np.random.seed(preprocessing.seed)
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

    name_subset = "FD001"
    # load_raw_df_data = preprocessing.load_raw_df_data(name_subset=name_subset)

    # for i in load_raw_df_data:
    #     print(i.shape)
    indices_cv = preprocessing.indices_cv(name_subset=name_subset, k=5)

    for indices_train, indices_val in indices_cv:

        windowing = preprocessing.windowing(
            name_subset=name_subset,
            normalize_x=True,
            indieces_train=indices_train,
            indieces_val=indices_val,
        )
        for i in windowing:
            print(i.shape)

        print()

    windowing = preprocessing.windowing(name_subset=name_subset, normalize_x=True)
    # for i in windowing:
    #     print(i.shape)
    # for i, j in load_raw_data[1].items():
    # print(i, j.shape)
    # print(j.head())

    # (
    #     X_train,
    #     X_test,
    #     y_train,
    #     y_test,
    #     X_test_final,
    #     y_test_final,
    #     n_windows_pro_train_engines,
    #     scaler_train,
    #     scaler_test,
    # ) = preprocessing.windowing(normalize_x=True, normalize_y=False)

    # for i, j in X_train.items():
    #     print(i, j.shape)

    # for i, j in y_train.items():
    #     print(i, j.shape)
    # print()

    # for i, j in X_test.items():
    #     print(i, j.shape)

    # for i, j in y_test.items():
    #     print(i, j.shape)
    # print()

    # for i, j in X_test_final.items():
    #     print(i, j.shape)

    # for i, j in y_test_final.items():
    #     print(i, j.shape)

    # print()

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
