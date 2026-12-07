#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from torch import Tensor, as_tensor, float32, tensor
from torch.utils.data import DataLoader, Dataset, Subset

from leakpro.utils.safe_io import load_population, save_population

POPULATION_FILE = "adult_data.npz"


class AdultDataset(Dataset):
    def __init__(self, x:tensor, y:tensor, dec_to_onehot:dict, one_hot_encoded:bool=True):
        self.x = x if isinstance(x, Tensor) else as_tensor(x, dtype=float32)
        self.y = y if isinstance(y, Tensor) else as_tensor(y, dtype=float32)

        # create dictionary to map between indices in categorical representation and one-hot encoded representation
        # For example: cols 1,2 continuous and col 3 categorical with 3 categories will be mapped to {1:1,2:2,3:[3,4,5]}
        # The population file stores it as JSON, whose keys are strings, so convert the keys back to int here.
        self.dec_to_onehot = {int(k): [int(c) for c in v] for k, v in dec_to_onehot.items()}
        self.one_hot_encoded = one_hot_encoded

    @property
    def data(self):
        return self.x

    @property
    def targets(self):
        return self.y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

    def subset(self, indices):
        return AdultDataset(self.x[indices], self.y[indices], self.dec_to_onehot, self.one_hot_encoded)


def download_adult_dataset(data_dir):
    """Download the Adult Dataset if it's not present."""
    # URLs for the dataset
    base_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
    data_file = os.path.join(data_dir, "adult.data")
    test_file = os.path.join(data_dir, "adult.test")

    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print("Created directory:", data_dir)
    else:
        print("Directory already exists:", data_dir)

    # Download the dataset if not present
    if not os.path.exists(data_file):
        print("Downloading adult.data...")
        urllib.request.urlretrieve(base_url + "adult.data", data_file)

    if not os.path.exists(test_file):
        print("Downloading adult.test...")
        urllib.request.urlretrieve(base_url + "adult.test", test_file)

def preprocess_adult_dataset(path):
    """Get the dataset, download it if necessary, and store it."""

    population_path = os.path.join(path, POPULATION_FILE)
    if os.path.exists(population_path):
        # Load the stored population (two arrays plus the dataset's params) and rebuild the dataset from it.
        population = load_population(population_path)
        dataset = AdultDataset(population.data, population.targets, **population.params)
    else:
        column_names = [
            "age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
        ]

        # Load and clean data
        df_train = pd.read_csv(os.path.join(path, "adult.data"), names=column_names)
        df_test = pd.read_csv(os.path.join(path, "adult.test"), names=column_names, header=0)
        df_test["income"] = df_test["income"].str.replace(".", "", regex=False)

        df_concatenated = pd.concat([df_train, df_test], axis=0)
        df_clean = df_concatenated.replace(" ?", np.nan).dropna()

        # Split features and labels
        x, y = df_clean.iloc[:, :-1], df_clean.iloc[:, -1]

        # Categorical and numerical columns
        # (pandas >= 3 reads text columns as a string dtype rather than "object", so test for numeric instead)
        numerical_features = [col for col in x.columns if pd.api.types.is_numeric_dtype(x[col])]
        categorical_features = [col for col in x.columns if col not in numerical_features]

        # Scaling numerical features
        scaler = StandardScaler()
        x_numerical = pd.DataFrame(scaler.fit_transform(x[numerical_features]), columns=numerical_features, index=x.index)

        # Label encode the categories
        one_hot_encoder = OneHotEncoder(sparse_output=False)
        x_categorical_one_hot = one_hot_encoder.fit_transform(x[categorical_features])
        one_hot_feature_names = one_hot_encoder.get_feature_names_out(categorical_features)
        x_categorical_one_hot_df = pd.DataFrame(x_categorical_one_hot, columns=one_hot_feature_names, index=x.index)

        # Concatenate the numerical and one-hot encoded categorical features
        x_final = pd.concat([x_numerical, x_categorical_one_hot_df], axis=1)

        # Label encode the target variable
        y = pd.Series(LabelEncoder().fit_transform(y))

        # Add numerical features to the dictionary
        # Keys are strings and values plain lists of ints, because the population stores this dict as JSON.
        dec_to_onehot_mapping = {}
        for i, feature in enumerate(numerical_features):
            dec_to_onehot_mapping[str(i)] = [int(x_final.columns.get_loc(feature))]  # Mapping to column index

        # Add one-hot encoded features to the dictionary
        for i, categorical_feature in enumerate(categorical_features):
            j = i + len(numerical_features)
            one_hot_columns = [col for col in one_hot_feature_names if col.startswith(categorical_feature)]
            dec_to_onehot_mapping[str(j)] = [int(x_final.columns.get_loc(col)) for col in one_hot_columns]

        #--------------------
        # Create tensor dataset to be stored
        x_tensor = tensor(x_final.values, dtype=float32)
        y_tensor = tensor(y.values, dtype=float32)
        dataset = AdultDataset(x_tensor, y_tensor, dec_to_onehot_mapping, one_hot_encoded=True)

        # Save the population for LeakPro: two arrays plus the dataset's constructor params.
        save_population(population_path, data=x_tensor, targets=y_tensor,
                        dec_to_onehot=dec_to_onehot_mapping, one_hot_encoded=True)
        print(f"Saved data to {population_path}")

    return dataset

def get_adult_dataloaders(dataset, train_fraction=0.3, test_fraction=0.3, seed=1234):
    """Split dataset into train/test loaders using a seeded random split.

    The previous version drew indices with np.random.choice() without a seed,
    reading numpy's global RNG state -- so the same audit.yaml config could
    produce a different train/test split (and therefore a different,
    unaudited population) on every run. This uses a seeded
    np.random.default_rng() permutation instead, so the split is reproducible
    across runs. `seed` should match audit.yaml's `random_seed`.
    """
    dataset_size = len(dataset)
    train_size = int(train_fraction * dataset_size)
    test_size = int(test_fraction * dataset_size)

    if train_size + test_size > dataset_size:
        raise ValueError("train_fraction + test_fraction must be <= 1.0")

    indices = np.random.default_rng(seed).permutation(dataset_size)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:train_size + test_size]

    train_subset = Subset(dataset, train_indices)
    test_subset = Subset(dataset, test_indices)

    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=128, shuffle=False)

    return train_loader, test_loader
