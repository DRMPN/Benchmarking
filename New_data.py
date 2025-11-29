#!/usr/bin/env python
# coding: utf-8


import copy
import os
from itertools import combinations, product

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator
from scipy.optimize import minimize
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CopulaGANSynthesizer, CTGANSynthesizer, TVAESynthesizer
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.api import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from tqdm import tqdm

device = torch.device("cpu")

# plt.style.use('ggplot')
plt.style.use("default")

import matplotlib as mpl

# set params for the article
mpl.rcParams["xtick.labelsize"] = 16
mpl.rcParams["ytick.labelsize"] = 16
mpl.rcParams["legend.fontsize"] = 14
mpl.rcParams["axes.labelsize"] = 18

# set params for the notebook
# mpl.rcParams['xtick.labelsize'] = 12
# mpl.rcParams['ytick.labelsize'] = 12
# mpl.rcParams['legend.fontsize'] = 10
# mpl.rcParams['axes.labelsize'] = 14


# import category_encoders as ce


from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from xgboost import XGBRegressor

data = pd.read_csv("Data/CarPrice_Assignment.csv")
data = data.dropna()
data = data.drop(["CarName", "car_ID", "symboling"], axis=1)

X, y = data.drop("price", axis=1), data["price"]
numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
cat_ord_columns = ["doornumber"]
cat_nominal_columns = np.setdiff1d(
    np.setdiff1d(X.columns, numeric_columns), cat_ord_columns
)

X["doornumber"] = X["doornumber"].replace({"two": 2, "four": 4})


assert (len(numeric_columns) + len(cat_ord_columns) + len(cat_nominal_columns)) == len(
    X.columns
)


X[cat_nominal_columns].apply(lambda x: len(x.unique()), axis=0).values.tolist()


length_cat_ordinal = len(cat_ord_columns)
length_cat_onehot = (
    X[cat_nominal_columns].apply(lambda x: len(x.unique()), axis=0).values.tolist()
)
length_num = len(cat_nominal_columns)


pd.concat([X[numeric_columns], y], axis=1)


scaler = MinMaxScaler()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=55555
)

xgb = XGBRegressor()

xgb.fit(X_train, y_train)


label_enc_dict = {"encoders": []}

for col in cat_ord_columns:
    label_encoder = LabelEncoder()
    X[col] = label_encoder.fit_transform(X[col])

    label_enc_dict["encoders"].append(label_encoder)


label_enc_dict


X


pd.get_dummies(X[cat_nominal_columns]).astype(float)


for col in cat_nominal_columns:
    print(pd.get_dummies(X[col]).astype(float))
