#!/usr/bin/env python
# coding: utf-8


import copy
import os
from itertools import combinations, product

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator
from scipy.optimize import minimize
from sdv.metadata import SingleTableMetadata
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# from sdv.single_table import CopulaGANSynthesizer, TVAESynthesizer, CTGANSynthesizer
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from tqdm import tqdm
from xgboost import XGBRegressor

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

import warnings

warnings.filterwarnings("ignore")


data = pd.read_csv("Data/walmart_cleaned.csv")


data["Date"] = pd.to_datetime(data["Date"])
data["day"] = data["Date"].dt.day
data["month"] = data["Date"].dt.month
data["year"] = data["Date"].dt.year
data = data.sort_values(by="Date").reset_index(drop=True)
# data = data.drop(['Date', 'Unnamed: 0', 'Store'], axis=1)


data.groupby("Date").sum()["Weekly_Sales"].plot()


data = data.drop(
    [
        "Unnamed: 0",
        "Date",
        "Store",
        "Type",
        "Dept",
        "MarkDown1",
        "MarkDown2",
        "MarkDown3",
        "MarkDown4",
        "MarkDown5",
        "Size",
    ],
    axis=1,
)


cat_cols_name = ["IsHoliday", "day", "month", "year"]
num_cols_name = ["Weekly_Sales", "Fuel_Price", "CPI", "Unemployment", "Temperature"]


pd.concat([data.drop("Weekly_Sales", axis=1), data[["Weekly_Sales"]]], axis=1)


X = data.drop("Weekly_Sales", axis=1)
y = data["Weekly_Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=55555
)


xgb = XGBRegressor()

xgb.fit(X_train, y_train)


xgb_pred = xgb.predict(X_test)


mean_absolute_percentage_error(y_test.values, xgb_pred), r2_score(
    y_test.values, xgb_pred
)


explainer = shap.TreeExplainer(xgb)
explanation = explainer(X_test)
shap.summary_plot(explanation, plot_size=[8, 6])


plt.plot(y[:100])

plt.show()
