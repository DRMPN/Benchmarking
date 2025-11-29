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
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tqdm import tqdm
from xgboost import XGBRegressor

from tools import *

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


# preprocess_data_aparts('train_data.csv')


data = pd.read_csv("train_data_aparts_pocessed.csv")


target_name = "pricemetr"
sc_feat_name = "floor"
cat_cols_name = np.array(["day", "Квартиры среднего качества (типовые)", "month"])
num_cols_name = np.array(
    [
        "Площадь квартиры",
        "количество этажей всего",
        "высота объекта",
        "Этажность объекта подземная",
        "Этажность объекта наземная",
        "Количество квартир",
        "Общая площадь объекта",
        "Площадь жилых помещений объекта",
        "lon",
        "lat",
        "metroprox",
        "rwprox",
        "medprox",
        "kidprox",
        "schoolprox",
        "cemetprox",
        "industrprox",
        "daysin",
        "daycos",
        "liveratio",
        "highratio",
        "year",
    ]
)

all_cols_names = [sc_feat_name] + list(cat_cols_name) + list(num_cols_name)


X, S, y = separate_features(data, target_name, sc_feat_name)
X, X_w_S, S, y, scaler_dict = encode_features_VAE(
    X, S, y, cat_cols_name, num_cols_name, "num"
)


# cat_cols_name = np.array(['day', 'Квартиры среднего качества (типовые)', 'month'])
# cat_cols_name_w_feat = np.hstack([cat_cols_name])

# num_cols_name = np.setdiff1d(data.columns, cat_cols_name)
# num_cols_name = np.setdiff1d(num_cols_name, [feat_name, 'pricemetr'])
# num_cols_name_w_feat = np.hstack([[feat_name], num_cols_name, ['pricemetr']])

# data = pd.concat([data[np.hstack(['floor', cat_cols_name])], data[np.hstack([num_cols_name, 'pricemetr'])]], axis=1)


length_num = len(num_cols_name)
length_cat = len(cat_cols_name)


# data.drop(['floor', 'pricemetr'], axis=1).iloc[:, length_cat:]


# X, y = data.drop('pricemetr', axis=1), data['pricemetr']


# scaler_num = MinMaxScaler()
# # scaler_cat = MinMaxScaler()
# # label_encoder = LabelEncoder()

# data_unnormalized = copy.deepcopy(data)
# data_unnormalized[num_cols_name_w_feat] = scaler_num.fit_transform(data_unnormalized[num_cols_name_w_feat])

# # label_encoders_arr = []
# # for col in cat_cols_name:
# #     label_encoder = LabelEncoder()
# #     data_unnormalized[col] = label_encoder.fit_transform(data_unnormalized[col])
# #     label_encoders_arr.append(label_encoder)


# data[num_cols_name_w_feat] = scaler_num.transform(data[num_cols_name_w_feat])
# data[cat_cols_name_w_feat] = scaler_cat.fit_transform(data[cat_cols_name_w_feat])


# data_vae = copy.deepcopy(data_unnormalized)


# data_vae = pd.concat([data_vae[feat_name], pd.get_dummies(data_vae[cat_cols_name].astype(str)).astype(float), data_vae[num_cols_name], data_vae['pricemetr']], axis=1)


# ## Baseline regression


# scaler = MinMaxScaler()
# data = pd.DataFrame(scaler.fit_transform(data), columns=data.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_w_S, y, test_size=0.3, random_state=55555
)

xgb = XGBRegressor()

xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)


mean_absolute_percentage_error(y_test.flatten(), xgb_pred), r2_score(
    y_test.flatten(), xgb_pred
)


# z = 0.5
# f = lambda arr: np.array(list(map(lambda y: 2 * y + 0.1, arr)))

# idx = X_test[X_test['floor'] > z].index

# plt.scatter(X_test['floor'].loc[idx], y_test.loc[idx])
# plt.scatter(X_test['floor'].loc[idx], f(y_test.loc[idx]))

# plt.show()


# sc_target = f(y_test.loc[idx])


explainer = shap.TreeExplainer(xgb)
explanation = explainer(X_test)
shap.summary_plot(explanation, plot_size=[8, 6], show=False)

plt.tight_layout(pad=0.5)
# plt.savefig('Images/SHAP_baseline_reg.pdf', dpi=300, bbox_inches='tight')


# ## Distillation


class ResidualBlock(nn.Module):
    def __init__(self, width, activation):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.activation = activation

    def forward(self, x):
        return self.activation(x + self.activation(self.fc1(x)))


class RegressionDistill(nn.Module):
    def __init__(self, in_dim):
        super(RegressionDistill, self).__init__()

        self.activation = nn.SiLU()
        self.hidden = 2**7

        self.model = nn.Sequential(
            nn.Linear(in_dim, self.hidden),
            nn.SiLU(),
            ResidualBlock(self.hidden, self.activation),
            ResidualBlock(self.hidden, self.activation),
            nn.Linear(self.hidden, 1),
        )

    def forward(self, x):
        out = self.model(x)

        return out


class DataseCustom(torch.utils.data.Dataset):
    def __init__(self, X_w_S, y, y_for_distill):
        self.X_w_S = X_w_S
        self.y = y
        self.y_for_distill = y_for_distill

    def __len__(self):
        return len(self.X_w_S)

    def __getitem__(self, idx):
        return [self.X_w_S[idx], self.y[idx], self.y_for_distill[idx]]


X_w_S_tensor = torch.tensor(X_train.astype("float32")).to(device)
y_tensor = torch.tensor(y_train.astype("float32")).to(device)
y_for_distill = torch.tensor(xgb.predict(X_train).reshape(-1, 1)).to(device)

reg_dataset = DataseCustom(X_w_S_tensor, y_tensor, y_for_distill)
reg_loader = torch.utils.data.DataLoader(reg_dataset, batch_size=256, shuffle=True)


def train_distilled_regression(reg_loader, num_epochs=50):
    reg_model = RegressionDistill(X_train.shape[1]).to(device)
    optim_reg = optim.AdamW(reg_model.parameters(), lr=3e-4)

    epochs = tqdm(range(num_epochs))

    for _ in epochs:
        for data_x, data_y, data_y_d in reg_loader:

            reg_pred = reg_model(data_x)

            loss = torch.mean((reg_pred - data_y) ** 2) + torch.mean(
                (reg_pred - data_y_d) ** 2
            )

            optim_reg.zero_grad()
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(reg_model.parameters(), max_norm=1)
            optim_reg.step()

        epochs.set_description(f"{loss.item()}")

    return reg_model


reg_model = train_distilled_regression(reg_loader, num_epochs=50)


plt.scatter(
    y_test.flatten(),
    reg_model(torch.tensor(X_test.astype("float32")).to(device))
    .detach()
    .cpu()
    .numpy()
    .T[0],
    alpha=0.6,
)
plt.scatter(y_test.flatten(), xgb.predict(X_test), alpha=0.6)

plt.show()


reg_model.eval()

for param in reg_model.parameters():
    param.requires_grad = False


mean_absolute_percentage_error(
    y_test.flatten(), reg_model(torch.tensor(X_test.astype("float32"))).detach().numpy()
), r2_score(
    y_test.flatten(), reg_model(torch.tensor(X_test.astype("float32"))).detach().numpy()
)


# # First model. Variational autoencoder. Soft scenarios.


class DataseCustomScenario(torch.utils.data.Dataset):
    def __init__(self, X, S, y_sc):
        self.X = X
        self.y_sc = y_sc
        self.S = S

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return [self.X[idx], self.S[idx], self.y_sc[idx]]


z = 0.7
idx_sc = np.where(S > 0.7)[0]
idx_sc_comp = np.setdiff1d(np.arange(len(S)), idx_sc)
f = lambda arr: np.array(
    list(map(lambda y: 0.0 * y + 0.1, arr))
)  # +  0.1 * np.sin(np.linspace(0, 1, len(arr))*5)


X_idxsc = torch.tensor(X[idx_sc].astype("float32"))

y_sc = np.array(
    sorted(
        np.array(
            list(
                zip(np.arange(len(idx_sc)), S[idx_sc].flatten(), f(y[idx_sc].flatten()))
            )
        ),
        key=lambda x: x[1],
    )
)
y_sc[:, 2] = y_sc[:, 2] - 0.1 * np.linspace(0, 1, len(y_sc))
y_sc = np.array(sorted(y_sc, key=lambda x: x[0]))
y_sc = torch.tensor(y_sc[:, 2].astype("float32")).view(-1, 1)


S_idxsc = torch.tensor(S[idx_sc].astype("float32")).view(-1, 1)


sc_dataset = DataseCustomScenario(X_idxsc.unsqueeze(1), S_idxsc, y_sc)
sc_loader = torch.utils.data.DataLoader(sc_dataset, batch_size=256, shuffle=True)


S_inv = scaler_dict["scaler_sc"].inverse_transform(S)


plt.subplots(figsize=(10, 5))

plt.scatter(S_inv[idx_sc], y[idx_sc], alpha=0.6, label="Initial data")
pd.DataFrame(np.concatenate([S_inv[idx_sc], y[idx_sc]], axis=1)).groupby(0)[
    1
].mean().plot(label="Average target line z>0.7")

plt.scatter(S_inv[idx_sc], y_sc, alpha=0.6, label="Target scenario")
pd.DataFrame(np.concatenate([S_inv[idx_sc], y_sc], axis=1)).groupby(0)[1].mean().plot(
    label="Average scenario line"
)

pd.DataFrame(np.concatenate([S_inv[idx_sc_comp], y[idx_sc_comp]], axis=1)).groupby(0)[
    1
].mean().plot(label="Average target line z<0.7")

# plt.scatter(S[np.setdiff1d(np.arange(len(S)), idx_sc)], y[np.setdiff1d(np.arange(len(S)), idx_sc)])

plt.xlabel("Floor")
plt.ylabel("Target value")
plt.legend()
plt.tight_layout(pad=0.5)
# plt.savefig('Images/average_scneario_line.pdf', dpi=300)
plt.show()


# num_classes_all = []

# for i in cat_cols_name:
#     num_classes_all.append(len(data_unnormalized.loc[:, i].unique()))
#     sum_classes_all = sum(num_classes_all)


sum_classes_all = X.shape[1] - length_num


class ResidualBlock_VAE(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock_VAE, self).__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding="same")
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding="same")
        self.bn2 = nn.BatchNorm1d(channels)

        self.act = nn.SiLU()

        self.drop1 = nn.Dropout(0.1)
        self.drop2 = nn.Dropout(0.1)

    def forward(self, x):
        skip = x
        out = self.conv1(x)
        out = self.act(out)
        out = out + skip
        out = self.bn1(out)
        out = self.drop1(out)

        # skip2 = out
        # out = self.conv2(out)
        # out = self.act(out)
        # out = out + skip2
        # out = self.bn2(out)
        # out = self.drop2(out)

        return out


# VAE model definition
class VAE(nn.Module):
    def __init__(
        self, input_channels=1, seq_length=128, latent_dim=16, hidden_channels=32
    ):
        super(VAE, self).__init__()
        self.seq_length = seq_length
        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels

        self.enc_conv1 = nn.Conv1d(
            input_channels, hidden_channels, kernel_size=3, padding="same"
        )
        self.enc_bn1 = nn.BatchNorm1d(hidden_channels)
        self.enc_res1 = ResidualBlock_VAE(hidden_channels)

        self.enc_conv2 = nn.Conv1d(
            hidden_channels, hidden_channels, kernel_size=3, padding="same"
        )
        self.enc_bn2 = nn.BatchNorm1d(hidden_channels)
        self.enc_res2 = ResidualBlock_VAE(hidden_channels)

        # self.h_dim_enc = seq_length * hidden_channels
        self.h_dim_enc = seq_length * hidden_channels

        self.fc_mu = nn.Sequential(nn.Linear(self.h_dim_enc, latent_dim))
        self.fc_logvar = nn.Sequential(nn.Linear(self.h_dim_enc, latent_dim))
        self.fc_decode = nn.Sequential(nn.Linear(latent_dim, self.h_dim_enc))

        self.dec_conv1 = nn.ConvTranspose1d(
            hidden_channels, hidden_channels, kernel_size=3, padding=1, output_padding=0
        )
        self.dec_bn1 = nn.BatchNorm1d(hidden_channels)
        self.dec_res1 = ResidualBlock_VAE(hidden_channels)

        self.dec_conv2 = nn.ConvTranspose1d(
            hidden_channels, hidden_channels, kernel_size=3, padding=1, output_padding=0
        )
        self.dec_res2 = ResidualBlock_VAE(hidden_channels)
        self.dec_conv3 = nn.ConvTranspose1d(
            hidden_channels, input_channels, kernel_size=1
        )

        self.act = nn.SiLU()

        # self.num_classes_for_all = num_classes_all
        self.fc_logits = nn.Linear(sum_classes_all, sum_classes_all)

    def encode(self, x):
        x = self.enc_conv1(x)

        x = self.act(x)
        x = self.enc_res1(x)

        x = self.enc_conv2(x)
        x = self.act(x)

        x = self.enc_res2(x)
        x = x.view(x.size(0), -1)

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        # conv_out_length = (self.seq_length) // 4
        x = self.fc_decode(z)

        x = x.view(z.size(0), self.hidden_channels, self.seq_length)

        x = self.dec_conv1(x)
        x = self.act(x)

        x = self.dec_res1(x)

        x = self.dec_conv2(x)
        x = self.dec_res2(x)

        x = self.dec_conv3(x)  # (BS, 1, 221)

        x_cat = x[:, :, :sum_classes_all]
        x_num = x[:, :, sum_classes_all:]

        # x_cat_logits = torch.split(self.fc_logits(x_cat), self.num_classes_for_all, dim=2)

        return F.sigmoid(x_num), self.fc_logits(x_cat)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x_num, recon_x_logits = self.decode(z)

        return recon_x_num, recon_x_logits, mu, logvar


def vae_loss(recon_x_num, recon_x_logits, x, S, y_sc, mu, logvar, beta, reg_model):
    mse_loss = F.mse_loss(recon_x_num, x[:, :, sum_classes_all:], reduction="mean")

    ce_loss = F.cross_entropy(
        recon_x_logits.squeeze(), x[:, :, :sum_classes_all].squeeze(1), reduction="mean"
    )

    kl_loss = torch.mean(-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    generated_labels = []
    for logits in recon_x_logits:
        sample = F.gumbel_softmax(logits.squeeze(), tau=0.5, hard=False, dim=0)
        generated_labels.append(sample)

    generated_labels = torch.stack(generated_labels, dim=1)

    reg_tensor = torch.cat((S, generated_labels, recon_x_num.squeeze(1)), dim=1)
    reg_pred_synth = reg_model(reg_tensor)
    ml_loss = torch.mean((reg_pred_synth - y_sc) ** 2)

    return (mse_loss + ce_loss) + beta * kl_loss + ml_loss


def train_vae(
    model, train_loader, reg_model, num_epochs=500, learning_rate=1e-3, device=None
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=2e-4
    )
    beta_sch = (
        torch.cat(
            [
                torch.tensor(np.linspace(0.0, 0.0005, num_epochs // 2)),
                torch.tensor(np.linspace(0.0005, 0.05, num_epochs // 2)),
            ]
        )
        .float()
        .to(device)
    )

    epochs = tqdm(range(num_epochs))

    losses = []
    model.train()
    for epoch in epochs:
        epoch_loss = 0

        for X, S, y_sc in train_loader:
            X = X.to(device)

            # one_hot_list = []
            # for i in range(length_cat):
            #     one_hot = F.one_hot(data[:, :, :length_cat].squeeze(1)[:, i].long(), num_classes=num_classes_all[i]).float()
            #     one_hot_list.append(one_hot)

            # data_cat = torch.cat(one_hot_list, dim=1).to(device).unsqueeze(1)
            # data_num = data[:, :, length_cat:]
            # u = torch.cat([data_num, data_cat], dim=2)

            recon_x_num, recon_x_logits, mu, logvar = model(X)

            loss = vae_loss(
                recon_x_num,
                recon_x_logits,
                X,
                S,
                y_sc,
                mu,
                logvar,
                beta_sch[epoch],
                reg_model,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()

        avg_loss = epoch_loss / len(train_loader.dataset)
        losses.append(avg_loss)
        # print(optimizer.param_groups[0]['lr'])
        if epoch % 100 == 0:
            epochs.set_description(f"Average Loss: {avg_loss:.4f}")

    return losses


seq_length = sum_classes_all + length_num

# Initialize the VAE model
model_vae = VAE(
    input_channels=1, seq_length=seq_length, latent_dim=128, hidden_channels=16
)

# Train the VAE
losses_vae = train_vae(
    model_vae, sc_loader, reg_model, num_epochs=3_000, learning_rate=2e-3
)


plt.plot(losses_vae[100:])
plt.show()


X_idxsc.unsqueeze(1).size()


model_vae.eval()

# one_hot_list = []
# for i in range(length_cat):
#     one_hot = F.one_hot(data_wo_x[:, :length_cat].squeeze(1)[:, i].long(), num_classes=num_classes_all[i]).float()
#     one_hot_list.append(one_hot)

# data_cat = torch.cat(one_hot_list, dim=1).to(device).unsqueeze(1)
# data_num = data_wo_x[:, length_cat:].unsqueeze(1)
# x = torch.cat([data_num, data_cat], dim=2)

synth_num, synth_cat, mu, logvar = model_vae(X_idxsc.unsqueeze(1))
# synth_vae = synth_vae.squeeze(1).detach().cpu()
# left = synth_vae.squeeze(1)[:, :pos]
# right = synth_vae.squeeze(1)[:, pos:]
# synth_vae = torch.cat((left, X_for_sc, right), dim=1)
# synth_df = pd.DataFrame(synth_vae.numpy(), columns=data.columns[:-1])


generated_labels = []

for logits in synth_cat:
    sample = F.gumbel_softmax(logits.squeeze(), tau=0.5, hard=True, dim=0)
    generated_labels.append(sample)

generated_labels = torch.stack(generated_labels, dim=1)


generated_labels.size()


# generated_labels = []
# for logits in synth_cat:
#     probs = F.softmax(logits.squeeze(), dim=1)
#     sample = torch.multinomial(probs, 1).squeeze()
#     generated_labels.append(sample)

# generated_labels = torch.stack(generated_labels, dim=1)


S_tensor = torch.tensor(S.astype("float32"))


synth_vae = (
    torch.cat([S_idxsc, generated_labels, synth_num.squeeze(1)], dim=1)
    .detach()
    .cpu()
    .numpy()
)
synth_df = pd.DataFrame(synth_vae)


# synth_pred = xgb.predict(synth_df)

# plt.scatter(y_test.loc[idx_sc].values, xgb.predict(data.loc[idx_sc]), alpha=0.8, label='Real bad X')
# plt.scatter(y_test.loc[idx_sc].values, synth_pred, alpha=0.8, label='Synth bad X')

# plt.legend()
# plt.show()


# plt.scatter(X_test['floor'].loc[idx], y_test.loc[idx])
# plt.scatter(X_test['floor'].loc[idx], f(y_test.loc[idx]))
# plt.scatter(X_test['floor'].loc[idx], xgb.predict(synth_df))

# plt.show()


plt.scatter(S_inv, y, alpha=0.3, label="Initial data")
plt.scatter(S_inv[idx_sc], y_sc, alpha=0.6, label="Target scenario")
plt.scatter(S_inv[idx_sc], xgb.predict(synth_df), alpha=0.6, label="Model scenario XGB")
plt.scatter(
    S_inv[idx_sc],
    reg_model(torch.tensor(synth_df.values)).numpy().flatten(),
    alpha=0.6,
    label="Model scenario NN",
)

plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.legend()
plt.show()


data_vae.loc[idx_sc]


synth_df


# for i in range(0,94, 5):
#     plt.hist(data_vae.loc[idx_sc].values[:, i], bins=40, alpha=0.7)
#     plt.hist(synth_vae[:, i], bins=40, alpha=0.7)

#     plt.show()


explainer = shap.TreeExplainer(xgb)
# explanation = explainer(data_vae.loc[idx_sc].drop('pricemetr', axis=1))
explanation = explainer(synth_df)
shap.summary_plot(explanation, plot_size=[8, 6])


plt.plot([0, 1], [0, 1], "--", color="black", label="Idenity line")
plt.scatter(
    data_vae.loc[idx_sc, "cemetprox"].values,
    synth_df["cemetprox"].values,
    zorder=3,
    label="cemetprox",
    color="tab:red",
)
plt.scatter(
    data_vae.loc[idx_sc, "Этажность объекта наземная"].values,
    synth_df["Этажность объекта наземная"].values,
    zorder=3,
    label="Этажность наз.",
    color="tab:blue",
)
plt.scatter(
    data_vae.loc[idx_sc, "Площадь жилых помещений объекта"].values,
    synth_df["Площадь жилых помещений объекта"].values,
    zorder=3,
    label="Площадь ж.п.",
    color="tab:green",
)


plt.legend()
plt.xlabel("Initial data")
plt.ylabel("Synthetic data")
plt.show()


# # Second model. Hard scenarios

# ### Определение значимости признаков


X_train, X_test, y_train, y_test = train_test_split(
    data.drop("pricemetr", axis=1), data["pricemetr"], test_size=0.3, random_state=55555
)


lr = LinearRegression(fit_intercept=False)
lr.fit(X_train, y_train)
reg_coef = lr.coef_

# mean_absolute_percentage_error(y_test.values, lr.predict(X_test)), r2_score(y_test.values, lr.predict(X_test))
# plt.bar(np.arange(len(reg_coef)), reg_coef)
# plt.show()


from sklearn.feature_selection import f_regression, r_regression
from statsmodels.stats.multitest import multipletests

# X - матрица признаков (25 переменных), y - целевая переменная
f_scores, p_values = f_regression(X_train, y_train)

# Выведите результаты
# for i, (f, p) in enumerate(zip(f_scores, p_values)):
#     print(f"Признак {i+1}: F={f:.2f}, p={p:.4f}")

reject, corrected_p, _, _ = multipletests(p_values, alpha=0.05, method="bonferroni")


xgb = XGBRegressor()

xgb.fit(X_train, y_train)
explainer = shap.TreeExplainer(xgb)
explanation = explainer(X_train)
# shap.summary_plot(explanation, plot_size=[8,6])


feat_order_df = pd.DataFrame(
    np.array(
        [
            X_train.columns,
            reg_coef,
            r_regression(X_train, y_train.values.flatten()),  # reject,
            explanation.values.mean(0),
        ]
    ).T
)

feat_order_df = feat_order_df.sort_values(by=[1, 2, 3], ascending=False)
feat_order_df


feat_order_names = feat_order_df[0].values
feat_order_names


feat_order_names = np.delete(feat_order_names, np.where(feat_order_names == "floor")[0])


# def identify_feat_order(sc_type: int):
#     feat_order_df = pd.DataFrame(np.array([X_train.columns,\
#                                        reg_coef,\
#                                        r_regression(X_train, y_train.values.flatten()),\
#                                        reject,\
#                                        explanation.values.mean(0)]).T)

#     if sc_type == 1:
#         feat_order_df = feat_order_df.sort_values(by=[1, 2, 3, 4], ascending=False)

#     elif sc_type == -1:
#         feat_order_df = feat_order_df.sort_values(by=[1, 2, 3, 4], ascending=True)


# import statsmodels.api as sm
# from statsmodels.formula.api import ols

# X_train_ols = sm.add_constant(X_train)
# ols_model = sm.OLS(y_train, X_train_ols)
# res_ols = ols_model.fit()
# print(res_ols.summary())
# res_ols.params


# https://www.geeksforgeeks.org/interpreting-the-results-of-linear-regression-using-ols-summary/


# sm.stats.anova_lm(res_ols, typ=1)


# from scipy.stats import spearmanr

# # Для каждой количественной переменной:
# for col in ['Площадь квартиры']:  # замените на список количественных переменных
#     corr, p = spearmanr(data[col], data['pricemetr'])
#     print(f"{col}: Spearman rho={corr:.2f}, p-value={p:.4f}")


# from scipy.stats import kruskal

# # Пример: df содержит 25 независимых переменных и одну зависимую 'target'
# # Для каждой категориальной переменной:
# for col in ['day', 'высота объекта']:  # замените на список категориальных переменных
#     groups = [group['pricemetr'].values for _, group in data.groupby(col)]
#     stat, p = kruskal(*groups)
#     print(f"{col}: H-statistic={stat:.2f}, p-value={p:.4f}")


# ### Создание сценария


feature_name = "floor"

X_exp = data.drop("pricemetr", axis=1)
y_exp = data[["pricemetr"]]

# X_exp = X_exp[['floor', 'day', 'Квартиры среднего качества (типовые)', 'cemetprox', 'highratio']]
# y_exp = data[['pricemetr']]

# num_cols_name = ['cemetprox', 'highratio']
# cat_cols_name = ['day', 'Квартиры среднего качества (типовые)']


xgb_exp = XGBRegressor()
xgb_exp.fit(X_exp, y_exp)

# pred_exp = xgb_exp.predict(X_test)


lr = LinearRegression(fit_intercept=False)
lr.fit(X_exp, y_exp)
lr.coef_


z = 0.6
idx_sc = X_exp[X_exp[feature_name] > z].index
f = lambda arr: np.array(list(map(lambda y: 0.7 * y + 0.1, arr)))

y_sc = np.array(
    sorted(
        np.array(
            list(
                zip(
                    np.arange(len(idx_sc)),
                    X_exp.loc[idx_sc, feature_name].values.flatten(),
                    f(y_exp.values.flatten()),
                )
            )
        ),
        key=lambda x: x[1],
    )
)
y_sc[:, 2] = y_sc[:, 2] - 0.1 * np.linspace(0, 1, len(y_sc))
y_sc = np.array(sorted(y_sc, key=lambda x: x[0]))
y_sc = torch.tensor(y_sc[:, 2].astype("float32")).view(-1, 1)


plt.scatter(X_exp[feature_name], y_exp, alpha=0.6)
plt.scatter(X_exp.loc[idx_sc, feature_name], y_sc, alpha=0.6)
plt.plot(
    np.linspace(0, 1, 100), lr.coef_[0][0] * np.linspace(0, 1, 100), color="tab:red"
)

plt.show()


feat_col_idx = np.where(X_exp.columns == feature_name)[0].item()


# num_cols_name = ['Общая площадь объекта', 'highratio']
# cat_cols_name = ['Этажность объекта наземная', 'Квартиры среднего качества (типовые)']


from functools import partial


def objective(trial, i):
    cat_arr = []
    for col in cat_cols_name:
        cat_arr.append(trial.suggest_categorical(f"{col}", X_exp[col].unique()))

    num_arr = []
    for col in num_cols_name:
        num_arr.append(trial.suggest_float(f"{col}", 0, 1, step=0.01))
        # num_arr.append(trial.suggest_categorical(f"{col}", X_exp[col].unique()))

    prediction = xgb_exp.predict(
        [np.hstack([[X_exp.loc[idx_sc].iloc[i, 0]], np.array(cat_arr), num_arr])]
    )

    objective = (prediction[0] - y_sc.numpy()[i][0]) ** 2
    # objective = (prediction - y.loc[idx_sc].iloc[0])**2
    if trial.should_prune():
        raise optuna.TrialPruned()

    return objective


scenario_df = pd.DataFrame(columns=np.hstack([cat_cols_name, num_cols_name]))
steps = tqdm(range(len(y_sc)))
optuna.logging.set_verbosity(optuna.logging.WARNING)

for i in steps:
    objective_with_args = partial(objective, i=i)
    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(), pruner=optuna.pruners.HyperbandPruner()
    )
    study.optimize(objective_with_args, n_trials=100)

    one_point_df = (
        pd.DataFrame(study.best_params.items())
        .T.iloc[[1]]
        .rename(
            columns=dict(
                zip(
                    np.arange(len(cat_cols_name) + len(num_cols_name)),
                    np.hstack([cat_cols_name, num_cols_name]),
                )
            )
        )
    )

    scenario_df = pd.concat([scenario_df, one_point_df])


# scenario_df = pd.DataFrame(study.best_params.items()).T
# scenario_df.columns = scenario_df.iloc[0]
# scenario_df = scenario_df.iloc[1:]
# scenario_df = pd.DataFrame(columns=np.hstack([num_cols_name, cat_cols_name]))
# scenario_df = pd.concat([scenario_df, pd.DataFrame(study.best_params.items()).T.iloc[[1]].rename(columns=dict(zip(np.arange(4), np.hstack([num_cols_name, cat_cols_name]))))])


scenario_df = scenario_df.reset_index(drop=True)
scenario_df = pd.concat(
    [X_exp.loc[idx_sc, feature_name].reset_index(drop=True), scenario_df], axis=1
).astype(float)
prediction_exp = xgb_exp.predict(scenario_df)


np.mean((prediction_exp - y_sc.numpy().flatten()) ** 2)


plt.scatter(X_exp[feature_name], y_exp, alpha=0.6, label="Initial data")
plt.scatter(X_exp.loc[idx_sc, feature_name], y_sc, alpha=0.6, label="Target scenario")
plt.scatter(X_exp.loc[idx_sc, feature_name], prediction_exp, label="Model scenario")
plt.plot(
    np.linspace(0, 1, 100), lr.coef_[0][0] * np.linspace(0, 1, 100), color="tab:red"
)

plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.legend()
plt.show()


def objective_cat(trial, col, i):
    feat = trial.suggest_categorical(f"{col}", X_exp[col].unique())

    X_exp_feat = X_exp.loc[idx_sc].iloc[i].copy()
    X_exp_feat[col] = feat

    prediction = xgb_exp.predict([X_exp_feat.values.T])
    objective = (prediction - y_sc.numpy()[i]) ** 2

    if trial.should_prune():
        raise optuna.TrialPruned()

    return objective


def objective_num(trial, col, i):
    feat = trial.suggest_float(f"{col}", 0, 1, step=0.001)

    X_exp_feat = X_exp.loc[idx_sc].iloc[i].copy()
    X_exp_feat[col] = feat

    prediction = xgb_exp.predict([X_exp_feat.values.T])
    objective = (prediction - y_sc.numpy()[i]) ** 2

    if trial.should_prune():
        raise optuna.TrialPruned()

    return objective


all_cat_df = []
all_num_df = []
all_prediction_err_cat = []
all_prediction_err_num = []

for col in cat_cols_name:
    feat_df = []
    scenario_df = X_exp.loc[idx_sc].copy()
    steps = tqdm(range(len(y_sc)))
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    for i in steps:
        objective_with_args = partial(objective_cat, col=col, i=i)
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(),
            pruner=optuna.pruners.HyperbandPruner(),
        )
        study.optimize(objective_with_args, n_trials=40)

        feat_df.append(study.best_params[col])

    scenario_df[col] = feat_df
    prediction_exp = xgb_exp.predict(scenario_df)

    all_cat_df.append(scenario_df)
    all_prediction_err_cat.append(
        np.mean((prediction_exp - y_sc.numpy().flatten()) ** 2)
    )


for col in num_cols_name:
    feat_df = []
    scenario_df = X_exp.loc[idx_sc].copy()
    steps = tqdm(range(len(y_sc)))
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    for i in steps:
        objective_with_args = partial(objective_num, col=col, i=i)
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(),
            pruner=optuna.pruners.HyperbandPruner(),
        )
        study.optimize(objective_with_args, n_trials=40)

        feat_df.append(study.best_params[col])

    scenario_df[col] = feat_df
    prediction_exp = xgb_exp.predict(scenario_df)

    all_num_df.append(scenario_df)
    all_prediction_err_num.append(
        np.mean((prediction_exp - y_sc.numpy().flatten()) ** 2)
    )


plt.scatter(X_exp[feature_name], y_exp, alpha=0.6, label="Initial data")
plt.scatter(X_exp.loc[idx_sc, feature_name], y_sc, alpha=0.6, label="Target scenario")

for i, d in enumerate(all_cat_df):
    plt.scatter(
        X_exp.loc[idx_sc, feature_name],
        xgb_exp.predict(d),
        label=f"Model scenario cat {i}",
    )

for i, d in enumerate(all_num_df):
    plt.scatter(
        X_exp.loc[idx_sc, feature_name],
        xgb_exp.predict(d),
        label=f"Model scenario num {i}",
    )

plt.plot(
    np.linspace(0, 1, 100), lr.coef_[0][0] * np.linspace(0, 1, 100), color="tab:red"
)

plt.xlabel("Feature X")
plt.ylabel("Target y")
# plt.legend(fontsize=10)
plt.show()


best_cat = sorted(zip(cat_cols_name, all_prediction_err_cat), key=lambda x: x[1])[0][0]
best_num = sorted(zip(num_cols_name, all_prediction_err_num), key=lambda x: x[1])[0][0]


from itertools import product

new_feat_to_optimize = np.vstack(
    [
        list(
            product(
                [best_cat],
                np.delete(cat_cols_name, np.where(cat_cols_name == best_cat)[0]),
            )
        ),
        list(product([best_cat], num_cols_name)),
        list(
            product(
                [best_num],
                np.delete(cat_cols_name, np.where(cat_cols_name == best_cat)[0]),
            )
        ),
        list(
            product(
                [best_num],
                np.delete(num_cols_name, np.where(num_cols_name == best_num)[0]),
            )
        ),
    ]
)


def objective_pairs(trial, pair, i):
    col1 = pair[0]
    if col1 in cat_cols_name:
        feat1 = trial.suggest_categorical(f"{col1}", X_exp[col1].unique())
    else:
        feat1 = trial.suggest_float(f"{col1}", 0, 1, step=0.01)

    col2 = pair[1]
    if col2 in cat_cols_name:
        feat2 = trial.suggest_categorical(f"{col2}", X_exp[col2].unique())
    else:
        feat2 = trial.suggest_float(f"{col2}", 0, 1, step=0.01)

    X_exp_feat = X_exp.loc[idx_sc].iloc[i].copy()
    X_exp_feat[col1] = feat1
    X_exp_feat[col2] = feat2

    prediction = xgb_exp.predict([X_exp_feat.values.T])
    objective = (prediction - y_sc.numpy()[i]) ** 2

    if trial.should_prune():
        raise optuna.TrialPruned()

    return objective


all_pairs_df = []
all_prediction_err_pairs = []

for pair in new_feat_to_optimize:
    feat_df1 = []
    feat_df2 = []

    scenario_df = X_exp.loc[idx_sc].copy()
    steps = tqdm(range(len(y_sc)))
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    for i in steps:
        objective_with_args = partial(objective_pairs, pair=pair, i=i)
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(),
            pruner=optuna.pruners.HyperbandPruner(),
        )
        study.optimize(objective_with_args, n_trials=40)

        feat_df1.append(study.best_params[pair[0]])
        feat_df2.append(study.best_params[pair[1]])

    scenario_df[pair[0]] = feat_df1
    scenario_df[pair[1]] = feat_df2

    prediction_exp = xgb_exp.predict(scenario_df)

    all_pairs_df.append(scenario_df)
    all_prediction_err_pairs.append(
        np.mean((prediction_exp - y_sc.numpy().flatten()) ** 2)
    )


idx_best = np.array(
    sorted(
        zip(np.arange(len(all_prediction_err_pairs)), all_prediction_err_pairs),
        key=lambda x: x[1],
    )
)[:1, 0].astype(int)


plt.scatter(X_exp[feature_name], y_exp, alpha=0.6, label="Initial data")
plt.scatter(X_exp.loc[idx_sc, feature_name], y_sc, alpha=0.6, label="Target scenario")

for i, d in enumerate(np.array(all_pairs_df)[idx_best]):
    plt.scatter(
        X_exp.loc[idx_sc, feature_name],
        xgb_exp.predict(d),
        label=f"Model scenario cat {i}",
    )


plt.show()


np.mean((xgb_exp.predict(all_pairs_df[idx_best[0]]) - y_sc.numpy().flatten()) ** 2)


# for col in cat_cols_name:
#     trial.suggest_categorical(f"{col}", X_exp[col].unique())

#     prediction = xgb_exp.predict([np.hstack([num_arr, cat_arr, [X_exp.loc[idx_sc].iloc[i, -1]]])])

#     objective = (prediction - y_sc.numpy()[i])**2
#     # objective = (prediction - y.loc[idx_sc].iloc[0])**2
#     if trial.should_prune():
#         #     raise optuna.TrialPruned()

#     return objective


col_id = np.where(X_exp.columns == cat_cols_name[0])[0][0]


col_id


X_exp.loc[:, X_exp.columns != cat_cols_name[0]]


np.mean((prediction_exp - y_sc.numpy().flatten()) ** 2)


# plt.scatter(X_exp[feature_name], y_exp, alpha=0.6, label='Initial data')
# plt.scatter(X_exp.loc[idx_sc, feature_name], y_sc, alpha=0.6, label='Target scenario')
# plt.scatter(X_exp.loc[idx_sc, feature_name], prediction_exp, label='Model scenario')
# plt.plot(np.linspace(0, 1, 100), lr.coef_[0][0] * np.linspace(0, 1, 100), color='tab:red')

# plt.xlabel('Feature X')
# plt.ylabel('Target y')
# plt.legend()
# plt.show()


# ## Genetic Algorithms


# def fitness(solution):
#     '''Fitness function is the Ordinary Least Squares'''
#     return 1/len(X)*np.sum(np.power(y-np.concatenate((X,np.ones((X.shape[0],1))),axis=1).dot(solution.reshape(-1,1)),2))

# def genPopulation(size=400):
#     '''Generate population of size individuals'''
#     # Coefficient and intercept in the range [-1, 1] since all data has been normalized with maximum value
#     solutions = ((np.random.rand(size, 2) * 2) - 1)
#     return solutions

# def selectBest(solutions):
#     '''Return the best 20 solution for current population'''
#     fitnesses = np.apply_along_axis(fitness, 1, solutions)
#     return solutions[np.argsort(fitnesses, axis=0)[:20],:]

# def crossover(sol1, sol2):
#     '''Perform crossover between two solutions by exchanging the intercepts and maintaining the coefficient'''
#     offsprings = np.array([[sol1[0], sol2[1]]])
#     offsprings = np.vstack((offsprings, [[sol2[0], sol1[1]]]))
#     offsprings = np.vstack((offsprings, [sol2]))
#     return offsprings

# def mutation(sol):
#     '''Perform mutation on the solution'''
#     mutationProb = 0.15
#     if np.random.rand() < mutationProb:
#         sol = sol + (((np.random.rand(2) * 2) - 1) * 0.1)
#     return sol


import random

from deap import algorithms, base, creator, tools

# def eval_func(individual):
#     prediction = xgb_exp.predict(np.hstack([[[X_exp.loc[idx_sc].iloc[0, 0]]], [individual]]))

#     return (-(prediction[0] - y_sc.numpy()[0][0])**2,)


feature_name = "floor"

X_exp = data.drop("pricemetr", axis=1)
y_exp = data[["pricemetr"]]

xgb_exp = XGBRegressor()
xgb_exp.fit(X_exp, y_exp)


lr = LinearRegression(fit_intercept=False)
lr.fit(X_exp, y_exp)
lr.coef_


z = 0.6
idx_sc = X_exp[X_exp[feature_name] > z].index
f = lambda arr: np.array(list(map(lambda y: 0.7 * y + 0.1, arr)))

y_sc = np.array(
    sorted(
        np.array(
            list(
                zip(
                    np.arange(len(idx_sc)),
                    X_exp.loc[idx_sc, feature_name].values.flatten(),
                    f(y_exp.values.flatten()),
                )
            )
        ),
        key=lambda x: x[1],
    )
)
y_sc[:, 2] = y_sc[:, 2] - 0.1 * np.linspace(0, 1, len(y_sc))
y_sc = np.array(sorted(y_sc, key=lambda x: x[0]))
y_sc = torch.tensor(y_sc[:, 2].astype("float32")).view(-1, 1)


# def custom_mutate(individual):
#     for i in range(len(individual)):
#         if random.random() < 0.1:
#             if i < len(cat_cols_name):  # Categorical
#                 individual[i] = random.sample(list(X_exp[cat_cols_name[i]].unique()), 1)[0]
#             else:                  # Numerical
#                 # idx = i - len(cat_cols_name)
#                 individual[i] = max(0, min(1, individual[i] + random.gauss(0, 1)))
#     return individual,

# creator.create("FitnessMax", base.Fitness, weights=(1.0,))
# creator.create("Individual", list, fitness=creator.FitnessMax)
# toolbox = base.Toolbox()

# for i, col in enumerate(cat_cols_name):
#     toolbox.register(f"cat_{i}", random.sample, list(X_exp[col].unique()), 1)

# for i in range(len(num_cols_name)):
#     toolbox.register(f"num_{i}", random.uniform, 0.0, 1.0)

# def make_individual():
#     return np.hstack([toolbox.__getattribute__(f"cat_{i}")() for i in range(len(cat_cols_name))] + \
#            [toolbox.__getattribute__(f"num_{i}")() for i in range(len(num_cols_name))])


# toolbox.register("individual", tools.initIterate, creator.Individual, make_individual)
# toolbox.register("population", tools.initRepeat, list, toolbox.individual)
# toolbox.register("mate", tools.cxBlend, alpha=0.1)
# toolbox.register("mutate", custom_mutate)
# toolbox.register("select", tools.selTournament, tournsize=3)


# def main():
#     pop = toolbox.population(n=100)
#     hof = tools.HallOfFame(1, similar=np.array_equal)
#     stats = tools.Statistics(lambda ind: ind.fitness.values)
#     stats.register("avg", lambda x: sum(i[0] for i in x)/len(x))
#     stats.register("max", lambda x: max(i[0] for i in x))

#     algorithms.eaSimple(pop, toolbox, 0.1, 0.1, 10, stats=stats, halloffame=hof, verbose=False)
#     return hof[0]


# steps = tqdm(range(len(y_sc)))
# best_individuals = []

# for i in steps:
#     def eval_func(individual):
#         prediction = xgb_exp.predict(np.hstack([[[X_exp.loc[idx_sc].iloc[i, 0]]], [individual]]))

#         return (-(prediction[0] - y_sc.numpy()[i][0])**2,)

#     toolbox.register("evaluate", eval_func)
#     best_individual = main()

#     best_individuals.append(best_individual)


# scenario_df_GA = np.concatenate([X_exp.loc[idx_sc].iloc[:, 0].values.reshape(-1, 1), np.array(best_individuals)], axis=1)


# scenario_df_GA = np.concatenate([X_exp.loc[idx_sc].iloc[:, 0].values.reshape(-1, 1), np.array(best_individuals)], axis=1)

# plt.scatter(X_exp[feature_name], y_exp, alpha=0.6, label='Initial data')
# plt.scatter(X_exp.loc[idx_sc, feature_name], y_sc, alpha=0.6, label='Target scenario')

# plt.scatter(X_exp.loc[idx_sc].iloc[:, 0], xgb_exp.predict(scenario_df_GA), label='Model scenario')

# plt.xlabel('Feature S')
# plt.ylabel('Target y')
# plt.legend()
# plt.show()


# scenario_df_GA = pd.DataFrame(scenario_df_GA, columns=X_exp.columns)


# plt.subplots(figsize=(10, 5))

# vis_arr1 = []
# vis_arr2 = []

# for col in X_exp.columns.values:
#     vis_arr1.append((data.loc[idx_sc, col]/data.loc[idx_sc, col].max()).mean())
#     vis_arr2.append((scenario_df_GA[col]/scenario_df_GA[col].max()).mean())

# plt.bar(X_exp.columns, vis_arr1, alpha=0.6, color='tab:blue', label='Initial data')
# plt.bar(X_exp.columns, vis_arr2, alpha=0.6, color='tab:red', label='Synth data')

# plt.xticks(rotation=90, fontsize=10)
# plt.ylabel('Mean value')
# plt.legend()
# plt.show()


# plt.plot([0, 1], [0, 1], '--', color='black', label='Idenity line')
# plt.scatter(data.loc[idx_sc, 'cemetprox'].values, scenario_df_GA['cemetprox'].values, zorder=3, label='cemetprox', color='tab:red')
# plt.scatter(data.loc[idx_sc, 'Этажность объекта наземная'].values,\
#             scenario_df_GA['Этажность объекта наземная'].values, zorder=3, label='Этажность наз.', color='tab:blue')
# plt.scatter(data.loc[idx_sc, 'Площадь жилых помещений объекта'].values,\
#             scenario_df_GA['Площадь жилых помещений объекта'].values, zorder=3, label='Площадь ж.п.', color='tab:green')


# plt.legend()
# plt.xlabel('Initial data')
# plt.ylabel('Synthetic data')
# plt.show()


# import gym
# from stable_baselines3 import PPO

# # Custom environment for scenario generation
# class ScenarioEnv(gym.Env):
#     def __init__(self):
#         self.action_space = gym.spaces.Box(low=-1, high=1, shape=(4,))  # Scenario parameters
#         self.observation_space = gym.spaces.Box(low=0, high=1, shape=(10,))  # State features
#         self.state = 0.0

#     def step(self, action):
#         # Modify scenario parameters (action)
#         # Run simulation and compute reward (e.g., realism score + challenge)
#         reward = self._compute_reward(action)
#         done = True  # Scenario complete
#         return self.state, reward, done, {}

#     def reset(self):
#         # Initialize with base scenario
#         return self.state

#     def _compute_reward(self, action):
#         # print(action)
#         # Realism (adversarial score) + challenge (model failure)
#         if np.mean(action) < 0.5:
#             return 0
#         else:
#             return 1


# env = ScenarioEnv()
# model = PPO("MlpPolicy", env, verbose=1)
# model.learn(total_timesteps=10000)


from SALib.analyze import sobol
from SALib.sample import saltelli

problem = {
    "num_vars": len(X_exp.columns),
    "names": list(X_exp.columns.values),
    "bounds": list(
        zip(X_exp.describe().loc["min"].values, X_exp.describe().loc["max"].values)
    ),
}

N = 10_000
X_saltelli = saltelli.sample(problem, N, calc_second_order=False)
y = xgb_exp.predict(X_saltelli).flatten()

Si = sobol.analyze(problem, y, calc_second_order=False)
Si["S1"] = np.maximum(Si["S1"], 0)
Si["ST"] = np.maximum(Si["ST"], 0)


Si["ST"].sum() + Si["S1"].sum()


plt.bar(X_exp.columns, Si["S1"], alpha=0.6, label="Single")
plt.bar(X_exp.columns, Si["ST"], alpha=0.6, label="Total")

plt.ylabel("Sobol index")
plt.legend()
plt.xticks(rotation=90, fontsize=12)

plt.show()


linear_coefs = lr.coef_[0]

sobol_indices = Si["S1"]

weights = sobol_indices + np.abs(linear_coefs)
weights /= weights.sum()
weights = weights[1:]
linear_coefs = lr.coef_[0][1:]


weights * 0.9


low = [0.0] * 10
up = [1.0] * 10
num1_copy = [0.3, 0.4, 0.4, 0.5, 0.1]
num2_copy = [0.1, 0.1, 0.8, 0.8, 0.9]

tools.cxTwoPoint(num1_copy, num2_copy)


tools.cxUniform(num1_copy, num2_copy, indpb=0.4)


def custom_crossover(ind1, ind2, cat_indpb=0.3, num_eta=10):

    cat1 = ind1[: len(cat_cols_name)]
    cat2 = ind2[: len(cat_cols_name)]
    num1 = ind1[len(cat_cols_name) :]
    num2 = ind2[len(cat_cols_name) :]

    cat1_copy = copy.deepcopy(list(cat1))
    cat2_copy = copy.deepcopy(list(cat2))
    num1_copy = copy.deepcopy(list(num1))
    num2_copy = copy.deepcopy(list(num2))

    tools.cxUniform(cat1_copy, cat2_copy, indpb=cat_indpb)

    low = [0.0] * len(num1_copy)
    up = [1.0] * len(num1_copy)
    tools.cxSimulatedBinaryBounded(num1_copy, num2_copy, eta=num_eta, low=low, up=up)

    ind1[:] = cat1_copy + num1_copy
    ind2[:] = cat2_copy + num2_copy

    return ind1, ind2


def custom_mutate(
    individual,
    weights,
    linear_coefs,
    target_direction,
    base_mutation_rate=0.8,
    mutation_strength=0.5,
):
    for i in range(len(individual)):
        mutation_prob = base_mutation_rate * weights[i]

        if random.random() < mutation_prob:
            if i < len(cat_cols_name):
                individual[i] = random.sample(
                    list(X_exp[cat_cols_name[i]].unique()), 1
                )[0]
            else:
                # idx = i - len(cat_cols_name)
                coef = linear_coefs[i]

                direction = 1 if coef * target_direction >= 0 else -1

                noise = direction * abs(
                    np.random.normal(0, weights[i] * mutation_strength)
                )
                individual[i] = max(0, min(1, individual[i] + noise))

    return (individual,)


creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)
toolbox = base.Toolbox()

for i, col in enumerate(cat_cols_name):
    toolbox.register(f"cat_{i}", random.sample, list(X_exp[col].unique()), 1)

for i in range(len(num_cols_name)):
    toolbox.register(f"num_{i}", random.uniform, 0.0, 1.0)


def make_individual():
    return np.hstack(
        [toolbox.__getattribute__(f"cat_{i}")() for i in range(len(cat_cols_name))]
        + [toolbox.__getattribute__(f"num_{i}")() for i in range(len(num_cols_name))]
    )


toolbox.register("individual", tools.initIterate, creator.Individual, make_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("mate", custom_crossover)

toolbox.register("select", tools.selTournament, tournsize=3)


def main(target_direction):
    toolbox.register(
        "evaluate",
        eval_func,
        y_target=y_sc,
        linear_coefs=linear_coefs,
        weights=weights,
        target_direction=target_direction,
    )
    # toolbox.unregister("mutate")
    toolbox.register(
        "mutate",
        custom_mutate,
        weights=weights,
        linear_coefs=linear_coefs,
        target_direction=target_direction,
    )

    pop = toolbox.population(n=20)
    hof = tools.HallOfFame(1, similar=np.array_equal)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", lambda x: sum(i[0] for i in x) / len(x))
    stats.register("max", lambda x: max(i[0] for i in x))

    algorithms.eaSimple(
        pop, toolbox, 0.1, 0.1, 10, stats=stats, halloffame=hof, verbose=False
    )

    return hof[0]


steps = tqdm(range(len(y_sc)))
best_individuals = []
prediction_exp = xgb_exp.predict(X_exp)

for i in steps:

    def eval_func(
        individual, y_target, linear_coefs, weights, target_direction, bonus_factor=0.9
    ):
        prediction = xgb_exp.predict(
            np.hstack([[[X_exp.loc[idx_sc].iloc[i, 0]]], [individual]])
        )
        error = -((prediction[0] - y_target.numpy()[i][0]) ** 2)

        # bonus = 0
        # for k, val in enumerate(individual):
        #     # if k > len(cat_cols_name):
        #         coef = linear_coefs[k]
        #         base_val = X_exp.loc[idx_sc].iloc[i, k+1]

        #         if coef * target_direction >= 0:  # Увеличение признака повышает таргет
        #             if val > base_val:
        #                 bonus += weights[k] * (val - base_val) * bonus_factor
        #         elif coef * target_direction < 0:  # Уменьшение признака повышает таргет
        #             if val < base_val:
        #                 bonus += weights[k] * (base_val - val) * bonus_factor

        total_fitness = error  # + bonus
        return (total_fitness,)

    if y_sc.numpy().flatten()[i] >= prediction_exp[i]:
        target_direction = 1
    else:
        target_direction = -1

    best_individual = main(target_direction)

    best_individuals.append(best_individual)


scenario_df_GA = np.concatenate(
    [X_exp.loc[idx_sc].iloc[:, 0].values.reshape(-1, 1), np.array(best_individuals)],
    axis=1,
)

plt.scatter(X_exp[feature_name], y_exp, alpha=0.6, label="Initial data")
plt.scatter(X_exp.loc[idx_sc, feature_name], y_sc, alpha=0.6, label="Target scenario")

plt.scatter(
    X_exp.loc[idx_sc].iloc[:, 0],
    xgb_exp.predict(scenario_df_GA),
    label="Model scenario",
)

plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.legend()
plt.show()


scenario_df_GA = pd.DataFrame(scenario_df_GA, columns=X_exp.columns)


scenario_df_GA["day"].value_counts()


X_exp["day"].value_counts()


# # plt.plot([0, 1], [0, 1], '--', color='black', label='Idenity line')
# plt.scatter(data.loc[idx_sc, 'cemetprox'].values, scenario_df_GA['cemetprox'].values, zorder=3, label='cemetprox', color='tab:red')
# plt.scatter(data.loc[idx_sc, 'Этажность объекта наземная'].values,\
#             scenario_df_GA['Этажность объекта наземная'].values, zorder=3, label='Этажность наз.', color='tab:blue')
# # plt.scatter(data.loc[idx_sc, 'Площадь жилых помещений объекта'].values,\
#             # scenario_df_GA['Площадь жилых помещений объекта'].values, zorder=3, label='Площадь ж.п.', color='tab:green')


# plt.legend()
# plt.xlabel('Initial data')
# plt.ylabel('Synthetic data')
# plt.show()


plt.subplots(figsize=(10, 5))

vis_arr1 = []
vis_arr2 = []

for col in X_exp.columns.values:
    vis_arr1.append((data.loc[idx_sc, col] / data.loc[idx_sc, col].max()).mean())
    vis_arr2.append((scenario_df_GA[col] / scenario_df_GA[col].max()).mean())

plt.bar(X_exp.columns, vis_arr1, alpha=0.6, color="tab:blue", label="Initial data")
plt.bar(X_exp.columns, vis_arr2, alpha=0.6, color="tab:red", label="Synth data")

plt.xticks(rotation=90, fontsize=10)
plt.ylabel("Mean value")
plt.legend()
plt.show()


# stochastic approximation,


plt.subplots(figsize=(10, 5))

plt.bar(
    X_exp.columns[1:], linear_coefs, alpha=0.6, color="tab:blue", label="Initial data"
)

plt.xticks(rotation=90, fontsize=10)
plt.ylabel("Mean value")
plt.legend()
plt.show()


fig, ax = plt.subplots(figsize=(10, 8))

# Получаем список признаков
features = [
    "cemetprox",
    "Этажность объекта наземная",
    "Площадь жилых помещений объекта",
]
colors = ["tab:red", "tab:blue", "tab:green"]
markers = ["o", "s", "^"]

# Основной цикл по признакам
for feature, color, marker in zip(features, colors, markers):
    x = data.loc[idx_sc, feature].values
    y = scenario_df_GA[feature].values

    # Рисуем линии изменения
    for i in range(len(x)):
        ax.plot(
            [x[i], y[i]], [x[i], y[i]], color=color, alpha=0.3, linewidth=1, zorder=1
        )

    # Точки для исходных и синтетических данных
    ax.scatter(
        x,
        y,
        c=color,
        marker=marker,
        s=80,
        label=feature,
        zorder=2,
        edgecolor="black",
        linewidth=0.5,
    )

# Добавляем диагональную линию y=x
lims = [
    np.min([ax.get_xlim(), ax.get_ylim()]),  # min of both axes
    np.max([ax.get_xlim(), ax.get_ylim()]),  # max of both axes
]
ax.plot(lims, lims, "k--", alpha=0.75, zorder=0)

# Стилизация
ax.set_xlabel("Initial data")
ax.set_ylabel("Synthetic data")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.7)
ax.set_title("Feature Changes: Original vs Synthetic Data")
plt.tight_layout()
plt.show()
