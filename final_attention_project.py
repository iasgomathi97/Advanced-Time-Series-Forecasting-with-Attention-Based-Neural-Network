# final_attention_project.py
# Full pipeline for Advanced Time Series Forecasting with Attention-Based Neural Networks.
# (This file was prepared for submission. Run with: python final_attention_project.py)

import os
import math
import random
from dataclasses import dataclass
from typing import Tuple, Dict, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    _HAS_SNS = True
except Exception:
    _HAS_SNS = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Optional pmdarima
try:
    import pmdarima as pm
    _HAS_PMD = True
except Exception:
    _HAS_PMD = False

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

@dataclass
class Config:
    n_features: int = 6
    n_timesteps: int = 4000
    input_window: int = 48
    output_horizon: int = 12
    batch_size: int = 64
    learning_rate: float = 1e-3
    num_epochs: int = 30
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    attn_dim: int = 64
    patience: int = 6
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_save: str = 'attention_model.pth'
    results_dir: str = 'results'
cfg = Config()

os.makedirs(cfg.results_dir, exist_ok=True)

def generate_synthetic_multivariate(n_timesteps: int, n_features: int, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    t = np.arange(n_timesteps)
    data = np.zeros((n_timesteps, n_features))
    base_trend = 0.0008 * t
    for f in range(n_features):
        freq = 0.005 + 0.003 * f
        seasonal = 0.8 * np.sin(2 * np.pi * freq * t + rng.uniform(-1,1))
        small_season = 0.2 * np.sin(2 * np.pi * (freq*4) * t + rng.uniform(-1,1))
        noise = 0.25 * rng.randn(n_timesteps)
        data[:, f] = base_trend * (1 + 0.15*f) + seasonal * (1 + 0.08*f) + small_season + noise
    for lag, coef in zip([1,3,7], [0.06, -0.04, 0.03]):
        if lag < n_timesteps:
            data[lag:, 0] += coef * data[:-lag, 1]
            data[lag:, 2] += -coef * data[:-lag, 0]
    for _ in range(max(3, n_timesteps // 300)):
        idx = rng.randint(100, n_timesteps - 50)
        amp = rng.randn() * 3
        width = rng.randint(2, 8)
        for f in range(n_features):
            data[idx:idx+width, f] += amp * (1 + 0.1 * f)
    df = pd.DataFrame(data, columns=[f'feat_{i}' for i in range(n_features)])
    df['time'] = pd.date_range(start='2000-01-01', periods=n_timesteps, freq='H')
    df.set_index('time', inplace=True)
    return df

def create_windows(df: pd.DataFrame, input_window: int, output_horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    data = df.values
    n = data.shape[0]
    X, y = [], []
    for start in range(0, n - input_window - output_horizon + 1):
        X.append(data[start:start+input_window])
        y.append(data[start+input_window:start+input_window+output_horizon])
    return np.stack(X), np.stack(y)

class TimeSeriesDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class AdditiveAttention(nn.Module):
    def __init__(self, query_dim, key_dim, attn_dim):
        super().__init__()
        self.W_q = nn.Linear(query_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(key_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)
    def forward(self, query, keys, mask=None):
        q = self.W_q(query).unsqueeze(1)
        k = self.W_k(keys)
        scores = self.v(torch.tanh(q + k)).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), keys).squeeze(1)
        return context, weights

class Encoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                           batch_first=True, dropout=dropout, bidirectional=False)
    def forward(self, x):
        outputs, (h, c) = self.rnn(x)
        return outputs, (h, c)

class Decoder(nn.Module):
    def __init__(self, output_size, hidden_size, num_layers, dropout, attn_dim):
        super().__init__()
        self.rnn = nn.LSTM(output_size, hidden_size, num_layers=num_layers,
                           batch_first=True, dropout=dropout)
        self.attn = AdditiveAttention(query_dim=hidden_size, key_dim=hidden_size, attn_dim=attn_dim)
        self.fc = nn.Linear(hidden_size * 2, output_size)
    def forward(self, prev_y, hidden, encoder_outputs):
        out, hidden = self.rnn(prev_y, hidden)
        dec_hidden = hidden[0][-1]
        context, weights = self.attn(dec_hidden, encoder_outputs)
        combined = torch.cat([dec_hidden, context], dim=-1)
        pred = self.fc(combined)
        return pred, hidden, weights

class Seq2SeqAttentionModel(nn.Module):
    def __init__(self, input_size, output_size, hidden_size, num_layers, dropout, attn_dim):
        super().__init__()
        self.encoder = Encoder(input_size, hidden_size, num_layers, dropout)
        self.decoder = Decoder(output_size, hidden_size, num_layers, dropout, attn_dim)
    def forward(self, src, tgt_steps):
        enc_outputs, enc_hidden = self.encoder(src)
        dec_hidden = enc_hidden
        prev_y = src[:, -1:, :].clone()
        preds = []
        attn_weights = []
        for t in range(tgt_steps):
            pred, dec_hidden, weights = self.decoder(prev_y, dec_hidden, enc_outputs)
            preds.append(pred.unsqueeze(1))
            attn_weights.append(weights.unsqueeze(1))
            prev_y = pred.unsqueeze(1)
        preds = torch.cat(preds, dim=1)
        attn_weights = torch.cat(attn_weights, dim=1)
        return preds, attn_weights

class LSTMForecast(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_horizon, dropout):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                           batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, input_size * output_horizon)
        self.input_size = input_size
        self.output_horizon = output_horizon
    def forward(self, x):
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        out = self.fc(last)
        out = out.view(x.size(0), self.output_horizon, self.input_size)
        return out

def scale_windows(scaler: StandardScaler, W: np.ndarray) -> np.ndarray:
    flat = W.reshape(-1, W.shape[-1])
    scaled = scaler.transform(flat).reshape(W.shape)
    return scaled

def inv_scale_windows(scaler: StandardScaler, W_scaled: np.ndarray) -> np.ndarray:
    flat = W_scaled.reshape(-1, W_scaled.shape[-1])
    inv = scaler.inverse_transform(flat).reshape(W_scaled.shape)
    return inv

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    rmse = math.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1)))
    mae = mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1))
    per_horizon = []
    for h in range(y_true.shape[1]):
        rmse_h = math.sqrt(mean_squared_error(y_true[:, h, :].reshape(-1), y_pred[:, h, :].reshape(-1)))
        mae_h = mean_absolute_error(y_true[:, h, :].reshape(-1), y_pred[:, h, :].reshape(-1))
        per_horizon.append({'horizon': h+1, 'rmse': rmse_h, 'mae': mae_h})
    return {'rmse': rmse, 'mae': mae, 'per_horizon': per_horizon}

def plot_losses(history, fname):
    plt.figure(figsize=(6,4))
    plt.plot(history['train_loss'], label='train')
    plt.plot(history['val_loss'], label='val')
    plt.xlabel('epoch')
    plt.ylabel('MSE loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()

def plot_sample_prediction(time_index, true_seq, pred_seq, feature=0, fname='sample_predictions.png'):
    plt.figure(figsize=(10,4))
    if hasattr(time_index, '__len__') and len(time_index) >= true_seq.shape[0]:
        x = time_index[-true_seq.shape[0]:]
        plt.plot(x, true_seq[:, feature], label='true')
        plt.plot(x, pred_seq[:, feature], label='pred')
        plt.xlabel('time')
    else:
        h = np.arange(true_seq.shape[0])
        plt.plot(h, true_seq[:, feature], label='true')
        plt.plot(h, pred_seq[:, feature], label='pred')
        plt.xlabel('horizon step')
    plt.legend()
    plt.title(f'Sample Forecast - feature {feature}')
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()

def visualize_attention_weights(attn_weights, savefile='attn_heatmap.png'):
    arr = attn_weights
    if arr.ndim == 3:
        avg = arr.mean(axis=0)
    else:
        avg = arr
    plt.figure(figsize=(10,4))
    if _HAS_SNS:
        sns.heatmap(avg, cmap='viridis')
    else:
        plt.imshow(avg, aspect='auto')
        plt.colorbar()
    plt.xlabel('encoder timestep')
    plt.ylabel('decoder timestep')
    plt.title('Average Attention Weights')
    plt.tight_layout()
    plt.savefig(savefile)
    plt.close()

def persistence_baseline(X_windows, horizon):
    last = X_windows[:, -1, :]
    return np.repeat(last[:, None, :], horizon, axis=1)

def moving_average_baseline(X_windows, horizon, window=12):
    w = min(window, X_windows.shape[1])
    avg = X_windows[:, -w:, :].mean(axis=1)
    return np.repeat(avg[:, None, :], horizon, axis=1)

def auto_arima_forecast_feature(train_series, n_periods):
    if not _HAS_PMD:
        raise RuntimeError("pmdarima not available")
    model = pm.auto_arima(train_series, error_action='ignore', suppress_warnings=True)
    return model.predict(n_periods=n_periods)

def train_attention(model, train_loader, val_loader, cfg):
    model.to(cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.MSELoss()
    best_val = float('inf')
    best_epoch = -1
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(cfg.num_epochs):
        model.train()
        train_running = 0.0
        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)
            optimizer.zero_grad()
            preds, _ = model(xb, tgt_steps=yb.shape[1])
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_running += loss.item() * xb.size(0)
        train_loss = train_running / len(train_loader.dataset)

        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(cfg.device)
                yb = yb.to(cfg.device)
                preds, _ = model(xb, tgt_steps=yb.shape[1])
                val_running += criterion(preds, yb).item() * xb.size(0)
        val_loss = val_running / len(val_loader.dataset)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        print(f"[Attention] Epoch {epoch+1}/{cfg.num_epochs} - train_loss: {train_loss:.6f} val_loss: {val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), cfg.model_save)
        if epoch - best_epoch > cfg.patience:
            print("[Attention] Early stopping triggered")
            break

    print(f"[Attention] Best val loss {best_val:.6f} at epoch {best_epoch+1}")
    return history

def main():
    print("Device:", cfg.device)
    print("Generating synthetic dataset...")
    df = generate_synthetic_multivariate(cfg.n_timesteps, cfg.n_features)
    X, y = create_windows(df, cfg.input_window, cfg.output_horizon)
    n_samples = X.shape[0]
    print(f"Total windows: {n_samples}")
    idx_train = int(0.70 * n_samples)
    idx_val = int(0.85 * n_samples)
    X_train, y_train = X[:idx_train], y[:idx_train]
    X_val, y_val = X[idx_train:idx_val], y[idx_train:idx_val]
    X_test, y_test = X[idx_val:], y[idx_val:]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, cfg.n_features))
    X_train_s = scale_windows(scaler, X_train)
    X_val_s = scale_windows(scaler, X_val)
    X_test_s = scale_windows(scaler, X_test)
    y_train_s = scale_windows(scaler, y_train)
    y_val_s = scale_windows(scaler, y_val)
    y_test_s = scale_windows(scaler, y_test)
    train_ds = TimeSeriesDataset(X_train_s, y_train_s)
    val_ds = TimeSeriesDataset(X_val_s, y_val_s)
    test_ds = TimeSeriesDataset(X_test_s, y_test_s)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    attn_model = Seq2SeqAttentionModel(input_size=cfg.n_features, output_size=cfg.n_features,
                                       hidden_size=cfg.hidden_size, num_layers=cfg.num_layers,
                                       dropout=cfg.dropout, attn_dim=cfg.attn_dim)
    lstm_model = LSTMForecast(input_size=cfg.n_features, hidden_size=cfg.hidden_size,
                              num_layers=cfg.num_layers, output_horizon=cfg.output_horizon,
                              dropout=cfg.dropout)
    print("Training attention model...")
    history = train_attention(attn_model, train_loader, val_loader, cfg)
    plot_losses(history, os.path.join(cfg.results_dir, 'loss_curve.png'))
    if os.path.exists(cfg.model_save):
        attn_model.load_state_dict(torch.load(cfg.model_save, map_location=cfg.device))
    attn_model.to(cfg.device).eval()
    print("Evaluating attention model on test set...")
    y_true_list, y_pred_attn_list, attn_list = [], [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(cfg.device)
            preds, attn_weights = attn_model(xb, tgt_steps=yb.shape[1])
            y_true_list.append(yb.cpu().numpy())
            y_pred_attn_list.append(preds.cpu().numpy())
            attn_list.append(attn_weights.cpu().numpy())
    y_true = np.concatenate(y_true_list, axis=0)
    y_pred_attn = np.concatenate(y_pred_attn_list, axis=0)
    attn_all = np.concatenate(attn_list, axis=0)
    y_true_inv = inv_scale_windows(scaler, y_true)
    y_pred_attn_inv = inv_scale_windows(scaler, y_pred_attn)
    metrics_attn = evaluate_predictions(y_true_inv, y_pred_attn_inv)
    print("Attention model metrics (overall):", {'rmse': metrics_attn['rmse'], 'mae': metrics_attn['mae']})
    for item in metrics_attn['per_horizon']:
        print(f"  horizon {item['horizon']:2d} - RMSE: {item['rmse']:.4f}, MAE: {item['mae']:.4f}")
    print("Training LSTM baseline (10 epochs for fast baseline)...")
    lstm_model.to(cfg.device)
    opt = optim.Adam(lstm_model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()
    for epoch in range(10):
        lstm_model.train()
        run = 0.0
        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)
            opt.zero_grad()
            preds = lstm_model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lstm_model.parameters(), 5.0)
            opt.step()
            run += loss.item() * xb.size(0)
        print(f"[LSTM] Epoch {epoch+1}/10 - loss: {run/len(train_loader.dataset):.6f}")
    print("Evaluating LSTM baseline on test set...")
    lstm_model.eval()
    y_pred_lstm_list = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(cfg.device)
            preds = lstm_model(xb)
            y_pred_lstm_list.append(preds.cpu().numpy())
    y_pred_lstm = np.concatenate(y_pred_lstm_list, axis=0)
    y_pred_lstm_inv = inv_scale_windows(scaler, y_pred_lstm)
    metrics_lstm = evaluate_predictions(y_true_inv, y_pred_lstm_inv)
    print("LSTM baseline metrics (overall):", {'rmse': metrics_lstm['rmse'], 'mae': metrics_lstm['mae']})
    print("Computing persistence & moving-average baselines...")
    pers_pred = persistence_baseline(X_test_s, cfg.output_horizon)
    pers_pred_inv = inv_scale_windows(scaler, pers_pred)
    metrics_pers = evaluate_predictions(y_true_inv, pers_pred_inv)
    ma_pred = moving_average_baseline(X_test_s, cfg.output_horizon, window=12)
    ma_pred_inv = inv_scale_windows(scaler, ma_pred)
    metrics_ma = evaluate_predictions(y_true_inv, ma_pred_inv)
    print("Persistence metrics:", {'rmse': metrics_pers['rmse'], 'mae': metrics_pers['mae']})
    print("Moving-average metrics:", {'rmse': metrics_ma['rmse'], 'mae': metrics_ma['mae']})
    metrics_arima = None
    if _HAS_PMD:
        try:
            arima_preds = []
            for feat in range(cfg.n_features):
                ts_train = df.iloc[:idx_val + cfg.input_window, feat].values
                fc = auto_arima_forecast_feature(ts_train, cfg.output_horizon)
                arima_preds.append(fc)
            arima_preds = np.stack(arima_preds, axis=-1)
            arima_preds_full = np.repeat(arima_preds[None, :, :], y_test.shape[0], axis=0)
            metrics_arima = evaluate_predictions(y_true_inv, arima_preds_full)
            print("Auto-ARIMA metrics (approx):", {'rmse': metrics_arima['rmse'], 'mae': metrics_arima['mae']})
        except Exception as e:
            print("Auto-ARIMA failed:", e)
    np.save(os.path.join(cfg.results_dir, 'y_true_test.npy'), y_true_inv)
    np.save(os.path.join(cfg.results_dir, 'y_pred_attn.npy'), y_pred_attn_inv)
    np.save(os.path.join(cfg.results_dir, 'y_pred_lstm.npy'), y_pred_lstm_inv)
    np.save(os.path.join(cfg.results_dir, 'attn_weights.npy'), attn_all)
    sample_idx = 0
    plot_time_index = df.index
    plot_sample_prediction(plot_time_index, y_true_inv[sample_idx], y_pred_attn_inv[sample_idx],
                           feature=0, fname=os.path.join(cfg.results_dir, 'sample_predictions.png'))
    avg_attn = attn_all.mean(axis=0)
    visualize_attention_weights(avg_attn, savefile=os.path.join(cfg.results_dir, 'attn_heatmap.png'))
    with open(os.path.join(cfg.results_dir, 'metrics_summary.txt'), 'w') as f:
        f.write("=== Metrics Summary ===\n\n")
        f.write("Attention model (overall): RMSE={:.6f}, MAE={:.6f}\n".format(metrics_attn['rmse'], metrics_attn['mae']))
        f.write("LSTM baseline (overall): RMSE={:.6f}, MAE={:.6f}\n".format(metrics_lstm['rmse'], metrics_lstm['mae']))
        f.write("Persistence baseline (overall): RMSE={:.6f}, MAE={:.6f}\n".format(metrics_pers['rmse'], metrics_pers['mae']))
        f.write("Moving-average baseline (overall): RMSE={:.6f}, MAE={:.6f}\n".format(metrics_ma['rmse'], metrics_ma['mae']))
        if metrics_arima:
            f.write("Auto-ARIMA (approx): RMSE={:.6f}, MAE={:.6f}\n".format(metrics_arima['rmse'], metrics_arima['mae']))
        f.write("\nPer-horizon (attention model):\n")
        for item in metrics_attn['per_horizon']:
            f.write(" horizon {} - RMSE {:.6f}, MAE {:.6f}\n".format(item['horizon'], item['rmse'], item['mae']))
    print("Artifacts saved in:", cfg.results_dir)
    print("Finish.")

if __name__ == '__main__':
    main()
