import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from datetime import datetime


# ============================================================
# 1) DATA LOADING + FEATURE ENGINEERING (shared by all models)
# ============================================================


class StockDataset:
    """
    Downloads stock data and builds consistent features used by all models.
    Features:
      - days (1..N within the *selected* dataset)
      - volume (scaled down)
      - returns (%)
      - yesterday_close
      - returns_lag1 (yesterday's returns)
      - volume_lag1 (yesterday's volume)
      - ma_5, ma_10 (moving averages)
      - ret_3, ret_5 (multi-day returns)
      - vol_5 (5-day volatility of returns)
      - vol_change (volume change vs yesterday)
      - range_pct (daily high-low range %)
      - prev_movement (yesterday up/down)
      - movement (classification target): 1 if Close > yesterday_close else 0
    Regression target:
      - intraday return (%) = (Close - Open) / Open * 100
        yesterday_close is excluded as a predictor -- it is irrelevant for
        predicting a return and its presence in the Close-price version caused
        the model to look artificially accurate via price autocorrelation.
    """

    def __init__(self, ticker: str, start: str, end: str):
        self.ticker = ticker
        self.start = start
        self.end = end
        self.data = None

    def download(self) -> pd.DataFrame:
        data = yf.download(self.ticker, start=self.start, end=self.end, progress=False)
        data.columns = [c[0] if isinstance(c, tuple) else c for c in data.columns]
        self.data = data
        return data

    def build_features(self) -> pd.DataFrame:
        if self.data is None:
            self.download()
        df = self.data.copy()
        df["returns"] = (df["Close"] - df["Open"]) / df["Open"] * 100.0
        df["yesterday_close"] = df["Close"].shift(1)
        # lagged features to avoid leakage (use yesterday's info to predict today)
        df["returns_lag1"] = df["returns"].shift(1)
        df["volume_lag1"] = df["Volume"].shift(1)
        # simple extra features (all based on past data)
        # shift(1) ensures the rolling window closes at yesterday, not today,
        # so today's close is not included in any predictor
        df["ma_5"] = df["Close"].rolling(window=5).mean().shift(1)
        df["ma_10"] = df["Close"].rolling(window=10).mean().shift(1)
        df["ret_3"] = df["Close"].pct_change(periods=3).shift(1) * 100.0
        df["ret_5"] = df["Close"].pct_change(periods=5).shift(1) * 100.0
        df["vol_5"] = df["returns"].rolling(window=5).std().shift(1)
        df["vol_change"] = (df["Volume"] - df["Volume"].shift(1)) / df["Volume"].shift(1)
        df["range_pct"] = (df["High"] - df["Low"]) / df["Open"] * 100.0
        df["prev_movement"] = (df["Close"].shift(1) > df["Close"].shift(2)).astype(int)
        df["movement"] = (df["Close"] > df["yesterday_close"]).astype(int)
        needed = [
            "Close",
            "Volume",
            "returns",
            "yesterday_close",
            "returns_lag1",
            "volume_lag1",
            "ma_5",
            "ma_10",
            "ret_3",
            "ret_5",
            "vol_5",
            "vol_change",
            "range_pct",
            "prev_movement",
            "movement"
        ]
        df = df.dropna(subset=needed)
        # days counter (re-indexed) - kept for plotting only
        df = df.reset_index()
        df["days"] = np.arange(1, len(df) + 1)
        return df

    def get_regression_data(self, df_features: pd.DataFrame):
        # target is today's intraday return, not close price
        # yesterday_close is intentionally omitted: it predicts price level not return,
        # and its inclusion inflated R² via autocorrelation in the close-price version
        y = df_features["returns"].to_numpy(dtype=float)
        x_prev_ret = df_features["returns_lag1"].to_numpy(dtype=float)
        x_prev_vol = (df_features["volume_lag1"].to_numpy(dtype=float) / 1e6)
        x_ma5 = df_features["ma_5"].to_numpy(dtype=float)
        x_ma10 = df_features["ma_10"].to_numpy(dtype=float)
        x_ret3 = df_features["ret_3"].to_numpy(dtype=float)
        x_ret5 = df_features["ret_5"].to_numpy(dtype=float)
        x_vol5 = df_features["vol_5"].to_numpy(dtype=float)
        x_volchg = df_features["vol_change"].to_numpy(dtype=float)
        x_range = df_features["range_pct"].to_numpy(dtype=float)
        x_prev_move = df_features["prev_movement"].to_numpy(dtype=float)
        X = np.column_stack([
            x_prev_ret,
            x_prev_vol,
            x_ma5,
            x_ma10,
            x_ret3,
            x_ret5,
            x_vol5,
            x_volchg,
            x_range,
            x_prev_move
        ])
        feature_names = [
            "returns_lag1",
            "volume_lag1_millions",
            "ma_5",
            "ma_10",
            "ret_3",
            "ret_5",
            "vol_5",
            "vol_change",
            "range_pct",
            "prev_movement"
        ]
        return X, y, feature_names, df_features

    def get_classification_data(self, df_features: pd.DataFrame):
        y = df_features["movement"].to_numpy(dtype=int)
        # use ONLY yesterday's info to predict today's movement
        x_prev_close = df_features["yesterday_close"].to_numpy(dtype=float)
        x_prev_ret = df_features["returns_lag1"].to_numpy(dtype=float)
        x_prev_vol = (df_features["volume_lag1"].to_numpy(dtype=float) / 1e6)
        x_ma5 = df_features["ma_5"].to_numpy(dtype=float)
        x_ma10 = df_features["ma_10"].to_numpy(dtype=float)
        x_ret3 = df_features["ret_3"].to_numpy(dtype=float)
        x_ret5 = df_features["ret_5"].to_numpy(dtype=float)
        x_vol5 = df_features["vol_5"].to_numpy(dtype=float)
        x_volchg = df_features["vol_change"].to_numpy(dtype=float)
        x_range = df_features["range_pct"].to_numpy(dtype=float)
        x_prev_move = df_features["prev_movement"].to_numpy(dtype=float)
        X = np.column_stack([
            x_prev_close,
            x_prev_ret,
            x_prev_vol,
            x_ma5,
            x_ma10,
            x_ret3,
            x_ret5,
            x_vol5,
            x_volchg,
            x_range,
            x_prev_move
        ])
        feature_names = [
            "yesterday_close",
            "returns_lag1",
            "volume_lag1_millions",
            "ma_5",
            "ma_10",
            "ret_3",
            "ret_5",
            "vol_5",
            "vol_change",
            "range_pct",
            "prev_movement"
        ]
        return X, y, feature_names, df_features


# ============================================================
# 2) SHARED UTILITIES (split, standardise, metrics)
# ============================================================


class DataUtils:
    @staticmethod
    def standardise_fit(X_train):
        mean = np.mean(X_train, axis=0)
        std = np.std(X_train, axis=0)
        std[std == 0] = 1.0
        return mean, std
    @staticmethod
    def standardise_apply(X, mean, std):
        return (X - mean) / std
    @staticmethod
    def mse(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        return float(np.mean((y_true - y_pred) ** 2))
    @staticmethod
    def r2(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot != 0 else 0.0
    @staticmethod
    def accuracy(y_true, y_pred_class):
        y_true = np.asarray(y_true, dtype=int)
        y_pred_class = np.asarray(y_pred_class, dtype=int)
        return float(np.mean(y_true == y_pred_class))
    @staticmethod
    def f1_score(y_true, y_pred_class):
        y_true = np.asarray(y_true, dtype=int)
        y_pred_class = np.asarray(y_pred_class, dtype=int)
        tp = np.sum((y_true == 1) & (y_pred_class == 1))
        fp = np.sum((y_true == 0) & (y_pred_class == 1))
        fn = np.sum((y_true == 1) & (y_pred_class == 0))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return float((2 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    @staticmethod
    def cumulative_walk(movement01):
        # 1 -> +1, 0 -> -1, then cumulative sum
        steps = 2 * movement01 - 1
        return np.cumsum(steps)


# ============================================================
# 3) BASE MODEL INTERFACE
# ============================================================


class BaseModel:

    def fit(self, X_train, y_train):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


# ============================================================
# 4) MULTIPLE LINEAR REGRESSION (Gradient Descent)
# ============================================================


class LinearRegressionGD(BaseModel):
    """
    y_hat = Xw + c
    using gradient descent on MSE.
    """

    def __init__(self, learning_rate=0.01, steps=2000):
        self.learning_rate = learning_rate
        self.steps = steps
        self.w = None
        self.c = 0.0

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        N, d = X_train.shape
        self.w = np.zeros(d, dtype=float)
        self.c = 0.0
        for _ in range(self.steps):
            y_pred = X_train @ self.w + self.c
            error = y_pred - y_train
            grad_w = (2.0 / N) * (X_train.T @ error)
            grad_c = (2.0 / N) * np.sum(error)
            self.w -= self.learning_rate * grad_w
            self.c -= self.learning_rate * grad_c
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w + self.c


# ============================================================
# 5) LOGISTIC REGRESSION (Gradient Descent)
# ============================================================


class LogisticRegressionGD(BaseModel):
    """
    p = sigmoid(Xw + c)
    minimise log loss with gradient descent.
    """

    def __init__(self, learning_rate=0.01, steps=3000):
        self.learning_rate = learning_rate
        self.steps = steps
        self.w = None
        self.c = 0.0
    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=int)
        N, d = X_train.shape
        self.w = np.zeros(d, dtype=float)
        self.c = 0.0
        for _ in range(self.steps):
            z = X_train @ self.w + self.c
            p = self.sigmoid(z)
            diff = (p - y_train)
            grad_w = (1.0 / N) * (X_train.T @ diff)
            grad_c = (1.0 / N) * np.sum(diff)
            self.w -= self.learning_rate * grad_w
            self.c -= self.learning_rate * grad_c
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        z = X @ self.w + self.c
        return self.sigmoid(z)

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


# ============================================================
# 6) DECISION TREE CLASSIFIER (custom)
# ============================================================


class TreeNode:

    def __init__(self, split_feature_index=None, split_threshold=None, left=None, right=None, predicted_class=None):
        self.split_feature_index = split_feature_index
        self.split_threshold = split_threshold
        self.left = left
        self.right = right
        self.predicted_class = predicted_class


class DecisionTreeClassifierCustom(BaseModel):

    def __init__(self, max_depth=5, min_samples_split=20, min_gini_decrease=1e-7):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gini_decrease = min_gini_decrease
        self.root = None
    @staticmethod
    def gini(y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return 1.0 - np.sum(p ** 2)
    @staticmethod
    def weighted_gini(y_left, y_right):
        nL, nR = len(y_left), len(y_right)
        n = nL + nR
        if n == 0:
            return 0.0
        return (nL / n) * DecisionTreeClassifierCustom.gini(y_left) + (nR / n) * DecisionTreeClassifierCustom.gini(y_right)
    @staticmethod
    def majority_class(y):
        classes, counts = np.unique(y, return_counts=True)
        return int(classes[np.argmax(counts)])

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=int)
        self.root = self._build_tree(X_train, y_train, depth=0)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row) for row in X], dtype=int)

    def _predict_one(self, x):
        node = self.root
        while node.predicted_class is None:
            if x[node.split_feature_index] <= node.split_threshold:
                node = node.left
            else:
                node = node.right
        return node.predicted_class

    def _best_split(self, X, y):
        N, d = X.shape
        parent_impurity = self.gini(y)
        best_feature = None
        best_threshold = None
        best_child_impurity = float("inf")
        for j in range(d):
            vals = X[:, j]
            unique_vals = np.unique(vals)
            if len(unique_vals) <= 1:
                continue
            unique_vals.sort()
            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
            for t in thresholds:
                left_mask = vals <= t
                right_mask = ~left_mask
                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue
                yL = y[left_mask]
                yR = y[right_mask]
                wg = self.weighted_gini(yL, yR)
                if wg < best_child_impurity:
                    best_child_impurity = wg
                    best_feature = j
                    best_threshold = float(t)
        return best_feature, best_threshold, parent_impurity, best_child_impurity

    def _build_tree(self, X, y, depth):
        if self.gini(y) == 0.0:
            return TreeNode(predicted_class=self.majority_class(y))
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return TreeNode(predicted_class=self.majority_class(y))
        feat, thr, parent_imp, child_imp = self._best_split(X, y)
        if feat is None:
            return TreeNode(predicted_class=self.majority_class(y))
        vals = X[:, feat]
        left_mask = vals <= thr
        right_mask = ~left_mask
        yL, yR = y[left_mask], y[right_mask]
        gini_decrease = parent_imp - self.weighted_gini(yL, yR)
        if gini_decrease < self.min_gini_decrease:
            return TreeNode(predicted_class=self.majority_class(y))
        left_child = self._build_tree(X[left_mask], yL, depth + 1)
        right_child = self._build_tree(X[right_mask], yR, depth + 1)
        return TreeNode(split_feature_index=feat, split_threshold=thr, left=left_child, right=right_child)


# ============================================================
# 7) PIPELINE (returns figures + metrics instead of plt.show())
# ============================================================


class StockMLPipeline:

    def __init__(self, ticker="AAPL"):
        self.ticker = ticker
    @staticmethod
    def _parse_date(s: str):
        return datetime.strptime(s, "%Y-%m-%d")

    def build_train_test_from_user_window(self, ticker: str, user_start: str, user_end: str):
        """
        User chooses [user_start, user_end] as the TEST window.
        Let T = number of trading days in that window.
        Total required ~ 5T (because test is 20%).
        Training required ~ 4T days immediately BEFORE user_start.
        """
        # Download enough history BEFORE the test window.
        # We do a generous calendar buffer; then we slice by trading days.
        start_dt = self._parse_date(user_start)
        end_dt = self._parse_date(user_end)
        if end_dt <= start_dt:
            raise ValueError("End date must be after start date.")
        # Big buffer to ensure we have enough trading days.
        # (Calendar days > trading days because weekends/holidays.)
        buffer_days = 365 * 5  # safe buffer, but we still slice properly
        download_start_dt = start_dt - pd.Timedelta(days=buffer_days)
        dataset = StockDataset(ticker, start=str(download_start_dt.date()), end=user_end)
        raw = dataset.download()
        if raw is None or len(raw) == 0:
            raise ValueError("No data downloaded. Check ticker and dates.")
        # slice out test by calendar date index
        raw = raw.copy()
        raw = raw.reset_index()
        raw["Date"] = pd.to_datetime(raw["Date"])
        raw = raw.set_index("Date")
        test_mask = (raw.index >= pd.to_datetime(user_start)) & (raw.index <= pd.to_datetime(user_end))
        test_raw = raw.loc[test_mask].copy()
        if len(test_raw) == 0:
            raise ValueError("Your chosen date range has 0 trading days (market closed / wrong dates).")
        T = len(test_raw)
        train_needed = 4 * T
        before_mask = (raw.index < pd.to_datetime(user_start))
        before_raw = raw.loc[before_mask].copy()
        if len(before_raw) == 0:
            raise ValueError("No training data exists before your chosen start date.")
        # take the last 4T trading days before test window
        train_raw = before_raw.tail(train_needed).copy()
        # combine train then test (for consistent feature engineering)
        combined = pd.concat([train_raw, test_raw], axis=0)
        # rebuild in StockDataset style
        dataset.data = combined.reset_index()
        dataset.data = dataset.data.set_index("Date")
        df_features = dataset.build_features()
        # compute split by dates in df_features (robust to dropna)
        df_features["Date"] = pd.to_datetime(df_features["Date"])
        is_test = (df_features["Date"] >= pd.to_datetime(user_start)) & (df_features["Date"] <= pd.to_datetime(user_end))
        split = int(np.where(is_test.to_numpy())[0][0])  # first test row index
        return dataset, df_features, split, T

    def figure_price_plot(self, df_features: pd.DataFrame, title: str, ticker2_df: pd.DataFrame = None, ticker2_label: str = None):
        fig = Figure(figsize=(10.8, 5.2), dpi=100)
        ax = fig.add_subplot(111)
        x = df_features["Date"]
        y = df_features["Close"]
        ax.plot(x, y, linewidth=2.0, label=f"{title}")
        if ticker2_df is not None:
            label = ticker2_label if ticker2_label else "Comparison"
            ax.plot(ticker2_df["Date"], ticker2_df["Close"], linewidth=2.0, label=label)
        ax.set_title("Stock Price Plot")
        ax.set_xlabel("Date")
        ax.set_ylabel("Close Price")
        ax.legend()
        fig.tight_layout()
        return fig

    def figure_linear_regression_test_only(self, dataset: StockDataset, df_features: pd.DataFrame, split: int):
        X, y, feature_names, df = dataset.get_regression_data(df_features)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        mean, std = DataUtils.standardise_fit(X_train)
        X_train_s = DataUtils.standardise_apply(X_train, mean, std)
        X_test_s = DataUtils.standardise_apply(X_test, mean, std)
        model = LinearRegressionGD(learning_rate=0.01, steps=2000)
        model.fit(X_train_s, y_train)
        y_pred_test = model.predict(X_test_s)
        # baseline: always predict the mean training return (naive, no market knowledge)
        baseline_pred = np.full(len(y_test), float(np.mean(y_train)))
        mse_test = DataUtils.mse(y_test, y_pred_test)
        r2_test = DataUtils.r2(y_test, y_pred_test)
        mse_baseline = DataUtils.mse(y_test, baseline_pred)
        r2_baseline = DataUtils.r2(y_test, baseline_pred)
        fig = Figure(figsize=(10.8, 5.2), dpi=100)
        ax = fig.add_subplot(111)
        x_test = df["Date"].to_numpy()[split:]
        ax.plot(x_test, y_test, marker="o", markersize=3.6, linewidth=2.0, label="Actual (test)")
        ax.plot(x_test, y_pred_test, marker="D", markersize=3.2, linewidth=2.0, label="Predicted (test)")
        ax.set_title(f"Linear Regression (returns) -- TEST ONLY ({dataset.ticker})")
        ax.set_xlabel("Date")
        ax.set_ylabel("Intraday Return (%)")
        ax.legend()
        fig.tight_layout()
        metrics = {
            "model": "Linear Regression (GD) -- target: intraday return (%)",
            "features": feature_names,
            "mse_test": mse_test,
            "r2_test": r2_test,
            "mse_baseline_mean_return": mse_baseline,
            "r2_baseline_mean_return": r2_baseline
        }
        return fig, metrics

    def figure_logistic_regression(self, dataset: StockDataset, df_features: pd.DataFrame, split: int):
        X, y, feature_names, df = dataset.get_classification_data(df_features)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        mean, std = DataUtils.standardise_fit(X_train)
        X_train_s = DataUtils.standardise_apply(X_train, mean, std)
        X_test_s = DataUtils.standardise_apply(X_test, mean, std)
        model = LogisticRegressionGD(learning_rate=0.01, steps=3000)
        model.fit(X_train_s, y_train)
        y_pred_proba = model.predict_proba(X_test_s)
        y_pred_class = (y_pred_proba >= 0.5).astype(int)
        acc = DataUtils.accuracy(y_test, y_pred_class)
        f1 = DataUtils.f1_score(y_test, y_pred_class)
        # baseline: predict no movement (0) every day
        baseline_pred = np.zeros_like(y_test)
        acc_baseline = DataUtils.accuracy(y_test, baseline_pred)
        f1_baseline = DataUtils.f1_score(y_test, baseline_pred)
        # plot: cumulative walk for movement (no probability axis)
        fig = Figure(figsize=(10.8, 5.2), dpi=100)
        ax = fig.add_subplot(111)
        dates_test = df["Date"].to_numpy()[split:]
        true_walk = DataUtils.cumulative_walk(y_test)
        pred_walk = DataUtils.cumulative_walk(y_pred_class)
        ax.plot(dates_test, true_walk, linewidth=2.2, marker="o", markersize=3.2, label="True cumulative")
        ax.plot(dates_test, pred_walk, linewidth=2.2, marker="D", markersize=3.0, label="Pred cumulative")
        wrong = (y_pred_class != y_test)
        ax.scatter(dates_test[wrong], pred_walk[wrong], marker="x", s=70, linewidths=2.0, label="Wrong days")
        ax.set_title(f"Logistic Regression -- Movement ({dataset.ticker})")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative movement")
        ax.legend(loc="best")
        fig.tight_layout()
        metrics = {
            "model": "Logistic Regression (GD)",
            "features": feature_names,
            "accuracy_test": acc,
            "f1_test": f1,
            "accuracy_baseline_no_move": acc_baseline,
            "f1_baseline_no_move": f1_baseline
        }
        return fig, metrics

    def figure_decision_tree(self, dataset: StockDataset, df_features: pd.DataFrame, split: int):
        X, y, feature_names, df = dataset.get_classification_data(df_features)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        model = DecisionTreeClassifierCustom(max_depth=5, min_samples_split=20, min_gini_decrease=1e-7)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = DataUtils.accuracy(y_test, y_pred)
        f1 = DataUtils.f1_score(y_test, y_pred)
        # baseline: predict no movement (0) every day
        baseline_pred = np.zeros_like(y_test)
        acc_baseline = DataUtils.accuracy(y_test, baseline_pred)
        f1_baseline = DataUtils.f1_score(y_test, baseline_pred)
        fig = Figure(figsize=(10.8, 5.2), dpi=100)
        ax = fig.add_subplot(111)
        dates_test = df["Date"].to_numpy()[split:]
        true_walk = DataUtils.cumulative_walk(y_test)
        pred_walk = DataUtils.cumulative_walk(y_pred)
        ax.plot(dates_test, true_walk, linewidth=2.2, marker="o", markersize=3.2, label="True cumulative")
        ax.plot(dates_test, pred_walk, linewidth=2.2, marker="D", markersize=3.0, label="Pred cumulative")
        wrong = (y_pred != y_test)
        ax.scatter(dates_test[wrong], pred_walk[wrong], marker="x", s=70, linewidths=2.0, label="Wrong days")
        ax.set_title(f"Decision Tree -- Movement ({dataset.ticker})")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative movement")
        ax.legend()
        fig.tight_layout()
        metrics = {
            "model": "Decision Tree (custom)",
            "features": feature_names,
            "accuracy_test": acc,
            "f1_test": f1,
            "accuracy_baseline_no_move": acc_baseline,
            "f1_baseline_no_move": f1_baseline
        }
        return fig, metrics

    def figure_compare_classifiers(self, dataset: StockDataset, df_features: pd.DataFrame, split: int):
        X, y, feature_names, df = dataset.get_classification_data(df_features)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        # logistic regression (standardized)
        mean, std = DataUtils.standardise_fit(X_train)
        X_train_s = DataUtils.standardise_apply(X_train, mean, std)
        X_test_s = DataUtils.standardise_apply(X_test, mean, std)
        log_model = LogisticRegressionGD(learning_rate=0.01, steps=3000)
        log_model.fit(X_train_s, y_train)
        log_pred = log_model.predict(X_test_s)
        # decision tree (raw features)
        tree_model = DecisionTreeClassifierCustom(max_depth=5, min_samples_split=20, min_gini_decrease=1e-7)
        tree_model.fit(X_train, y_train)
        tree_pred = tree_model.predict(X_test)
        # metrics
        log_acc = DataUtils.accuracy(y_test, log_pred)
        log_f1 = DataUtils.f1_score(y_test, log_pred)
        tree_acc = DataUtils.accuracy(y_test, tree_pred)
        tree_f1 = DataUtils.f1_score(y_test, tree_pred)
        baseline_pred = np.zeros_like(y_test)
        acc_baseline = DataUtils.accuracy(y_test, baseline_pred)
        f1_baseline = DataUtils.f1_score(y_test, baseline_pred)
        # plot
        fig = Figure(figsize=(10.8, 5.2), dpi=100)
        ax = fig.add_subplot(111)
        dates_test = df["Date"].to_numpy()[split:]
        true_walk = DataUtils.cumulative_walk(y_test)
        log_walk = DataUtils.cumulative_walk(log_pred)
        tree_walk = DataUtils.cumulative_walk(tree_pred)
        ax.plot(dates_test, true_walk, linewidth=2.2, marker="o", markersize=3.0, label="True cumulative")
        ax.plot(dates_test, log_walk, linewidth=2.0, label="Logistic cumulative")
        ax.plot(dates_test, tree_walk, linewidth=2.0, label="Decision Tree cumulative")
        ax.set_title(f"Logistic vs Decision Tree -- Movement ({dataset.ticker})")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative movement")
        ax.legend()
        fig.tight_layout()
        metrics_list = [
            {
                "model": "Logistic Regression (GD)",
                "features": feature_names,
                "accuracy_test": log_acc,
                "f1_test": log_f1,
                "accuracy_baseline_no_move": acc_baseline,
                "f1_baseline_no_move": f1_baseline
            },
            {
                "model": "Decision Tree (custom)",
                "features": feature_names,
                "accuracy_test": tree_acc,
                "f1_test": tree_f1,
                "accuracy_baseline_no_move": acc_baseline,
                "f1_baseline_no_move": f1_baseline
            }
        ]
        return fig, metrics_list


# ============================================================
# 8) GUI (Tkinter) -- keeps your variable names + layout
# ============================================================


class StockPredictionApp(tk.Tk):

    def __init__(window):
        super().__init__()  # this initialises the tk.Tk parent properly
        window.title("Stock Price Prediction (Intraday Return)")
        window.geometry("1200x750")
        window.configure(bg="white")
        window.resizable(False, False)
        # variables (kept)
        window.var_ticker = tk.StringVar(value="AAPL")
        window.var_ticker_compare = tk.StringVar()
        window.var_start_date = tk.StringVar(value="2024-10-01")
        window.var_end_date = tk.StringVar(value="2025-01-01")
        window.var_graph_type = tk.StringVar(value="line")
        window.var_prediction_mode = tk.StringVar(value="most recent")
        window.model_vars = {}
        # pipeline holder
        window.pipeline = StockMLPipeline()
        # matplotlib holders
        window.fig = None
        window.canvas = None
        # layout frames
        window.create_top_frame()
        window.create_plot_frame()
        window.create_bottom_frame()

    # ----------------------------
    # Validation helpers

    # ----------------------------

    def _valid_date(window, s: str):
        try:
            datetime.strptime(s, "%Y-%m-%d")
            return True
        except Exception:
            return False

    def _get_inputs_or_error(window):
        ticker = window.var_ticker.get().strip().upper()
        start = window.var_start_date.get().strip()
        end = window.var_end_date.get().strip()
        if ticker == "":
            messagebox.showerror("Input error", "Ticker cannot be empty.")
            return None
        if not window._valid_date(start) or not window._valid_date(end):
            messagebox.showerror("Input error", "Dates must be in YYYY-MM-DD format.")
            return None
        return ticker, start, end

    # ----------------------------
    # GUI build

    # ----------------------------

    def create_top_frame(window):
        top_frame = ttk.LabelFrame(window, text="select stock and date range")
        top_frame.pack(fill=tk.X, padx=10, pady=8)
        ttk.Label(top_frame, text="Ticker:").grid(row=0, column=0, padx=5, pady=5, sticky='e')
        ttk.Entry(top_frame, textvariable=window.var_ticker, width=10).grid(row=0, column=1, padx=5, pady=5)
        ttk.Label(top_frame, text="From").grid(row=0, column=2, padx=5, pady=5, sticky='e')
        ttk.Entry(top_frame, textvariable=window.var_start_date, width=12).grid(row=0, column=3, padx=5, pady=5)
        ttk.Label(top_frame, text="To").grid(row=0, column=4, padx=5, pady=5, sticky='e')
        ttk.Entry(top_frame, textvariable=window.var_end_date, width=12).grid(row=0, column=5, padx=5, pady=5)
        ttk.Label(top_frame, text="Graph Type:").grid(row=0, column=6, padx=5, pady=5, sticky='e')
        graph_options = ["line"]  # keep simple for NEA; candlestick needs extra handling
        ttk.Combobox(
            top_frame,
            textvariable=window.var_graph_type,
            values=graph_options,
            state="readonly",
            width=15
        ).grid(row=0, column=7, padx=5, pady=5)
        ttk.Button(top_frame, text="Plot Graph", command=window.on_plot_graph).grid(row=0, column=8, padx=10, pady=5)
        ttk.Button(top_frame, text="Run Selected Models", command=window.on_run_models).grid(row=0, column=9, padx=10, pady=5)

    def create_plot_frame(window):
        window.plot_frame = ttk.LabelFrame(window, text="Stock Price Plot")
        window.plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
        # placeholder message
        window.plot_placeholder = ttk.Label(window.plot_frame, text="Your graph will appear here.", anchor="center")
        window.plot_placeholder.pack(fill=tk.BOTH, expand=True)

    def create_bottom_frame(window):
        bottom_frame = ttk.Frame(window)
        bottom_frame.pack(fill=tk.X, expand=True, padx=10, pady=8)
        # LEFT - ML MODELS
        ml_frame = ttk.LabelFrame(bottom_frame, text="Machine Learning Models")
        ml_frame.grid(row=0, column=0, padx=10, pady=5, sticky='n')
        ml_options = ["Linear Regression", "Decision Tree", "Logistic Regression"]
        for model in ml_options:
            var = tk.BooleanVar(value=False)
            ttk.Checkbutton(ml_frame, text=model, variable=var).pack(anchor='w', padx=5, pady=2)
            window.model_vars[model] = var
        # MIDDLE - ADVANCED FEATURES SUMMARY
        summary_frame = ttk.LabelFrame(bottom_frame, text="Feature Summary (Simple)")
        summary_frame.grid(row=0, column=1, padx=15, pady=5, sticky='n')
        window.summary_text = tk.Text(summary_frame, width=30, height=7, wrap="word")
        window.summary_text.pack(padx=6, pady=6)
        window.summary_text.insert(tk.END, "Select a ticker and date range, then plot to see summary.")
        window.summary_text.config(state="disabled")
        # RIGHT - COMPARISONS
        compare_frame = ttk.LabelFrame(bottom_frame, text="Compare with another stock")
        compare_frame.grid(row=0, column=3, padx=10, pady=5, sticky='n')
        ttk.Label(compare_frame, text="Ticker 2:").grid(row=0, column=0, padx=5, pady=5, sticky='e')
        ttk.Entry(compare_frame, textvariable=window.var_ticker_compare, width=10).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(compare_frame, text="Compare", command=window.on_compare).grid(row=0, column=2, padx=5, pady=5)

    # ----------------------------
    # Plot display helper

    # ----------------------------

    def show_figure(window, fig: Figure):
        # remove placeholder
        if hasattr(window, "plot_placeholder") and window.plot_placeholder.winfo_exists():
            window.plot_placeholder.destroy()
        # clear old canvas
        if window.canvas is not None:
            window.canvas.get_tk_widget().destroy()
            window.canvas = None
        window.fig = fig
        window.canvas = FigureCanvasTkAgg(fig, master=window.plot_frame)
        window.canvas.draw()
        window.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ----------------------------
    # Metrics window

    # ----------------------------

    def show_metrics_window(window, metrics_list):
        win = tk.Toplevel(window)
        win.title("Model Metrics")
        win.geometry("650x420")
        text = tk.Text(win, wrap="word")
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        for metrics in metrics_list:
            text.insert(tk.END, f"=== {metrics.get('model', 'Model')} ===\n")
            if "features" in metrics:
                text.insert(tk.END, f"Features: {metrics['features']}\n")
            for k, v in metrics.items():
                if k in ["model", "features"]:
                    continue
                text.insert(tk.END, f"{k}: {v}\n")
            text.insert(tk.END, "\n")
        text.config(state="disabled")

    def update_summary_window(window, df_features: pd.DataFrame, start: str, end: str):
        df_features["Date"] = pd.to_datetime(df_features["Date"])
        mask = (df_features["Date"] >= pd.to_datetime(start)) & (df_features["Date"] <= pd.to_datetime(end))
        df_range = df_features.loc[mask].copy()
        if len(df_range) == 0:
            summary = "No data in range."
        else:
            last = df_range.iloc[-1]
            trend_hint = "MA5 > MA10 (short trend up)" if last["ma_5"] > last["ma_10"] else "MA5 <= MA10 (short trend down/flat)"
            vol_avg = float(df_range["vol_5"].mean())
            vol_hint = "Volatility higher than average (more jumpy)" if last["vol_5"] > vol_avg else "Volatility lower than average (calmer)"
            summary = (
                f"Rows in range: {len(df_range)}\n"
                f"Last close: {last['Close']:.2f}\n"
                f"MA5 / MA10: {last['ma_5']:.2f} / {last['ma_10']:.2f}\n"
                f"3d / 5d return: {last['ret_3']:.2f}% / {last['ret_5']:.2f}%\n"
                f"Volatility 5d: {last['vol_5']:.2f}\n"
                f"Volume change: {last['vol_change']:.2f}\n"
                f"Range %: {last['range_pct']:.2f}\n"
                f"Prev movement: {int(last['prev_movement'])}\n"
                f"Hint: {trend_hint}\n"
                f"Hint: {vol_hint}\n"
            )
        window.summary_text.config(state="normal")
        window.summary_text.delete("1.0", tk.END)
        window.summary_text.insert(tk.END, summary)
        window.summary_text.config(state="disabled")

    # ----------------------------
    # Button actions

    # ----------------------------

    def on_plot_graph(window):
        inputs = window._get_inputs_or_error()
        if inputs is None:
            return
        ticker, start, end = inputs
        try:
            # build train/test, then plot only the selected date range
            dataset, df_features, split, T = window.pipeline.build_train_test_from_user_window(ticker, start, end)
            df_features["Date"] = pd.to_datetime(df_features["Date"])
            mask = (df_features["Date"] >= pd.to_datetime(start)) & (df_features["Date"] <= pd.to_datetime(end))
            df_range = df_features.loc[mask].copy()
            title = f"{ticker} (selected date range)"
            fig = window.pipeline.figure_price_plot(df_range, title=title)
            window.show_figure(fig)
            window.update_summary_window(df_features, start, end)
        except Exception as e:
            messagebox.showerror("Plot error", str(e))

    def on_compare(window):
        inputs = window._get_inputs_or_error()
        if inputs is None:
            return
        ticker, start, end = inputs
        ticker2 = window.var_ticker_compare.get().strip().upper()
        if ticker2 == "":
            messagebox.showerror("Input error", "Ticker 2 cannot be empty.")
            return
        try:
            dataset1, df1, split1, T1 = window.pipeline.build_train_test_from_user_window(ticker, start, end)
            dataset2, df2, split2, T2 = window.pipeline.build_train_test_from_user_window(ticker2, start, end)
            title = f"{ticker} vs {ticker2}"
            df1["Date"] = pd.to_datetime(df1["Date"])
            df2["Date"] = pd.to_datetime(df2["Date"])
            mask1 = (df1["Date"] >= pd.to_datetime(start)) & (df1["Date"] <= pd.to_datetime(end))
            mask2 = (df2["Date"] >= pd.to_datetime(start)) & (df2["Date"] <= pd.to_datetime(end))
            fig = window.pipeline.figure_price_plot(
                df1.loc[mask1].copy(),
                title=title,
                ticker2_df=df2.loc[mask2].copy(),
                ticker2_label=ticker2
            )
            window.show_figure(fig)
        except Exception as e:
            messagebox.showerror("Compare error", str(e))

    def on_run_models(window):
        inputs = window._get_inputs_or_error()
        if inputs is None:
            return
        ticker, start, end = inputs
        chosen = [name for name, var in window.model_vars.items() if var.get()]
        if len(chosen) == 0:
            messagebox.showwarning("No models selected", "Tick at least one model.")
            return
        try:
            dataset, df_features, split, T = window.pipeline.build_train_test_from_user_window(ticker, start, end)
            # run chosen models, show combined plot when possible, and metrics in window
            metrics_list = []
            last_fig = None
            has_log = "Logistic Regression" in chosen
            has_tree = "Decision Tree" in chosen
            has_linear = "Linear Regression" in chosen
            if (has_log and has_tree):
                fig, compare_metrics = window.pipeline.figure_compare_classifiers(dataset, df_features, split)
                last_fig = fig
                metrics_list.extend(compare_metrics)
            if has_linear and (has_log or has_tree):
                messagebox.showwarning(
                    "Model compare",
                    "Linear Regression uses a different target/plot and cannot be compared on the same graph. "
                    "It will still run, but only the classification models are plotted together."
                )
            for model_name in chosen:
                if model_name == "Linear Regression":
                    fig, metrics = window.pipeline.figure_linear_regression_test_only(dataset, df_features, split)
                    if not (has_log and has_tree):
                        last_fig = fig
                    metrics_list.append(metrics)
                elif model_name == "Logistic Regression":
                    if not (has_log and has_tree):
                        fig, metrics = window.pipeline.figure_logistic_regression(dataset, df_features, split)
                        last_fig = fig
                        metrics_list.append(metrics)
                elif model_name == "Decision Tree":
                    if not (has_log and has_tree):
                        fig, metrics = window.pipeline.figure_decision_tree(dataset, df_features, split)
                        last_fig = fig
                        metrics_list.append(metrics)
            if last_fig is not None:
                window.show_figure(last_fig)
            window.update_summary_window(df_features, start, end)
            window.show_metrics_window(metrics_list)
        except Exception as e:
            messagebox.showerror("Run error", str(e))
if __name__ == "__main__":
    app = StockPredictionApp()
    app.mainloop()