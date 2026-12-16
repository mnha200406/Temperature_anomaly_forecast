
import numpy as np


class RidgeRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.mean = None
        self.std = None
        self.w = None

    # Lay tham so de sklearn.clone() co the sao chep mo hinh
    def get_params(self, deep=True):
        return {
            "alpha": self.alpha
        }

    def fit(self, X, y):
        # Chuyen du lieu thanh NumPy array
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        # Chuan hoa dac trung
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        # Tranh chia cho 0
        self.std[self.std == 0] = 1.0

        X = (X - self.mean) / self.std

        # Them cot bias = 1
        X = np.c_[np.ones(X.shape[0]), X]

        # Tao ma tran don vi
        I = np.eye(X.shape[1])

        # Khong phat he so bias
        I[0, 0] = 0

        # Tinh trong so theo cong thuc Ridge
        A = X.T @ X + self.alpha * I
        B = X.T @ y

        self.w = np.linalg.solve(A, B)

        return self

    def predict(self, X):
        # Chuyen du lieu thanh NumPy array
        X = np.asarray(X, dtype=float)

        # Chuan hoa bang thong ke tu tap train
        X = (X - self.mean) / self.std

        # Them cot bias = 1
        X = np.c_[np.ones(X.shape[0]), X]

        # Tinh gia tri du doan
        return X @ self.w
