import numpy as np


class Perceptron:
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta  # 学習率
        self.n_iter = n_iter  # エポック数
        self.random_state = random_state

    def fit(self, X, y):
        """訓練データに適合させるメインの処理。ここの処理の流れに注目!"""

        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b_ = np.float64(0.0)
        self.errors_ = []

        """Perceptronの学習では、各エポックで各サンプルに対して重みを更新する。"""
        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w_ += update * xi
                self.b_ += update
                errors += int(update != 0.0)  # 誤差を追加

        self.errors_.append(errors)

        return self

    def net_input(self, X):
        """総入力を計算"""
        return np.dot(X, self.w_) + self.b_

    def predict(self, X):
        """クラスラベルの予測"""
        return np.where(self.net_input(X) >= 0.0, 1, -1)
