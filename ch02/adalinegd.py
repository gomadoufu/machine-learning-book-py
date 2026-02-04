import numpy as np


class AdalineGD:
    """ADAptive LInear NEuron 分類器"""

    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta  # 学習率
        self.n_iter = n_iter  # エポック数
        self.random_state = random_state

    def fit(self, X, y):
        """訓練データに適合させるメインの処理。ここの処理の流れに注目!"""
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b_ = np.float64(0.0)
        self.losses_ = []

        """Adalineの学習では、各エポックで全サンプルに対して重みを更新する。"""
        for i in range(self.n_iter):
            net_input = self.net_input(X)
            output = self.activation(net_input)
            errors = y - output
            self.w_ += self.eta * 2.0 * X.T.dot(errors) / X.shape[0]
            self.b_ += self.eta * 2.0 * errors.mean()
            loss = (errors**2).mean()
            self.losses_.append(loss)
        return self

    def net_input(self, X):
        """総入力を計算"""
        return np.dot(X, self.w_) + self.b_

    def activation(self, X):
        """活性化関数。adlineの場合は概念的なものであり、恒等関数としている"""
        return X

    def predict(self, X):
        """クラスラベルの予測"""
        return np.where(self.net_input(X) >= 0.0, 1, -1)
