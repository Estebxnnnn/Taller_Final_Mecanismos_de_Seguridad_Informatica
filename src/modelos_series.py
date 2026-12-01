"""
modelos_series.py - Modelos de series temporales para el módulo de pronóstico.

* ARIMA: usa statsmodels (SARIMAX) si está instalado. Si no, usa una
  implementación propia en NumPy del estimador de Hannan-Rissanen para
  ARIMA(p,d,q) con término autorregresivo estacional opcional (lag 24 h),
  con selección de orden por AIC.
* LSTM: usa TensorFlow/Keras (una capa oculta, Sección V-F) si está
  instalado. Si no, usa una LSTM de una capa implementada en NumPy con
  retropropagación en el tiempo (BPTT) y optimizador Adam.

Ambas variantes exponen la misma interfaz: fit(serie) / pronosticar(h).
"""
import numpy as np

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa
    HAY_STATSMODELS = True
except ImportError:
    HAY_STATSMODELS = False

try:
    from tensorflow import keras  # noqa
    HAY_KERAS = True
except ImportError:
    HAY_KERAS = False


# =============================================================== ARIMA
class ARIMA:
    def __init__(self, p=2, d=0, q=1, estacional=24):
        self.p, self.d, self.q, self.s = p, d, q, estacional
        self.backend = "statsmodels" if HAY_STATSMODELS else "numpy (Hannan-Rissanen)"

    # ---- implementación NumPy
    def _lags(self):
        lags = list(range(1, self.p + 1))
        if self.s:
            lags.append(self.s)
        return lags

    def fit(self, y):
        y = np.asarray(y, float)
        self.y_orig = y.copy()
        if HAY_STATSMODELS:
            self.m = SARIMAX(y, order=(self.p, self.d, self.q),
                             seasonal_order=(1, 0, 0, self.s) if self.s else (0, 0, 0, 0),
                             trend="c").fit(disp=False)
            self.aic = self.m.aic
            return self
        z = np.diff(y, n=self.d) if self.d else y.copy()
        self.mu = z.mean()
        z = z - self.mu
        # Etapa 1: AR largo para estimar las innovaciones
        L = max(self._lags()) + 12
        Xl = np.column_stack([z[L - k:len(z) - k] for k in range(1, L + 1)])
        b, *_ = np.linalg.lstsq(Xl, z[L:], rcond=None)
        e = np.zeros_like(z)
        e[L:] = z[L:] - Xl @ b
        # Etapa 2: regresión sobre lags de z y de e
        lags, m0 = self._lags(), max(self._lags() + [self.q]) + L
        cols = [z[m0 - k:len(z) - k] for k in lags] + [e[m0 - k:len(z) - k] for k in range(1, self.q + 1)]
        X = np.column_stack(cols)
        self.coef, *_ = np.linalg.lstsq(X, z[m0:], rcond=None)
        res = z[m0:] - X @ self.coef
        self.sigma2 = res.var()
        n, k = len(res), len(self.coef) + 1
        self.aic = n * np.log(self.sigma2 + 1e-12) + 2 * k
        self.z, self.e = z, np.concatenate([e[:m0], res])
        return self

    def pronosticar(self, h):
        if HAY_STATSMODELS:
            return np.clip(self.m.forecast(h), 0, None)
        z, e = list(self.z), list(self.e)
        lags = self._lags()
        for _ in range(h):
            x = [z[-k] for k in lags] + [e[-k] for k in range(1, self.q + 1)]
            z.append(float(np.dot(self.coef, x)))
            e.append(0.0)
        f = np.array(z[-h:]) + self.mu
        if self.d:
            f = self.y_orig[-1] + np.cumsum(f)
        return np.clip(f, 0, None)

    @classmethod
    def seleccionar(cls, y, grid_p=(1, 2, 3), grid_q=(0, 1, 2), grid_s=(0, 24)):
        mejor = None
        for p in grid_p:
            for q in grid_q:
                for s in grid_s:
                    try:
                        m = cls(p, 0, q, s).fit(y)
                    except Exception:
                        continue
                    if mejor is None or m.aic < mejor.aic:
                        mejor = m
        return mejor

    def __repr__(self):
        est = f"x(1,0,0)[{self.s}]" if self.s else ""
        return f"ARIMA({self.p},{self.d},{self.q}){est}"


# =============================================================== LSTM (NumPy)
def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class LSTMNumpy:
    """LSTM de una capa + capa densa lineal. Entrenamiento con BPTT + Adam."""

    def __init__(self, n_in, n_h=16, semilla=0):
        r = np.random.default_rng(semilla)
        s = 1 / np.sqrt(n_in + n_h)
        self.W = r.normal(0, s, (4 * n_h, n_in + n_h))
        self.b = np.zeros(4 * n_h); self.b[n_h:2 * n_h] = 1.0     # sesgo de olvido
        self.V = r.normal(0, 1 / np.sqrt(n_h), (1, n_h)); self.c = np.zeros(1)
        self.n_h = n_h
        self.params = [self.W, self.b, self.V, self.c]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def _forward(self, X):                       # X: (B, T, n_in)
        B, T, _ = X.shape
        H = self.n_h
        h, c = np.zeros((B, H)), np.zeros((B, H))
        cache = []
        for t in range(T):
            xh = np.concatenate([X[:, t], h], 1)
            a = xh @ self.W.T + self.b
            i, f, o, g = _sig(a[:, :H]), _sig(a[:, H:2*H]), _sig(a[:, 2*H:3*H]), np.tanh(a[:, 3*H:])
            c_prev = c
            c = f * c + i * g
            h = o * np.tanh(c)
            cache.append((xh, i, f, o, g, c_prev, c))
        y = h @ self.V.T + self.c
        return y[:, 0], h, cache

    def predecir(self, X):
        return self._forward(X)[0]

    def _paso(self, X, y, lr):
        B = len(X)
        yhat, h, cache = self._forward(X)
        dy = (2 * (yhat - y) / B)[:, None]
        gV, gc = dy.T @ h, dy.sum(0)
        dh, dc = dy @ self.V, np.zeros_like(h)
        gW, gb = np.zeros_like(self.W), np.zeros_like(self.b)
        H = self.n_h
        for xh, i, f, o, g, c_prev, c in reversed(cache):
            tc = np.tanh(c)
            do = dh * tc
            dc = dc + dh * o * (1 - tc ** 2)
            di, df, dg = dc * g, dc * c_prev, dc * i
            da = np.concatenate([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - g ** 2)], 1)
            gW += da.T @ xh; gb += da.sum(0)
            dxh = da @ self.W
            dh = dxh[:, -H:]
            dc = dc * f
        grads = [gW, gb, gV, gc]
        norma = np.sqrt(sum((g_ ** 2).sum() for g_ in grads))
        if norma > 5:
            grads = [g_ * 5 / norma for g_ in grads]
        self.t += 1
        for k, (p, g_) in enumerate(zip(self.params, grads)):
            self.m[k] = 0.9 * self.m[k] + 0.1 * g_
            self.v[k] = 0.999 * self.v[k] + 0.001 * g_ ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t); vh = self.v[k] / (1 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
        return float(((yhat - y) ** 2).mean())

    def fit(self, X, y, epocas=60, lote=32, lr=0.005, semilla=0):
        r = np.random.default_rng(semilla)
        hist = []
        for _ in range(epocas):
            idx = r.permutation(len(X))
            perd = [self._paso(X[idx[k:k + lote]], y[idx[k:k + lote]], lr) for k in range(0, len(X), lote)]
            hist.append(np.mean(perd))
        return hist


class PronosticadorLSTM:
    """Ventana de 24 h de conteos + codificación cíclica de hora/día -> siguiente hora."""
    VENTANA = 24

    def __init__(self, n_h=16, epocas=60, semilla=0):
        self.n_h, self.epocas, self.semilla = n_h, epocas, semilla
        self.backend = "keras" if HAY_KERAS else "numpy (BPTT + Adam)"

    @staticmethod
    def _calendario(idx):
        h, d = idx.hour.values, idx.day_of_week.values
        return np.column_stack([np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24), (d >= 5).astype(float)])

    def _ventanas(self, y, cal):
        W = self.VENTANA
        X = np.stack([np.column_stack([y[t-W:t], cal[t-W+1:t+1]]) for t in range(W, len(y))])
        return X, y[W:]

    def fit(self, serie):
        self.escala = max(serie.max(), 1.0)
        y = serie.values / self.escala
        cal = self._calendario(serie.index)
        X, t = self._ventanas(y, cal)
        if HAY_KERAS:
            self.m = keras.Sequential([keras.layers.Input(X.shape[1:]), keras.layers.LSTM(self.n_h),
                                       keras.layers.Dense(1)])
            self.m.compile("adam", "mse")
            self.hist = self.m.fit(X, t, epochs=self.epocas, batch_size=32, verbose=0).history["loss"]
        else:
            self.m = LSTMNumpy(X.shape[2], self.n_h, self.semilla)
            self.hist = self.m.fit(X, t, epocas=self.epocas, semilla=self.semilla)
        self.y, self.idx = y, serie.index
        return self

    def pronosticar(self, h, historia=None):
        """Pronóstico recursivo de h horas a partir de la historia dada."""
        import pandas as pd
        if historia is not None:
            y, idx = historia.values / self.escala, historia.index
        else:
            y, idx = self.y, self.idx
        futuro = pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=h, freq="h")
        todo = idx.append(futuro)
        cal = self._calendario(todo)
        y = list(y)
        n0 = len(idx)
        for k in range(h):
            t = n0 + k
            x = np.column_stack([y[t-self.VENTANA:t], cal[t-self.VENTANA+1:t+1]])[None]
            p = float(self.m.predict(x, verbose=0)[0, 0]) if HAY_KERAS else float(self.m.predecir(x)[0])
            y.append(max(p, 0.0))
        return np.array(y[-h:]) * self.escala
