import numpy as np
import pandas as pd
import streamlit as st
import flwr as fl
from flwr.server.strategy.aggregate import aggregate

st.set_page_config(page_title="IoT-FedGuard", page_icon="📡", layout="wide")

FEATURES = ["paket/detik", "ukuran paket", "IP tujuan unik", "port tujuan unik",
            "rasio upload", "query DNS", "rasio SYN", "variasi jeda paket"]

# Profil trafik normal tiap jenis perangkat (skala log)
DEVICES = {
    "Kamera pintar":    [3.5, 6.5, 1.0, 0.7, 1.5, 1.0, 0.3, 1.0],
    "Termostat":        [0.5, 4.5, 0.7, 0.5, 0.2, 0.7, 0.2, 2.0],
    "Smart plug":       [1.0, 4.0, 0.5, 0.4, 0.3, 0.5, 0.2, 1.8],
    "Asisten suara":    [2.5, 5.5, 1.5, 0.9, 0.8, 2.0, 0.4, 1.2],
}
DEVICE_NAMES = list(DEVICES)

# Pergeseran trafik saat perangkat terinfeksi
ATTACKS = {
    "Botnet scan":  [0.8, 0.0, 1.8, 1.6, 0.0, 0.3, 1.0, 0.2],
    "DDoS flood":   [2.0, -0.5, 0.5, 0.3, 1.2, 0.0, 1.2, 0.5],
}


def generate(device, n, attack_frac, attack, rng):
    base = np.array(DEVICES[device])
    X = base + rng.normal(0, 0.35, (n, len(base)))
    y = (rng.random(n) < attack_frac).astype(float)
    shift = np.array(ATTACKS[attack])
    strength = rng.uniform(0.7, 1.3, (n, 1))
    X += y[:, None] * strength * shift
    return X, y


def scaler():
    rng = np.random.default_rng(0)
    ref = np.vstack([generate(d, 300, 0.0, "Botnet scan", rng)[0] for d in DEVICE_NAMES])
    return ref.mean(0), ref.std(0)


MU, SD = scaler()


def norm(X):
    return (X - MU) / SD


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train(w, b, X, y, epochs, lr=0.1):
    for _ in range(epochs):
        g = sigmoid(X @ w + b) - y
        w = w - lr * (X.T @ g) / len(y)
        b = b - lr * np.array([g.mean()])
    return w, b


def accuracy(w, b, X, y):
    return float(((sigmoid(X @ w + b) > 0.5) == y).mean())


class IoTClient(fl.client.NumPyClient):
    """Satu lokasi/gateway IoT dengan trafik privat."""

    def __init__(self, X, y, epochs, noise, clip):
        self.X, self.y = X, y
        self.epochs, self.noise, self.clip = epochs, noise, clip
        self.rng = np.random.default_rng()

    def get_parameters(self, config):
        return [np.zeros(self.X.shape[1]), np.zeros(1)]

    def fit(self, parameters, config):
        w0, b0 = parameters
        w, b = train(w0.copy(), b0.copy(), self.X, self.y, self.epochs)
        delta = np.concatenate([w - w0, b - b0])
        n = np.linalg.norm(delta)
        if n > self.clip:
            delta *= self.clip / n
        if self.noise > 0:
            delta += self.rng.normal(0, self.noise * self.clip, delta.shape)
        return [w0 + delta[:-1], b0 + delta[-1:]], len(self.y), {}

    def evaluate(self, parameters, config):
        w, b = parameters
        return 0.0, len(self.y), {"accuracy": accuracy(w, b, self.X, self.y)}


st.title("📡 IoT-FedGuard")
st.caption("Banyak lokasi IoT melatih detektor serangan bersama (Flower) tanpa membagikan log trafik mentah.")

with st.sidebar:
    st.header("Pengaturan")
    n_clients = st.slider("Jumlah lokasi (klien)", 4, 12, 8)
    attack = st.selectbox("Jenis serangan", list(ATTACKS))
    blind = st.slider("% lokasi yang TIDAK pernah kena serangan", 0, 75, 50, 25)
    rounds = st.slider("Ronde federated", 1, 30, 15)
    epochs = st.slider("Epoch lokal / ronde", 1, 10, 5)
    noise = st.slider("Noise privasi (σ)", 0.0, 2.0, 0.0, 0.05)
    clip = st.slider("Clipping norm", 0.1, 5.0, 1.0)
    run = st.button("▶️ Jalankan simulasi", type="primary")

if run:
    rng = np.random.default_rng(7)
    n_blind = int(round(n_clients * blind / 100))
    blind_ids = set(rng.choice(n_clients, n_blind, replace=False).tolist())

    clients, info = [], []
    for i in range(n_clients):
        dev = DEVICE_NAMES[i % len(DEVICE_NAMES)]
        frac = 0.0 if i in blind_ids else 0.35
        X, y = generate(dev, 400, frac, attack, rng)
        clients.append(IoTClient(norm(X), y, epochs, noise, clip))
        info.append((f"Lokasi {i+1}", dev, len(y), f"{y.mean():.0%}"))

    # Data uji global: tiap jenis perangkat, 50% serangan
    tests = {}
    for d in DEVICE_NAMES:
        Xt, yt = generate(d, 400, 0.5, attack, rng)
        tests[d] = (norm(Xt), yt)
    Xte = np.vstack([t[0] for t in tests.values()])
    yte = np.concatenate([t[1] for t in tests.values()])

    # Federated learning (FedAvg dari Flower)
    params = clients[0].get_parameters({})
    hist = []
    for r in range(1, rounds + 1):
        res = [c.fit(params, {})[:2] for c in clients]
        params = aggregate(res)
        hist.append({"Ronde": r, "Federated": accuracy(params[0], params[1], Xte, yte)})

    # Baseline: tiap lokasi melatih sendiri
    local = []
    for c in clients:
        w, b = train(np.zeros(8), np.zeros(1), c.X, c.y, epochs * rounds)
        local.append(accuracy(w, b, Xte, yte))

    df = pd.DataFrame(hist).set_index("Ronde")
    df["Lokal saja (rata-rata)"] = np.mean(local)

    a, b_ = st.columns(2)
    a.metric("Federated", f"{df['Federated'].iloc[-1]:.1%}")
    b_.metric("Lokal saja (rata-rata)", f"{np.mean(local):.1%}")

    st.subheader("Akurasi pada data uji global")
    st.line_chart(df)

    st.subheader("Akurasi model federated per jenis perangkat")
    st.dataframe(pd.DataFrame({
        "Perangkat": DEVICE_NAMES,
        "Akurasi": [f"{accuracy(params[0], params[1], *tests[d]):.1%}" for d in DEVICE_NAMES],
    }), hide_index=True)

    st.subheader("Data tiap lokasi")
    st.dataframe(pd.DataFrame({
        "Lokasi": [i[0] for i in info], "Perangkat": [i[1] for i in info],
        "Sampel": [i[2] for i in info], "% serangan": [i[3] for i in info],
        "Akurasi lokal saja": [f"{a:.1%}" for a in local],
    }), hide_index=True)

    st.info("Lokasi yang tidak pernah kena serangan tidak bisa mengenali serangan sendiri. "
            "Lewat federated learning, mereka tetap terlindungi berkat pengalaman lokasi lain.")
else:
    st.write("Atur parameter di sidebar, lalu tekan **Jalankan simulasi**.")
