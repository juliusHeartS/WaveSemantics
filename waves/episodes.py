"""Detect supported Morlet episodes and measure conditional persistence."""

import numpy as np
from scipy import fft

fs = 5000
tiempo = np.arange(100) / 100
centros = np.geomspace(12, 2150, 79)
bordes = np.array([15, 25, 39, 61, 95, 145, 225, 350, 550, 900, 1400, 2100])
grupos = [
    np.where((centros >= a) & (centros < b))[0] for a, b in zip(bordes, bordes[1:])
]


def modulos_morlet(y):
    y = np.asarray(y, dtype="float64")
    espectro = fft.fft(y - y.mean(-1, keepdims=True), axis=-1)
    hz = fft.fftfreq(5000, 1 / fs)
    salida = np.empty((len(y), len(centros), 100), dtype="float32")
    for j, f in enumerate(centros):
        idx = np.where((hz > 0) & (abs(hz - f) <= 6 * f / 9))[0]
        peso = 2 * np.exp(-0.5 * ((hz[idx] - f) / (f / 9)) ** 2)
        inicio = idx[0] // 100 * 100
        largo = (idx[-1] // 100 + 1) * 100 - inicio
        bloque = np.zeros((len(y), largo), dtype="complex128")
        bloque[:, idx - inicio] = espectro[:, idx] * peso
        salida[:, j] = (
            abs(fft.ifft(bloque.reshape(len(y), -1, 100).sum(1), axis=1)) / 50
        )
    return salida


def medir_lote(y):
    amp = modulos_morlet(y)
    esc = np.std(y, axis=1)[:, None]
    activos = np.zeros((len(y), len(grupos), 100), bool)
    for j, lista in enumerate(grupos):
        for k in lista:
            f = centros[k]
            vecinos = [
                v
                for v in range(max(0, k - 9), min(len(centros), k + 10))
                if abs(v - k) >= 4
            ]
            fondo = np.median(amp[:, vecinos], axis=1)
            ridge = (amp[:, k] >= amp[:, k - 1]) & (amp[:, k] > amp[:, k + 1])
            ridge &= (amp[:, k] >= 0.04 * esc) & (amp[:, k] >= 3 * fondo) & (esc > 0)
            margen = 2 * 9 / (2 * np.pi * f)
            activos[:, j] |= ridge & (tiempo >= margen) & (tiempo <= 1 - margen)
        minimo = max(2, int(np.ceil(200 / np.sqrt(bordes[j] * bordes[j + 1]))))
        from scipy.ndimage import binary_opening

        activos[:, j] = binary_opening(
            activos[:, j], structure=np.ones((1, minimo), bool)
        )
    return activos


def reloj(ids):
    return np.random.default_rng(581).integers(24, 55, size=int(np.max(ids)) + 1)[ids]


import random

import pandas as pd
from scipy import stats

from . import WORK, N
from .data import digest, partition
from .discovery.noise_profiles import NoiseProfileConfig
from .discovery.signal_generator import generate_demo_signal

clases = ("Simultaneous", "Persistence", "Order")
bands = [f"{a}-{b}" for a, b in zip(bordes, bordes[1:])]


def discovery_family():
    cfg = NoiseProfileConfig(
        p_has_noise=0.8, p_gaussian=0.7, gaussian_std_relative=0.15
    )
    directory = WORK / "discovery"
    directory.mkdir(exist_ok=True, parents=True)
    import json

    file = directory / "signals.npy"
    split = directory / "partition.json"
    if not (file.exists() and split.exists()):
        groups = {}
        matrix = np.empty((10240, N), dtype="f")
        for i in range(len(matrix)):
            seed = 202611180000 + i
            np.random.seed(seed % 2**32)
            random.seed(seed)
            _, _, wave, m = generate_demo_signal(
                0.0, 4 * np.pi, N / (4 * np.pi), cfg, np.random.default_rng(seed)
            )
            matrix[i] = wave[:N]
            key = m["noise_profile"]["noise_type"] + "_" + m["amplitude_spline_type"]
            groups.setdefault(key, []).append(i)
        np.save(file, matrix)
        split.write_text(json.dumps(partition(groups)))
    if (
        digest(file)
        != "12601fcc13c9a37185ec3f5eaf32fa510d59216bb45683bd0ce008f99ab25026"
    ):
        raise ValueError("Check the discovery family hash and package versions.")
    return np.load(file, mmap_mode="r"), json.loads(split.read_text())


def oportunidades(estados, ids, clase, a, b):
    i = np.arange(len(ids))
    if clase == "Order":
        x = estados[:, a]
        y = estados[:, b]
        on = x[:, 30:70] & ~(x[:, 29:69] | x[:, 28:68] | x[:, 27:67])
        hay = on.any(1)
        k = 30 + on.argmax(1)
        ok = hay & ~(y[i, k - 1] | y[i, k] | y[i, k + 1])
        futuro = np.any(y[i[:, None], k[:, None] + np.arange(4, 17)], axis=1)
        pasado = np.any(y[i[:, None], k[:, None] - np.arange(4, 17)], axis=1)
        return (k, ok, ok, futuro, pasado)
    k = reloj(ids)
    x = estados[i, a, k]
    y = estados[i, b, k + (25 if clase == "Persistence" else 0)]
    return (k, x, ~x, y, y)


def contar(estados, ids, regla):
    clase, a, b = regla
    k, g, h, y, z = oportunidades(estados, ids, clase, a, b)
    return [
        int(g.sum()),
        int((g & y).sum()),
        int(h.sum()),
        int((h & z).sum()),
        int((g & y & ~z).sum()),
        int((g & ~y & z).sum()),
    ]


def efecto(c):
    n, x, m, y, *_ = c
    return x / n - y / m if n and m else np.nan


def candidatos():
    for a in range(len(grupos)):
        yield ("Persistence", a, a)
        for b in range(len(grupos)):
            if abs(a - b) >= 2:
                yield ("Simultaneous", a, b)
                yield ("Order", a, b)


def escoger(e, ids):
    mitades = np.array_split(np.random.default_rng(951).permutation(len(ids)), 2)
    registros = []
    for r in candidatos():
        c = [contar(e[i], ids[i], r) for i in mitades]
        if min((v[j] for v in c for j in (0, 2))) >= 80:
            registros.append(
                dict(regla=list(r), efectos=[efecto(v) for v in c], conteos=c)
            )
    elegidos = []
    for clase in clases:
        ordenados = sorted(
            (v for v in registros if v["regla"][0] == clase),
            key=lambda v: -min(v["efectos"]),
        )
        usados = set()
        for v in ordenados:
            par = tuple(sorted(v["regla"][1:]))
            if par in usados:
                continue
            usados.add(par)
            elegidos.append(v)
            if len(usados) == 2:
                break
    return (elegidos, registros)


def prueba(c, clase):
    n, x, m, y, u, v = c
    if clase == "Order":
        p = stats.binomtest(u, u + v, 0.5).pvalue if u + v else 1.0
        sim = np.random.default_rng(48).multinomial(
            n, [u / n, v / n, 1 - (u + v) / n], size=5000
        )
        dif = (sim[:, 0] - sim[:, 1]) / n
    else:
        p = stats.fisher_exact([[x, n - x], [y, m - y]]).pvalue
        rng = np.random.default_rng(48)
        dif = rng.binomial(n, x / n, 5000) / n - rng.binomial(m, y / m, 5000) / m
    return (float(p), np.round(100 * np.quantile(dif, [0.025, 0.975]), 2).tolist())


def persistence():
    waves, split = discovery_family()
    train, valid = [np.sort(split[k]) for k in ("training", "validation")]

    def episodes(ids):
        return np.concatenate(
            [medir_lote(waves[ids[j : j + 48]]) for j in range(0, len(ids), 48)]
        )

    train_states = episodes(train)
    rules, _ = escoger(train_states, train)
    assert len(rules) == 6
    val_states = episodes(valid)
    rows = []
    for item in rules:
        kind, a, b = item["regla"]
        numbers = contar(val_states, valid, item["regla"])
        n, x, m, y, _, _ = numbers
        p, _ = prueba(numbers, kind)
        gamma = efecto(numbers)
        pi = n / (n + m)
        rows.append(
            dict(
                relation=kind,
                band=bands[a],
                target=bands[b],
                active=n,
                both=x,
                inactive=m,
                later_only=y,
                pi=pi,
                gamma=gamma,
                p=p,
                stable=min(item["efectos"]) > 0,
                reduction=pi * (1 - pi) * gamma**2 if kind == "Persistence" else np.nan,
            )
        )
    prev = 0.0
    for i, r in enumerate(sorted(rows, key=lambda v: v["p"])):
        prev = max(prev, min(1.0, (len(rows) - i) * r["p"]))
        r["adjusted_p"] = prev
        r["supported"] = (
            r["stable"]
            and min(r["active"], r["inactive"]) >= 30
            and round(100 * r["gamma"], 2) >= 3
            and prev < 0.05
        )
    df = pd.DataFrame(rows)
    (WORK / "results").mkdir(exist_ok=True, parents=True)
    df.to_csv(WORK / "results/discovery.csv", index=False)
    df[df.relation == "Persistence"].to_csv(
        WORK / "results/persistence.csv", index=False
    )
    return df


if __name__ == "__main__":
    print(persistence().to_string(index=False))
