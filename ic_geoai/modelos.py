"""Modelos tabulares (seção 7)."""

import re

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from .estatistica import ape


def f_alvo(y, cfg):
    return np.log(np.asarray(y, float)) if cfg["transformar_alvo"] == "log" else np.asarray(y, float)


def f_alvo_inv(z, cfg):
    return np.exp(z) if cfg["transformar_alvo"] == "log" else z


def _ridge(seed, **p):  return make_pipeline(StandardScaler(), Ridge(**p))


def _rf(seed, **p):     return RandomForestRegressor(random_state=seed, n_jobs=-1, **p)


def _lgbm(seed, **p):   return lgb.LGBMRegressor(random_state=seed, verbose=-1, **p)


def _xgb(seed, **p):    return xgb.XGBRegressor(random_state=seed, n_jobs=-1, **p)


def _saida(cfg, yva, zva, zte, params, n_testadas):
    # pred = exp simples (métrica principal). Com duan_smearing, grava também pred_duan = exp(z) * fator de Duan, com o
    # fator estimado nos resíduos de validação (sensibilidade; nunca no teste).
    out = {"pred_val": f_alvo_inv(zva, cfg), "pred_te": f_alvo_inv(zte, cfg), "params": params, "n_testadas": n_testadas}
    if cfg.get("duan_smearing") and cfg["transformar_alvo"] == "log":
        fator = float(np.mean(np.exp(np.log(np.asarray(yva, float)) - zva)))
        out.update(fator_duan=fator, pred_te_duan=out["pred_te"] * fator, pred_val_duan=out["pred_val"] * fator)
    return out


class ModeloTabular:
    def __init__(self, nome, fabrica, grade):
        self.nome, self.fabrica, self.grade, self.cols = nome, fabrica, grade, None

    def _criar(self, seed, p):
        return self.fabrica(seed, **p)

    def ajustar_e_prever(self, Xtr, ytr, Xva, yva, Xte, cfg, seed):
        todas = list(ParameterGrid(self.grade))
        teto = cfg["n_iter_igual"] if cfg.get("orcamento_igual") else cfg["n_iter_busca"]   # orçamento igual
        n = min(teto, len(todas))
        escolhidas = [todas[i] for i in np.random.default_rng(seed).choice(len(todas), n, replace=False)]
        melhor_erro, melhor_mod, melhor_p = np.inf, None, None
        for p in escolhidas:
            mod = self._criar(seed, p)
            mod.fit(Xtr, f_alvo(ytr, cfg))
            erro = ape(yva, f_alvo_inv(mod.predict(Xva), cfg)).mean()    # escolha pela validação
            if erro < melhor_erro:
                melhor_erro, melhor_mod, melhor_p = erro, mod, p
        return _saida(cfg, yva, melhor_mod.predict(Xva), melhor_mod.predict(Xte), melhor_p, n)


class ModeloRidgeEspacial(ModeloTabular):
    # Ridge com splines em (x, y), com one-hot da célula H3 (res. 8) ou com one-hot do bairro; atributos padronizados dentro do pipeline.
    def __init__(self, nome, tipo, grade):
        super().__init__(nome, None, grade)
        self.tipo = tipo

    def _criar(self, seed, p):
        cols = list(self.cols)
        if self.tipo == "splines":
            xy = [cols.index("x"), cols.index("y")]
            resto = [i for i, c in enumerate(cols) if c not in ("x", "y")]
            pre = ColumnTransformer([("sp", SplineTransformer(n_knots=10, degree=3), xy), ("res", StandardScaler(), resto)])
        else:                                                       # one-hot da célula H3 (h3onehot) ou do bairro (unidadeonehot)
            col = "unidade_cod" if self.tipo == "unidadeonehot" else "h3_cod"
            h = [cols.index(col)]
            resto = [i for i, c in enumerate(cols) if c != col]
            pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), h), ("res", StandardScaler(), resto)])
        return make_pipeline(pre, Ridge(**p))


class ModeloKNN:
    # Média dos k vizinhos do treino (BallTree, coordenadas projetadas), em log. "bruto" = linhas; "unico" = uma
    # linha por coordenada distinta (média do log do alvo na coordenada).
    def __init__(self, nome, k, unico=False, ponderado=False):
        self.nome, self.k, self.unico, self.ponderado, self.cols = nome, k, unico, ponderado, None

    def ajustar_e_prever(self, Xtr, ytr, Xva, yva, Xte, cfg, seed):
        ix = [self.cols.index("x"), self.cols.index("y")]
        P, z = Xtr[:, ix], f_alvo(ytr, cfg)
        if self.unico:
            uniq, inv = np.unique(np.round(P, 0), axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            P, z = uniq, np.bincount(inv, weights=z) / np.bincount(inv)
        k = min(self.k, len(P))
        m = KNeighborsRegressor(n_neighbors=k, weights="distance" if self.ponderado else "uniform", algorithm="ball_tree").fit(P, z)
        return _saida(cfg, yva, m.predict(Xva[:, ix]), m.predict(Xte[:, ix]),
                      {"k": k, "unico": self.unico, "ponderado": self.ponderado}, 1)


def _padrao_ordinal(df_cols, X):
    # Nível do padrão de construção como escore ordinal (baixo < normal < alto < luxo; nível 1-3 dentro de cada faixa).
    rank, sc = {"baixo": 1, "normal": 2, "alto": 3, "luxo": 4}, np.zeros(len(X))
    for j, c in enumerate(df_cols):
        m = re.match(r"padrao_(\w+?)_nivel_(\d)$|padrao_(\w+?)_(\d)$", c)
        if m:
            t, l = m.group(1) or m.group(3), int(m.group(2) or m.group(4))
            sc += X[:, j] * ((rank.get(t, 1) - 1) * 3 + l)
    return sc


def _covariaveis_locais(cols, X):
    # Covariáveis do GWR/krigagem: atributos contínuos + escore ordinal do padrão (os dummies do padrão são colineares
    # e quase vazios localmente, o que torna a regressão local singular).
    cont = [j for j, c in enumerate(cols) if c not in ("x", "y") and not c.startswith("padrao_")]
    cols_pad = [c for c in cols if c.startswith("padrao_")]
    M = X[:, cont]
    if cols_pad:
        idx = [cols.index(c) for c in cols_pad]
        M = np.column_stack([M, _padrao_ordinal(cols_pad, X[:, idx])])
    return M


class ModeloGWR:
    # Regressão geograficamente ponderada com kernel bisquare adaptativo (k vizinhos mais próximos do treino) e ridge
    # local (intercepto sem penalidade). Implementação própria, no lugar do mgwr: com dados reais o mgwr falha com
    # "Matrix is singular" (dummies constantes na vizinhança, coordenadas repetidas), pois não regulariza.
    # Para estabilizar a previsão: (i) as covariáveis do teste são limitadas à faixa do treino; (ii) a previsão é limitada
    # à faixa do alvo transformado do treino; (iii) a penalidade lambda também entra na busca. k e lambda são escolhidos
    # pela validação (nunca pelo teste), numa grade; treino em subamostra de até cfg["gwr_krig_max_treino"] pontos.
    GRADE_K = (50, 100, 200, 400, 800)
    GRADE_LAMBDA = (1.0, 10.0, 100.0)

    def __init__(self, nome="GWR"):
        self.nome, self.cols = nome, None

    def ajustar_e_prever(self, Xtr, ytr, Xva, yva, Xte, cfg, seed):
        from scipy.spatial import cKDTree
        ix = [self.cols.index("x"), self.cols.index("y")]
        M, z = _covariaveis_locais(self.cols, Xtr), f_alvo(ytr, cfg)
        sc = StandardScaler().fit(M)
        sub = np.sort(np.random.default_rng(seed).choice(len(z), min(cfg["gwr_krig_max_treino"], len(z)), replace=False))
        co, zs = Xtr[sub][:, ix], z[sub]
        Cs = sc.transform(M[sub])
        lo, hi = Cs.min(axis=0), Cs.max(axis=0)                          # faixa das covariáveis no treino
        zlo, zhi = float(zs.min()), float(zs.max())                       # faixa do alvo transformado no treino
        A = np.c_[np.ones(len(sub)), Cs]
        arvore = cKDTree(co)
        grade_k = [k for k in self.GRADE_K if k < len(sub)] or [max(5, len(sub) - 1)]
        kmax = max(grade_k)
        pens = {}
        for lam in self.GRADE_LAMBDA:
            pn = np.eye(A.shape[1]) * lam + 1e-8 * np.eye(A.shape[1])
            pn[0, 0] = 1e-8
            pens[lam] = pn

        def prever(X):
            P = X[:, ix]
            C = np.clip(sc.transform(_covariaveis_locais(self.cols, X)), lo, hi)
            Q = np.c_[np.ones(len(X)), C]
            d, vz = arvore.query(P, k=kmax)
            saida = {(k, lam): np.empty(len(X)) for k in grade_k for lam in self.GRADE_LAMBDA}
            for i in range(len(X)):
                for k in grade_k:
                    di, vi = d[i, :k], vz[i, :k]
                    w = (1.0 - (di / (di[-1] + 1e-9)) ** 2) ** 2          # bisquare adaptativo
                    Av = A[vi]
                    Aw = Av * w[:, None]
                    G, h = Av.T @ Aw, Aw.T @ zs[vi]
                    for lam in self.GRADE_LAMBDA:
                        beta = np.linalg.solve(G + pens[lam], h)
                        saida[(k, lam)][i] = Q[i] @ beta
            return {kk: np.clip(v, zlo, zhi) for kk, v in saida.items()}

        pv = prever(Xva)
        erros = {kk: ape(yva, f_alvo_inv(v, cfg)).mean() for kk, v in pv.items()}
        kbest = min(erros, key=erros.get)
        pt = prever(Xte)
        return _saida(cfg, yva, pv[kbest], pt[kbest],
                      {"k_vizinhos": int(kbest[0]), "lambda_local": float(kbest[1]), "n_treino_usado": int(len(sub))}, 1)


class ModeloKrigagem:
    # Regressão-krigagem. Ridge nas covariáveis (sem x, y) + krigagem ordinária (pykrige) dos resíduos do treino, em
    # coordenadas distintas (média dos resíduos por coordenada), subamostra de até cfg["gwr_krig_max_treino"] nós e
    # vizinhança de 64 pontos. O modelo de variograma (esférico ou exponencial) é escolhido pela validação.
    def __init__(self, nome="Krigagem"):
        self.nome, self.cols = nome, None

    def ajustar_e_prever(self, Xtr, ytr, Xva, yva, Xte, cfg, seed):
        from pykrige.ok import OrdinaryKriging
        ix = [self.cols.index("x"), self.cols.index("y")]
        M, z = _covariaveis_locais(self.cols, Xtr), f_alvo(ytr, cfg)
        sc = StandardScaler().fit(M)
        base = Ridge(alpha=1.0).fit(sc.transform(M), z)
        res = z - base.predict(sc.transform(M))
        uniq, inv = np.unique(np.round(Xtr[:, ix], 0), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        r_no = np.bincount(inv, weights=res) / np.bincount(inv)
        if len(uniq) > cfg["gwr_krig_max_treino"]:
            s = np.sort(np.random.default_rng(seed).choice(len(uniq), cfg["gwr_krig_max_treino"], replace=False))
            uniq, r_no = uniq[s], r_no[s]
        def prever(X, vm_ok):
            kp, _ = vm_ok.execute("points", X[:, ix[0]], X[:, ix[1]], backend="loop", n_closest_points=min(64, len(uniq)))
            return base.predict(sc.transform(_covariaveis_locais(self.cols, X))) + np.asarray(kp)
        melhor = None
        for vm in ("spherical", "exponential"):
            try:
                ok = OrdinaryKriging(uniq[:, 0], uniq[:, 1], r_no, variogram_model=vm, nlags=20, enable_plotting=False)
                zva = prever(Xva, ok)
            except Exception as e:                       # variograma sem ajuste possível: tenta o outro modelo
                continue
            erro = ape(yva, f_alvo_inv(zva, cfg)).mean()
            if melhor is None or erro < melhor[0]:
                melhor = (erro, vm, ok, zva)
        if melhor is None:
            raise RuntimeError("krigagem: nenhum variograma pôde ser ajustado")
        _, vm, ok, zva = melhor
        return _saida(cfg, yva, zva, prever(Xte, ok), {"variograma": vm, "n_nos": int(len(uniq))}, 2)


MODELOS = {}
NOMES_KNN = []


def registrar_modelos(cfg):
    MODELOS.clear()
    NOMES_KNN.clear()
    MODELOS.update({
        "Ridge": ModeloTabular("Ridge", _ridge, {"alpha": [0.1, 1, 10, 100]}),
        "RandomForest": ModeloTabular("RandomForest", _rf, {
            "n_estimators": [100, 200], "min_samples_leaf": [1, 3, 5], "max_features": [0.5, 1.0]}),
        "LightGBM": ModeloTabular("LightGBM", _lgbm, {
            "n_estimators": [200, 400], "learning_rate": [0.03, 0.1],
            "num_leaves": [15, 31, 63], "min_child_samples": [10, 20]}),
        "XGBoost": ModeloTabular("XGBoost", _xgb, {
            "n_estimators": [200, 400], "learning_rate": [0.03, 0.1], "max_depth": [3, 5, 7]}),
        "RidgeSplines": ModeloRidgeEspacial("RidgeSplines", "splines", {"alpha": [0.1, 1, 10, 100]}),
        "RidgeH3OneHot": ModeloRidgeEspacial("RidgeH3OneHot", "h3onehot", {"alpha": [1, 10, 100, 1000]}),
        "RidgeBairroOneHot": ModeloRidgeEspacial("RidgeBairroOneHot", "unidadeonehot", {"alpha": [1, 10, 100, 1000]}),
        "GWR": ModeloGWR(),
        "Krigagem": ModeloKrigagem(),
    })
    for _k in cfg["knn_ks"]:
        for _v in ("bruto", "unico"):
            MODELOS[f"KNN_k{_k}_{_v}"] = ModeloKNN(f"KNN_k{_k}_{_v}", _k, unico=(_v == "unico"))
            NOMES_KNN.append(f"KNN_k{_k}_{_v}")
