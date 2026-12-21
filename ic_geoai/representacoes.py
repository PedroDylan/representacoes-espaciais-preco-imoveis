"""Representações espaciais (seção 6)."""

import h3
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.manifold import SpectralEmbedding
from sklearn.model_selection import GroupKFold, KFold

from .divisoes import celulas_h3


def dobras_internas(df_tr, divisao, cfg, n=5, seed=0):
    # Dobras da codificação com preço que respeitam o desenho da divisão externa.
    # Devolve lista de (posições de ajuste, posições de aplicação) ou None (= dobras aleatórias da v4).
    if cfg.get("te_folds") != "agrupado":
        return None
    pos = np.arange(len(df_tr))
    if divisao.startswith("temporal"):               # dobras progressivas; a primeira recebe a média global
        ordem = np.argsort(df_tr[cfg["col_data"]].to_numpy(), kind="stable")
        partes = np.array_split(ordem, n)
        return [(np.concatenate(partes[:i]) if i else np.array([], dtype=int), partes[i]) for i in range(n)]
    if divisao == "blocos_h3":
        g = celulas_h3(df_tr, cfg["h3_res_blocos"])
    elif divisao == "grupo_coord":
        g = df_tr["grupo_coord"].to_numpy()
    elif divisao == "grupos_imovel":
        g = df_tr["id_imovel"].to_numpy()
    else:
        return None
    return list(GroupKFold(n_splits=n).split(pos, groups=g))


class CodificadorAlvo:
    # Média suavizada de log(preço) por categoria. No treino usa dobras (fora da dobra), para que o preço do próprio
    # imóvel (e, com dobras agrupadas, do seu grupo) nunca entre na sua feature. Categoria não vista: n_c = 0 => média global.
    def __init__(self, m=10, n_dobras=5):
        self.m, self.n_dobras = m, n_dobras

    @staticmethod
    def _tabela(cats, z):
        return pd.DataFrame({"c": cats, "z": z}).groupby("c")["z"].agg(["sum", "count"])

    def _mapear(self, cats, tab, g, pais=None, tab_pai=None):
        # prior = média global (padrão) ou, com `pais`, a média suavizada da categoria-mãe (que recua para a global se a mãe também é nova)
        s = np.nan_to_num(tab["sum"].reindex(cats).to_numpy())
        n = np.nan_to_num(tab["count"].reindex(cats).to_numpy())
        prior = g
        if pais is not None and tab_pai is not None:
            sp = np.nan_to_num(tab_pai["sum"].reindex(pais).to_numpy())
            npai = np.nan_to_num(tab_pai["count"].reindex(pais).to_numpy())
            prior = (sp + self.m * g) / (npai + self.m)
        return (s + self.m * prior) / (n + self.m)

    def ajustar_transformar(self, cats, z, seed, dobras=None, pais=None):
        cats, z = np.asarray(cats), np.asarray(z, float)
        pais = None if pais is None else np.asarray(pais)
        self.global_, self.tab_ = z.mean(), self._tabela(cats, z)
        self.tab_pai_ = self._tabela(pais, z) if pais is not None else None
        oof, nv = np.empty(len(z)), []
        splits = dobras if dobras is not None else list(KFold(self.n_dobras, shuffle=True, random_state=seed).split(z))
        for i_tr, i_va in splits:
            g = z[i_tr].mean() if len(i_tr) else self.global_
            vazia = pd.DataFrame({"sum": [], "count": []})
            tab = self._tabela(cats[i_tr], z[i_tr]) if len(i_tr) else vazia
            tab_p = (self._tabela(pais[i_tr], z[i_tr]) if len(i_tr) else vazia) if pais is not None else None
            oof[i_va] = self._mapear(cats[i_va], tab, g, None if pais is None else pais[i_va], tab_p)
            nv.append(np.mean(~pd.Index(cats[i_va]).isin(tab.index)))
        self.frac_nv_oof_ = float(np.mean(nv))
        return oof

    def transformar(self, cats, pais=None):
        cats = np.asarray(cats)
        self.frac_nv_ = float(np.mean(~pd.Index(cats).isin(self.tab_.index)))
        return self._mapear(cats, self.tab_, self.global_, None if pais is None else np.asarray(pais), self.tab_pai_ if pais is not None else None)


class Representacao:
    nome = "base"
    def __init__(self, cfg):
        self.cfg = cfg
        self.ctx = {}
    def atributos(self, df):
        X = df[self.cfg["cols_atributos"]].astype(float).copy()
        X["x"], X["y"] = df["x"].to_numpy(), df["y"].to_numpy()
        return X
    def ajustar_transformar_treino(self, df_tr, seed):
        raise NotImplementedError
    def transformar(self, df):
        raise NotImplementedError


class R0Coordenadas(Representacao):
    nome = "R0_coords"
    def ajustar_transformar_treino(self, df_tr, seed):
        return self.atributos(df_tr)
    def transformar(self, df):
        return self.atributos(df)


class R1H3(Representacao):
    def __init__(self, cfg, pois, resolucao, k_anel=1, codificar_alvo=False):
        super().__init__(cfg)
        self.res, self.k, self.cod = resolucao, k_anel, codificar_alvo
        self.nome = f"R1_h3r{resolucao}" + ("_alvo" if codificar_alvo else "")
        self.cats = sorted(pois["categoria"].unique())
        cel = [h3.latlng_to_cell(a, b, resolucao) for a, b in zip(pois["lat"], pois["lon"])]
        self.tab_poi = (pd.crosstab(pd.Series(cel, name="celula"), pd.Series(pois["categoria"].to_numpy(), name="cat"))
                          .reindex(columns=self.cats, fill_value=0))

    def _feats_poi(self, celulas):
        base = self.tab_poi
        na_celula = base.reindex(celulas).fillna(0).to_numpy()
        no_anel, cache = np.zeros_like(na_celula), {}
        for i, c in enumerate(celulas):
            if c not in cache:
                viz = [v for v in h3.grid_disk(c, self.k) if v != c]
                cache[c] = base.reindex(viz).fillna(0).to_numpy().sum(axis=0)
            no_anel[i] = cache[c]
        cols = [f"poi_{c}_celula" for c in self.cats] + [f"poi_{c}_anel" for c in self.cats]
        return pd.DataFrame(np.hstack([na_celula, no_anel]), columns=cols)

    def _montar(self, df, celulas, enc=None):
        F = self._feats_poi(celulas)
        F.index = df.index
        X = pd.concat([self.atributos(df), F], axis=1)
        if enc is not None:
            X["h3_media_log_preco"] = enc
        return X

    def _pais(self, celulas):
        # Célula-mãe para o fallback da codificação (cfg["te_fallback"] == "pai"). Em blocos de resolução r, a mãe precisa ser mais grossa que r
        # para conter células de treino; por padrão, r - 1.
        if self.cfg.get("te_fallback") != "pai":
            return None
        r = self.cfg.get("te_pai_res") or max(0, int(self.cfg.get("h3_res_blocos", self.res)) - 1)
        r = min(int(r), self.res - 1)
        mapa = {c: h3.cell_to_parent(c, r) for c in pd.unique(celulas)}
        return np.array([mapa[c] for c in celulas])

    def ajustar_transformar_treino(self, df_tr, seed):
        cel, enc = celulas_h3(df_tr, self.res), None
        if self.cod:
            self.cod_ = CodificadorAlvo(m=self.cfg.get("te_m", 10.0))
            enc = self.cod_.ajustar_transformar(cel, np.log(df_tr[self.cfg["col_alvo"]]), seed,
                                                dobras_internas(df_tr, self.ctx.get("divisao", ""), self.cfg, seed=seed), pais=self._pais(cel))
            self.info_ = {"te_frac_nv_oof": self.cod_.frac_nv_oof_}
        return self._montar(df_tr, cel, enc)

    def transformar(self, df):
        cel = celulas_h3(df, self.res)
        enc = self.cod_.transformar(cel, self._pais(cel)) if self.cod else None
        if self.cod:
            self.frac_ultima_ = self.cod_.frac_nv_
        return self._montar(df, cel, enc)


class R2Unidade(Representacao):
    nome = "R2_unidade"
    def ajustar_transformar_treino(self, df_tr, seed):
        self.cod_ = CodificadorAlvo(m=self.cfg.get("te_m", 10.0))
        enc = self.cod_.ajustar_transformar(df_tr[self.cfg["col_unidade"]].astype(str),
                                            np.log(df_tr[self.cfg["col_alvo"]]), seed,
                                            dobras_internas(df_tr, self.ctx.get("divisao", ""), self.cfg, seed=seed))
        self.info_ = {"te_frac_nv_oof": self.cod_.frac_nv_oof_}
        X = self.atributos(df_tr)
        X["unidade_media_log_preco"] = enc
        return X
    def transformar(self, df):
        X = self.atributos(df)
        X["unidade_media_log_preco"] = self.cod_.transformar(df[self.cfg["col_unidade"]].astype(str))
        self.frac_ultima_ = self.cod_.frac_nv_
        return X


class R6Spectral2Vec(Representacao):
    def __init__(self, cfg, n_components=4, n_neighbors=10):
        super().__init__(cfg)
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.nome = f"R6_spectral_{n_components}d"
        self.embed_ = None
        self.coords_tr_ = None
        self.emb_tr_ = None

    # Grafo kNN sobre coordenadas distintas, componentes conexas tratadas
    def _ajustar_novo(self, df_tr, seed):
        from scipy.sparse.csgraph import connected_components
        from sklearn.neighbors import kneighbors_graph
        self._novo = True
        coords = df_tr[["x", "y"]].to_numpy()
        uniq, inv = np.unique(np.round(coords, 0), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        k = max(1, min(self.n_neighbors, len(uniq) - 1))
        G = kneighbors_graph(uniq, n_neighbors=k, mode="connectivity", include_self=False)
        A = G.maximum(G.T).tolil()
        n0, lab = connected_components(A.tocsr(), directed=False)
        if n0 > 1:                                   # anexa cada componente menor ao ponto mais próximo do principal
            principal = np.argmax(np.bincount(lab))
            idx_p = np.where(lab == principal)[0]
            arvore = cKDTree(uniq[idx_p])
            for c in range(n0):
                if c == principal:
                    continue
                nos = np.where(lab == c)[0]
                d, j = arvore.query(uniq[nos])
                i_min = int(np.argmin(d))
                a, b = nos[i_min], idx_p[j[i_min]]
                A[a, b] = 1.0
                A[b, a] = 1.0
        A = A.tocsr()
        n1, _ = connected_components(A, directed=False)
        emb = SpectralEmbedding(n_components=self.n_components, affinity="precomputed", random_state=seed).fit_transform(A)
        self.uniq_, self.emb_nos_, self.arvore_ = uniq, emb, cKDTree(uniq)
        self.info_ = {"r6_n_nos": int(len(uniq)), "r6_comp_antes": int(n0), "r6_comp_depois": int(n1)}
        X = self.atributos(df_tr)
        e = self._media_vizinhos(coords) if self.cfg.get("r6_treino_mesmo_procedimento") else emb[inv]
        for i in range(self.n_components):
            X[f"spectral_dim_{i}"] = e[:, i]
        return X

    def _media_vizinhos(self, coords):
        # média ponderada (1/d) dos vizinhos em outros nós do treino (nós a <= 1,5 m são ignorados)
        kq = min(self.n_neighbors + 1, len(self.uniq_))
        dist, idx = self.arvore_.query(coords, k=kq)
        dist, idx = np.atleast_2d(dist.reshape(len(coords), -1)), idx.reshape(len(coords), -1)
        w = np.where(dist > 1.5, 1.0 / np.maximum(dist, 1e-5), 0.0)
        w[w.sum(axis=1) == 0] = 1.0
        w = w / w.sum(axis=1, keepdims=True)
        return (self.emb_nos_[idx] * w[:, :, None]).sum(axis=1)

    def ajustar_transformar_treino(self, df_tr, seed):
        if self.cfg.get("r6_componente_conexa"):
            return self._ajustar_novo(df_tr, seed)
        X_attr = self.atributos(df_tr)
        coords = df_tr[["x", "y"]].to_numpy()
        self.coords_tr_ = coords
        self.embed_ = SpectralEmbedding(
            n_components=self.n_components,
            affinity='nearest_neighbors',
            n_neighbors=self.n_neighbors,
            random_state=seed
        )
        self.emb_tr_ = self.embed_.fit_transform(coords)
        for i in range(self.n_components):
            X_attr[f"spectral_dim_{i}"] = self.emb_tr_[:, i]
        return X_attr

    def transformar(self, df):
        X_attr = self.atributos(df)
        coords_te = df[["x", "y"]].to_numpy()
        if getattr(self, "_novo", False):
            emb_te = self._media_vizinhos(coords_te)
            for i in range(self.n_components):
                X_attr[f"spectral_dim_{i}"] = emb_te[:, i]
            return X_attr
        tree = cKDTree(self.coords_tr_)
        dist, idx = tree.query(coords_te, k=self.n_neighbors)
        dist = np.maximum(dist, 1e-5)
        pesos = 1.0 / dist
        pesos /= pesos.sum(axis=1, keepdims=True)
        emb_te = np.zeros((len(df), self.n_components))
        for i in range(len(df)):
            emb_te[i] = np.sum(self.emb_tr_[idx[i]] * pesos[i][:, np.newaxis], axis=0)
        for i in range(self.n_components):
            X_attr[f"spectral_dim_{i}"] = emb_te[:, i]
        return X_attr


class RNenhuma(Representacao):
    # Só atributos do imóvel, sem coordenadas (mede o ganho total da localização).
    nome = "R_nenhuma"
    def atributos(self, df):
        return df[self.cfg["cols_atributos"]].astype(float).copy()
    def ajustar_transformar_treino(self, df_tr, seed):
        return self.atributos(df_tr)
    def transformar(self, df):
        return self.atributos(df)


class RH3Cod(Representacao):
    # Atributos + código inteiro da célula H3 (usado só pelo RidgeH3OneHot, que aplica o one-hot; célula nova = -1).
    def __init__(self, cfg, resolucao=8):
        super().__init__(cfg)
        self.res = resolucao
        self.nome = "R_h3cod"
    def _cod(self, df):
        return pd.Series(celulas_h3(df, self.res)).map(self.mapa_).fillna(-1).astype(float).to_numpy()
    def ajustar_transformar_treino(self, df_tr, seed):
        self.mapa_ = {c: i for i, c in enumerate(pd.unique(celulas_h3(df_tr, self.res)))}
        X = self.atributos(df_tr); X["h3_cod"] = self._cod(df_tr); return X
    def transformar(self, df):
        X = self.atributos(df); X["h3_cod"] = self._cod(df); return X


class RUnidadeCod(Representacao):
    # Atributos + código inteiro da unidade administrativa (bairro) do treino; unidade nova = -1 (usado só pelo RidgeBairroOneHot).
    nome = "R_bairrocod"
    def _cod(self, df):
        return df[self.cfg["col_unidade"]].astype(str).map(self.mapa_).fillna(-1).astype(float).to_numpy()
    def ajustar_transformar_treino(self, df_tr, seed):
        self.mapa_ = {c: i for i, c in enumerate(pd.unique(df_tr[self.cfg["col_unidade"]].astype(str)))}
        X = self.atributos(df_tr); X["unidade_cod"] = self._cod(df_tr); return X
    def transformar(self, df):
        X = self.atributos(df); X["unidade_cod"] = self._cod(df); return X


def montar_representacoes(cfg, pois):
    reps = {
        "R_nenhuma": lambda: RNenhuma(cfg),
        "R0_coords": lambda: R0Coordenadas(cfg),
        "R2_unidade": lambda: R2Unidade(cfg),
        "R6_spectral_4d": lambda: R6Spectral2Vec(cfg, n_components=4),
        "R6_spectral_8d": lambda: R6Spectral2Vec(cfg, n_components=8),
        "R_h3cod": lambda: RH3Cod(cfg, 8),
        "R_bairrocod": lambda: RUnidadeCod(cfg),
    }
    for r in cfg["h3_resolucoes"]:
        reps[f"R1_h3r{r}"] = lambda r=r: R1H3(cfg, pois, r)
        reps[f"R1_h3r{r}_alvo"] = lambda r=r: R1H3(cfg, pois, r, codificar_alvo=True)
    return reps
