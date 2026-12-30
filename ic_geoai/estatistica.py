"""Métricas e testes estatísticos (seção 5)."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .divisoes import celulas_h3


METRICAS = ["MAPE", "MdAPE", "PE10", "PE20", "MAE", "RMSE", "VIES"]


def ape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return np.abs(y - p) / np.abs(y)


def metricas(y, p):
    a = ape(y, p)
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "MAPE": 100 * a.mean(), "MdAPE": 100 * np.median(a),
        "PE10": 100 * (a <= 0.10 + 1e-12).mean(), "PE20": 100 * (a <= 0.20 + 1e-12).mean(),
        "MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
        "VIES": 100 * np.mean((p - y) / np.abs(y)),            # erro percentual médio com sinal
    }


def bootstrap_pareado(ape_a, ape_b, n_boot=2000, seed=0, bloco=200, return_p=False):
    # Diferença média (a - b) com IC de 95%. Valor positivo: b erra menos que a.
    # Com return_p=True devolve também o valor-p bilateral do bootstrap (percentil), com correção de +1.
    rng = np.random.default_rng(seed)
    d = np.asarray(ape_a) - np.asarray(ape_b)
    n = len(d)
    medias = []
    for _ in range(0, n_boot, bloco):
        idx = rng.integers(0, n, size=(min(bloco, n_boot - len(medias)), n))
        medias.extend(d[idx].mean(axis=1))
    medias = np.asarray(medias)
    saida = (d.mean(), tuple(np.percentile(medias, [2.5, 97.5])))
    if not return_p:
        return saida
    p = min(1.0, 2 * (1 + min((medias <= 0).sum(), (medias >= 0).sum())) / (n_boot + 1))
    return saida + (p,)


def holm(pvalores):
    # Correção de Holm para comparações múltiplas: devolve os valores-p ajustados, na ordem original.
    p = np.asarray(pvalores, float)
    ajustados, maximo = np.empty(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        maximo = max(maximo, (len(p) - r) * p[i])
        ajustados[i] = min(1.0, maximo)
    return ajustados


def moran_i(coords, valores, k=8, n_perm=99, seed=0):
    # Moran's I com os k vizinhos mais próximos (pesos padronizados por linha) e p-valor por permutação.
    z = np.asarray(valores, float) - np.mean(valores)
    _, viz = cKDTree(coords).query(coords, k=k + 1)
    viz = viz[:, 1:]
    estat = lambda v: (v * v[viz].mean(axis=1)).sum() / (v ** 2).sum()
    I = estat(z)
    rng = np.random.default_rng(seed)
    perm = np.array([estat(rng.permutation(z)) for _ in range(n_perm)])
    p = (1 + (perm >= I).sum()) / (n_perm + 1)
    return I, p


# Bootstrap por cluster, equivalência (TOST), calibração, IAAO, Moran com outros pesos
def _codigos(clusters):
    cod, uniq = pd.factorize(pd.Series(np.asarray(clusters, dtype=object)))
    return cod, len(uniq)


def bootstrap_cluster_pareado(ape_a, ape_b, clusters, n=5000, seed=0, bloco=250):
    # Reamostra clusters inteiros. delta = média(a - b); positivo = b erra menos que a.
    return agregar_repeticoes([np.asarray(ape_a) - np.asarray(ape_b)], [clusters], n=n, seed=seed, bloco=bloco)


def agregar_repeticoes(deltas, clusters, n=5000, seed=0, bloco=250):
    # A mesma reamostra de clusters vale para todas as repetições; o delta agregado é a média dos deltas por repetição.
    conj = pd.Index(pd.unique(np.concatenate([np.asarray(c, dtype=object) for c in clusters])))
    G, R = len(conj), len(deltas)
    S, C = np.zeros((R, G)), np.zeros((R, G))
    for r, (d, c) in enumerate(zip(deltas, clusters)):
        cod = conj.get_indexer(np.asarray(c, dtype=object))
        S[r] = np.bincount(cod, weights=np.asarray(d, float), minlength=G)
        C[r] = np.bincount(cod, minlength=G)
    delta = float(np.mean([S[r].sum() / C[r].sum() for r in range(R)]))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(0, n, bloco):
        idx = rng.integers(0, G, size=(min(bloco, n - len(boot)), G))
        medias = np.zeros(len(idx))
        for r in range(R):
            num, den = S[r][idx].sum(axis=1), C[r][idx].sum(axis=1)
            medias += np.where(den > 0, num / np.maximum(den, 1), 0.0)
        boot.extend(medias / R)
    boot = np.asarray(boot)
    p = min(1.0, 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (len(boot) + 1))
    return {"delta": delta, "ic95": tuple(np.percentile(boot, [2.5, 97.5])),
            "ic90": tuple(np.percentile(boot, [5, 95])), "p": p, "n_clusters": G}


def bootstrap_cluster_estat(pares, clusters, estat="media", n=5000, seed=0, bloco=250):
    # Diferença entre duas listas de modelos, com IC por bootstrap que reamostra clusters inteiros (a mesma reamostra vale para todos os pares).
    # pares: lista de (A, B); A e B são APE por imóvel, em vetor ou em matriz (imóveis x sementes), com as mesmas linhas.
    # delta = média sobre os pares de [média sobre as sementes de estat(A) - média sobre as sementes de estat(B)]; positivo = A erra mais.
    # estat = "media" (MAPE) ou "mediana" (MdAPE; a diferença de medianas, não a mediana das diferenças).
    pares = [(np.asarray(a, float).reshape(len(a), -1), np.asarray(b, float).reshape(len(b), -1)) for a, b in pares]
    if estat == "media":
        deltas = [A.mean(axis=1) - B.mean(axis=1) for A, B in pares]
        return agregar_repeticoes(deltas, [clusters] * len(deltas), n=n, seed=seed, bloco=bloco)
    if estat != "mediana":
        raise ValueError(f"estat desconhecida: {estat}")
    cod, G = _codigos(clusters)
    ordem = np.argsort(cod, kind="stable")
    cortes = np.searchsorted(cod[ordem], np.arange(G + 1))
    membros = [ordem[cortes[g]:cortes[g + 1]] for g in range(G)]
    amostra = lambda idx: float(np.mean([np.median(A[idx], axis=0).mean() - np.median(B[idx], axis=0).mean() for A, B in pares]))
    rng = np.random.default_rng(seed)
    boot = np.empty(n)
    for i in range(n):
        boot[i] = amostra(np.concatenate([membros[g] for g in rng.integers(0, G, G)]))
    p = min(1.0, 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (n + 1))
    return {"delta": amostra(np.arange(len(cod))), "ic95": tuple(np.percentile(boot, [2.5, 97.5])),
            "ic90": tuple(np.percentile(boot, [5, 95])), "p": p, "n_clusters": G}


def agregar_entre_execucoes(deltas, n=5000, seed=0):
    # Inferência com a execução (janela de teste ou partição) como unidade: média das diferenças por execução, desvio entre execuções,
    # IC e p-valor por bootstrap das execuções (percentil; p bilateral com correção de +1) e, como conferência para poucas execuções,
    # IC e p de t de Student. Com menos de 6 execuções os dois são descritivos: o bootstrap de percentil fica estreito demais.
    from scipy import stats
    d = np.asarray(deltas, float)
    d = d[~np.isnan(d)]
    m = len(d)
    if m == 0:
        raise ValueError("agregar_entre_execucoes: nenhuma execução")
    media = float(d.mean())
    boot = d[np.random.default_rng(seed).integers(0, m, size=(n, m))].mean(axis=1)
    saida = {"delta": media, "dp": float(d.std(ddof=1)) if m > 1 else float("nan"), "n_execucoes": m, "n_positivas": int((d > 0).sum()),
             "ic95": tuple(np.percentile(boot, [2.5, 97.5])), "ic90": tuple(np.percentile(boot, [5, 95])),
             "p": min(1.0, 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (n + 1))}
    if m > 1:
        ep = d.std(ddof=1) / np.sqrt(m)
        saida["ic95_t"] = (media - stats.t.ppf(0.975, m - 1) * ep, media + stats.t.ppf(0.975, m - 1) * ep)
        saida["p_t"] = float(2 * stats.t.sf(abs(media / ep), m - 1)) if ep > 0 else float("nan")
    else:
        saida["ic95_t"], saida["p_t"] = (float("nan"), float("nan")), float("nan")
    return saida


def tost_equivalencia(ic90, margem):
    # Equivalência declarada se o IC90 do delta cabe em (-margem, +margem).
    return bool(ic90[0] > -margem and ic90[1] < margem)


def decidir(res, margem, p_holm=None, alfa=0.05):
    # "diferente" exige significância após Holm (p_holm < alfa). Sem p_holm (uso isolado), cai para o IC95 sem ajuste.
    # Equivalência (TOST): IC90 do delta dentro de (-margem, +margem); essa checagem não é ajustada por múltiplas
    # comparações (limitação a declarar). Uma diferença pode ser "diferente" e ao mesmo tempo estar dentro da margem
    # (efeito estatisticamente detectável, mas pequeno): ver a coluna dentro_da_margem.
    if p_holm is not None:
        diferente = p_holm < alfa
    else:
        diferente = res["ic95"][0] > 0 or res["ic95"][1] < 0
    if diferente:
        return "diferente"
    return "equivalente" if margem is not None and tost_equivalencia(res["ic90"], margem) else "inconclusivo"


def clusters_da_divisao(df, divisao, cfg):
    if divisao == "blocos_h3":
        return celulas_h3(df, cfg["h3_res_blocos"])
    if divisao == "grupos_imovel":
        return df["id_imovel"].to_numpy()
    return df["grupo_coord"].to_numpy() if "grupo_coord" in df else df["id_imovel"].to_numpy()


def comparar_pares_v5(previsoes, df, cfg, resultados, alfa=0.05):
    # Referência = menor MAPE de validação. Delta agregado (pp de MAPE) + IC95 por cluster, Holm na família da divisão
    # (todas as comparações com a referência, incluindo os modelos novos) e decisão diferente/equivalente/inconclusivo.
    alvo, chave = df[cfg["col_alvo"]], ["divisao", "representacao", "modelo"]
    val = resultados.groupby(chave)["val_MAPE"].mean()
    teste = resultados.groupby(chave)["teste_MAPE"].mean()
    margem = cfg.get("margem_equiv_pp") if cfg.get("tost") else None
    linhas = []
    for divisao in val.index.get_level_values("divisao").unique():
        v = val.xs(divisao, level="divisao")
        ref = v.idxmin()
        outros = [o for o in v.index if o != ref]
        reps = sorted({r for (d, r, _, _) in previsoes if d == divisao})
        cl_all = clusters_da_divisao(df, divisao, cfg)
        cl = pd.Series(cl_all, index=df.index)
        bruto = {}
        for outro in outros:
            deltas, clus = [], []
            for rep_i in reps:
                a, b = previsoes.get((divisao, rep_i, *ref)), previsoes.get((divisao, rep_i, *outro))
                if a is None or b is None:
                    continue
                idx = a.index.intersection(b.index)
                y = alvo.loc[idx].to_numpy()
                deltas.append(100 * (ape(y, b.loc[idx].to_numpy()) - ape(y, a.loc[idx].to_numpy())))
                clus.append(cl.loc[idx].to_numpy())
            # delta = (outro - referência) em pp de MAPE; positivo = a referência erra menos
            if deltas:
                bruto[outro] = agregar_repeticoes(deltas, clus, n=cfg["n_boot"], seed=cfg["seed"])
        pa = dict(zip(bruto, holm([bruto[o]["p"] for o in bruto]))) if bruto else {}
        for outro, r in bruto.items():
            linhas.append({"divisao": divisao, "referencia": f"{ref[0]} · {ref[1]}", "comparado_com": f"{outro[0]} · {outro[1]}",
                           "delta_MAPE_pp": round(r["delta"], 3), "ic95": f"[{r['ic95'][0]:.3f}; {r['ic95'][1]:.3f}]",
                           "p": round(r["p"], 4), "p_holm": round(pa[outro], 4), "decisao": decidir(r, margem, pa[outro], alfa),
                           "ic_exclui_zero_sem_ajuste": bool(r["ic95"][0] > 0 or r["ic95"][1] < 0),
                           "dentro_da_margem": bool(margem is not None and tost_equivalencia(r["ic90"], margem)),
                           "n_clusters": r["n_clusters"], "ic90_lo": round(r["ic90"][0], 4), "ic90_hi": round(r["ic90"][1], 4),
                           "mape_teste_ref": round(teste[(divisao, *ref)], 2), "mape_teste_outro": round(teste[(divisao, *outro)], 2)})
    return pd.DataFrame(linhas)


# Calibração, viés e medidas IAAO
def quintis_previstos(y, yhat, por="previsto"):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ref = yhat if por == "previsto" else y
    q = pd.qcut(ref, 5, labels=[f"Q{i}" for i in range(1, 6)])
    linhas = []
    for nome in q.categories:
        m = np.asarray(q == nome)
        a = ape(y[m], yhat[m])
        linhas.append({"quintil": nome, "n": int(m.sum()), "MAPE": 100 * a.mean(), "MdAPE": 100 * np.median(a),
                       "VIES": 100 * np.mean((yhat[m] - y[m]) / y[m]), "MAE": float(np.mean(np.abs(yhat[m] - y[m]))),
                       "RMSLE": float(np.sqrt(np.mean((np.log1p(yhat[m]) - np.log1p(y[m])) ** 2)))})
    return pd.DataFrame(linhas).round(3)


def calibracao_decis(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    d = pd.qcut(yhat, 10, labels=False, duplicates="drop")
    tab = pd.DataFrame({"decil": d, "previsto": yhat, "real": y}).groupby("decil").mean()
    inclinacao = float(np.polyfit(yhat, y, 1)[0])            # y ~ y_hat por MQO
    return tab, inclinacao


def iaao(y, yhat):
    # Razão r = y_hat / y (avaliado / venda). IAAO (2013): COD em torno da mediana; PRD = média / média ponderada;
    # PRB: regressão de (r - med)/med em ln(V)/0,693, com V = 0,5*y + 0,5*(y_hat/med) (Apêndice D do Standard on Ratio Studies).
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    r = yhat / y
    med = np.median(r)
    cod = 100 * np.mean(np.abs(r - med)) / med
    prd = r.mean() / (yhat.sum() / y.sum())
    V = 0.5 * y + 0.5 * (yhat / med)
    x, dep = np.log(V) / 0.693, (r - med) / med
    prb = float(np.polyfit(x, dep, 1)[0])
    return {"COD": cod, "PRD": prd, "PRB": prb, "mediana_razao": med}


def tabela_q1(df, y, yhat, cfg):
    # Q1 do valor real: padrão de construção, bairros, ano de construção e razão declarado/venal (checa subdeclaração).
    idx = y.index
    q = pd.qcut(y, 5, labels=False)
    g = df.loc[idx[q == 0]]
    pad = [c for c in df.columns if c.startswith("padrao_")]
    saida = {"n_Q1": len(g)}
    if pad:
        saida["padrao_mais_comum"] = g[pad].idxmax(axis=1).value_counts(normalize=True).head(3).round(3).to_dict()
    saida["bairros_mais_comuns"] = g["bairro"].value_counts(normalize=True).head(5).round(3).to_dict()
    saida["ano_construcao_mediano"] = float((g["data"].dt.year - g["idade_anos"]).median())
    if "venal" in df and df["venal"].notna().any():
        raz = (g["preco"] * g["area_m2"]) / g["venal"]
        resto = df.loc[idx[q > 0]]
        raz_r = (resto["preco"] * resto["area_m2"]) / resto["venal"]
        saida["razao_declarado_venal_mediana_Q1"] = float(raz.replace([np.inf, -np.inf], np.nan).median())
        saida["razao_declarado_venal_mediana_Q2a5"] = float(raz_r.replace([np.inf, -np.inf], np.nan).median())
    return saida


# Moran com k variável e pesos por inverso da distância
def moran_i_pesos(coords, valores, k=8, pesos="knn", n_perm=499, seed=0):
    z = np.asarray(valores, float) - np.mean(valores)
    dist, viz = cKDTree(coords).query(coords, k=k + 1)
    dist, viz = dist[:, 1:], viz[:, 1:]
    w = np.ones_like(dist) if pesos == "knn" else 1.0 / np.maximum(dist, 1.0)
    w = w / w.sum(axis=1, keepdims=True)
    estat = lambda v: (v * (w * v[viz]).sum(axis=1)).sum() / (v ** 2).sum()
    I = estat(z)
    rng = np.random.default_rng(seed)
    perm = np.array([estat(rng.permutation(z)) for _ in range(n_perm)])
    return I, (1 + (perm >= I).sum()) / (n_perm + 1)


def moran_variantes(previsoes, df, cfg, divisao, n_perm=499):
    # Erro relativo médio por grupo_coord; k em cfg["moran_ks"] (pesos iguais) e inverso da distância (k=8).
    variantes = [("knn", k) for k in cfg["moran_ks"]] + [("idw", 8)]
    acum = {}
    for (d, r, rep, mod), pred in previsoes.items():
        if d != divisao:
            continue
        sub = df.loc[pred.index]
        e = pd.DataFrame({"g": sub["grupo_coord"].to_numpy(), "x": sub["x"].to_numpy(), "y": sub["y"].to_numpy(),
                          "res": ((pred - sub[cfg["col_alvo"]]) / sub[cfg["col_alvo"]]).to_numpy()}).groupby("g").mean()
        for pesos, k in variantes:
            if len(e) <= k + 1:
                continue
            I, p = moran_i_pesos(e[["x", "y"]].to_numpy(), e["res"].to_numpy(), k=k, pesos=pesos, n_perm=n_perm, seed=cfg["seed"] + r)
            acum.setdefault((rep, mod, f"{pesos}_k{k}"), []).append((I, p))
    linhas = [{"divisao": divisao, "representacao": a, "modelo": b, "variante": c, "I_medio": round(np.mean([x for x, _ in v]), 4),
               "reps_p<=0.05": f"{sum(p <= 0.05 for _, p in v)}/{len(v)}", "n_grupos_medio": None} for (a, b, c), v in acum.items()]
    return pd.DataFrame(linhas)
