"""Divisões treino, validação e teste (seção 4)."""

import h3
import numpy as np
import pandas as pd


def dividir_temporal(df, taxas, col_data):
    ordem = df[col_data].sort_values(kind="stable").index
    n = len(df)
    n_tr, n_va = int(n * taxas[0]), int(n * taxas[1])
    s = pd.Series(2, index=df.index)
    s.loc[ordem[:n_tr]] = 0
    s.loc[ordem[n_tr:n_tr + n_va]] = 1
    return s


def dividir_temporal_movel(df, taxas, col_data, k, largura=None, min_treino=0.3):
    # Origem móvel: a repetição k usa a k-ésima janela de teste, contando do fim da série. A janela de teste tem
    # metade da fração de teste (taxas[2] / 2), ou `largura` (fração dos dados) quando informada; a validação (taxas[1])
    # vem logo antes e o treino é tudo o que vem antes. Registros posteriores ao teste ficam com -1 (não são usados),
    # para o treino nunca ver o futuro. A repetição para quando o treino ficaria com menos de `min_treino` dos dados.
    if k < 0:
        raise ValueError("temporal_movel: o índice da repetição não pode ser negativo")
    ordem = df[col_data].sort_values(kind="stable").index
    n = len(df)
    w, v = int(n * (largura if largura else taxas[2] / 2)), int(n * taxas[1])
    fim = n - k * w
    ini_te, ini_va = fim - w, fim - w - v
    if ini_va < int(min_treino * n):
        raise ValueError(f"temporal_movel: a repetição {k} deixaria menos de {min_treino:.0%} dos dados no treino "
                         f"(use no máximo {int((n_max_janelas(n, w, v, min_treino)))} repetições)")
    s = pd.Series(-1, index=df.index)
    s.loc[ordem[:ini_va]] = 0
    s.loc[ordem[ini_va:ini_te]] = 1
    s.loc[ordem[ini_te:fim]] = 2
    return s


def n_max_janelas(n, w, v, min_treino=0.3):
    # número máximo de janelas da origem móvel com esta largura (w e v em linhas)
    k = 0
    while n - (k + 1) * w - v >= int(min_treino * n):
        k += 1
    return k


DIVISAO_PRONTA = {}  # semente -> partição pronta (seção 9)


META_DIV = {}     # (tipo, semente) -> tamanhos reais e descartes de cada divisão


def celulas_h3(df, res):
    return np.array([h3.latlng_to_cell(a, b, res) for a, b in zip(df["lat"], df["lon"])])


def _anel(celulas_alvo, k):
    proibidas = set()
    for c in set(celulas_alvo):
        proibidas.update(h3.grid_disk(c, k))
    return proibidas


def dividir_blocos_h3(df, res, taxas, seed, buffer_aneis=0, buffer_res=None):
    celulas = celulas_h3(df, res)
    unicas, contagem = np.unique(celulas, return_counts=True)
    ordem = np.random.default_rng(seed).permutation(len(unicas))
    n = len(df)
    lim_tr, lim_va = taxas[0] * n, (taxas[0] + taxas[1]) * n
    destino, acumulado = {}, 0
    for i in ordem:
        destino[unicas[i]] = 0 if acumulado < lim_tr else (1 if acumulado < lim_va else 2)
        acumulado += contagem[i]
    s = pd.Series([destino[c] for c in celulas], index=df.index)
    descartados = 0
    if buffer_aneis > 0:                        # descarta do treino as linhas a <= k anéis de qualquer linha de val/teste
        r = buffer_res or res
        fina = celulas if r == res else celulas_h3(df, r)
        proibidas = _anel(fina[(s > 0).to_numpy()], buffer_aneis)
        remover = (s == 0).to_numpy() & np.isin(fina, list(proibidas))
        descartados = int(remover.sum())
        s[remover] = -1
    META_DIV[("blocos_h3", seed)] = {"descartados_buffer": descartados}
    return s


def dividir_por_grupo(chaves, taxas, seed, indice):
    # Todos os registros de um mesmo grupo ficam no mesmo conjunto.
    unicas, contagem = np.unique(chaves, return_counts=True)
    ordem = np.random.default_rng(seed).permutation(len(unicas))
    n = len(chaves)
    lim_tr, lim_va = taxas[0] * n, (taxas[0] + taxas[1]) * n
    destino, acumulado = {}, 0
    for i in ordem:
        destino[unicas[i]] = 0 if acumulado < lim_tr else (1 if acumulado < lim_va else 2)
        acumulado += contagem[i]
    return pd.Series([destino[c] for c in chaves], index=indice)


def dividir_temporal_movel_excl(df, taxas, col_data, k, largura=None, min_treino=0.3):
    # Como a origem móvel, mas remove de treino/validação as linhas cuja coordenada aparece no teste da repetição.
    s = dividir_temporal_movel(df, taxas, col_data, k, largura, min_treino)
    coords_teste = set(df.loc[s == 2, "grupo_coord"])
    remover = (s.isin([0, 1])) & df["grupo_coord"].isin(coords_teste)
    META_DIV[("temporal_movel_excl", k)] = {"descartados_coord": int(remover.sum())}
    s[remover] = -1
    return s


def dividir(df, tipo, cfg, seed):
    if tipo == "temporal":
        return dividir_temporal(df, cfg["taxas"], cfg["col_data"])
    if tipo == "temporal_movel":                 # a repetição é inferida da semente (seed = cfg["seed"] + repetição)
        return dividir_temporal_movel(df, cfg["taxas"], cfg["col_data"], seed - cfg["seed"],
                                      cfg.get("janela_frac"), cfg.get("min_treino_frac", 0.3))
    if tipo == "temporal_movel_excl":            # sem coordenadas compartilhadas entre treino/val e teste
        s = dividir_temporal_movel_excl(df, cfg["taxas"], cfg["col_data"], seed - cfg["seed"],
                                        cfg.get("janela_frac"), cfg.get("min_treino_frac", 0.3))
        META_DIV[(tipo, seed)] = META_DIV.pop((tipo, seed - cfg["seed"]))
        return s
    if tipo == "blocos_h3":
        return dividir_blocos_h3(df, cfg["h3_res_blocos"], cfg["taxas"], seed,
                                 cfg.get("buffer_h3_k", 0), cfg.get("buffer_h3_res"))
    if tipo == "pronta":                         # partição já calculada (usada na comparação com as GNNs)
        return DIVISAO_PRONTA[seed].reindex(df.index).fillna(-1).astype(int)
    if tipo == "grupo_coord":                    # todas as unidades de uma coordenada no mesmo conjunto
        return dividir_por_grupo(df["grupo_coord"].to_numpy(), cfg["taxas"], seed, df.index)
    if tipo == "grupos_imovel":                  # mantida como comparação do vazamento por imóvel
        return dividir_por_grupo(df["id_imovel"].to_numpy(), cfg["taxas"], seed, df.index)
    raise ValueError(f"divisão desconhecida: {tipo}")
