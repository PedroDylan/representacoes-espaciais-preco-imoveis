"""Análise confirmatória do PROTOCOLO.md: hipóteses H1 a H3, uma diferença por execução e inferência entre as execuções."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .analises import _md
from .estatistica import agregar_entre_execucoes, ape, bootstrap_cluster_estat, decidir, holm

REF_R0 = "R0_coords · LightGBM"

# hipótese -> (descrição, pares (A, B)); cada lado é ("gnn", variante) ou ("ref", "representação · modelo").
# delta = métrica(A) - métrica(B), em pp: positivo = A erra mais. Em H3, A é a rede com arestas.
HIPOTESES = {
    "H1": ("GNN heterogênea x LightGBM com coordenadas (R0)",
           [(("gnn", "hetero"), ("ref", REF_R0))]),
    "H2": ("GNN heterogênea x homogênea com POIs e sem arestas",
           [(("gnn", "hetero"), ("gnn", "homo_euclidiano_poi_sem_arestas"))]),
    "H3": ("arestas nas homogêneas euclidianas, com e sem POIs (média dos dois pares)",
           [(("gnn", "homo_euclidiano"), ("gnn", "homo_euclidiano_sem_arestas")),
            (("gnn", "homo_euclidiano_poi"), ("gnn", "homo_euclidiano_poi_sem_arestas"))]),
}
ESTAT = {"MAPE": "media", "MdAPE": "mediana"}


def carregar_execucoes(cfg):
    # Lê o que salvar_referencia_grafos gravou (previsões de teste por execução), sem calcular nada.
    pasta = Path(cfg.get("pasta_grafos", "grafos_cache")) / "previsoes_execucao"
    return [pickle.load(open(p, "rb")) for p in sorted(pasta.glob("*.pkl"))] if pasta.exists() else []


def _apes(ex, lado):
    tipo, nome = lado
    P = ex["gnn" if tipo == "gnn" else "ref"].get(nome)
    if P is None:
        return None
    y = ex["y"].to_numpy()
    return np.column_stack([ape(y, P.loc[ex["y"].index, c].to_numpy()) for c in P.columns])


def delta_da_execucao(ex, pares, metrica, n_boot=5000, seed=0):
    # Diferença da métrica numa execução, em pp, com IC95 por bootstrap de clusters dentro da execução (complemento: a inferência é entre execuções).
    mats = []
    for a, b in pares:
        A, B = _apes(ex, a), _apes(ex, b)
        if A is None or B is None:
            return None
        mats.append((A, B))
    r = bootstrap_cluster_estat(mats, ex["cluster"].to_numpy(), estat=ESTAT[metrica], n=n_boot, seed=seed)
    return {"delta_pp": 100 * r["delta"], "ic95_inf": 100 * r["ic95"][0], "ic95_sup": 100 * r["ic95"][1],
            "n_teste": len(ex["y"]), "n_clusters": r["n_clusters"], "n_sementes": max(A.shape[1] for A, _ in mats)}


def analise_confirmatoria(cfg, execucoes=None, metricas=None, divisao_primaria="temporal_movel", min_execucoes=6, n_boot=None):
    # Devolve (por_execucao, resumo). resumo: uma linha por (métrica, hipótese, divisão) com média e desvio das diferenças entre execuções,
    # IC95 e p por bootstrap das execuções, IC95 e p de t, e a decisão. Só a métrica primária da divisão primária, com pelo menos
    # min_execucoes execuções, entra na correção de Holm e na decisão confirmatória; o resto sai como descritivo.
    execucoes = execucoes if execucoes is not None else carregar_execucoes(cfg)
    primaria = cfg.get("metrica_primaria", "MAPE")
    metricas = metricas or [primaria] + [m for m in ESTAT if m != primaria]
    n_boot = n_boot or cfg.get("n_boot", 5000)
    seed = cfg.get("seed", 0)
    linhas = []
    for met in metricas:
        for h, (desc, pares) in HIPOTESES.items():
            for ex in sorted(execucoes, key=lambda e: (e["divisao"], e["repeticao"])):
                r = delta_da_execucao(ex, pares, met, n_boot, seed)
                if r is not None:
                    linhas.append({"metrica": met, "hipotese": h, "divisao": ex["divisao"], "repeticao": ex["repeticao"], **r})
    por_ex = pd.DataFrame(linhas)
    if por_ex.empty:
        return por_ex, pd.DataFrame()
    resumo = []
    for (met, h, div), g in por_ex.groupby(["metrica", "hipotese", "divisao"], sort=False):
        ag = agregar_entre_execucoes(g["delta_pp"].to_numpy(), n=n_boot, seed=seed)
        resumo.append({"metrica": met, "hipotese": h, "descricao": HIPOTESES[h][0], "divisao": div, "n_execucoes": ag["n_execucoes"],
                       "delta_medio_pp": ag["delta"], "dp_entre_execucoes_pp": ag["dp"], "n_execucoes_delta_positivo": ag["n_positivas"],
                       "ic95_bootstrap": f"[{ag['ic95'][0]:.3f}; {ag['ic95'][1]:.3f}]", "p_bootstrap": ag["p"],
                       "ic95_t": f"[{ag['ic95_t'][0]:.3f}; {ag['ic95_t'][1]:.3f}]", "p_t": ag["p_t"],
                       "confirmatoria": bool(met == primaria and div == divisao_primaria and ag["n_execucoes"] >= min_execucoes),
                       "_res": ag})
    resumo = pd.DataFrame(resumo)
    resumo["p_holm"] = np.nan
    resumo["decisao"] = "descritivo"
    conf = resumo["confirmatoria"].to_numpy()
    if conf.any():
        resumo.loc[conf, "p_holm"] = holm(resumo.loc[conf, "p_bootstrap"].to_numpy())
        for i in resumo.index[conf]:
            resumo.loc[i, "decisao"] = decidir(resumo.loc[i, "_res"], cfg.get("margem_equiv_pp"), resumo.loc[i, "p_holm"])
    return por_ex, resumo.drop(columns="_res")


def escrever_confirmatoria(cfg):
    # Roda a análise e grava confirmatoria_por_execucao.csv, confirmatoria_H1_H3.csv e confirmatoria_H1_H3.md em pasta_saidas.
    por_ex, resumo = analise_confirmatoria(cfg)
    if resumo.empty:
        print("Sem previsões por execução no cache: nada a analisar.")
        return por_ex, resumo
    pasta = Path(cfg["pasta_saidas"]); pasta.mkdir(parents=True, exist_ok=True)
    por_ex.round(4).to_csv(pasta / "confirmatoria_por_execucao.csv", index=False)
    resumo.round(4).to_csv(pasta / "confirmatoria_H1_H3.csv", index=False)
    cols = ["metrica", "hipotese", "divisao", "n_execucoes", "delta_medio_pp", "dp_entre_execucoes_pp", "n_execucoes_delta_positivo",
            "ic95_bootstrap", "p_bootstrap", "ic95_t", "p_t", "p_holm", "decisao"]
    tab = _md(resumo[cols].round(4), index=False)
    hip = "\n".join(f"- {h}: {d}" for h, (d, _) in HIPOTESES.items())
    (pasta / "confirmatoria_H1_H3.md").write_text(
        "# Hipóteses H1 a H3 (PROTOCOLO.md)\n\n" + hip + "\n\n"
        f"delta = métrica do primeiro modelo - métrica do segundo, em pontos percentuais; positivo = o primeiro erra mais. "
        f"Métrica primária: {cfg.get('metrica_primaria', 'MAPE')}. A unidade de inferência é a execução (janela de teste): "
        "média e desvio das diferenças entre execuções, IC95 e p por bootstrap das execuções e, como conferência, IC e p de t de Student. "
        "O IC por imóveis (bootstrap de clusters) de cada execução está em confirmatoria_por_execucao.csv. "
        "Holm vale só para H1 a H3, na métrica primária e na divisão temporal; as demais linhas são descritivas. "
        "Com menos de 6 execuções a linha também é descritiva.\n\n" + tab + "\n", encoding="utf-8")
    return por_ex, resumo
