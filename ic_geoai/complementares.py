"""Análises complementares sobre as previsões salvas (seção 8.10)."""

from pathlib import Path

import numpy as np
import pandas as pd

from .analises import _md
from .config import CONFIG
from .dados import FORTALEZA, _nome_coluna
from .divisoes import dividir, dividir_temporal_movel
from .estatistica import agregar_repeticoes, ape, clusters_da_divisao, decidir, holm, metricas
from .executor import executar_sem_tocar_duan


# 8.10 Funções das análises complementares (itens 2 a 9)
_ARV = ("Ridge", "RandomForest", "LightGBM", "XGBoost")


_CH = ["divisao", "representacao", "modelo"]


def _tentar(nome, f, *a, **k):
    # Uma análise que falha não derruba as demais ("Executar tudo" sem supervisão).
    try:
        return f(*a, **k)
    except Exception as e:
        print(f"[{nome}] não executado: {type(e).__name__}: {e}")
        return None


def _salvar_md(nome, titulo, blocos, pasta=None):
    p = Path(pasta or CONFIG["pasta_saidas"]); p.mkdir(parents=True, exist_ok=True)
    corpo = [f"# {titulo}\n"]
    for sub, conteudo in blocos:
        corpo.append(f"## {sub}\n")
        corpo.append(_md(conteudo, index=False) if isinstance(conteudo, pd.DataFrame) else str(conteudo))
        corpo.append("")
    (p / nome).write_text("\n".join(corpo) + "\n")
    return p / nome


def _deltas_rep(previsoes, alvo, divisao, a, b, cl=None):
    # delta por repetição = 100 * (APE_b - APE_a), em pontos percentuais; positivo = `a` erra menos. a, b = (representação, modelo).
    saida = []
    for rep_i in sorted({r for (d, r, _, _) in previsoes if d == divisao}):
        pa, pb = previsoes.get((divisao, rep_i, *a)), previsoes.get((divisao, rep_i, *b))
        if pa is None or pb is None:
            continue
        idx = pa.index.intersection(pb.index)
        y = alvo.loc[idx].to_numpy()
        saida.append((rep_i, 100 * (ape(y, pb.loc[idx].to_numpy()) - ape(y, pa.loc[idx].to_numpy())),
                      None if cl is None else cl.loc[idx].to_numpy()))
    return saida


# ---------------------------------------------------------------- item 8: janelas, tamanhos e defasagem de datas
def tabela_janelas(df, cfg, resultados=None):
    # Tamanho e período de treino/validação/teste de cada janela temporal. Com taxas (0,7; 0,1; 0,2), a origem móvel usa
    # janela de teste = taxas[2] / 2 = 10% da base (não 20%): é isto que deve constar no texto do artigo.
    linhas = []
    for divisao in [d for d in cfg["divisoes"] if d.startswith("temporal")]:
        for rep_i in range(cfg["n_repeticoes"]):
            try:
                s = dividir(df, divisao, cfg, cfg["seed"] + rep_i)
            except ValueError as e:
                linhas.append({"divisao": divisao, "janela": rep_i, "observacao": str(e)[:90]}); continue
            lin = {"divisao": divisao, "janela": rep_i}
            for nome, p in (("treino", 0), ("val", 1), ("teste", 2)):
                m = s == p
                lin[f"n_{nome}"] = int(m.sum())
                if m.any():
                    lin[f"{nome}_de"] = df.loc[m, cfg["col_data"]].min().date()
                    lin[f"{nome}_ate"] = df.loc[m, cfg["col_data"]].max().date()
            lin["n_descartados"] = int((s == -1).sum())
            lin["pct_teste_da_base"] = round(100 * lin["n_teste"] / len(df), 2)
            linhas.append(lin)
    tab = pd.DataFrame(linhas)
    if resultados is not None and len(tab) and "n_treino" in resultados:
        extra = (resultados.groupby(["divisao", "repeticao"])[["n_treino", "q_removidos_treino"]].first().reset_index()
                 .rename(columns={"repeticao": "janela", "n_treino": "n_treino_apos_corte", "q_removidos_treino": "removidos_pelo_corte"}))
        tab = tab.merge(extra, on=["divisao", "janela"], how="left")
    return tab


def defasagem_datas(df, cfg):
    # Defasagem entre a data usada nas divisões (cadastro) e a data real da transação, nas linhas que têm as duas.
    # Mede também quantas linhas mudariam de partição se a divisão usasse a data da transação, com os mesmos limites.
    if "data_transacao" not in df or df["data_transacao"].notna().sum() == 0:
        print("data_transacao ausente: defasagem não medida"); return None
    col = cfg["col_data"]
    sub = df[df["data_transacao"].notna()]
    lag = (sub[col] - sub["data_transacao"]).dt.days
    q = lag.quantile([0.25, 0.5, 0.75, 0.9, 0.99])
    resumo = pd.DataFrame([{"n_com_data_transacao": len(sub), "pct_da_base": round(100 * len(sub) / len(df), 2),
                            "min_dias": int(lag.min()), "p25": q[0.25], "mediana": q[0.5], "p75": q[0.75], "p90": q[0.9],
                            "p99": q[0.99], "max_dias": int(lag.max()), "pct_defasagem_negativa": round(100 * (lag < 0).mean(), 2)}])
    cobertura = (df.assign(ano=df[col].dt.year, tem=df["data_transacao"].notna()).groupby("ano")
                   .agg(n=("tem", "size"), pct_com_data_transacao=("tem", lambda v: round(100 * v.mean(), 1))).reset_index())
    # impacto no atributo tempo_meses (calculado a partir do cadastro): erro de tempo, em meses
    resumo["erro_tempo_meses_mediano"] = round(float(lag.median()) / 30.44, 2)
    linhas = []
    for k in range(cfg["n_repeticoes"]):
        try:
            s = dividir_temporal_movel(df, cfg["taxas"], col, k)
        except ValueError:
            break
        t_va, t_te = df.loc[s == 1, col].min(), df.loc[s == 2, col].min()
        t_fim = df.loc[s == 2, col].max()
        dt = sub["data_transacao"]
        s_t = pd.Series(np.select([dt < t_va, dt < t_te, dt <= t_fim], [0, 1, 2], default=-1), index=sub.index)
        s_c = s.loc[sub.index]
        usados = s_c >= 0
        if not usados.any():
            continue
        linhas.append({"janela": k, "n_com_data_e_usadas": int(usados.sum()),
                       "pct_muda_de_particao": round(100 * (s_t != s_c)[usados].mean(), 2),
                       "teste_com_transacao_antes_do_teste": int(((s_c == 2) & (s_t < 2)).sum()),
                       "treino_val_com_transacao_dentro_ou_apos_o_teste": int(((s_c.isin([0, 1])) & (dt >= t_te)).sum())})
    return {"resumo": resumo, "cobertura_por_ano": cobertura, "troca_de_particao": pd.DataFrame(linhas)}


# ---------------------------------------------------------------- item 2: faixa de quantis do treino
def mape_na_faixa(previsoes, df, cfg, resultados):
    # Para cada combinação: MAPE no teste inteiro e só nas linhas do teste dentro da faixa de quantis do treino (a faixa que o
    # corte usou). A diferença mostra quanto do MAPE vem dos valores extremos que o treino não viu.
    if not cfg.get("corte_quantis_apos_split"):
        print("corte_quantis_apos_split desligado: o teste já foi aparado junto com a base"); return None
    faixa = resultados.groupby(["divisao", "repeticao"])[["q_lo", "q_hi"]].first()
    linhas = []
    for (d, r, rn, mn), p in previsoes.items():
        y = df.loc[p.index, cfg["col_alvo"]].to_numpy()
        lo, hi = faixa.loc[(d, r)]
        dentro = (y >= lo) & (y <= hi)
        a, b = metricas(y, p.to_numpy()), metricas(y[dentro], p.to_numpy()[dentro])
        linhas.append({"divisao": d, "representacao": rn, "modelo": mn, "MAPE_todo": a["MAPE"], "MAPE_na_faixa": b["MAPE"],
                       "MdAPE_todo": a["MdAPE"], "MdAPE_na_faixa": b["MdAPE"], "pct_teste_fora": 100 * (~dentro).mean()})
    return pd.DataFrame(linhas).groupby(_CH).mean().round(3).reset_index()


# ---------------------------------------------------------------- item 3: ganho da localização
def ganho_da_localizacao(previsoes, df, cfg, resultados, alfa=0.05):
    # Compara, para cada modelo, R_nenhuma (só atributos e tempo) com cada representação e cada representação com a R0 (coordenadas).
    # delta = erro da base - erro da representação, em pp de MAPE; positivo = a representação erra menos. Bootstrap por cluster,
    # Holm dentro de cada divisão. A margem de equivalência é a de cfg["margem_equiv_pp"] (a confirmar).
    alvo = df[cfg["col_alvo"]]
    teste = resultados.groupby(_CH)["teste_MAPE"].mean()
    val = resultados.groupby(_CH)["val_MAPE"].mean()
    margem = cfg.get("margem_equiv_pp") if cfg.get("tost") else None
    n_boot = min(cfg["n_boot"], 2000)
    linhas, decomp = [], []
    for divisao in teste.index.get_level_values("divisao").unique():
        t, v = teste.xs(divisao, level="divisao"), val.xs(divisao, level="divisao")
        if not any(r == "R_nenhuma" for r, _ in t.index):
            continue
        cl = pd.Series(clusters_da_divisao(df, divisao, cfg), index=df.index)
        bruto = []
        for mod in [m for m in _ARV if ("R_nenhuma", m) in t.index]:
            reps = [r for (r, m) in t.index if m == mod and r not in ("R_nenhuma",)]
            pares = [(r, "R_nenhuma", f"R_nenhuma -> {r}") for r in reps]
            pares += [(r, "R0_coords", f"R0_coords -> {r}") for r in reps if r != "R0_coords" and ("R0_coords", mod) in t.index]
            for rep_a, rep_b, nome in pares:
                dr = _deltas_rep(previsoes, alvo, divisao, (rep_a, mod), (rep_b, mod), cl)
                if not dr:
                    continue
                res = agregar_repeticoes([d for _, d, _ in dr], [c for _, _, c in dr], n=n_boot, seed=cfg["seed"])
                bruto.append((mod, nome, rep_a, rep_b, res))
            cand = [r for r in reps if ("R_nenhuma", mod) in t.index]
            if cand:
                melhor = min(cand, key=lambda r: v[(r, mod)])      # escolhida pela validação
                tot = t[("R_nenhuma", mod)] - t[(melhor, mod)]
                coord = t[("R_nenhuma", mod)] - t[("R0_coords", mod)] if ("R0_coords", mod) in t.index else np.nan
                decomp.append({"divisao": divisao, "modelo": mod, "MAPE_sem_localizacao": round(t[("R_nenhuma", mod)], 2),
                               "MAPE_R0": round(t[("R0_coords", mod)], 2) if ("R0_coords", mod) in t.index else np.nan,
                               "melhor_pela_validacao": melhor, "MAPE_melhor": round(t[(melhor, mod)], 2),
                               "ganho_total_pp": round(tot, 2), "ganho_so_com_coordenadas_pp": round(coord, 2),
                               "ganho_alem_das_coordenadas_pp": round(tot - coord, 2),
                               "pct_do_ganho_alem_das_coordenadas": round(100 * (tot - coord) / tot, 1) if tot else np.nan})
        if bruto:
            ph = holm([b[4]["p"] for b in bruto])
            for (mod, nome, rep_a, rep_b, res), p_h in zip(bruto, ph):
                linhas.append({"divisao": divisao, "modelo": mod, "comparacao": nome, "delta_MAPE_pp": round(res["delta"], 3),
                               "ic95": f"[{res['ic95'][0]:.3f}; {res['ic95'][1]:.3f}]", "p_holm": round(float(p_h), 4),
                               "decisao": decidir(res, margem, float(p_h), alfa), "n_clusters": res["n_clusters"],
                               "MAPE_base": round(teste[(divisao, rep_b, mod)], 2), "MAPE_comparado": round(teste[(divisao, rep_a, mod)], 2)})
    return pd.DataFrame(linhas), pd.DataFrame(decomp)


# ---------------------------------------------------------------- item 6: janelas, margem e decomposição
def delta_por_janela(previsoes, df, cfg, resultados):
    # Diferença pareada (outro - referência), em pp de MAPE, em cada janela, com média e desvio entre janelas.
    # Positivo = a referência (menor MAPE de validação) erra menos. O desvio entre janelas é a medida de variação ao longo do tempo.
    alvo = df[cfg["col_alvo"]]
    val = resultados.groupby(_CH)["val_MAPE"].mean()
    linhas = []
    for divisao in val.index.get_level_values("divisao").unique():
        v = val.xs(divisao, level="divisao")
        ref = v.idxmin()
        for outro in [o for o in v.index if o != ref]:
            dr = _deltas_rep(previsoes, alvo, divisao, ref, outro)
            if not dr:
                continue
            medias = np.array([d.mean() for _, d, _ in dr])
            lin = {"divisao": divisao, "referencia": f"{ref[0]} · {ref[1]}", "comparado_com": f"{outro[0]} · {outro[1]}"}
            lin.update({f"janela_{r}": round(float(d.mean()), 3) for r, d, _ in dr})
            lin.update({"media_pp": round(float(medias.mean()), 3), "dp_entre_janelas_pp": round(float(medias.std(ddof=1)), 3) if len(medias) > 1 else np.nan,
                        "n_janelas": len(medias), "ref_vence_em": f"{int((medias > 0).sum())}/{len(medias)}"})
            linhas.append(lin)
    return pd.DataFrame(linhas)


def sensibilidade_margem(comp, margens):
    # Quantas comparações de cada divisão são "equivalentes" para cada margem. "diferente" não depende da margem.
    if comp is None or "ic90_lo" not in comp:
        print("comp sem ic90 (recalcule a 8.3b)"); return None
    linhas = []
    for margem in margens:
        eq = (comp["ic90_lo"] > -margem) & (comp["ic90_hi"] < margem)
        dec = np.where(comp["decisao"] == "diferente", "diferente", np.where(eq, "equivalente", "inconclusivo"))
        for d, g in pd.DataFrame({"divisao": comp["divisao"], "dec": dec}).groupby("divisao"):
            vc = g["dec"].value_counts()
            linhas.append({"margem_pp": margem, "divisao": d, "comparacoes": len(g),
                           **{k: int(vc.get(k, 0)) for k in ("diferente", "equivalente", "inconclusivo")}})
    return pd.DataFrame(linhas)


def decomposicao_variacao(resultados, excluir=("R_nenhuma", "R_h3cod", "R_bairrocod"), modelos=_ARV):
    # Quanto da variação do MAPE de teste vem do modelo, da representação e da interação, depois de tirar o efeito da janela.
    # Grade completa (janela x representação x modelo) com representações que valem para todos os modelos (sem as "_alvo").
    # Também a amplitude (máx - mín) entre modelos e entre representações em cada janela, com média e desvio.
    linhas = []
    for divisao, g in resultados.groupby("divisao"):
        g = g[g["modelo"].isin(modelos) & ~g["representacao"].isin(excluir) & ~g["representacao"].str.endswith("_alvo")]
        for nome, mods in (("com Ridge", [m for m in modelos]), ("só árvores", [m for m in modelos if m != "Ridge"])):
            h = g[g["modelo"].isin(mods)]
            reps = sorted(h["representacao"].unique())
            mods = [m for m in mods if all(((h.representacao == r) & (h.modelo == m)).any() for r in reps)]   # só modelos presentes em todas as representações
            if len(reps) < 2 or len(mods) < 2:
                continue
            janelas = [j for j in sorted(h["repeticao"].unique())
                       if len(h[(h.repeticao == j) & h.representacao.isin(reps) & h.modelo.isin(mods)]) == len(reps) * len(mods)]
            if not janelas:
                continue
            arr = np.array([[[h[(h.repeticao == j) & (h.representacao == r) & (h.modelo == m)]["teste_MAPE"].iloc[0] for m in mods]
                             for r in reps] for j in janelas])                       # (janela, representação, modelo)
            amp_mod = (arr.max(axis=2) - arr.min(axis=2)).mean(axis=1)               # por janela
            amp_rep = (arr.max(axis=1) - arr.min(axis=1)).mean(axis=1)
            c = arr - arr.mean(axis=(1, 2), keepdims=True)                           # tira a dificuldade da janela
            m_ = c.mean(axis=0); gm = m_.mean()
            ss_mod = len(reps) * ((m_.mean(axis=0) - gm) ** 2).sum()
            ss_rep = len(mods) * ((m_.mean(axis=1) - gm) ** 2).sum()
            ss_int = ((m_ - m_.mean(axis=0, keepdims=True) - m_.mean(axis=1, keepdims=True) + gm) ** 2).sum()
            tot = ss_mod + ss_rep + ss_int
            sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
            linhas.append({"divisao": divisao, "modelos": nome, "n_janelas": len(janelas), "n_representacoes": len(reps), "n_modelos": len(mods),
                           "pct_modelo": round(100 * ss_mod / tot, 1) if tot else np.nan, "pct_representacao": round(100 * ss_rep / tot, 1) if tot else np.nan,
                           "pct_interacao": round(100 * ss_int / tot, 1) if tot else np.nan,
                           "amplitude_entre_modelos_pp": f"{amp_mod.mean():.2f} ± {sd(amp_mod):.2f}",
                           "amplitude_entre_representacoes_pp": f"{amp_rep.mean():.2f} ± {sd(amp_rep):.2f}"})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- itens 5 e 9: segmentos observáveis e tipo do imóvel
def _rotulo_padrao(sub):
    cols = [c for c in sub.columns if c.startswith("padrao_")]
    return sub[cols].idxmax(axis=1).str.replace("padrao_", "", regex=False) if cols else None


def _quintis_rotulo(v, fmt="{:.0f}"):
    # Rótulos "Q1 [a a b]" ... "Q5 [...]": a ordem alfabética coincide com a ordem dos quintis (intervalos de pandas em texto não coincidem).
    v = np.asarray(v, float)
    cod = pd.qcut(v, 5, labels=False, duplicates="drop")
    faixas = pd.DataFrame({"c": cod, "v": v}).dropna().groupby("c")["v"].agg(["min", "max"])
    mapa = {c: f"Q{int(c) + 1} [{fmt.format(r['min'])} a {fmt.format(r['max'])}]" for c, r in faixas.iterrows()}
    return pd.Series(cod).map(mapa).to_numpy()


def erro_por_observaveis(previsoes, df, cfg, divisao, rep_nome, mod, n_bairros=10):
    # Erro por segmentos definidos só por atributos observáveis (nunca pelo alvo), então sem o artefato da regressão à média.
    # Junta as previsões de todas as repetições da divisão para a combinação (rep_nome, mod).
    ps = [p for k, p in previsoes.items() if k[0] == divisao and k[2] == rep_nome and k[3] == mod]
    if not ps:
        return {}
    pred = pd.concat(ps)
    sub = df.loc[pred.index]
    y = sub[cfg["col_alvo"]].to_numpy()
    e = (pred.to_numpy() - y) / y
    base = pd.DataFrame({"ape": np.abs(e), "vies": e, "aerr": np.abs(pred.to_numpy() - y)}, index=pred.index)

    def tabela(rotulos, nome):
        t = (base.assign(seg=np.asarray(rotulos, dtype=object)).dropna(subset=["seg"]).groupby("seg", observed=True)
                  .agg(n=("ape", "size"), MAPE=("ape", "mean"), MdAPE=("ape", "median"), MAE=("aerr", "mean"), VIES=("vies", "mean")))
        t[["MAPE", "MdAPE", "VIES"]] *= 100
        t.insert(0, "pct_n", 100 * t["n"] / t["n"].sum())
        return t.round(2).reset_index().rename(columns={"seg": nome})

    saida = {}
    if "tipo_imovel" in sub:
        saida["tipo do imóvel" + (" (proxy)" if str(cfg.get("tipo_origem", "")).startswith("proxy") else "")] = tabela(sub["tipo_imovel"], "tipo")
    top = sub["bairro"].value_counts().head(n_bairros).index
    saida[f"bairro (os {n_bairros} mais frequentes)"] = tabela(np.where(sub["bairro"].isin(top), sub["bairro"], "outros"), "bairro")
    pad = _rotulo_padrao(sub)
    if pad is not None:
        saida["padrão de construção"] = tabela(pad, "padrao")
    for col, nome, fmt in (("area_m2", "área (quintis, m²)", "{:.0f}"), ("idade_anos", "idade (quintis, anos)", "{:.0f}")):
        if col in sub:
            saida[nome] = tabela(_quintis_rotulo(sub[col], fmt), col)
    saida["distância ao centro da amostra (quintis, km)"] = tabela(_quintis_rotulo(np.hypot(sub["x"], sub["y"]) / 1000, "{:.1f}"), "dist_km")
    saida["ano da data usada na divisão"] = tabela(sub[cfg["col_data"]].dt.year, "ano")
    return saida


def descricao_tipo(df, cfg):
    # Quantos imóveis de cada tipo, preço mediano e, se a origem for o proxy, quão bem ele separa prédios de lotes isolados.
    if "tipo_imovel" not in df:
        return None
    n_coord = df.groupby("grupo_coord")["grupo_coord"].transform("size") if "grupo_coord" in df else pd.Series(1, index=df.index)
    t = (df.assign(_compart=n_coord > 1).groupby("tipo_imovel")
           .agg(n=("tipo_imovel", "size"), preco_mediano=(cfg["col_alvo"], "median"), area_mediana=("area_m2", "median"),
                pct_na_coordenada_compartilhada=("_compart", lambda v: round(100 * v.mean(), 1))).round(1).reset_index())
    t.insert(0, "origem", cfg.get("tipo_origem", "?"))
    return t


# ---------------------------------------------------------------- reexecuções pequenas (modelos de árvore, poucas repetições)
def _rodar_prev(df, cfg, representacoes, modelos, comb, n_rep=None, divisoes=None):
    # Como _rodar, mas devolve também as previsões. Usa o executor isolado: PREVISOES_DUAN da execução principal não pode ser sobrescrita.
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        r, p = executar_sem_tocar_duan(df, dict(cfg, checkpoint=False, n_repeticoes=n_rep or cfg["sens_n_rep"],
                                                divisoes=divisoes or cfg["sens_divisoes"]), representacoes, modelos, comb)
    return r, p


def _combinacoes_sens(cfg, representacoes, modelos, reps=("R_nenhuma", "R0_coords")):
    return [(r, m) for r in reps if r in representacoes for m in cfg["sens_modelos"] if m in modelos]


def exp_sensibilidade_corte(df, cfg, representacoes, modelos):
    # Item 2. A: protocolo (corte só no treino; teste íntegro). B: v4 (corte na base inteira, antes da divisão; treino e teste aparados).
    # D: sem corte. "A na faixa": o teste de A restrito à faixa dos quantis do treino (mesmas linhas que o B avalia, em geral).
    if not cfg.get("corte_quantis_apos_split"):
        print("o df já foi aparado no carregamento (v4); a sensibilidade exige corte_quantis_apos_split=True"); return None
    alvo, comb = cfg["col_alvo"], _combinacoes_sens(cfg, representacoes, modelos)
    lo, hi = df[alvo].quantile(FORTALEZA["limites"]["quantis_alvo"])
    df_v4 = df[df[alvo].between(lo, hi)]
    r_a, p_a = _rodar_prev(df, dict(cfg, corte_quantis_apos_split=True), representacoes, modelos, comb)
    r_b, _ = _rodar_prev(df_v4, dict(cfg, corte_quantis_apos_split=False), representacoes, modelos, comb)
    r_d, _ = _rodar_prev(df, dict(cfg, corte_quantis_apos_split=False), representacoes, modelos, comb)
    faixa = r_a.groupby(["divisao", "repeticao"])[["q_lo", "q_hi"]].first()
    linhas = []
    for (d, r, rn, mn), p in p_a.items():
        y = df.loc[p.index, alvo].to_numpy()
        l_, h_ = faixa.loc[(d, r)]
        dentro = (y >= l_) & (y <= h_)
        m = metricas(y[dentro], p.to_numpy()[dentro])
        linhas.append({"divisao": d, "representacao": rn, "modelo": mn, "A_na_faixa_MAPE": m["MAPE"], "A_na_faixa_MdAPE": m["MdAPE"]})
    na_faixa = pd.DataFrame(linhas).groupby(_CH).mean()
    def agr(r, rot):
        return r.groupby(_CH)[["teste_MAPE", "teste_MdAPE", "teste_VIES"]].mean().rename(columns=lambda c: f"{rot}_{c.replace('teste_', '')}")
    tab = pd.concat([agr(r_a, "A_protocolo"), na_faixa, agr(r_b, "B_v4"), agr(r_d, "D_sem_corte")], axis=1).round(3).reset_index()
    tab.attrs["n_teste_linhas"] = {"A": int(r_a["n_teste"].mean()), "B": int(r_b["n_teste"].mean()), "D": int(r_d["n_teste"].mean())}
    return tab


def exp_alvo_deflacionado(df, cfg, representacoes, modelos):
    # Item 8. Treina em R$/m² deflacionado e devolve a previsão à escala nominal (dividindo pelo fator do mês do teste); as métricas
    # são calculadas no nominal nas duas versões. Requer a coluna fator_defl (FORTALEZA["deflator_csv"]).
    if "fator_defl" not in df or df["fator_defl"].isna().all():
        print("sem fator_defl: informe FORTALEZA['deflator_csv'] (CSV mes,indice; baixar_ipca_sgs() gera um) e recarregue"); return None
    alvo = cfg["col_alvo"]
    nominal = df[alvo] / df["fator_defl"] if cfg.get("alvo") == "deflacionado" else df[alvo]
    d2 = df.assign(preco_nominal=nominal, preco_real=nominal * df["fator_defl"])
    comb = _combinacoes_sens(cfg, representacoes, modelos)
    r_n, _ = _rodar_prev(d2, dict(cfg, col_alvo="preco_nominal"), representacoes, modelos, comb)
    r_r, p_r = _rodar_prev(d2, dict(cfg, col_alvo="preco_real"), representacoes, modelos, comb)
    linhas = []
    for (d, r, rn, mn), p in p_r.items():
        y = d2.loc[p.index, "preco_nominal"].to_numpy()
        m = metricas(y, (p / d2.loc[p.index, "fator_defl"]).to_numpy())
        linhas.append({"divisao": d, "repeticao": r, "representacao": rn, "modelo": mn, **{f"defl_{k}": v for k, v in m.items()}})
    defl = pd.DataFrame(linhas).groupby(_CH)[["defl_MAPE", "defl_MdAPE", "defl_VIES"]].mean()
    nom = r_n.groupby(_CH)[["teste_MAPE", "teste_MdAPE", "teste_VIES"]].mean().rename(columns=lambda c: c.replace("teste_", "nominal_"))
    tab = pd.concat([nom, defl], axis=1)
    tab["MAPE_defl_menos_nominal_pp"] = tab["defl_MAPE"] - tab["nominal_MAPE"]
    return tab.round(3).reset_index()


def exp_tipo_atributo(df, cfg, representacoes, modelos):
    # Item 9. Com e sem o tipo do imóvel como atributo (dummies), modelos de árvore; erro geral e por tipo (previsões do teste).
    if "tipo_imovel" not in df or df["tipo_imovel"].nunique() < 2:
        print("tipo_imovel ausente ou com um só valor"); return None
    dum = pd.get_dummies(df["tipo_imovel"], prefix="tipo", dtype=float)
    dum.columns = [_nome_coluna(c) for c in dum.columns]
    d2 = pd.concat([df, dum], axis=1)
    comb = _combinacoes_sens(cfg, representacoes, modelos)
    r0, p0 = _rodar_prev(d2, cfg, representacoes, modelos, comb)
    r1, p1 = _rodar_prev(d2, dict(cfg, cols_atributos=list(cfg["cols_atributos"]) + list(dum.columns)), representacoes, modelos, comb)
    geral = pd.concat([r0.groupby(_CH)["teste_MAPE"].mean().rename("MAPE_sem_tipo"), r1.groupby(_CH)["teste_MAPE"].mean().rename("MAPE_com_tipo")], axis=1)
    geral["delta_pp(sem - com)"] = geral["MAPE_sem_tipo"] - geral["MAPE_com_tipo"]
    geral["origem_do_tipo"] = cfg.get("tipo_origem", "?")        # "proxy:fracao_ideal" é redundante por construção (a fração ideal já é atributo)
    por_tipo = []
    for rot, prev in (("sem_tipo", p0), ("com_tipo", p1)):
        for (d, r, rn, mn), p in prev.items():
            y = d2.loc[p.index, cfg["col_alvo"]].to_numpy()
            a = pd.DataFrame({"tipo": d2.loc[p.index, "tipo_imovel"].to_numpy(), "ape": ape(y, p.to_numpy())})
            for t, g in a.groupby("tipo"):
                por_tipo.append({"divisao": d, "representacao": rn, "modelo": mn, "tipo": t, "versao": rot, "n": len(g), "MAPE": 100 * g["ape"].mean()})
    pt = (pd.DataFrame(por_tipo).groupby(_CH + ["tipo", "versao"])[["n", "MAPE"]].mean().unstack("versao").round(2))
    pt.columns = [f"{a}_{b}" for a, b in pt.columns]
    return geral.round(3).reset_index(), pt.reset_index()


def exp_fallback_te(df, cfg, representacoes, modelos):
    # Item 4. Codificação com preço da célula H3 em blocos: categoria não vista = média global (padrão) ou média suavizada da célula-mãe.
    # Nos blocos, as células de teste são todas "não vistas": sem fallback a variável vira constante. Mostra quanto o fallback recupera.
    reps = [f"R1_h3r{r}_alvo" for r in cfg["h3_resolucoes"] if f"R1_h3r{r}_alvo" in representacoes]
    if not reps or "blocos_h3" not in cfg["divisoes"]:
        print("sem R1_*_alvo ou sem a divisão blocos_h3"); return None
    comb = [(r, m) for r in reps + ["R0_coords"] for m in cfg["sens_modelos"] if m in modelos]
    cols = ["representacao", "modelo", "teste_MAPE", "teste_VIES", "frac_nv_val", "frac_nv_teste", "te_frac_nv_oof"]
    blocos = []
    for rot, extra in (("média global (padrão)", dict(te_fallback=None)), ("célula-mãe", dict(te_fallback="pai"))):
        r, _ = _rodar_prev(df, dict(cfg, **extra), representacoes, modelos, comb, divisoes=["blocos_h3"])
        blocos.append(r.groupby(["representacao", "modelo"])[[c for c in cols[2:] if c in r]].mean().round(4).assign(fallback=rot).reset_index())
    return pd.concat(blocos, ignore_index=True)
