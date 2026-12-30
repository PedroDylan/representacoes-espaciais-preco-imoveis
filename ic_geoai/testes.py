"""Testes sintéticos do notebook (seções 8.1, 8.10 e 9.4). Para rodar: python -m ic_geoai.testes"""

import gzip
import json
import pickle
import tempfile
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from .complementares import (
    decomposicao_variacao, defasagem_datas, delta_por_janela, erro_por_observaveis, ganho_da_localizacao,
    mape_na_faixa, sensibilidade_margem, tabela_janelas,
)
from .config import CONFIG, FASES
from .dados import adicionar_grupos, preparar_df
from .divisoes import META_DIV, _anel, celulas_h3, dividir, n_max_janelas
from .estatistica import (
    agregar_entre_execucoes, bootstrap_cluster_estat, bootstrap_cluster_pareado, bootstrap_pareado, decidir, iaao, metricas,
    moran_i_pesos, quintis_previstos,
)
from .executor import executar_sem_tocar_duan
from . import grafos as _grafos
from .grafos import (
    _arq_ckpt, _classe_comparison, _clusters, _copiar_para, _treinar_hetero, _treinar_homo, ape_sementes, carregar_referencias_grafos,
    comparar_arestas, dados_para_hrn, fabrica_dataload, matriz_sementes, metricas_sementes, plano_grafos,
    preparar_hrn, reverter_alvo, salvar_referencia_grafos, sem_arestas,
)
from .modelos import (
    MODELOS, ModeloGWR, ModeloKNN, ModeloKrigagem, ModeloRidgeEspacial, ModeloTabular, _ridge, _saida,
    registrar_modelos,
)
from .representacoes import (
    CodificadorAlvo, R6Spectral2Vec, RNenhuma, RUnidadeCod, dobras_internas, montar_representacoes,
)


# Os testes montam a própria configuração a partir do CONFIG global, que na fase confirmatória já traz janelas de 5%, clusters H3 e 3 sementes.
# Estes valores fixam o comportamento padrão para que o resultado do teste não dependa da fase em que o fluxo está.
_NEUTRO = dict(janela_frac=None, min_treino_frac=0.3, bootstrap_cluster="coord", bootstrap_h3_res=8, grafos_sementes=1, metrica_primaria="MAPE")

# Testes de divisões, codificação, baselines, R6, estatística, IAAO e Moran (dados sintéticos; rodam em segundos)
def _cidade_teste(n_coords=900, por_coord=3, seed=0, ruido=0.1):
    rng = np.random.default_rng(seed)
    lat = rng.uniform(-3.85, -3.70, n_coords); lon = rng.uniform(-38.60, -38.45, n_coords)
    d = pd.DataFrame({"lat": np.repeat(lat, por_coord), "lon": np.repeat(lon, por_coord)})
    d["data"] = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 1500, len(d)), unit="D")
    d["area_m2"] = rng.uniform(40, 200, len(d)); d["idade_anos"] = rng.uniform(0, 40, len(d))
    d["bairro"] = rng.choice([f"B{i}" for i in range(12)], len(d)); d["id_imovel"] = [f"i{i}" for i in range(len(d))]
    d = d.sort_values("data").reset_index(drop=True)
    d = preparar_df(d); d = adicionar_grupos(d, 0)
    sup = np.sin(d["x"] / 2500) + np.cos(d["y"] / 3500)
    d["preco"] = np.exp(7 + 0.5 * sup + rng.normal(0, ruido, len(d)))
    return d


def testes_v5(verbose=True):
    cfg = dict(CONFIG, **_NEUTRO, taxas=(0.7, 0.1, 0.2), h3_res_blocos=7, buffer_h3_k=1, buffer_h3_res=9, te_folds="agrupado",
               cols_atributos=["area_m2", "idade_anos"], col_unidade="bairro", n_boot=300, seed=1,
               corte_quantis_apos_split=True, grupo_coord=True, duan_smearing=True, r6_componente_conexa=True,
               r6_treino_mesmo_procedimento=True)
    d = _cidade_teste()
    ok = lambda nome: print("  ok:", nome) if verbose else None

    # Divisões
    s = dividir(d, "blocos_h3", cfg, 1)
    assert set(s.unique()) <= {-1, 0, 1, 2} and (s == 0).any() and (s == 2).any()
    c7 = celulas_h3(d, 7)
    assert not (set(c7[s == 0]) & set(c7[s == 2])), "célula compartilhada entre treino e teste"
    fina = celulas_h3(d, 9); proib = _anel(fina[(s > 0).to_numpy()], 1)
    assert not (set(fina[(s == 0).to_numpy()]) & proib), "linha de treino dentro do anel de buffer"
    assert META_DIV[("blocos_h3", 1)]["descartados_buffer"] == int((s == -1).sum()); ok("blocos H3 com buffer")
    s = dividir(d, "grupo_coord", cfg, 1)
    assert not (set(d.loc[s == 0, "grupo_coord"]) & set(d.loc[s == 2, "grupo_coord"])), "coordenada compartilhada"; ok("grupo_coord disjunto")
    s0 = dividir(d, "temporal_movel", cfg, 1); s1 = dividir(d, "temporal_movel_excl", cfg, 1)
    assert (set(d.loc[s0 == 0, "grupo_coord"]) & set(d.loc[s0 == 2, "grupo_coord"])), "teste exige coordenadas repetidas"
    ct = set(d.loc[s1 == 2, "grupo_coord"])
    assert not (set(d.loc[s1.isin([0, 1]), "grupo_coord"]) & ct), "coordenada do teste na temporal com exclusão"
    assert (s1 == 2).sum() == (s0 == 2).sum(); ok("temporal com exclusão de coordenadas")
    # Codificação agrupada, sem vazamento e categoria não vista
    s = dividir(d, "blocos_h3", cfg, 1); tr = d[s == 0]
    dob = dobras_internas(tr, "blocos_h3", cfg)
    g = celulas_h3(tr, 7)
    for i_aj, i_ap in dob:
        assert not (set(g[i_aj]) & set(g[i_ap])), "grupo na dobra de ajuste e de aplicação"
    cod = CodificadorAlvo(); z = np.log(tr["preco"].to_numpy()); cats = tr["bairro"].to_numpy()
    oof = cod.ajustar_transformar(cats, z, 0, dob)
    z2 = z.copy(); z2[dob[0][1]] *= 5                  # muda o preço das linhas da 1ª dobra de aplicação
    oof2 = CodificadorAlvo().ajustar_transformar(cats, z2, 0, dob)
    assert np.allclose(oof[dob[0][1]], oof2[dob[0][1]]), "a codificação de uma linha usa o preço do seu próprio grupo"
    assert abs(cod.transformar(np.array(["categoria_nova"]))[0] - cod.global_) < 1e-12, "categoria não vista deve dar a média global"
    assert cod.frac_nv_ == 1.0; ok("codificação sem vazamento / categoria não vista")
    tdob = dobras_internas(tr, "temporal_movel", cfg)
    assert len(tdob[0][0]) == 0 and all(d.loc[tr.index[a], "data"].max() <= d.loc[tr.index[b], "data"].min() for a, b in tdob[1:]); ok("dobras temporais progressivas")
    # Baselines
    s = dividir(d, "grupo_coord", cfg, 1); tr_, va_, te_ = d[s == 0], d[s == 1], d[s == 2]
    X = lambda x: x[["area_m2", "idade_anos", "x", "y"]].to_numpy(); cols = ["area_m2", "idade_anos", "x", "y"]
    knn = ModeloKNN("k", 10, unico=True); knn.cols = cols
    rg = ModeloTabular("Ridge", _ridge, {"alpha": [1.0]}); rg.cols = cols
    a = knn.ajustar_e_prever(X(tr_), tr_["preco"].to_numpy(), X(va_), va_["preco"].to_numpy(), X(te_), cfg, 0)
    b = rg.ajustar_e_prever(X(tr_), tr_["preco"].to_numpy(), X(va_), va_["preco"].to_numpy(), X(te_), cfg, 0)
    assert metricas(te_["preco"], a["pred_te"])["MAPE"] < metricas(te_["preco"], b["pred_te"])["MAPE"], "kNN deveria vencer o Ridge linear em superfície suave"
    sp = ModeloRidgeEspacial("sp", "splines", {"alpha": [0.01]}); sp.cols = cols
    c = sp.ajustar_e_prever(X(tr_), tr_["preco"].to_numpy(), X(va_), va_["preco"].to_numpy(), X(te_), cfg, 0)
    assert metricas(te_["preco"], c["pred_te"])["MAPE"] < metricas(te_["preco"], b["pred_te"])["MAPE"] / 2, "splines devem reproduzir a superfície conhecida"
    saida = _saida(cfg, va_["preco"].to_numpy(), np.log(va_["preco"].to_numpy()), np.log(te_["preco"].to_numpy()), {}, 1)
    assert abs(saida["fator_duan"] - 1) < 1e-12; ok("kNN > Ridge linear, splines, Duan = 1 sem ruído")
    assert min(12, len(list(ParameterGrid(MODELOS["XGBoost"].grade)))) == 12; ok("orçamento igual")
    # GWR e krigagem em superfície espacial conhecida
    cg = dict(cfg, gwr_krig_max_treino=1200)
    cols2 = ["area_m2", "idade_anos", "x", "y"]
    for M_ in (ModeloGWR(), ModeloKrigagem()):
        M_.cols = cols2
        o = M_.ajustar_e_prever(X(tr_), tr_["preco"].to_numpy(), X(va_), va_["preco"].to_numpy(), X(te_), cg, 0)
        assert metricas(te_["preco"], o["pred_te"])["MAPE"] < metricas(te_["preco"], b["pred_te"])["MAPE"], f"{M_.nome} deveria vencer o Ridge linear em superfície suave"
    ok(f"GWR e krigagem vencem o Ridge linear em superfície suave")
    # robustez do GWR: coordenadas repetidas, dummies
    # localmente constantes e covariáveis do teste muito fora da faixa do treino
    rg = np.random.default_rng(5); ng = 900
    xy_ = np.repeat(rg.uniform(0, 8000, (ng // 3, 2)), 3, axis=0)
    area_ = rg.uniform(40, 200, ng); dum_ = (rg.random(ng) < 0.1) * (xy_[:, 0] > 6000)
    preco_ = 3000 * np.exp(0.002 * area_ / 10 + xy_[:, 0] / 20000) * rg.lognormal(0, 0.15, ng)
    colsg = ["area_m2", "dummy", "x", "y"]
    Xg = np.c_[area_, dum_, xy_]
    Xte_g = Xg[:200].copy(); Xte_g[:, 0] = 1e6                       # área absurda no teste
    og = ModeloGWR(); og.cols = colsg
    rg_ = og.ajustar_e_prever(Xg[200:], preco_[200:], Xg[:100], preco_[:100], Xte_g, dict(cfg, gwr_krig_max_treino=700), 0)
    assert np.isfinite(rg_["pred_te"]).all() and rg_["pred_te"].max() < 5 * preco_.max(), "GWR extrapolou fora da faixa do treino"
    ok("GWR robusto (coordenadas repetidas, dummies constantes, covariável fora da faixa)")
    # R6 com duas regiões distantes
    rng = np.random.default_rng(3)
    dd = pd.DataFrame({"x": np.r_[rng.uniform(0, 3000, 200), rng.uniform(60000, 63000, 200)],
                       "y": np.r_[rng.uniform(0, 3000, 200), rng.uniform(0, 3000, 200)],
                       "area_m2": 50.0, "idade_anos": 5.0})
    r6 = R6Spectral2Vec(dict(cfg, r6_componente_conexa=True), 4, 8)
    Xr = r6.ajustar_transformar_treino(dd, 0)
    assert r6.info_["r6_comp_antes"] == 2 and r6.info_["r6_comp_depois"] == 1 and np.isfinite(Xr.to_numpy()).all(); ok("R6 detecta e trata componentes")
    # Estatística
    rng = np.random.default_rng(0)
    r = bootstrap_cluster_pareado(np.ones(60), np.ones(60), np.repeat(np.arange(6), 10), n=300)
    assert r["delta"] == 0 and decidir(r, 0.25) == "equivalente"
    # decisão usa Holm: IC95 que exclui zero, mas p_holm alto, não é "diferente"
    rr = {"delta": 0.5, "ic95": (0.1, 0.9), "ic90": (0.2, 0.8), "p": 0.02, "n_clusters": 10}
    assert decidir(rr, 0.25, p_holm=0.8) == "inconclusivo", "decidir ignorou o Holm"
    assert decidir(rr, 0.25, p_holm=0.01) == "diferente"
    assert decidir(rr, 0.25) == "diferente"                      # sem p_holm: IC95 sem ajuste
    rq = {"delta": 0.02, "ic95": (-0.1, 0.14), "ic90": (-0.08, 0.12), "p": 0.7, "n_clusters": 10}
    assert decidir(rq, 0.25, p_holm=1.0) == "equivalente"
    cl = np.repeat(np.arange(40), 10); u = rng.normal(0, 1, 40)[cl]
    dlt = 0.7 + u + rng.normal(0, 0.3, 400)
    r = bootstrap_cluster_pareado(dlt, np.zeros(400), cl, n=500); assert abs(r["delta"] - dlt.mean()) < 1e-9
    cobre, larg_c, larg_s = 0, [], []
    for sim in range(200):
        G, m = 30, 8; cl = np.repeat(np.arange(G), m)
        d_ = 0.5 + rng.normal(0, 1, G)[cl] + rng.normal(0, 0.3, G * m)
        rc = bootstrap_cluster_pareado(d_, np.zeros(len(d_)), cl, n=300, seed=sim)
        _, ic_s = bootstrap_pareado(d_, np.zeros(len(d_)), n_boot=300, seed=sim)
        cobre += rc["ic95"][0] <= 0.5 <= rc["ic95"][1]; larg_c.append(np.diff(rc["ic95"])[0]); larg_s.append(ic_s[1] - ic_s[0])
    assert cobre / 200 >= 0.90, f"cobertura do IC por cluster = {cobre/200:.2f}"
    assert np.mean(larg_c) > np.mean(larg_s), "IC por cluster deveria ser mais largo que o simples"
    if verbose: print(f"  ok: bootstrap por cluster (cobertura {cobre/200:.2f}; largura {np.mean(larg_c):.2f} vs {np.mean(larg_s):.2f})")
    # IAAO
    y = rng.uniform(100, 1000, 500)
    m_ = iaao(y, 0.9 * y); assert m_["COD"] < 1e-9 and abs(m_["PRD"] - 1) < 1e-9 and abs(m_["PRB"]) < 1e-9
    m_ = iaao(y, y ** 0.8 * 3); assert m_["PRD"] > 1 and m_["PRB"] < 0
    qt = quintis_previstos(y, y * np.exp(rng.normal(0, .1, 500))); assert len(qt) == 5; ok("IAAO (razão constante; viés regressivo)")
    # Moran
    co = rng.uniform(0, 1000, (600, 2))
    I, p = moran_i_pesos(co, rng.normal(0, 1, 600), 8, "knn", 199); assert abs(I) < 0.1 and p > 0.01
    I, p = moran_i_pesos(co, co[:, 0] / 100, 8, "idw", 199); assert I > 0.8 and p <= 0.01; ok("Moran (ruído ~0; tendência alta)")
    print("testes_v5: todos passaram")


# Testes sintéticos das análises complementares (rodam em segundos)
def testes_itens_2_9():
    cfg = dict(CONFIG, **_NEUTRO, taxas=(0.7, 0.1, 0.2), h3_res_blocos=7, buffer_h3_k=0, te_folds="agrupado", cols_atributos=["area_m2", "idade_anos"],
               col_unidade="bairro", n_boot=300, seed=1, corte_quantis_apos_split=True, grupo_coord=True, n_repeticoes=3,
               divisoes=["temporal_movel"], sens_modelos=["LightGBM"], sens_divisoes=["temporal_movel", "blocos_h3"], sens_n_rep=2)
    d = _cidade_teste(n_coords=900, por_coord=3, seed=4)
    # --- item 4: codificação com célula-mãe
    c7 = celulas_h3(d, 9); pai = np.array([h3.cell_to_parent(c, 7) for c in c7]); z = np.log(d["preco"].to_numpy())
    cod = CodificadorAlvo(m=10.0)
    g_ = celulas_h3(d, 7)
    from sklearn.model_selection import GroupKFold as _GKF
    dob = list(_GKF(5).split(np.arange(len(d)), groups=g_))
    oof = cod.ajustar_transformar(c7, z, 0, dob, pais=pai)
    z2 = z.copy(); z2[dob[0][1]] *= 5
    oof2 = CodificadorAlvo(m=10.0).ajustar_transformar(c7, z2, 0, dob, pais=pai)
    assert np.allclose(oof[dob[0][1]], oof2[dob[0][1]]), "fallback por célula-mãe vazou o preço da própria dobra"
    nova = np.array(["8980e1d0cb3ffff"]); pai_vista = np.array([pai[0]])
    esperado = (cod.tab_pai_.loc[pai[0], "sum"] + 10 * cod.global_) / (cod.tab_pai_.loc[pai[0], "count"] + 10)
    assert abs(cod.transformar(nova, pai_vista)[0] - esperado) < 1e-9, "célula não vista deve receber a média suavizada da mãe"
    assert abs(cod.transformar(nova, np.array(["x"]))[0] - cod.global_) < 1e-9, "mãe também não vista: média global"
    assert abs(cod.transformar(nova)[0] - cod.global_) < 1e-9
    # padrão inalterado
    a = CodificadorAlvo().ajustar_transformar(c7, z, 0, dob); b = CodificadorAlvo().ajustar_transformar(c7, z, 0, dob, pais=None)
    assert np.allclose(a, b); print("  ok: item 4, fallback por célula-mãe (sem vazamento; padrão inalterado)")
    # --- item 7: Ridge com dummies de bairro
    rng = np.random.default_rng(2)
    d["bairro"] = rng.choice([f"B{i}" for i in range(12)], len(d))
    ef = {b: rng.normal(0, 0.5) for b in d["bairro"].unique()}
    d["preco"] = np.exp(7 + d["bairro"].map(ef).to_numpy() + 0.002 * d["area_m2"] + rng.normal(0, 0.05, len(d)))
    s = dividir(d, "temporal_movel", cfg, cfg["seed"])
    tr, va, te = d[s == 0], d[s == 1], d[s == 2]
    rep = RUnidadeCod(cfg); Xtr = rep.ajustar_transformar_treino(tr, 0)
    cols = [c for c in Xtr.columns]
    mb = ModeloRidgeEspacial("b", "unidadeonehot", {"alpha": [1.0]}); mb.cols = cols
    ml = ModeloTabular("Ridge", _ridge, {"alpha": [1.0]}); ml.cols = [c for c in cols if c != "unidade_cod"]
    XT = lambda x, c: x[c].to_numpy()
    ob = mb.ajustar_e_prever(Xtr[cols].to_numpy(), tr["preco"].to_numpy(), rep.transformar(va)[cols].to_numpy(), va["preco"].to_numpy(), rep.transformar(te)[cols].to_numpy(), cfg, 0)
    Xl = RNenhuma(cfg); Xl_tr = Xl.ajustar_transformar_treino(tr, 0)
    ol = ml.ajustar_e_prever(Xtr[ml.cols].to_numpy(), tr["preco"].to_numpy(), rep.transformar(va)[ml.cols].to_numpy(), va["preco"].to_numpy(), rep.transformar(te)[ml.cols].to_numpy(), cfg, 0)
    mb_, ml_ = metricas(te["preco"], ob["pred_te"])["MAPE"], metricas(te["preco"], ol["pred_te"])["MAPE"]
    assert mb_ < 0.5 * ml_, f"Ridge com dummies de bairro ({mb_:.1f}) deveria vencer o Ridge sem bairro ({ml_:.1f})"
    te2 = te.assign(bairro="Bnovo"); assert (rep.transformar(te2)["unidade_cod"] == -1).all()
    assert np.isfinite(mb.ajustar_e_prever(Xtr[cols].to_numpy(), tr["preco"].to_numpy(), rep.transformar(va)[cols].to_numpy(), va["preco"].to_numpy(), rep.transformar(te2)[cols].to_numpy(), cfg, 0)["pred_te"]).all()
    print(f"  ok: item 7, Ridge com dummies de bairro ({mb_:.1f}%) x Ridge sem bairro ({ml_:.1f}%); bairro novo tratado")
    # --- item 5: MAE nos quintis previstos
    y_ = rng.uniform(100, 1000, 300); qt = quintis_previstos(y_, y_ * np.exp(rng.normal(0, .1, 300)))
    assert "MAE" in qt and (qt["MAE"] > 0).all(); print("  ok: item 5, MAE nos quintis do valor previsto")
    # --- item 8: janelas e defasagem
    tj = tabela_janelas(d, cfg)
    assert len(tj) == 3 and (abs(tj["pct_teste_da_base"] - 10.0) < 0.1).all(), "a janela de teste deve ter metade da fração de teste (10%)"
    d_l = d.assign(data_transacao=d["data"] - pd.to_timedelta(26, unit="D"))
    d_l.loc[d_l.index[::9], "data_transacao"] = pd.NaT
    dd = defasagem_datas(d_l, cfg)
    assert dd["resumo"]["mediana"].iloc[0] == 26 and 0 < dd["resumo"]["pct_da_base"].iloc[0] < 100
    assert (dd["troca_de_particao"]["treino_val_com_transacao_dentro_ou_apos_o_teste"] == 0).all()   # a transação vem antes do cadastro
    d_n = d_l.assign(data_transacao=d_l["data"] + pd.to_timedelta(40, unit="D"))                         # transação depois do cadastro
    dn = defasagem_datas(d_n, cfg); assert (dn["troca_de_particao"]["treino_val_com_transacao_dentro_ou_apos_o_teste"] >= 0).all()
    print("  ok: item 8, janelas de 10% e defasagem de datas")
    # --- item 6: decomposição e margem
    linhas = []
    for j in range(4):
        for ri, rn in enumerate(["R0_coords", "R1_h3r8", "R2_unidade"]):
            for mi, mn in enumerate(["Ridge", "RandomForest", "LightGBM", "XGBoost"]):
                linhas.append({"divisao": "x", "repeticao": j, "representacao": rn, "modelo": mn, "teste_MAPE": 20 + j + (8 if mn == "Ridge" else 0) + 0.2 * ri + 0.5 * mi})
    dv = decomposicao_variacao(pd.DataFrame(linhas))
    assert dv.loc[dv.modelos == "com Ridge", "pct_modelo"].iloc[0] > 90 and dv.loc[dv.modelos == "só árvores", "n_modelos"].iloc[0] == 3
    comp_t = pd.DataFrame({"divisao": ["a", "a", "a"], "decisao": ["inconclusivo", "diferente", "inconclusivo"],
                           "ic90_lo": [-0.1, 0.2, -0.6], "ic90_hi": [0.1, 0.5, 0.7]})
    sm = sensibilidade_margem(comp_t, [0.25, 1.0])
    assert sm.loc[sm.margem_pp == 0.25, "equivalente"].iloc[0] == 1 and sm.loc[sm.margem_pp == 1.0, "equivalente"].iloc[0] == 2
    print("  ok: item 6, decomposição modelo x representação e sensibilidade da margem")
    # --- itens 3, 5 e 6 com previsões de verdade (R_nenhuma x R0 x R6), temporal e blocos
    d = _cidade_teste(n_coords=900, por_coord=3, seed=4)
    d["bairro"] = rng.choice([f"B{i}" for i in range(12)], len(d))
    d["tipo_imovel"] = np.where(rng.random(len(d)) < 0.5, "casa", "apartamento")
    cfg2 = dict(cfg, divisoes=["temporal_movel", "blocos_h3"], n_repeticoes=3, n_iter_busca=2, modo="completo", baselines=True, tost=True, margem_equiv_pp=0.25,
                bootstrap="cluster", h3_resolucoes=[8], te_fallback=None)
    reps_ = {k: v for k, v in montar_representacoes(cfg2, pd.DataFrame({"lat": [-3.7], "lon": [-38.5], "categoria": ["comercio"]})).items() if k in ("R_nenhuma", "R0_coords", "R2_unidade")}
    mods_ = {k: MODELOS[k] for k in ("Ridge", "LightGBM")}
    comb_ = [(r, m) for r in reps_ for m in mods_]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        res_, prev_ = executar_sem_tocar_duan(d, dict(cfg2, checkpoint=False), reps_, mods_, comb_)
    gl, dc = ganho_da_localizacao(prev_, d, cfg2, res_)
    lin = gl[(gl.divisao == "temporal_movel") & (gl.modelo == "LightGBM") & (gl.comparacao == "R_nenhuma -> R0_coords")]
    assert len(lin) == 1 and lin["delta_MAPE_pp"].iloc[0] > 0 and lin["decisao"].iloc[0] == "diferente", "a localização deveria ajudar na superfície sintética"
    assert (dc["ganho_total_pp"] > 0).all(), "o ganho total sobre a base sem localização deveria ser positivo na superfície sintética"
    assert np.allclose(dc["ganho_alem_das_coordenadas_pp"], dc["ganho_total_pp"] - dc["ganho_so_com_coordenadas_pp"], atol=0.02)   # pode ser negativo: a validação escolhe a representação, o teste decide
    dj = delta_por_janela(prev_, d, cfg2, res_); assert {"media_pp", "dp_entre_janelas_pp", "ref_vence_em"} <= set(dj.columns)
    eo = erro_por_observaveis(prev_, d, cfg2, "temporal_movel", "R0_coords", "LightGBM")
    k_tipo = next(k for k in eo if k.startswith("tipo do imóvel"))
    assert abs(eo[k_tipo]["n"].sum() - sum(len(p) for k, p in prev_.items() if k[0] == "temporal_movel" and k[2:] == ("R0_coords", "LightGBM"))) < 1
    dm = pd.DataFrame({"preco": [100.0, 100.0, 100.0, 1.0]})                  # 1 linha extrema (valor 1) fora da faixa [50, 200]
    pm = {("temporal_movel", 0, "R", "M"): pd.Series([100.0] * 4, index=dm.index)}
    rm = pd.DataFrame({"divisao": ["temporal_movel"], "repeticao": [0], "q_lo": [50.0], "q_hi": [200.0]})
    mf = mape_na_faixa(pm, dm, dict(cfg2, col_alvo="preco"), rm)
    assert abs(mf["MAPE_todo"].iloc[0] - 2475.0) < 1e-6 and mf["MAPE_na_faixa"].iloc[0] == 0 and mf["pct_teste_fora"].iloc[0] == 25.0
    qs = erro_por_observaveis(prev_, d, cfg2, "temporal_movel", "R0_coords", "LightGBM")["área (quintis, m²)"]["area_m2"].tolist()
    assert qs == sorted(qs), "quintis fora de ordem"
    print("  ok: itens 3, 5, 6 e 2 sobre previsões reais (sintéticas)")
    print("testes_itens_2_9: todos passaram")


def _retomada_do_treino_final(treinar, chamada_que_cai):
    # Treino final interrompido no meio e retomado do checkpoint tem que dar o mesmo resultado que o treino sem interrupção.
    import tempfile
    import utilis
    from . import grafos
    from .grafos import ESTUDO_OPTUNA
    guardado, a_cada, treino = dict(ESTUDO_OPTUNA), grafos.EPOCAS_POR_CHECKPOINT, utilis.train
    try:
        with tempfile.TemporaryDirectory() as tmp:
            ESTUDO_OPTUNA.update(storage=f"sqlite:///{tmp}/optuna.db", pasta=Path(tmp))
            grafos.EPOCAS_POR_CHECKPOINT = 2
            ESTUDO_OPTUNA["nome"] = "referencia"
            ref, p_ref = treinar()
            ESTUDO_OPTUNA["nome"] = "interrompido"
            chamadas = [0]

            def cai(*a, **k):
                chamadas[0] += 1
                if chamadas[0] == chamada_que_cai:
                    raise KeyboardInterrupt
                return treino(*a, **k)

            utilis.train = cai
            try:
                treinar()
                raise AssertionError("o treino devia ter sido interrompido")
            except KeyboardInterrupt:
                pass
            finally:
                utilis.train = treino
            assert grafos._arq_ckpt().exists()
            ret, p_ret = treinar()
    finally:
        ESTUDO_OPTUNA.clear(); ESTUDO_OPTUNA.update(guardado); grafos.EPOCAS_POR_CHECKPOINT = a_cada; utilis.train = treino
    for k in ("val", "te"):
        assert ref[k].index.equals(ret[k].index) and np.allclose(ref[k].to_numpy(), ret[k].to_numpy(), atol=1e-6)
    assert p_ref["epocas_treinadas"] == p_ret["epocas_treinadas"]


def _referencia_das_gnns(verbose=True):
    # Referência tabular e diferença GNN - tabular: valor conhecido, gravação, releitura e junção das repetições (não usa torch).
    rng = np.random.default_rng(3)
    cfg = dict(CONFIG, **_NEUTRO, seed=1, n_boot=300)
    mape = lambda y, p: float(np.mean(np.abs(y - p.to_numpy()) / y) * 100)
    with tempfile.TemporaryDirectory() as pasta:
        for rep, com_cluster in ((0, True), (1, False)):                # a repetição 1 não tem grupo_coord
            n = 400
            sub = pd.DataFrame({"preco": rng.uniform(1000, 5000, n)}, index=np.arange(1000, 1000 + n))
            if com_cluster:
                sub["grupo_coord"] = rng.integers(0, 80, n)
            idx = sub.index[-100:]; y = sub.loc[idx, "preco"].to_numpy()
            p_gnn = pd.Series(y * rng.normal(1, 0.30, 100), index=idx)    # a GNN erra mais que a referência
            p_ref = pd.Series(y * rng.normal(1, 0.15, 100), index=idx)
            prev = {("temporal_movel", rep, "hetero", "GNN"): p_gnn}
            prev_ref = {("pronta", 0, "R0_coords", "LightGBM"): p_ref}
            linhas = [{"representacao": "hetero", "teste_MAPE": mape(y, p_gnn), "val_MAPE": 20.0}]
            res_ref = pd.DataFrame([{"divisao": "pronta", "repeticao": 0, "representacao": "R0_coords", "modelo": "LightGBM",
                                     "teste_MAPE": mape(y, p_ref)}])
            p_sem = pd.Series(y * rng.normal(1, 0.20, 100), index=idx)    # variante sem arestas, melhor que a com arestas
            prev[("temporal_movel", rep, "homo_euclidiano", "GNN")] = p_gnn
            prev[("temporal_movel", rep, "homo_euclidiano_sem_arestas", "GNN")] = p_sem
            linhas += [{"representacao": "homo_euclidiano", "teste_MAPE": mape(y, p_gnn), "val_MAPE": 20.0},
                       {"representacao": "homo_euclidiano_sem_arestas", "teste_MAPE": mape(y, p_sem), "val_MAPE": 20.0}]
            if rep == 0:                                                  # a hetero tem 3 sementes; o registro guarda uma coluna por semente
                _grafos.SEMENTES_GNN[("temporal_movel", 0, "hetero")] = pd.DataFrame(
                    {0: p_gnn.to_numpy(), 1: p_gnn.to_numpy() * 1.01, 2: p_gnn.to_numpy() * 0.99}, index=idx)
            ref, cmp, abl = salvar_referencia_grafos(pasta, "temporal_movel", rep, sub, linhas, prev, prev_ref, res_ref, cfg)
            _grafos.SEMENTES_GNN.pop(("temporal_movel", 0, "hetero"), None)
            ex = pickle.load(open(Path(pasta) / "previsoes_execucao" / f"temporal_movel_{rep}_400.pkl", "rb"))
            assert ex["divisao"] == "temporal_movel" and ex["repeticao"] == rep and ex["n_amostra"] == 400
            assert ex["y"].index.equals(idx) and np.allclose(ex["y"].to_numpy(), y) and ex["cluster"].index.equals(idx)
            assert set(ex["gnn"]) == {"hetero", "homo_euclidiano", "homo_euclidiano_sem_arestas"} and set(ex["ref"]) == {"R0_coords · LightGBM"}
            assert ex["gnn"]["hetero"].shape == (100, 3 if rep == 0 else 1) and ex["gnn"]["homo_euclidiano"].shape == (100, 1)
            assert ex["ref"]["R0_coords · LightGBM"].index.equals(idx) and np.allclose(ex["ref"]["R0_coords · LightGBM"][0].to_numpy(), p_ref.to_numpy())
            assert len(abl) == 1 and abl["variante"].iloc[0] == "homo_euclidiano"
            esp_a = mape(y, p_gnn) - mape(y, p_sem)
            da = abl["delta_MAPE_pp(com arestas - sem arestas)"].iloc[0]
            assert abs(da - esp_a) < 0.01 and esp_a > 3, "efeito das arestas = MAPE com arestas - MAPE sem arestas"
            la, ha = [float(x) for x in abl["ic95"].iloc[0].strip("[]").split(";")]
            assert la < da < ha
            assert abl["divisao"].iloc[0] == "temporal_movel" and abl["repeticao"].iloc[0] == rep
            esperado = mape(y, p_gnn) - mape(y, p_ref)
            assert len(cmp) == 3 and set(cmp["grafo"]) == {"hetero", "homo_euclidiano", "homo_euclidiano_sem_arestas"}
            cmp = cmp[cmp["grafo"] == "hetero"].reset_index(drop=True)
            d = cmp["delta_MAPE_pp(GNN - tabular)"].iloc[0]
            assert abs(d - esperado) < 0.01 and esperado > 5, "a diferença deve ser a diferença entre os dois MAPE"
            lo, hi = [float(x) for x in cmp["ic95"].iloc[0].strip("[]").split(";")]
            assert lo < d < hi and lo > 0, "o IC deve conter a diferença e, aqui, excluir o zero"
            assert abs(cmp["teste_MAPE_GNN"].iloc[0] - cmp["teste_MAPE_referencia"].iloc[0] - d) < 0.01
            assert (ref["divisao"] == "temporal_movel").all() and (ref["repeticao"] == rep).all() and (ref["n_amostra"] == 400).all()
        from .confirmatoria import carregar_execucoes
        lidas = carregar_execucoes({"pasta_grafos": pasta})
        assert sorted(e["repeticao"] for e in lidas) == [0, 1] and carregar_execucoes({"pasta_grafos": pasta + "/nao_existe"}) == []
        ref_todas, cmp_todas, abl_todas = carregar_referencias_grafos({"pasta_grafos": pasta})
        assert sorted(cmp_todas["repeticao"]) == [0, 0, 0, 1, 1, 1] and sorted(ref_todas["repeticao"]) == [0, 1]
        assert sorted(abl_todas["repeticao"]) == [0, 1]
        vazio = carregar_referencias_grafos({"pasta_grafos": pasta + "/nao_existe"})
        assert len(vazio) == 3 and all(t.empty for t in vazio)
        pc = pd.Series([1.0, 2.0]); sub0 = pd.DataFrame({"preco": [1.0, 1.0]})
        assert comparar_arestas({("a", 0, "homo_euclidiano", "GNN"): pc}, sub0, cfg).empty    # sem a versão sem arestas, nada a comparar
    with tempfile.TemporaryDirectory() as pasta2:                        # clusters H3 (fase confirmatória): a subamostra tem lat e lon
        n = 400
        sub = pd.DataFrame({"preco": rng.uniform(1000, 5000, n), "lat": rng.uniform(-3.85, -3.70, n), "lon": rng.uniform(-38.60, -38.45, n)},
                           index=np.arange(n))
        idx = sub.index[-100:]; y = sub.loc[idx, "preco"].to_numpy()
        p_gnn = pd.Series(y * rng.normal(1, 0.30, 100), index=idx); p_ref = pd.Series(y * rng.normal(1, 0.15, 100), index=idx)
        res_ref = pd.DataFrame([{"divisao": "pronta", "repeticao": 0, "representacao": "R0_coords", "modelo": "LightGBM", "teste_MAPE": mape(y, p_ref)}])
        salvar_referencia_grafos(pasta2, "blocos_h3", 0, sub, [{"representacao": "hetero", "teste_MAPE": mape(y, p_gnn), "val_MAPE": 20.0}],
                                 {("blocos_h3", 0, "hetero", "GNN"): p_gnn}, {("pronta", 0, "R0_coords", "LightGBM"): p_ref}, res_ref,
                                 dict(cfg, bootstrap_cluster="h3", bootstrap_h3_res=8))
        ex = pickle.load(open(Path(pasta2) / "previsoes_execucao" / "blocos_h3_0_400.pkl", "rb"))
        assert (ex["cluster"].to_numpy() == celulas_h3(sub.loc[idx], 8)).all() and ex["cluster"].nunique() > 1
    if verbose:
        print("  ok: referência tabular, diferença GNN - tabular e efeito das arestas: valores, gravação, releitura e junção das repetições")


def _plano_das_gnns(verbose=True):
    # Repetições por divisão e variantes sem arestas no plano de execução (não usa torch).
    cfg = dict(CONFIG, grafos_divisoes=["temporal_movel", "blocos_h3"], grafos_repeticoes=[0, 1, 2],
               grafos_repeticoes_por_divisao={"blocos_h3": [0]},
               grafos_variantes=["homo_euclidiano", "homo_euclidiano_sem_arestas", "hetero"])
    plano = plano_grafos(cfg)
    esperado = {(d, r, v) for v in cfg["grafos_variantes"] for d, rs in (("temporal_movel", (0, 1, 2)), ("blocos_h3", (0,))) for r in rs}
    assert set(plano) == esperado and len(plano) == len(esperado) == 12, "blocos_h3 só na repetição 0; temporal_movel nas 3"
    reps = [r for _, r, _ in plano]
    assert reps == sorted(reps), "a repetição 0 de todas as divisões vem antes das seguintes"
    assert [v for d, r, v in plano if r == 0][:2] == ["homo_euclidiano", "homo_euclidiano"], "variante barata primeiro, divisões juntas"
    sem = plano_grafos(dict(cfg, grafos_repeticoes_por_divisao={}))
    assert len(sem) == 18, "sem a exceção, todas as divisões usam grafos_repeticoes"
    if verbose:
        print("  ok: plano das GNNs: repetições por divisão, ordem e variantes sem arestas")


# 9.4 Testes sintéticos do adaptador (sem OSM): dados, escala, ordem, busca e treino
def testes_grafos(verbose=True):
    _referencia_das_gnns(verbose)
    _plano_das_gnns(verbose)
    try:
        import torch, rustworkx as rx
        preparar_hrn()
        from graphoperation import to_pyg
        from utilis import ScaleTransformer
    except Exception as e:
        print("testes_grafos pulado (dependências do HeteroRoadNet ausentes):", e); return
    ok = lambda n: print("  ok:", n) if verbose else None
    cfg = dict(CONFIG, **_NEUTRO, cols_atributos=["area_m2", "idade_anos"], taxas=(0.7, 0.1, 0.2), seed=1, modo="fumaca")
    df = _cidade_teste(n_coords=500, por_coord=2, seed=5)
    s = dividir(df, "grupo_coord", cfg, 1)
    sub, s_sub = dados_para_hrn(df, s, cfg, 600, seed=1)
    assert len(sub) <= 603 and set(s_sub.unique()) == {0, 1, 2}
    assert not (set(sub.loc[s_sub == 0, "grupo_coord"]) & set(sub.loc[s_sub == 2, "grupo_coord"])); ok("subamostra proporcional e disjunta")
    dataload_f, info = fabrica_dataload(sub, s_sub, cfg)
    d, (lat, lon, raio, crs) = dataload_f(split_rate=(0.7, 0.1, 0.2), scale=True, add_train_price=True)
    tr = d["split_type"] == 0
    assert abs(d.loc[tr, "regression_target"].min() - 0.01) < 1e-9 and abs(d.loc[tr, "regression_target"].max() - 1.01) < 1e-9
    assert np.allclose(reverter_alvo(d["regression_target"], info), sub[cfg["col_alvo"]].to_numpy())
    assert d.loc[~tr, "train_price"].nunique() == 1 and np.allclose(d.loc[tr, "train_price"], d.loc[tr, "regression_target"]); ok("escala MinMax + 0,01 do repositório e reversão")
    # grafo homogêneo sintético (como ComparisonG.homograph)
    feats = ["area_m2", "idade_anos"]; n = len(d); rng = np.random.default_rng(0)
    perm = rng.permutation(n)                                  # ordem dos nós diferente da ordem das linhas
    G = rx.PyGraph(); ids = {}
    for r in perm:
        ids[r] = G.add_node({**{k: float(d.loc[r, k]) for k in ["x", "y"] + feats}, "split_type": int(d.loc[r, "split_type"]),
                             "regression_target": float(d.loc[r, "regression_target"]), "nid": int(r)})
    xy, st = d[["x", "y"]].to_numpy(), d["split_type"].to_numpy(); trn = np.where(st == 0)[0]
    from scipy.spatial import cKDTree
    arv = cKDTree(xy[trn])
    for r in range(n):
        dist, j = arv.query(xy[r], k=4)
        for dd, jj in zip(dist, j):
            if trn[jj] != r:
                G.add_edge(ids[r], ids[trn[jj]], {"weight": float(max(dd, 1.0))})
    tr_g, val_g, test_g = to_pyg(G, "homo", ["x", "y"] + feats, "weight", None, ScaleTransformer(), None)
    ordem = np.array([G[i]["nid"] for i in G.node_indices()])
    pred, params = _treinar_homo(tr_g, val_g, test_g, None, ordem, s_sub.to_numpy(), info["alvo_escalado"], 2, 3, 12, 5, 0, "cpu")
    assert set(pred["te"].index) == set(np.where(s_sub.to_numpy() == 2)[0]) and np.isfinite(pred["te"].to_numpy()).all()
    assert np.isfinite(reverter_alvo(pred["te"].to_numpy(), info)).all(); ok("GNN homogênea: busca, treino, ordem conferida, reversão")
    p3, _ = _treinar_homo(tr_g, val_g, test_g, None, ordem, s_sub.to_numpy(), info["alvo_escalado"], 2, 3, 12, 5, 0, "cpu", n_sementes=3)
    assert len(p3["sementes"]) == 3 and all(x["te"].index.equals(pred["te"].index) for x in p3["sementes"])
    assert np.allclose(p3["te"].to_numpy(), pred["te"].to_numpy()) and np.allclose(p3["sementes"][0]["te"].to_numpy(), pred["te"].to_numpy()), \
        "a semente 0 com 3 sementes tem de reproduzir o resultado de uma semente só"
    assert not np.allclose(p3["sementes"][0]["te"].to_numpy(), p3["sementes"][1]["te"].to_numpy()), "sementes diferentes, previsões diferentes"
    ok("GNN homogênea com 3 sementes: a busca roda uma vez, a semente 0 reproduz o resultado anterior e as outras diferem")
    _retomada_do_treino_final(lambda: _treinar_homo(tr_g, val_g, test_g, None, ordem, s_sub.to_numpy(), info["alvo_escalado"], 2, 3, 12, 50, 0, "cpu"), 6)
    ok("GNN homogênea: treino final interrompido e retomado do checkpoint reproduz o treino contínuo")
    # ablação sem arestas: mesmos nós e variáveis, nenhuma aresta; cada imóvel depende só das próprias variáveis
    from model import HomoGNN
    tr0, va0, te0 = sem_arestas(tr_g), sem_arestas(val_g), sem_arestas(test_g)
    assert tr0.edge_index.shape == (2, 0) and te0.edge_attr.shape[0] == 0 and tr_g.edge_index.shape[1] > 0, "o original não pode ser alterado"
    assert torch.equal(tr0.x, tr_g.x) and torch.equal(tr0.y, tr_g.y) and torch.equal(te0.mask, test_g.mask)
    torch.manual_seed(0); m0 = HomoGNN(8, 0.0, 8, 0.0, 8).eval()
    with torch.no_grad():
        todos = m0(te0).reshape(-1)
        sozinho = torch.stack([m0(type(te0)(x=te0.x[i:i + 1], edge_index=te0.edge_index, edge_attr=te0.edge_attr)).reshape(-1)[0] for i in range(5)])
        com = m0(test_g).reshape(-1)
    assert torch.allclose(todos[:5], sozinho, atol=1e-5), "sem arestas, a previsão de um imóvel não pode depender dos outros"
    assert not torch.allclose(todos, com, atol=1e-5), "com arestas, os vizinhos entram na previsão"
    pred0, _ = _treinar_homo(tr0, va0, te0, None, ordem, s_sub.to_numpy(), info["alvo_escalado"], 2, 3, 12, 5, 0, "cpu")
    assert set(pred0["te"].index) == set(pred["te"].index) and np.isfinite(pred0["te"].to_numpy()).all(); ok("GNN sem arestas: nenhuma aresta, previsão independente dos vizinhos, treino e ordem conferida")
    # grafo heterogêneo sintético (como ComparisonG.dump_road_subg_dataset)
    na = {"road": ["x", "y", "street_count"], "pois": ["x", "y", "p1"], "target": ["x", "y", "train_price"] + feats}
    rd = {k: len(v) for k, v in na.items()}
    esc = ScaleTransformer({"road_coords": xy, "length": np.linspace(1, 500, 50).reshape(-1, 1)})
    ds = {"train_subgs": [], "val_subgs": [], "test_subgs": []}
    for r in range(len(d)):
        g = rx.PyGraph(); rds = []
        for _ in range(6):
            p = xy[rng.integers(0, len(xy))]; rds.append(g.add_node({"x": float(p[0]), "y": float(p[1]), "street_count": 3, "node_label": "road"}))
        for a, b in zip(rds[:-1], rds[1:]): g.add_edge(a, b, {"length": float(rng.uniform(5, 400))})
        for _ in range(2):
            q = g.add_node({"x": float(xy[r][0]) + 5, "y": float(xy[r][1]) + 5, "p1": 1.0, "node_label": "pois"}); g.add_edge(q, rds[0], {"length": 20.0})
        row = {"x": float(xy[r][0]), "y": float(xy[r][1]), "train_price": float(d.loc[r, "train_price"]), **{k: float(d.loc[r, k]) for k in feats}}
        t = g.add_node({**row, "node_label": "target"}); g.add_edge(t, rds[1], {"length": 30.0})
        g.attrs = {"y": float(d.loc[r, "regression_target"]), "split_type": float(d.loc[r, "split_type"]), "radius": 1000.0,
                   "target_feats": str({k: v for k, v in row.items()})}
        data = to_pyg(g, "hetero", na, "length", rd, esc, "length")
        ds[["train_subgs", "val_subgs", "test_subgs"][int(d.loc[r, "split_type"])]].append(data)
    pred, params = _treinar_hetero(ds, s_sub.to_numpy(), info["alvo_escalado"], 2, 2, 6, 3, 16, 0, "cpu")
    assert len(pred["te"]) == int((s_sub == 2).sum()); ok("HeteroRoadNet: busca, treino, ordem das previsões conferida (shuffle=False)")
    ph, _ = _treinar_hetero(ds, s_sub.to_numpy(), info["alvo_escalado"], 2, 2, 6, 3, 16, 0, "cpu", n_sementes=2)
    assert len(ph["sementes"]) == 2 and np.allclose(ph["te"].to_numpy(), pred["te"].to_numpy()), "hetero: semente 0 igual ao resultado de uma semente"
    assert not np.allclose(ph["sementes"][0]["te"].to_numpy(), ph["sementes"][1]["te"].to_numpy()); ok("HeteroRoadNet com 2 sementes")
    _retomada_do_treino_final(lambda: _treinar_hetero(ds, s_sub.to_numpy(), info["alvo_escalado"], 2, 2, 6, 50, 16, 0, "cpu"), 4)
    ok("HeteroRoadNet: treino final interrompido e retomado do checkpoint reproduz o treino contínuo")
    _leitura_do_graph_json(na, esc, xy, d, feats, rng, ok)
    _construcao_em_disco_local(sub, s_sub, cfg, ok)
    _espelho_no_drive(ok)
    print("testes_grafos: todos passaram")


def _leitura_do_graph_json(na, esc, xy, d, feats, rng, ok):
    # dump_road_subg_dataset: o original só olha a primeira linha do graph.json.gz; a subclasse acha cada tipo de nó em qualquer linha.
    import rustworkx as rx
    from comparisongraph import ComparisonG
    ignorar = ["split_type", "regression_target", "nid", "osmid_original", "street_count_x", "node_label", "x", "y", "train_price"]
    padrao = ["split_type", "regression_target", "nid", "osmid_original", "street_count", "node_label", "__networkx_node__",
              "geometry", "osmid", "lon", "lat", "highway", "x", "y", "ref", "train_price"]
    st = lambda dct: {k: str(v) for k, v in dct.items()}
    def linha(r, com_rua=True):
        g = rx.PyGraph(); rds = []
        if com_rua:
            for _ in range(5):
                q = xy[rng.integers(0, len(xy))]; rds.append(g.add_node({"x": float(q[0]), "y": float(q[1]), "street_count": 3, "node_label": "road"}))
            for a, b in zip(rds[:-1], rds[1:]): g.add_edge(a, b, {"length": float(rng.uniform(5, 400)), "travel_time": 1.0, "edge_label": "road"})
        for _ in range(2):
            q = g.add_node({"x": float(xy[r][0]) + 5, "y": float(xy[r][1]) + 5, "p1": 1.0, "node_label": "pois"})
            if com_rua: g.add_edge(q, rds[0], {"length": 20.0, "travel_time": 1.0, "edge_label": "pois"})
        row = {"x": float(xy[r][0]), "y": float(xy[r][1]), "train_price": float(d.loc[r, "train_price"]), **{k: float(d.loc[r, k]) for k in feats}}
        t = g.add_node({**row, "node_label": "target"})
        if com_rua: g.add_edge(t, rds[1], {"length": 30.0, "travel_time": 1.0, "edge_label": "target"})
        g.attrs = {"y": float(d.loc[r, "regression_target"]), "split_type": float(d.loc[r, "split_type"]), "radius": 1000.0, "target_feats": str(row)}
        return json.dumps(rx.node_link_json(g, node_attrs=st, edge_attrs=st, graph_attrs=st))
    def arquivo(pasta, linhas):
        with gzip.open(Path(pasta) / "graph.json.gz", "wt", encoding="utf-8") as f:
            for l in linhas:
                f.write(l + "\n")
    CG = _classe_comparison()
    with tempfile.TemporaryDirectory() as pasta:
        cg = object.__new__(CG); cg.ordens = {}; cg.save_p = pasta; cg.scalers = esc
        rs = list(range(len(d)))[:12]
        arquivo(pasta, [linha(rs[0], com_rua=False)] + [linha(r) for r in rs[1:]])        # primeira linha sem nenhum nó de rua
        try:
            ComparisonG.dump_road_subg_dataset(cg, padrao, ["length"])
            raise AssertionError("o método original deveria quebrar com a primeira linha sem 'road'")
        except KeyError as e:
            assert "road" in str(e)
        cg.dump_road_subg_dataset(padrao, ["length"])
        import torch
        ds = torch.load(Path(pasta) / "hetero_travel_length.pt", weights_only=False)
        todos = [g for v in ds.values() for g in v]
        assert len(todos) == len(rs)
        # largura por tipo: x, y + o que não está na lista de ignorados (street_count é ignorado na lista real, então a rua fica com 2)
        assert {g["road"].x.shape[1] for g in todos} == {2} and {g["pois"].x.shape[1] for g in todos} == {len(na["pois"])}
        assert {g["target"].x.shape[1] for g in todos} == {len(na["target"])}
        sem_rua = [g for g in todos if g["road"].x.abs().sum() == 0]
        assert len(sem_rua) == 1, "a linha sem rua entra no conjunto, com zeros no lugar dos nós de rua"
        arquivo(pasta, [linha(r, com_rua=False) for r in rs[:3]])                          # nenhuma linha com rua
        try:
            cg.dump_road_subg_dataset(padrao, ["length"])
            raise AssertionError("sem nenhum nó de rua o erro deve ser explícito")
        except RuntimeError as e:
            assert "road" in str(e)
    ok("dump_road_subg_dataset: primeira linha sem nós de rua não quebra mais (o original quebra) e erro explícito quando faltam em todas")


def _construcao_em_disco_local(sub, s_sub, cfg, ok):
    # construir_hrn grava no disco local e leva só os .pt para a pasta de cache; cópia confere o tamanho e tenta de novo.
    import torch
    guardados = (_grafos._classe_comparison, _grafos.atributos_ignorados, _grafos.time.sleep, _grafos.shutil.copyfile)
    chamadas = []
    class Falso:
        ordens = {(False, False): [0, 1, 2]}
        def __init__(self, tags, dataload_f, **k):
            chamadas.append(Path(k["save_p"])); self.save_p = k["save_p"]; dataload_f()      # o ComparisonG real chama o dataload no __init__
        def main(self, graph_const, exclude_node_group_attrs):
            (Path(self.save_p) / "graph.json.gz").write_bytes(b"x" * 1000)
            for nome in ("homo_euclidean_data.pt", "hetero_travel_length.pt"):
                torch.save({"n": nome}, Path(self.save_p) / nome)
    try:
        _grafos._classe_comparison = lambda: Falso
        _grafos.atributos_ignorados = lambda cg, CG: []
        _grafos.time.sleep = lambda s: None
        with tempfile.TemporaryDirectory() as raiz:
            pasta = Path(raiz) / "cache" / "temporal_movel_1_5000"
            _grafos.construir_hrn(sub, s_sub, cfg, pasta, ["homo_euclidiano", "hetero"])
            assert sorted(f.name for f in pasta.iterdir()) == ["hetero_travel_length.pt", "homo_euclidean_data.pt", "meta.json"], \
                "o cache leva só os .pt e o meta.json (sem o graph.json.gz e sem .tmp)"
            assert len(chamadas) == 1 and not str(chamadas[0]).startswith(raiz) and not chamadas[0].exists(), "construção local, apagada depois"
            assert torch.load(pasta / "hetero_travel_length.pt", weights_only=False) == {"n": "hetero_travel_length.pt"}
            _grafos._classe_comparison = lambda: (_ for _ in ()).throw(AssertionError("deveria ler do cache"))
            r = _grafos.construir_hrn(sub, s_sub, cfg, pasta, ["homo_euclidiano", "hetero"])
            assert r["pasta"] == pasta and len(chamadas) == 1
            # cópia: primeira tentativa falha, a segunda passa; arquivo truncado nunca vira o definitivo
            orig = guardados[3]; falhas = {"n": 1}
            def instavel(o, dest):
                if falhas["n"]:
                    falhas["n"] -= 1; raise OSError(107, "Transport endpoint is not connected")
                return orig(o, dest)
            _grafos.shutil.copyfile = instavel
            fonte = Path(raiz) / "a.pt"; fonte.write_bytes(b"abc" * 100)
            _copiar_para(fonte, Path(raiz) / "b.pt")
            assert (Path(raiz) / "b.pt").read_bytes() == fonte.read_bytes() and not (Path(raiz) / "b.pt.tmp").exists()
            _grafos.shutil.copyfile = lambda o, dest: Path(dest).write_bytes(b"abc")           # sempre truncado
            try:
                _copiar_para(fonte, Path(raiz) / "c.pt")
                raise AssertionError("cópia truncada deveria falhar")
            except OSError:
                assert not (Path(raiz) / "c.pt").exists()
    finally:
        (_grafos._classe_comparison, _grafos.atributos_ignorados, _grafos.time.sleep, _grafos.shutil.copyfile) = guardados
    ok("construir_hrn: grafos no disco local, só os .pt vão ao cache, leitura do cache e cópia com conferência de tamanho")


def _espelho_no_drive(ok):
    # Optuna e checkpoints trabalham no disco local e são espelhados no Drive; sessão nova retoma só do Drive; falha do Drive não derruba o treino.
    import optuna
    import torch
    from .grafos import ESTUDO_OPTUNA
    g = _grafos
    guardado, dormir, copiar, copyfile = dict(ESTUDO_OPTUNA), g.time.sleep, g._copiar_para, g.shutil.copyfile
    g.time.sleep = lambda s: None
    try:
        with tempfile.TemporaryDirectory() as raiz:
            raiz = Path(raiz); drive = raiz / "drive"; drive.mkdir()
            chamadas = []

            def objetivo(t):
                chamadas.append(t.number)
                return (t.suggest_float("x", -3, 3) - 1) ** 2

            def sessao(local, nome):
                g._restaurar_optuna(drive, local)
                ESTUDO_OPTUNA.update(storage=f"sqlite:///{local / 'optuna.db'}", pasta=local, drive=drive, nome=nome)

            sessao(raiz / "local1", "estudo")
            p1 = g._otimizar(objetivo, 4, 0)
            assert len(chamadas) == 4 and (drive / "optuna.db").exists() and not (drive / "optuna.db-journal").exists()
            assert not (raiz / "local1" / "optuna.instantaneo.db").exists() or (raiz / "local1" / "optuna.db").exists()
            chamadas.clear(); sessao(raiz / "local2", "estudo")                    # disco local novo: só o Drive tem o estudo
            assert g._otimizar(objetivo, 4, 0) == p1 and chamadas == []
            g._otimizar(objetivo, 6, 0)
            assert len(chamadas) == 2
            no_drive = optuna.load_study(study_name="estudo", storage=f"sqlite:///{drive / 'optuna.db'}")
            assert len(no_drive.trials) == 6, "o Drive recebe uma cópia depois de cada trial"
            # o Drive cai no meio do estudo: avisa e o estudo termina com a cópia local
            chamadas.clear()
            g._copiar_para = lambda *a, **k: (_ for _ in ()).throw(OSError(107, "Transport endpoint is not connected"))
            ESTUDO_OPTUNA["nome"] = "com_drive_fora"
            g._otimizar(objetivo, 3, 0)
            assert len(chamadas) == 3
            g._copiar_para = copiar
            # banco estragado no Drive: não é usado, fica de lado, e o estudo recomeça vazio
            drive2 = raiz / "drive2"; drive2.mkdir()
            (drive2 / "optuna.db").write_bytes(b"isto nao e um banco sqlite " * 50)
            g._restaurar_optuna(drive2, raiz / "local3")
            assert not (raiz / "local3" / "optuna.db").exists() and not (drive2 / "optuna.db").exists()
            assert len(list(drive2.glob("optuna.db.estragado-*"))) == 1
            # checkpoint: salvo no local, copiado ao Drive e trazido de volta numa sessão nova
            m = torch.nn.Linear(2, 1); o = torch.optim.SGD(m.parameters(), lr=0.1)
            ESTUDO_OPTUNA.update(pasta=raiz / "local1", drive=drive, nome="variante", storage="x")
            arq = g._arq_ckpt()
            g._salvar_ckpt(arq, 50, m, o, 1.0, m.state_dict(), 0, {"a": 1})
            assert (drive / "ckpt_treino" / "variante.pt").exists()
            arq.unlink()
            g._trazer_do_drive("ckpt_treino/variante.pt", arq)
            m2 = torch.nn.Linear(2, 1); o2 = torch.optim.SGD(m2.parameters(), lr=0.1)
            assert g._retomar_ckpt(arq, m2, o2, {"a": 1})[0] == 50
            # pickle: primeira cópia falha, a segunda passa; nada truncado no destino
            falhas = {"n": 1}

            def instavel(o_, d_):
                if falhas["n"]:
                    falhas["n"] -= 1; raise OSError(107, "Transport endpoint is not connected")
                return copyfile(o_, d_)
            g.shutil.copyfile = instavel
            g._gravar_pickle({"a": [1, 2, 3]}, drive / "res" / "x.pkl")
            import pickle
            assert pickle.load(open(drive / "res" / "x.pkl", "rb")) == {"a": [1, 2, 3]} and not list((drive / "res").glob("*.tmp"))
    finally:
        g.time.sleep, g._copiar_para, g.shutil.copyfile = dormir, copiar, copyfile
        ESTUDO_OPTUNA.clear(); ESTUDO_OPTUNA.update(guardado)
    ok("Optuna e checkpoints: trabalho local, espelho no Drive depois de cada trial, retomada em sessão nova, Drive fora do ar e banco estragado")


def testes_confirmatorio(verbose=True):
    # Fase confirmatória do PROTOCOLO.md: janelas, estatística entre execuções, sementes, clusters H3 e análise H1 a H3 (sem torch, rápido)
    import pickle
    from . import confirmatoria as cf
    from .config import preparar_pastas
    from .saidas import config_json, versao_do_codigo
    ok = lambda n: print("  ok:", n) if verbose else None
    df = _cidade_teste(n_coords=2000, por_coord=3, seed=3)           # 6.000 linhas
    base = dict(CONFIG, **_NEUTRO, taxas=(0.7, 0.1, 0.2), col_data="data", seed=10)
    n = len(df)
    # janelas: o padrão não muda; com janela_frac = 0,05 cabem 10 janelas de teste e o treino nunca fica abaixo de 30%
    s0 = dividir(df, "temporal_movel", base, 10)
    assert (s0 == 2).sum() == int(n * 0.1) and (s0 == 1).sum() == int(n * 0.1), "padrão: janela de 10% e validação de 10%"
    for k in range(6):
        dividir(df, "temporal_movel", base, 10 + k)
    try:
        dividir(df, "temporal_movel", base, 16); raise AssertionError("o padrão tem de parar na repetição 6")
    except ValueError as e:
        assert "no máximo 6" in str(e)
    cfg5 = dict(base, janela_frac=0.05)
    for k in range(10):
        sk = dividir(df, "temporal_movel", cfg5, 10 + k)
        assert (sk == 2).sum() == int(n * 0.05) and (sk == 1).sum() == int(n * 0.10) and (sk == 0).sum() >= int(0.4 * n) - 1, k
        ordem = df.sort_values("data", kind="stable").index
        assert df.loc[sk[sk == 0].index, "data"].max() <= df.loc[sk[sk == 1].index, "data"].min() <= df.loc[sk[sk == 1].index, "data"].max() \
            <= df.loc[sk[sk == 2].index, "data"].min(), "treino < validação < teste no tempo"
    assert n_max_janelas(n, int(n * 0.05), int(n * 0.10)) == 12
    try:
        dividir(df, "temporal_movel", cfg5, 22); raise AssertionError("a repetição 12 não cabe")
    except ValueError as e:
        assert "no máximo 12" in str(e)
    ok("janelas: padrão idêntico ao anterior, 10 janelas de 5% com treino >= 40%, erro na 13ª")
    # a fase confirmatória troca as janelas, as sementes, a métrica e os clusters, e não mistura pastas com a exploratória
    c = dict(CONFIG, **FASES["confirmatorio"])
    assert c["janela_frac"] == 0.05 and c["grafos_sementes"] == 3 and c["metrica_primaria"] == "MdAPE" and c["bootstrap_cluster"] == "h3"
    assert len(c["grafos_repeticoes"]) == 10 and c["grafos_repeticoes_por_divisao"]["blocos_h3"] == [0, 1, 2]
    plano = plano_grafos(c)
    assert sum(1 for d, r, v in plano if v == "hetero" and d == "temporal_movel") == 10 and sum(1 for d, r, v in plano if v == "hetero" and d == "blocos_h3") == 3
    assert len(plano) == (7 * 10 + 7 * 3) if len(c["grafos_variantes"]) == 7 else True
    with tempfile.TemporaryDirectory() as t:
        pc = dict(CONFIG, modo="completo", fase="confirmatorio", pasta_saida=t + "/r", pasta_grafos=t + "/g", pasta_saidas=t + "/s", usar_drive=False)
        preparar_pastas(pc); preparar_pastas(pc)
        assert pc["pasta_grafos"].endswith("g_confirmatorio") and pc["pasta_saidas"].endswith("s_confirmatorio") and pc["pasta_saida"] == t + "/r", pc
        pe = dict(CONFIG, modo="completo", fase="exploratorio", pasta_saida=t + "/r2", pasta_grafos=t + "/g2", pasta_saidas=t + "/s2", usar_drive=False)
        preparar_pastas(pe)
        assert pe["pasta_grafos"] == t + "/g2" and pe["pasta_saidas"] == t + "/s2", "a exploratória não muda de pasta"
        pf = dict(CONFIG, modo="fumaca", fase="confirmatorio", pasta_saida=t + "/r3", pasta_grafos=t + "/g3", pasta_saidas=t + "/s3", usar_drive=False)
        preparar_pastas(pf); preparar_pastas(pf)
        assert pf["pasta_grafos"].endswith("g3_confirmatorio_fumaca") and pf["pasta_saida"].endswith("r3_fumaca"), pf["pasta_grafos"]
    ok("fase confirmatória: parâmetros, plano (10 janelas, 3 blocos) e pastas separadas, sem sufixo duplicado")
    # estatística: média e mediana por cluster, com sementes, contra valores conhecidos
    rng = np.random.default_rng(0)
    m = 600
    cl = np.repeat(np.arange(120), 5)
    a = np.abs(rng.normal(0.20, 0.05, (m, 3))); b = a - 0.03 + rng.normal(0, 0.005, (m, 3))
    r = bootstrap_cluster_estat([(a, b)], cl, "media", n=800)
    assert abs(r["delta"] - (a.mean(axis=1) - b.mean(axis=1)).mean()) < 1e-12 and r["ic95"][0] > 0 and r["p"] < 0.01 and r["n_clusters"] == 120
    r = bootstrap_cluster_estat([(a, b)], cl, "mediana", n=800)
    esp = np.mean([np.median(a[:, j]) - np.median(b[:, j]) for j in range(3)])
    assert abs(r["delta"] - esp) < 1e-12 and r["ic95"][0] > 0 and r["p"] < 0.01
    r2 = bootstrap_cluster_estat([(a[:, 0], b[:, 0])], cl, "mediana", n=800)
    assert abs(r2["delta"] - (np.median(a[:, 0]) - np.median(b[:, 0]))) < 1e-12, "vetor = matriz de uma coluna"
    r3 = bootstrap_cluster_estat([(a, a)], cl, "mediana", n=800)
    assert r3["delta"] == 0 and r3["ic95"][0] <= 0 <= r3["ic95"][1] and r3["p"] > 0.5
    rr = bootstrap_cluster_estat([(a, b), (b, b)], cl, "media", n=800)
    assert abs(rr["delta"] - 0.5 * (a.mean(axis=1) - b.mean(axis=1)).mean()) < 1e-12, "com dois pares, média dos pares"
    ok("bootstrap por cluster: média e mediana com sementes, vetor, par idêntico e média de pares")
    # inferência entre execuções
    d = np.array([1.0, 1.4, 0.8, 1.1, 1.2, 0.9, 1.3, 1.0, 1.1, 1.2])
    ag = agregar_entre_execucoes(d, n=4000)
    ep = d.std(ddof=1) / np.sqrt(len(d))
    assert abs(ag["delta"] - d.mean()) < 1e-12 and abs(ag["dp"] - d.std(ddof=1)) < 1e-12 and ag["n_positivas"] == 10 and ag["n_execucoes"] == 10
    assert ag["ic95"][0] > 0 and ag["p"] < 0.01 and ag["p_t"] < 1e-4 and abs(ag["ic95_t"][1] - ag["ic95_t"][0] - 2 * 2.2622 * ep) < 1e-3
    ag0 = agregar_entre_execucoes([0.5, -0.5, 0.3, -0.3, 0.1, -0.1], n=4000)
    assert ag0["ic95"][0] < 0 < ag0["ic95"][1] and ag0["p"] > 0.5 and ag0["n_positivas"] == 3
    um = agregar_entre_execucoes([0.7], n=100)
    assert um["delta"] == 0.7 and np.isnan(um["dp"]) and np.isnan(um["p_t"])
    ok("inferência entre execuções: média, desvio, IC e p por bootstrap e por t, uma execução só")
    # métricas, matriz e APE por semente
    y = np.array([100., 200., 300., 400.]); P = pd.DataFrame({0: [110., 180., 300., 440.], 1: [90., 220., 330., 360.]})
    mm, dp = metricas_sementes(y, P)
    ms = [metricas(y, P[c].to_numpy()) for c in P.columns]
    assert abs(mm["MAPE"] - np.mean([x["MAPE"] for x in ms])) < 1e-12 and abs(dp - np.std([x["MAPE"] for x in ms], ddof=1)) < 1e-12
    assert metricas_sementes(y, P[[0]])[1] == 0.0 and ape_sementes(y, P).shape == (4, 2)
    _grafos.SEMENTES_GNN[("d", 0, "v")] = P.set_index(pd.RangeIndex(4))
    ok_prev = pd.Series(P[0].to_numpy(), index=pd.RangeIndex(4))
    assert matriz_sementes(("d", 0, "v"), ok_prev).shape == (4, 2)
    assert matriz_sementes(("d", 0, "v"), ok_prev + 1).shape == (4, 1), "previsão de outra execução: usa só a recebida"
    assert matriz_sementes(("d", 9, "v"), ok_prev).shape == (4, 1)
    _grafos.SEMENTES_GNN.pop(("d", 0, "v"))
    ok("métricas, matriz e APE por semente; registro desconfiado de resto de outra execução")
    # clusters: coordenada (padrão) e célula H3 r8
    sub = df.iloc[:300]
    c0 = _clusters(sub, dict(bootstrap_cluster="coord")); c8 = _clusters(sub, dict(bootstrap_cluster="h3", bootstrap_h3_res=8))
    assert c0.nunique() == sub["grupo_coord"].nunique() and c8.nunique() <= c0.nunique() and (c8.index == sub.index).all()
    assert (c8.to_numpy() == celulas_h3(sub, 8)).all() and _clusters(sub).nunique() == c0.nunique()
    ok("clusters do bootstrap: coordenada por padrão e célula H3 de resolução 8 sob pedido")
    # análise H1 a H3 com previsões sintéticas de diferença conhecida
    def execucao(div, rep, bias, rng):
        nn = 400
        idx = pd.RangeIndex(nn)
        y = pd.Series(np.exp(rng.normal(12, 0.4, nn)), index=idx)
        cl = pd.Series(np.repeat(np.arange(nn // 4), 4), index=idx)
        erro = lambda dp: y * (1 + rng.normal(0, dp, nn)) 
        gnn = {"hetero": pd.concat([erro(0.20 + bias["hetero"]).rename(0), erro(0.20 + bias["hetero"]).rename(1)], axis=1),
               "homo_euclidiano": erro(0.20 + bias["com"]).to_frame(0), "homo_euclidiano_sem_arestas": erro(0.20).to_frame(0),
               "homo_euclidiano_poi": erro(0.20 + bias["com"]).to_frame(0), "homo_euclidiano_poi_sem_arestas": erro(0.20).to_frame(0)}
        ref = {cf.REF_R0: erro(0.20).to_frame(0)}
        return {"divisao": div, "repeticao": rep, "n_amostra": nn, "y": y, "cluster": cl, "gnn": gnn, "ref": ref}
    rng = np.random.default_rng(5)
    exs = [execucao("temporal_movel", k, dict(hetero=0.0, com=0.10), rng) for k in range(8)] + \
          [execucao("blocos_h3", k, dict(hetero=0.0, com=0.10), rng) for k in range(3)]
    cfgc = dict(CONFIG, **{**_NEUTRO, "metrica_primaria": "MdAPE"}, n_boot=600, seed=0, margem_equiv_pp=0.25)
    por_ex, res = cf.analise_confirmatoria(cfgc, exs, n_boot=600)
    assert set(res["hipotese"]) == {"H1", "H2", "H3"} and set(res["metrica"]) == {"MdAPE", "MAPE"}
    assert len(por_ex) == 2 * 3 * (8 + 3), len(por_ex)
    prim = res[(res.metrica == "MdAPE") & (res.divisao == "temporal_movel")]
    assert prim["confirmatoria"].all() and prim["p_holm"].notna().all()
    assert not res[res.divisao == "blocos_h3"]["confirmatoria"].any() and (res[res.divisao == "blocos_h3"]["decisao"] == "descritivo").all()
    assert not res[res.metrica == "MAPE"]["confirmatoria"].any()
    h3_ = prim.set_index("hipotese").loc["H3"]
    assert h3_["delta_medio_pp"] > 4 and h3_["n_execucoes_delta_positivo"] == 8 and h3_["decisao"] == "diferente", h3_.to_dict()
    h1_ = prim.set_index("hipotese").loc["H1"]
    assert abs(h1_["delta_medio_pp"]) < 3 and h1_["n_execucoes"] == 8
    # a ordem das linhas das previsões não pode importar: embaralha o índice de uma execução e confere o mesmo delta
    ex2 = dict(exs[0]); emb = np.random.default_rng(1).permutation(400)
    ex2["gnn"] = {k: v.iloc[emb] for k, v in exs[0]["gnn"].items()}; ex2["ref"] = {k: v.iloc[emb] for k, v in exs[0]["ref"].items()}
    a1 = cf.delta_da_execucao(exs[0], cf.HIPOTESES["H3"][1], "MdAPE", 300); a2 = cf.delta_da_execucao(ex2, cf.HIPOTESES["H3"][1], "MdAPE", 300)
    assert abs(a1["delta_pp"] - a2["delta_pp"]) < 1e-9, "alinhamento por índice, não por posição"
    # H3 com poucas execuções (< 6) fica descritiva mesmo na métrica primária
    _, res5 = cf.analise_confirmatoria(cfgc, [e for e in exs if e["divisao"] == "temporal_movel"][:4], n_boot=300)
    assert not res5["confirmatoria"].any() and (res5["decisao"] == "descritivo").all()
    ok("análise H1 a H3: diferença conhecida recuperada, Holm só na primária/temporal, blocos H3 e poucas execuções descritivos, alinhamento por índice")
    # arquivos de saída lidos de pickles no cache
    with tempfile.TemporaryDirectory() as t:
        pg = Path(t) / "g"; (pg / "previsoes_execucao").mkdir(parents=True)
        for e in exs[:8]:
            pickle.dump(e, open(pg / "previsoes_execucao" / f"{e['divisao']}_{e['repeticao']}_400.pkl", "wb"))
        cc = dict(cfgc, pasta_grafos=str(pg), pasta_saidas=str(Path(t) / "s"))
        pe_, rs = cf.escrever_confirmatoria(cc)
        for f in ("confirmatoria_por_execucao.csv", "confirmatoria_H1_H3.csv", "confirmatoria_H1_H3.md"):
            assert (Path(t) / "s" / f).exists(), f
        assert len(pd.read_csv(Path(t) / "s" / "confirmatoria_H1_H3.csv")) == len(rs) == 6
        assert "H3" in (Path(t) / "s" / "confirmatoria_H1_H3.md").read_text(encoding="utf-8")
        vazio = dict(cc, pasta_grafos=str(Path(t) / "nada"))
        assert cf.escrever_confirmatoria(vazio)[1].empty
    ok("confirmatoria_*.csv/.md gravados a partir de previsoes_execucao/*.pkl; sem cache, não quebra")
    # entrega da fase confirmatória e desvio de executar() para ela
    import zipfile
    from types import SimpleNamespace
    from . import pipeline as pl
    guardado_cfg = dict(pl.CONFIG)
    try:
        with tempfile.TemporaryDirectory() as t:
            pg = Path(t) / "g"; (pg / "previsoes_execucao").mkdir(parents=True); (pg / "resultados_grafos").mkdir(); (pg / "referencia_tabular").mkdir()
            pickle.dump(exs[0], open(pg / "previsoes_execucao" / "temporal_movel_0_400.pkl", "wb"))
            pickle.dump(("x",), open(pg / "resultados_grafos" / "temporal_movel_0_homo_euclidiano.pkl", "wb"))
            (Path(t) / "s").mkdir(); (Path(t) / "s" / "confirmatoria_H1_H3.md").write_text("oi"); (Path(t) / "s" / "lixo.bin").write_bytes(b"1")
            pl.CONFIG.update(pasta_saida=t + "/r", pasta_grafos=str(pg), pasta_saidas=str(Path(t) / "s"))
            Path(t, "r").mkdir()
            pl.etapa_entrega_confirmatoria(SimpleNamespace(TAB_GRAFOS=pd.DataFrame({"a": [1]}), REF_GRAFOS=pd.DataFrame(),
                                                           CMP_GRAFOS=pd.DataFrame(), ARESTAS_GRAFOS=pd.DataFrame()))
            nomes = set(zipfile.ZipFile(Path(t) / "r" / "entrega_confirmatoria.zip").namelist())
            assert {"config.json", "saidas/confirmatoria_H1_H3.md", "previsoes_execucao/temporal_movel_0_400.pkl", "resultados_grafos.csv",
                    "resultados_grafos/temporal_movel_0_homo_euclidiano.pkl"} <= nomes and "saidas/lixo.bin" not in nomes, nomes
            cj = json.loads(zipfile.ZipFile(Path(t) / "r" / "entrega_confirmatoria.zip").read("config.json"))
            assert cj["protocolo"]["fase"] == "confirmatorio" and "codigo" in cj
        chamadas = []
        original = pl.executar_confirmatorio
        pl.executar_confirmatorio = lambda sob=None: chamadas.append(sob) or "fase confirmatória"
        try:
            assert pl.executar({"fase": "confirmatorio", "modo": "completo"}) == "fase confirmatória" and chamadas == [{"fase": "confirmatorio", "modo": "completo"}]
        finally:
            pl.executar_confirmatorio = original
    finally:
        pl.CONFIG.clear(); pl.CONFIG.update(guardado_cfg)
    ok("entrega_confirmatoria.zip (config, CSVs e md, pickles de previsões e resultados) e desvio de executar(fase=confirmatorio)")
    # na fase confirmatória, uma falha ao gravar as previsões por execução para a execução; na exploratória continua só avisando
    orig = (_grafos.preparar_hrn, _grafos.construir_hrn, _grafos.executar_sem_tocar_duan, _grafos.ModeloGrafo.ajustar_e_prever, _grafos.salvar_referencia_grafos)
    guardado_opt = dict(_grafos.ESTUDO_OPTUNA)               # rodar_grafos aponta o estudo do Optuna para um banco temporário: não pode vazar para os testes seguintes
    try:
        def falso(self, dados, sub, s_sub, cfg, seed, device=None):
            alvo = sub[cfg["col_alvo"]]
            sem = [{"pred_val": alvo[(s_sub == 1).to_numpy()] * 1.1, "pred_te": alvo[(s_sub == 2).to_numpy()] * (0.9 + 0.01 * k)} for k in range(2)]
            return {"pred_val": sem[0]["pred_val"], "pred_te": sem[0]["pred_te"], "sementes": sem, "params": {}}
        def quebra(*a, **k):
            raise KeyError("lat")
        _grafos.preparar_hrn = lambda *a, **k: None
        _grafos.construir_hrn = lambda *a, **k: {"s": None}
        _grafos.executar_sem_tocar_duan = lambda *a, **k: (pd.DataFrame(), {})
        _grafos.ModeloGrafo.ajustar_e_prever = falso
        _grafos.salvar_referencia_grafos = quebra
        cfg_r = dict(CONFIG, **{**_NEUTRO, "grafos_sementes": 2}, cols_atributos=["area_m2", "idade_anos"], taxas=(0.7, 0.1, 0.2), seed=1,
                     modo="fumaca", grafo_max_linhas=600, h3_resolucoes=[9])
        dfr = _cidade_teste(n_coords=500, por_coord=2, seed=5)
        for fase, deve_parar in (("exploratorio", False), ("confirmatorio", True)):
            with tempfile.TemporaryDirectory() as t:
                parou = False
                try:
                    with __import__("contextlib").redirect_stdout(__import__("io").StringIO()):
                        _grafos.rodar_grafos(dfr, dict(cfg_r, fase=fase), {}, {}, "grupo_coord", 0, variantes=["homo_euclidiano"], pasta=t)
                except KeyError:
                    parou = True
                assert parou == deve_parar, (fase, parou)
                assert len(list((Path(t) / "resultados_grafos").glob("*.pkl"))) == 1, "a variante terminada fica salva mesmo quando a gravação da referência falha"
    finally:
        (_grafos.preparar_hrn, _grafos.construir_hrn, _grafos.executar_sem_tocar_duan, _grafos.ModeloGrafo.ajustar_e_prever, _grafos.salvar_referencia_grafos) = orig
        _grafos.ESTUDO_OPTUNA.clear(); _grafos.ESTUDO_OPTUNA.update(guardado_opt)
    ok("rodar_grafos: falha ao gravar a referência para a execução na fase confirmatória e só avisa na exploratória; a variante pronta fica salva")
    # os testes do fluxo não podem depender da fase: rodam com o CONFIG no estado da fase confirmatória, como no Colab
    guardado = dict(CONFIG)
    try:
        CONFIG.update(FASES["confirmatorio"])
        assert CONFIG["bootstrap_cluster"] == "h3" and CONFIG["janela_frac"] == 0.05
        _referencia_das_gnns(False); _plano_das_gnns(False)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            testes_v5(False); testes_itens_2_9()
    finally:
        CONFIG.clear(); CONFIG.update(guardado)
    ok("testes do fluxo (referência das GNNs, plano, v5 e itens 2 a 9) passam com o CONFIG no estado da fase confirmatória")
    # config.json leva o commit do código
    cj = config_json(dict(a=1), {"fase": "confirmatorio"})
    assert cj["protocolo"]["fase"] == "confirmatorio" and cj["config"] == {"a": 1} and "versoes" in cj and isinstance(cj["codigo"], dict)
    v = versao_do_codigo()
    assert v == {} or (len(v["commit"]) == 40 and isinstance(v["arvore_limpa"], bool))
    ok("config.json: bloco 'codigo' com o hash do commit (vazio fora de um repositório)")
    # nome dos checkpoints por semente
    from .grafos import ESTUDO_OPTUNA
    guardado = dict(ESTUDO_OPTUNA)
    try:
        ESTUDO_OPTUNA.update(storage="sqlite:///x.db", pasta="/tmp/zz", nome="grafo_hetero")
        assert _arq_ckpt(0).name == "grafo_hetero.pt" and _arq_ckpt(2).name == "grafo_hetero_s2.pt"
    finally:
        ESTUDO_OPTUNA.clear(); ESTUDO_OPTUNA.update(guardado)
    ok("checkpoints por semente: semente 0 com o nome de sempre, as outras com _s<k>")
    print("testes_confirmatorio: todos passaram")


if __name__ == "__main__":
    registrar_modelos(CONFIG)
    testes_v5()
    testes_itens_2_9()
    testes_confirmatorio()
    if CONFIG.get("rodar_grafos"):
        testes_grafos()
