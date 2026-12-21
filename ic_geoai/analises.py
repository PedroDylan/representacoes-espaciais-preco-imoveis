"""Verificações, resultados e análises dos erros (seções 8.1 a 8.8)."""

import hashlib
import pickle
from pathlib import Path

import h3
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CONFIG
from .divisoes import celulas_h3, dividir, dividir_temporal_movel
from .estatistica import METRICAS, ape, bootstrap_pareado, holm, metricas, moran_i
from .executor import executar_sem_tocar_duan
from .representacoes import R0Coordenadas, R1H3, R2Unidade


def verificar_sanidade(df, pois, cfg):
    # 1. métricas com resposta conhecida
    m = metricas([100.0, 200.0], [110.0, 180.0])
    assert abs(m["MAPE"] - 10) < 1e-9 and m["PE10"] == 100.0 and m["PE20"] == 100.0

    # 2. divisões: cobrem tudo e respeitam as proporções
    for tipo in cfg["divisoes"]:
        s = dividir(df, tipo, cfg, cfg["seed"])
        if tipo.startswith("temporal_movel"):
            continue                                           # verificada no item 5 (as proporções são outras)
        assert set(s.unique()) - {-1} == {0, 1, 2}
        prop = s[s >= 0].value_counts(normalize=True)
        if cfg.get("buffer_h3_k", 0) == 0 or tipo != "blocos_h3":
            assert abs(prop[0] - cfg["taxas"][0]) < 0.08, f"{tipo}: proporção de treino fora do esperado"
        if tipo == "temporal":
            d = df[cfg["col_data"]]
            assert d[s == 0].max() <= d[s == 1].min() and d[s == 1].max() <= d[s == 2].min()
        if tipo == "blocos_h3":
            c = celulas_h3(df, cfg["h3_res_blocos"])
            assert not (set(c[s == 0]) & set(c[s == 2])), "célula H3 compartilhada entre treino e teste"
        if tipo == "grupo_coord":
            gc = df["grupo_coord"].to_numpy()
            assert not (set(gc[s == 0]) & set(gc[s == 2])), "coordenada compartilhada entre treino e teste"
        if tipo == "grupos_imovel":
            ids = df["id_imovel"].to_numpy()
            assert not (set(ids[s == 0]) & set(ids[s == 2])), "imóvel compartilhado entre treino e teste"

    # 3. sem vazamento: o preço de validação/teste não pode influenciar as features
    s = dividir(df, "temporal", cfg, 0)
    tr, te = df[s == 0], df[s == 2]
    for rep in (R1H3(cfg, pois, cfg["h3_resolucoes"][0], codificar_alvo=True), R2Unidade(cfg)):
        Xtr = rep.ajustar_transformar_treino(tr, 0)
        Xte = rep.transformar(te)
        te_alterado = te.copy()
        te_alterado[cfg["col_alvo"]] *= 5                      # muda os preços de teste
        pd.testing.assert_frame_equal(Xte, rep.transformar(te_alterado))
        # no treino a codificação deve ser fora da dobra, não a média dentro da amostra
        col = [c for c in Xtr.columns if c.endswith("media_log_preco")][0]
        cats = (celulas_h3(tr, rep.res) if isinstance(rep, R1H3) else tr[cfg["col_unidade"]].astype(str).to_numpy())
        dentro = rep.cod_.transformar(cats)
        assert not np.allclose(Xtr[col].to_numpy(), dentro), f"{rep.nome}: codificação do treino não é fora da dobra"

    # 4. bootstrap com vetores iguais não encontra diferença
    d, (lo, hi) = bootstrap_pareado(np.ones(50), np.ones(50), n_boot=200)
    assert d == 0 and lo == 0 and hi == 0

    # 5. origem móvel: janelas em ordem, sem sobreposição e sem usar o futuro
    if len(df) > 200:
        dt = df[cfg["col_data"]]
        anterior = None
        for k in range(3):
            s = dividir_temporal_movel(df, cfg["taxas"], cfg["col_data"], k)
            assert dt[s == 0].max() <= dt[s == 1].min() and dt[s == 1].max() <= dt[s == 2].min()
            if (s == -1).any():
                assert dt[s == -1].min() >= dt[s == 2].max(), "registros do futuro misturados ao treino"
            teste = set(s[s == 2].index)
            if anterior is not None:
                assert not (anterior & teste), "janelas de teste se sobrepõem"
                assert dt[list(teste)].max() <= dt[list(anterior)].min(), "janelas fora de ordem"
            anterior = teste
        try:
            dividir_temporal_movel(df, cfg["taxas"], cfg["col_data"], 50)
            raise SystemExit("deveria recusar repetições demais")
        except ValueError:
            pass

    # 6. viés com sinal
    assert abs(metricas([100.0, 200.0], [110.0, 220.0])["VIES"] - 10) < 1e-9
    assert abs(metricas([100.0, 100.0], [90.0, 90.0])["VIES"] + 10) < 1e-9

    # 7. Holm e valor-p do bootstrap
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    a = rng.uniform(0.2, 0.4, 300)
    b = a - 0.1 + rng.normal(0, 0.02, 300)
    assert bootstrap_pareado(a, b, n_boot=1000, return_p=True)[2] < 0.01
    assert bootstrap_pareado(np.ones(50), np.ones(50), n_boot=200, return_p=True)[2] == 1.0

    print("Verificações de sanidade: OK")


def resumir(res, prefixo="teste_"):
    cols = [prefixo + m for m in METRICAS]
    g = res.groupby(["divisao", "representacao", "modelo"])[cols]
    media, dp = g.mean(), g.std(ddof=1).fillna(0)
    media.columns = dp.columns = METRICAS
    tabela = media.round(2).astype(str) + " ± " + dp.round(2).astype(str)
    ordem = media["MAPE"].rename("_mape")
    tabela = tabela.join(ordem).sort_values(["divisao", "_mape"]).drop(columns="_mape")
    return tabela, media, dp


def grafico_mape(media, dp, titulo="MAPE no teste (média ± desvio entre repetições)"):
    divisoes = list(media.index.get_level_values("divisao").unique())
    fig, eixos = plt.subplots(1, len(divisoes), figsize=(6.5 * len(divisoes), 6), squeeze=False)
    for eixo, divisao in zip(eixos[0], divisoes):
        sub = media.xs(divisao, level="divisao")["MAPE"].sort_values(ascending=False)
        erro = dp.xs(divisao, level="divisao")["MAPE"].reindex(sub.index)
        rotulos = [f"{r} · {m}" for r, m in sub.index]
        eixo.barh(rotulos, sub.values, xerr=erro.values, color="#2F5D8C", alpha=0.85)
        eixo.set_title(f"{divisao}"); eixo.set_xlabel("MAPE (%)"); eixo.grid(axis="x", alpha=0.3)
    fig.suptitle(titulo); fig.tight_layout(); plt.show()


def comparar_pares(previsoes, df, cfg, resultados, alfa=0.05):
    # Referência de cada divisão: o par de menor MAPE de validação (nunca de teste, que favoreceria o vencedor).
    # Valores-p por bootstrap pareado, corrigidos por Holm dentro de cada divisão e repetição.
    alvo = df[cfg["col_alvo"]]
    chave = ["divisao", "representacao", "modelo"]
    val = resultados.groupby(chave)["val_MAPE"].mean()
    teste = resultados.groupby(chave)["teste_MAPE"].mean()
    linhas = []
    for divisao in val.index.get_level_values("divisao").unique():
        v = val.xs(divisao, level="divisao")
        ref = v.idxmin()
        outros = [o for o in v.index if o != ref]
        n_boot = max(cfg["n_boot"], 2000, int(np.ceil(2 * len(outros) / alfa)))
        reps = sorted({r for (d, r, _, _) in previsoes if d == divisao})
        bruto = {}
        for rep_i in reps:
            a = previsoes.get((divisao, rep_i, *ref))
            if a is None:
                continue
            y = alvo.loc[a.index].to_numpy()
            ape_ref = ape(y, a.to_numpy())
            for outro in outros:
                b = previsoes.get((divisao, rep_i, *outro))
                if b is None:
                    continue
                d, (lo, hi), p = bootstrap_pareado(ape(y, b.loc[a.index].to_numpy()), ape_ref, n_boot, seed=rep_i, return_p=True)
                bruto[(rep_i, outro)] = (100 * d, 100 * lo, 100 * hi, p)
        ajustado = {}
        for rep_i in reps:
            ch = [o for o in outros if (rep_i, o) in bruto]
            for o, pa in zip(ch, holm([bruto[(rep_i, o)][3] for o in ch])):
                ajustado[(rep_i, o)] = pa
        for outro in outros:
            it = [(r, bruto[(r, outro)]) for r in reps if (r, outro) in bruto]
            if not it:
                continue
            linhas.append({
                "divisao": divisao, "referencia": f"{ref[0]} · {ref[1]}", "comparado_com": f"{outro[0]} · {outro[1]}",
                "dif_MAPE_pp": round(np.mean([x[1][0] for x in it]), 2),
                "ic95_medio": f"[{np.mean([x[1][1] for x in it]):.2f}; {np.mean([x[1][2] for x in it]):.2f}]",
                "melhor_ic": f"{sum(x[1][1] > 0 for x in it)}/{len(it)}",
                "pior_ic": f"{sum(x[1][2] < 0 for x in it)}/{len(it)}",
                "melhor_holm": f"{sum(ajustado[(x[0], outro)] < alfa and x[1][0] > 0 for x in it)}/{len(it)}",
                "pior_holm": f"{sum(ajustado[(x[0], outro)] < alfa and x[1][0] < 0 for x in it)}/{len(it)}",
                "mape_teste_ref": round(teste[(divisao, *ref)], 2), "mape_teste_outro": round(teste[(divisao, *outro)], 2)})
    return pd.DataFrame(linhas)


def verificar_pareamento(cfg):
    # A referência do pareamento é escolhida pela validação, não pelo teste.
    rng = np.random.default_rng(1)
    dft = pd.DataFrame({cfg["col_alvo"]: rng.uniform(1000, 5000, 400)})
    prev = {("temporal", 0, "R0", m): pd.Series(dft[cfg["col_alvo"]] * (1 + rng.normal(0, sd, 400)), index=dft.index)
            for m, sd in (("A", 0.20), ("B", 0.10), ("C", 0.30))}
    res = pd.DataFrame([
        {"divisao": "temporal", "repeticao": 0, "representacao": "R0", "modelo": "A", "val_MAPE": 10.0, "teste_MAPE": 20.0},
        {"divisao": "temporal", "repeticao": 0, "representacao": "R0", "modelo": "B", "val_MAPE": 12.0, "teste_MAPE": 8.0},
        {"divisao": "temporal", "repeticao": 0, "representacao": "R0", "modelo": "C", "val_MAPE": 15.0, "teste_MAPE": 25.0}])
    tab = comparar_pares(prev, dft, {**cfg, "n_repeticoes": 1, "n_boot": 300}, res)
    assert (tab["referencia"] == "R0 · A").all(), "a referência deve ser escolhida pela validação"
    print("Verificação do pareamento (referência por validação): OK")


def memo_disco(nome, func, previsoes, df, cfg, extra=()):
    # Reutiliza o resultado se as previsões e os parâmetros forem os mesmos; senão recalcula e grava.
    d = Path(cfg["pasta_saida"]) / "cache_analises"; d.mkdir(parents=True, exist_ok=True)
    ass = hashlib.md5(repr((nome, len(previsoes), sorted(previsoes), len(df), cfg.get("n_boot"), cfg.get("seed"),
                            cfg.get("margem_equiv_pp"), cfg.get("bootstrap"), extra)).encode()).hexdigest()[:12]
    f = d / f"{nome}_{ass}.pkl"
    if f.exists():
        print(f"{nome}: lido do cache ({f.name})"); return pickle.load(open(f, "rb"))
    out = func(); pickle.dump(out, open(f, "wb")); return out


def moran_residuos(previsoes, df, cfg, divisao, k=8, n_perm=499):
    por_combo = {}
    for (d, r, rep, mod), pred in previsoes.items():
        if d != divisao:
            continue
        y = df.loc[pred.index, cfg["col_alvo"]].to_numpy()
        residuo = (pred.to_numpy() - y) / y
        I, p = moran_i(df.loc[pred.index, ["x", "y"]].to_numpy(), residuo, k=k, n_perm=n_perm, seed=cfg["seed"] + r)
        por_combo.setdefault((rep, mod), []).append((I, p))
    linhas = []
    for (rep, mod), vals in por_combo.items():
        Is, ps = np.array([a for a, _ in vals]), np.array([b for _, b in vals])
        linhas.append({"representacao": rep, "modelo": mod, "Moran_I_medio": round(Is.mean(), 3),
                       "dp": round(Is.std(ddof=1), 3) if len(Is) > 1 else 0.0, "reps_com_p<=0.05": f"{(ps <= 0.05).sum()}/{len(ps)}"})
    return pd.DataFrame(linhas).sort_values("Moran_I_medio")


def erro_por_segmento(previsoes, df, cfg, divisao, rep_nome, mod, por="preco", n_faixas=5):
    # Viés (erro percentual médio com sinal) e MAPE por faixa. por: "preco" (quantis do valor real) ou "dist_centro" (km).
    tabelas = []
    for (d, r, rn, mn), pred in previsoes.items():
        if (d, rn, mn) != (divisao, rep_nome, mod):
            continue
        y = df.loc[pred.index, cfg["col_alvo"]].to_numpy()
        ref = y if por == "preco" else np.hypot(df.loc[pred.index, "x"], df.loc[pred.index, "y"]).to_numpy() / 1000
        faixa = pd.qcut(ref, n_faixas, labels=False, duplicates="drop")
        e = (pred.to_numpy() - y) / y
        t = (pd.DataFrame({"faixa": faixa, "ref": ref, "ape": np.abs(e), "vies": e, "aerr": np.abs(pred.to_numpy() - y)})
               .groupby("faixa").agg(n=("ape", "size"), de=("ref", "min"), ate=("ref", "max"), MAPE=("ape", "mean"), VIES=("vies", "mean"), MAE=("aerr", "mean")))
        t[["MAPE", "VIES"]] *= 100
        tabelas.append(t)
    return pd.concat(tabelas).groupby(level=0).mean().round(2)


def mapa_erro_h3(previsoes, df, cfg, chave, res=8):
    pred = previsoes[chave]
    y = df.loc[pred.index, cfg["col_alvo"]].to_numpy()
    erro = ape(y, pred.to_numpy())
    cel = [h3.latlng_to_cell(a, b, res) for a, b in zip(df.loc[pred.index, "lat"], df.loc[pred.index, "lon"])]
    t = pd.DataFrame({"cel": cel, "ape": erro}).groupby("cel")["ape"].agg(["mean", "count"]).reset_index()
    ll = np.array([h3.cell_to_latlng(c) for c in t["cel"]])
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(ll[:, 1], ll[:, 0], c=100 * t["mean"], s=20 + 6 * t["count"], cmap="viridis", alpha=0.9)
    fig.colorbar(sc, label="MAPE médio na célula (%)")
    ax.set_title("Erro por hexágono H3 · " + " · ".join(map(str, chave)))
    ax.xaxis.set_major_locator(plt.MaxNLocator(5)); ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); plt.show()


# 8.8 Auditoria do HeteroRoadNet: efeito de três características do código
def auditoria_efeito(df, cfg, n_seeds=10, pasta=None):
    X = R0Coordenadas(cfg).atributos(df); y = df[cfg["col_alvo"]].to_numpy()
    s = dividir(df, "temporal", cfg, cfg["seed"]); tr, va, te = (s == 0).to_numpy(), (s == 1).to_numpy(), (s == 2).to_numpy()
    P = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    mape = lambda a, b: 100 * np.mean(np.abs(a - b) / np.abs(a))
    # (a) escala do alvo: min-max (ajustado no treino) + 0,01, como em dataloader.py:23-39 do repositório
    lo, hi = y[tr].min(), y[tr].max(); yp = (y - lo) / (hi - lo) + 0.01
    m0 = lgb.LGBMRegressor(random_state=0, **P).fit(X[tr], y[tr]); mape_orig = mape(y[te], m0.predict(X[te]))
    m1 = lgb.LGBMRegressor(random_state=0, **P).fit(X[tr], yp[tr]); p1 = m1.predict(X[te])
    mape_escala = mape(yp[te], p1); mape_volta = mape(y[te], (p1 - 0.01) * (hi - lo) + lo)
    # (b) 10 sementes: média x "substitui se o erro de teste for menor" x escolha pela validação
    val_, te_ = [], []
    for sd in range(n_seeds):
        m = lgb.LGBMRegressor(random_state=sd, **P).fit(X[tr], y[tr])
        val_.append(mape(y[va], m.predict(X[va]))); te_.append(mape(y[te], m.predict(X[te])))
    # (c) pareamento por posição quando cada modelo devolve o teste em ordem embaralhada
    pa = m0.predict(X[te]); pb = lgb.LGBMRegressor(random_state=1, **P).fit(X[tr], y[tr]).predict(X[te])
    ape_a, ape_b = np.abs(y[te] - pa) / y[te], np.abs(y[te] - pb) / y[te]
    ordem = np.random.default_rng(0).permutation(len(pb))
    pos = 100 * (ape_a - ape_b[ordem]); real = 100 * (ape_a - ape_b)
    linhas = [
        ("(a) MAPE, LightGBM no alvo original (R$/m²)", mape_orig),
        ("(a) MAPE, alvo min-max + 0,01, medido na escala transformada", mape_escala),
        ("(a) MAPE, alvo min-max + 0,01, convertido de volta para R$/m²", mape_volta),
        ("(b) MAPE de teste, média de 10 sementes", np.mean(te_)),
        ("(b) MAPE de teste, regra 'fica a semente de menor erro de teste'", np.min(te_)),
        ("(b) MAPE de teste, semente escolhida pela validação", te_[int(np.argmin(val_))]),
        ("(c) diferença média de APE entre dois modelos, pareada por id (pp)", real.mean()),
        ("(c) idem, pareada por posição com um dos modelos embaralhado (pp)", pos.mean()),
        ("(c) fração de pares em que o sinal da diferença muda", np.mean(np.sign(pos) != np.sign(real))),
    ]
    tab = pd.DataFrame(linhas, columns=["medida", "valor"]).round(4)
    _p = Path(pasta or CONFIG["pasta_saidas"]); _p.mkdir(parents=True, exist_ok=True)
    (_p / "auditoria_efeito.md").write_text(
        "# Efeito de características do código do HeteroRoadNet (LightGBM, Fortaleza, divisão temporal de corte único)\n\n"
        + tab.to_markdown(index=False) + "\n\nGerado por `auditoria_efeito` (célula 8.8).\n")
    return tab


# 8.8b Diagnóstico da codificação com preço em blocos e sensibilidades de buffer e m
def _md(t, **kw):
    try:
        return t.to_markdown(**kw)
    except Exception:
        return t.to_string()


def _rodar(df, cfg, representacoes, modelos, comb):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        r, _ = executar_sem_tocar_duan(df, dict(cfg, checkpoint=False, n_repeticoes=1), representacoes, modelos, comb)
    return r


def exp_blocos_codificacao(df, cfg, representacoes, modelos, pasta=None, ms=(5, 10, 50), ks=(0, 1, 2)):
    base = dict(cfg, divisoes=["blocos_h3"])
    res_h3 = cfg["h3_resolucoes"][-1]
    comb = [("R0_coords", "LightGBM"), ("R2_unidade", "LightGBM"), (f"R1_h3r{res_h3}_alvo", "LightGBM")]
    cols = ["representacao", "teste_MAPE", "teste_VIES", "frac_nv_val", "frac_nv_teste", "te_frac_nv_oof"]
    blocos = []
    for nome, mod in (("dobras aleatórias (v4)", dict(te_folds="aleatorio")), ("dobras agrupadas", dict(te_folds="agrupado"))):
        r = _rodar(df, dict(base, **mod), representacoes, modelos, comb)
        blocos.append(f"## Codificação: {nome} (R0 = sem a variável com preço)\n\n" + _md(r[cols].round(4), index=False))
    for m in ms:
        r = _rodar(df, dict(base, te_folds="agrupado", te_m=m), representacoes, modelos, comb[1:])
        blocos.append(f"## Sensibilidade a m = {m} (dobras agrupadas)\n\n" + _md(r[cols].round(4), index=False))
    for k in ks:
        r = _rodar(df, dict(base, buffer_h3_k=k), representacoes, modelos, comb[:1])
        blocos.append(f"## Sensibilidade ao buffer = {k} anel(éis) (R0 + LightGBM)\n\n" +
                      _md(r[["teste_MAPE", "n_treino", "n_teste", "descartados_buffer"]].round(4), index=False))
    _p = Path(pasta or cfg["pasta_saidas"]); _p.mkdir(parents=True, exist_ok=True)
    (_p / "diag_codificacao.md").write_text("# Diagnóstico da codificação em blocos H3, sensibilidades de m e do buffer (1 repetição)\n\n" + "\n\n".join(blocos) + "\n")
    return blocos
