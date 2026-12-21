"""Execução do experimento tabular, checkpoint e retomada (seção 8)."""

import glob
import json
import pickle
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG
from .dados import FORTALEZA, aparar_alvo
from .divisoes import META_DIV, dividir
from .estatistica import metricas
from .modelos import NOMES_KNN


def executar_experimento(df, cfg, representacoes, modelos, combinacoes):
    import pickle
    registros, previsoes, previsoes_duan = [], {}, {}
    alvo = cfg["col_alvo"]
    ck = Path(cfg["pasta_saida"]) / "checkpoint.pkl"
    if cfg.get("checkpoint") and ck.exists():
        registros, previsoes, previsoes_duan = pickle.load(open(ck, "rb"))
        print(f"checkpoint: {len(registros)} combinações já concluídas serão puladas")
    feitos = {(r["divisao"], r["repeticao"], r["representacao"], r["modelo"]) for r in registros}

    for divisao in cfg["divisoes"]:
        print(f"\n=== Divisão: {divisao} ===")
        for rep_i in range(cfg["n_repeticoes"]):
            seed = cfg["seed"] + rep_i
            pendentes = [(r, m) for r, m in combinacoes if r in representacoes and (divisao, rep_i, r, m) not in feitos]
            if not pendentes:
                continue
            try:
                s = dividir(df, divisao, cfg, seed)
            except ValueError as e:
                print(f"  repetição {rep_i} pulada: {e}")
                continue
            tr, va, te = df[s == 0], df[s == 1], df[s == 2]
            lim_q, q_rem = (np.nan, np.nan), 0
            if cfg.get("corte_quantis_apos_split"):       # limites dos quantis só do treino; teste intacto
                n0 = len(tr)
                tr, _, lim_q = aparar_alvo(tr, te, alvo, FORTALEZA["limites"]["quantis_alvo"])
                q_rem = n0 - len(tr)
            y_tr, y_va, y_te = tr[alvo].to_numpy(), va[alvo].to_numpy(), te[alvo].to_numpy()
            meta = {"n_treino": len(tr), "n_val": len(va), "n_teste": len(te), "q_lo": lim_q[0], "q_hi": lim_q[1],
                    "q_removidos_treino": q_rem, "descartados_buffer": 0, "descartados_coord": 0}
            meta.update(META_DIV.get((divisao, seed), {}))

            for nome_rep, func_rep in representacoes.items():
                combos = [m for r, m in pendentes if r == nome_rep]
                if not combos:
                    continue
                rep = func_rep()
                rep.cfg = cfg                                  # a configuração desta execução (não a global)
                rep.ctx = {"divisao": divisao, "seed": seed}
                X_tr = rep.ajustar_transformar_treino(tr, seed)
                X_va = rep.transformar(va); fv = getattr(rep, "frac_ultima_", np.nan)
                X_te = rep.transformar(te); ft = getattr(rep, "frac_ultima_", np.nan)
                cols_feats = [c for c in X_tr.columns if c not in ["lat", "lon", alvo, "data", "bairro", "id_imovel", "grupo_coord"]]
                extra = dict(meta, frac_nv_val=fv, frac_nv_teste=ft, **getattr(rep, "info_", {}))

                for nome_mod in combos:
                    mod = modelos[nome_mod]
                    mod.cols = cols_feats
                    t0 = time.time()
                    res_mod = mod.ajustar_e_prever(X_tr[cols_feats].to_numpy(), y_tr, X_va[cols_feats].to_numpy(), y_va,
                                                   X_te[cols_feats].to_numpy(), cfg, seed)
                    m_te, m_va = metricas(y_te, res_mod["pred_te"]), metricas(y_va, res_mod["pred_val"])
                    chave = (divisao, rep_i, nome_rep, nome_mod)
                    previsoes[chave] = pd.Series(res_mod["pred_te"], index=te.index)
                    reg = {"divisao": divisao, "repeticao": rep_i, "representacao": nome_rep, "modelo": nome_mod,
                           "melhores_params": json.dumps(res_mod["params"]), "n_testadas": res_mod.get("n_testadas"),
                           "tempo_s": round(time.time() - t0, 2), **extra}
                    for k, v in m_te.items(): reg["teste_" + k] = v
                    for k, v in m_va.items(): reg["val_" + k] = v
                    if "pred_te_duan" in res_mod:
                        previsoes_duan[chave] = pd.Series(res_mod["pred_te_duan"], index=te.index)
                        reg["fator_duan"] = res_mod["fator_duan"]
                        for k, v in metricas(y_te, res_mod["pred_te_duan"]).items(): reg["teste_duan_" + k] = v
                    registros.append(reg)
                    if cfg.get("checkpoint"):
                        Path(cfg["pasta_saida"]).mkdir(parents=True, exist_ok=True)
                        pickle.dump((registros, previsoes, previsoes_duan), open(ck, "wb"))
                    print(f"Rep {rep_i+1}/{cfg['n_repeticoes']} | {nome_rep} + {nome_mod} -> MAPE Teste: {m_te['MAPE']:.2f}%")
    global PREVISOES_DUAN
    PREVISOES_DUAN = previsoes_duan
    return pd.DataFrame(registros), previsoes


PREVISOES_DUAN = {}


def executar_sem_tocar_duan(*args, **kwargs):
    # executar_experimento grava a previsão de Duan na global PREVISOES_DUAN. Diagnósticos, sensibilidades, testes e a referência das GNNs
    # rodam o executor de novo; sem esta proteção, eles sobrescrevem a global e salvar_execucao grava pred_duan só de uma execução pequena.
    global PREVISOES_DUAN
    guarda = PREVISOES_DUAN
    try:
        return executar_experimento(*args, **kwargs)
    finally:
        PREVISOES_DUAN = guarda


def montar_combinacoes(cfg, modelos_ativos):
    arv = [m for m in modelos_ativos if m in ("Ridge", "RandomForest", "LightGBM", "XGBoost")]
    novos = cfg["baselines"] and cfg["modo"] != "fumaca"
    C = []
    if cfg["baselines"]:
        C += [("R_nenhuma", m) for m in arv]
    C += [("R0_coords", m) for m in arv]
    if novos:                                          # kNN, Ridge com splines, Ridge com one-hot H3
        C += [("R0_coords", n) for n in NOMES_KNN] + [("R0_coords", "RidgeSplines"), ("R_h3cod", "RidgeH3OneHot"), ("R_bairrocod", "RidgeBairroOneHot")]
        if cfg.get("rodar_gwr_krig"):
            C += [("R0_coords", "GWR"), ("R0_coords", "Krigagem")]
    for r in ("R2_unidade", "R6_spectral_4d", "R6_spectral_8d"):
        C += [(r, m) for m in arv]
    for res in cfg["h3_resolucoes"]:
        C += [(f"R1_h3r{res}", m) for m in arv]
        C += [(f"R1_h3r{res}_alvo", m) for m in arv if m in ("RandomForest", "LightGBM", "Ridge")]
    return C


def corrigir_checkpoint_pois():
    REFAZER_GWR = False       # True apaga as linhas do GWR do checkpoint (com cópia de segurança)
    if CONFIG.get("pois_sinteticos"):
        raise RuntimeError("Os POIs desta sessão são sintéticos. Baixe os reais (Seção 3.2) e rode tudo de novo.")
    ck = Path(CONFIG["pasta_saida"]) / "checkpoint.pkl"
    marca = Path(CONFIG["pasta_saida"]) / "pois_origem.txt"
    if CONFIG.get("checkpoint") and ck.exists():
        _reg, _prev, _prev_duan = pickle.load(open(ck, "rb"))
        _n0 = len(_reg)
        _ja_real = marca.exists() and marca.read_text().strip() == "real"
        _remover = []
        if not _ja_real:
            _remover.append(lambda rep, mod: str(rep).startswith("R1_"))
        if REFAZER_GWR:
            _remover.append(lambda rep, mod: mod == "GWR")
        if _remover:
            shutil.copy(ck, ck.with_name("checkpoint_backup_antes_pois_reais.pkl"))
            _drop = lambda rep, mod: any(f(rep, mod) for f in _remover)
            _reg = [r for r in _reg if not _drop(r["representacao"], r["modelo"])]
            _prev = {k: v for k, v in _prev.items() if not _drop(k[2], k[3])}
            _prev_duan = {k: v for k, v in _prev_duan.items() if not _drop(k[2], k[3])}
            pickle.dump((_reg, _prev, _prev_duan), open(ck, "wb"))
            print(f"{_n0 - len(_reg)} registros removidos do checkpoint (esperado para a R1: 350). Cópia: {ck.with_name('checkpoint_backup_antes_pois_reais.pkl')}")
        else:
            print("checkpoint mantido (R1 já calculada com POIs reais).")
    marca.parent.mkdir(parents=True, exist_ok=True)
    marca.write_text("real")


def _candidatos_retomada(cfg):
    c = []
    if cfg.get("retomar_de"): c.append(Path(cfg["retomar_de"]))
    for padrao in ("/content/drive/MyDrive/IC_geoai/retomar/*", "/content/*.zip", "/content/*/checkpoint.pkl", "*.zip", "entrega*"):
        c += [Path(p) for p in glob.glob(padrao)]
    return c


def _ler_execucao(caminho):
    # Devolve (registros, previsoes, previsoes_duan) a partir de: checkpoint.pkl; pasta com resultados.csv + previsoes_teste.csv;
    # ou .zip contendo qualquer um dos dois.
    caminho = Path(caminho)
    if caminho.suffix == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="retomada_"))
        zipfile.ZipFile(caminho).extractall(tmp)
        return _ler_execucao(tmp)
    if caminho.is_file() and caminho.suffix == ".pkl":
        return pickle.load(open(caminho, "rb"))
    cks = sorted(caminho.rglob("checkpoint.pkl"), key=lambda p: p.stat().st_mtime)
    if cks:
        return pickle.load(open(cks[-1], "rb"))
    res = sorted(caminho.rglob("resultados.csv"), key=lambda p: p.stat().st_mtime)
    if not res:
        raise FileNotFoundError(f"nada para retomar em {caminho}")
    r = pd.read_csv(res[-1])
    registros = r.to_dict("records")
    previsoes, duan = {}, {}
    pc = res[-1].with_name("previsoes_teste.csv")
    if pc.exists():
        p = pd.read_csv(pc)
        for k, g in p.groupby(["divisao", "repeticao", "representacao", "modelo"], sort=False):
            chave = (k[0], int(k[1]), k[2], k[3])
            previsoes[chave] = pd.Series(g["pred"].to_numpy(), index=g["idx"].to_numpy())
            if "pred_duan" in g and g["pred_duan"].notna().any():
                duan[chave] = pd.Series(g["pred_duan"].to_numpy(), index=g["idx"].to_numpy())
    else:
        print("  aviso: sem previsoes_teste.csv; só as métricas foram recuperadas (as análises por previsão vão exigir recálculo).")
    return registros, previsoes, duan


def retomar_execucao(cfg, df, forcar=False):
    # Junta o que já foi calculado ao checkpoint atual, sem sobrescrever o que já existe nele.
    # Descarta combinações cujo índice de previsões não existe no `df` desta sessão (amostra ou dados diferentes).
    ck = Path(cfg["pasta_saida"]) / "checkpoint.pkl"
    atual = pickle.load(open(ck, "rb")) if ck.exists() else ([], {}, {})
    reg, prev, duan = list(atual[0]), dict(atual[1]), dict(atual[2])
    feitos = {(r["divisao"], r["repeticao"], r["representacao"], r["modelo"]) for r in reg}
    fontes = [Path(cfg["retomar_de"])] if cfg.get("retomar_de") else _candidatos_retomada(cfg)
    novos = 0
    for f in fontes:
        try:
            r2, p2, d2 = _ler_execucao(f)
        except Exception as e:
            if cfg.get("retomar_de"): print("  não foi possível ler", f, "->", e)
            continue
        for r in r2:
            ch = (r["divisao"], int(r["repeticao"]), r["representacao"], r["modelo"])
            if ch in feitos: continue
            if ch in p2 and not p2[ch].index.isin(df.index).all():
                continue
            reg.append(r); feitos.add(ch); novos += 1
            if ch in p2: prev[ch] = p2[ch]
            if ch in d2: duan[ch] = d2[ch]
        print(f"  lido de {f}: {len(r2)} registros")
    if novos or not ck.exists():
        ck.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump((reg, prev, duan), open(ck, "wb"))
    print(f"retomada: {novos} combinações importadas | checkpoint tem {len(reg)} no total")
    return len(reg)
