"""Integração com o repositório do HeteroRoadNet: grafos, GNNs e executor (seção 9)."""

import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .ambiente import display
from .config import CONFIG
from .divisoes import DIVISAO_PRONTA, dividir
from .estatistica import ape, bootstrap_cluster_pareado, metricas
from .executor import executar_sem_tocar_duan
from .modelos import ModeloGWR, ModeloKrigagem


HRN_COMMIT = "015ae0d918ff5614a5797e6e8631a3fe075ae498"


HRN_VARIANTES = {                       # variante -> (arquivo gerado pelo ComparisonG, chave em ComparisonG.ordens)
    "homo_euclidiano":     ("homo_euclidean_data.pt",     (False, False)),
    "homo_via":            ("homo_length_data.pt",        (False, True)),
    "homo_euclidiano_poi": ("homo_euclidean_poi_data.pt", (True, False)),
    "homo_via_poi":        ("homo_length_poi_data.pt",    (True, True)),
}


HRN_TAGS = {"amenity": True, "shop": True, "leisure": True, "public_transport": True}   # POIs do OSM (ajustável)


def _get_pois_df_robusto(tag, centroid, dist, to_csr):
    # Mesma lógica de pointoperation.get_pois_df (commit 015ae0d), com três ajustes de compatibilidade:
    # (1) osmnx >= 2 devolve o índice como (element, id), e o repositório espera (element_type, osmid);
    # (2) falha com mensagem clara se o OSM devolver 0 POIs;
    # (3) guarda o resultado do OSM em disco, para não baixar de novo a cada divisão/repetição.
    import hashlib, pickle
    import osmnx as ox
    pasta = Path(CONFIG.get("pasta_grafos", "grafos_cache")); pasta.mkdir(parents=True, exist_ok=True)
    chave = hashlib.md5(repr((round(centroid[0], 4), round(centroid[1], 4), round(float(dist), -1), sorted(tag.items()))).encode()).hexdigest()[:10]
    arq = pasta / f"pois_osm_{chave}.pkl"
    if arq.exists():
        df = pickle.load(open(arq, "rb")); print(f"    POIs do OSM lidos do cache ({arq.name}): {len(df)} feições")
    else:
        df = ox.features.features_from_point(centroid, tag, dist=dist)
        print(f"    POIs do OSM: {len(df)} feições; índice={list(df.index.names)}; colunas={list(df.columns)[:10]}")
        if len(df) == 0:
            raise RuntimeError("O OSM devolveu 0 POIs para estas tags e este raio. Confira HRN_TAGS e a conexão.")
        pickle.dump(df, open(arq, "wb"))
    df = df.reset_index()
    ren = {}
    for a, b in (("element", "element_type"), ("level_0", "element_type"), ("id", "osmid"), ("level_1", "osmid")):
        if a in df.columns and b not in df.columns:
            ren[a] = b
    df = df.rename(columns=ren)
    if "element_type" not in df.columns or "osmid" not in df.columns:
        raise KeyError(f"colunas inesperadas dos POIs do OSM: {list(df.columns)[:15]}")
    keep_cols = [i for i in df.columns if i in ["element_type", "osmid", "geometry"] or i in tag.keys()]
    df = df[keep_cols].copy()
    nao_no = df["element_type"] != "node"
    df.loc[nao_no, "geometry"] = [g.centroid for g in df.loc[nao_no, "geometry"]]
    df["geometry"] = [ox.projection.project_geometry(g, to_crs=to_csr)[0] for g in df["geometry"]]
    df["y"], df["x"] = np.array([g.y for g in df.geometry]), np.array([g.x for g in df.geometry])
    encode_col = [i for i in df.columns if i not in ["osmid", "geometry", "y", "x"]]
    df = pd.get_dummies(df, columns=encode_col, dtype=int)
    df["split_type"] = -1
    return df


def preparar_hrn(pasta="HeteroRoadNet"):
    import subprocess, sys
    if not Path(pasta).exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/ArmonGo/HeteroRoadNet", pasta], check=True)
    subprocess.run(["git", "-C", pasta, "checkout", "-q", HRN_COMMIT], check=True)
    import optuna
    if int(optuna.__version__.split(".")[0]) >= 4:
        raise RuntimeError(f"optuna {optuna.__version__} é incompatível com o repositório (suggest_int com passo posicional). "
                           "Use: pip install 'optuna==3.6.1' e reinicie o ambiente.")
    codigo = str(Path(pasta).resolve() / "code_git")
    if codigo not in sys.path:
        sys.path.insert(0, codigo)
    import pointoperation, comparisongraph                  # troca a função de POIs nos dois módulos que a usam
    pointoperation.get_pois_df = _get_pois_df_robusto
    comparisongraph.get_pois_df = _get_pois_df_robusto
    return codigo


def params_grafos(cfg):
    # Valores do repositório (main.py): 100 trials de 100 épocas, treino final de até 3000 épocas, paciência 100, lote 128.
    if cfg.get("modo") == "fumaca":
        return dict(trials=3, epocas_busca=5, epocas=20, paciencia=10, lote=64)
    return dict(trials=100, epocas_busca=100, epocas=3000, paciencia=100, lote=128)


def dados_para_hrn(df, s, cfg, max_linhas=None, seed=0):
    # Subamostra proporcional por partição (as partições continuam disjuntas); linhas com s = -1 saem.
    s = s[s >= 0]
    if max_linhas and len(s) > max_linhas:
        rng = np.random.default_rng(seed)
        manter = []
        for p in (0, 1, 2):
            ix = s.index[s == p]
            manter.append(rng.choice(ix, max(1, int(round(max_linhas * len(ix) / len(s)))), replace=False))
        s = s.loc[np.sort(np.concatenate(manter))]
    return df.loc[s.index], s


def fabrica_dataload(sub, s_sub, cfg):
    # Devolve (dataload_f, info). dataload_f(split_rate, scale, add_train_price) -> (tabela, (lat, lon, raio, crs)), como o repositório.
    from pointoperation import find_centroid_and_radius, project_nodes_csr
    from utilis import get_local_crs
    info = {}
    def dataload_f(split_rate=None, scale=True, add_train_price=True):
        d = sub[["lat", "lon"] + list(cfg["cols_atributos"])].astype(float).reset_index(drop=True)
        d["regression_target"] = sub[cfg["col_alvo"]].astype(float).to_numpy()
        d["split_type"] = s_sub.to_numpy().astype(int)
        (lat, lon), raio = find_centroid_and_radius(list(zip(d["lat"], d["lon"])))
        to_csr = get_local_crs(lat, lon, raio)
        d = project_nodes_csr(d, to_csr)
        cols = [c for c in d.columns if c not in ("lon", "lat", "x", "y", "split_type")]
        tr = d["split_type"] == 0
        mn, mx = d.loc[tr, cols].min(), d.loc[tr, cols].max()
        amp = (mx - mn).replace(0, 1.0)
        d[cols] = (d[cols] - mn) / amp                                  # MinMax ajustado só no treino (scale_feats)
        info.update(alvo_min=float(mn["regression_target"]), alvo_amp=float(amp["regression_target"]), desloc=0.01)
        d["regression_target"] = d["regression_target"] + 0.01          # o repositório soma 0,01 ao alvo
        if add_train_price:
            d["train_price"] = d["regression_target"]
            d.loc[~tr, "train_price"] = d.loc[tr, "regression_target"].mean()
        info["alvo_escalado"] = d["regression_target"].to_numpy().copy()
        return d, (lat, lon, raio, to_csr)
    return dataload_f, info


def reverter_alvo(y_escalado, info):
    # preco = (alvo - 0,01) * amplitude_treino + mínimo_treino
    return (np.asarray(y_escalado, float) - info["desloc"]) * info["alvo_amp"] + info["alvo_min"]


def _classe_comparison():
    from comparisongraph import ComparisonG
    class ComparisonGExp(ComparisonG):
        # Igual ao do repositório; só registra, para cada grafo homogêneo, a ordem dos nós (linha da tabela, `nid`).
        def __init__(self, *a, **k):
            self.ordens = {}
            super().__init__(*a, **k)
        def homograph(self, threshold=0.1, use_pois=False, use_road=False, **kw):
            orig = self.dis.calculate_distance
            def gravar(*a, **k):
                out = orig(*a, **k)
                self.ordens[(use_pois, use_road)] = [int(self.roadG_dis[n]["nid"]) for n in out[0]]
                return out
            self.dis.calculate_distance = gravar
            try:
                return super().homograph(threshold=threshold, use_pois=use_pois, use_road=use_road, **kw)
            finally:
                self.dis.calculate_distance = orig
    return ComparisonGExp


def atributos_ignorados(cg, CG):
    # O repositório monta as features dos nós com os atributos do primeiro nó de cada tipo. No osmnx 2 só alguns nós da malha têm
    # cluster, junction ou railway, e isso quebra o to_pyg. Só x e y da malha entram como features.
    import inspect
    padrao = list(inspect.signature(CG.main).parameters["exclude_node_group_attrs"].default)
    chaves = set().union(*(set(cg.roadG[i].keys()) for i in cg.roadG.node_indices()))
    chaves -= set(cg.pois_df.columns) | set(cg.target_df.columns)
    extras = sorted(chaves - set(padrao))
    print(f"    atributos da malha fora das features: {extras}")
    return padrao + extras


def construir_hrn(sub, s_sub, cfg, pasta, variantes, tags=None):
    # Gera os arquivos do repositório (grafos) para esta divisão/repetição. Cache em `pasta`.
    import torch
    pasta = Path(pasta); pasta.mkdir(parents=True, exist_ok=True)
    dataload_f, info = fabrica_dataload(sub, s_sub, cfg)
    meta_f = pasta / "meta.json"
    if meta_f.exists():                               # cache: grafos já construídos nesta divisão/repetição
        m = json.loads(meta_f.read_text())
        faltam = [v for v in variantes if not (pasta / (m["arquivos"].get(v) or "_")).exists()]
        if not faltam and m["n"] == len(sub):
            dataload_f()                              # recalcula só `info` (barato); não toca na malha
            class _CG: pass
            cg = _CG(); cg.ordens = {tuple(json.loads(k)): v for k, v in m["ordens"].items()}
            print(f"    grafos lidos do cache ({pasta.name})")
            return {"cg": cg, "info": info, "pasta": pasta, "alvo_escalado": info["alvo_escalado"], "s": s_sub.to_numpy()}
    CG = _classe_comparison()
    cg = CG(tags or HRN_TAGS, dataload_f, tolerance=30, adaptive_radius=True, steiner_tree=True, save_p=str(pasta))
    construtos = []
    if any(v.startswith("homo") for v in variantes): construtos.append("homo")
    if "hetero" in variantes: construtos.append("hetero")
    if construtos:
        cg.main(graph_const=construtos, exclude_node_group_attrs=atributos_ignorados(cg, CG))
    arq = {v: (HRN_VARIANTES[v][0] if v != "hetero" else "hetero_travel_length.pt") for v in variantes}
    ant = json.loads(meta_f.read_text()) if meta_f.exists() else {"arquivos": {}, "ordens": {}}
    ant["arquivos"].update(arq)
    ant["ordens"].update({json.dumps(list(k)): list(map(int, v)) for k, v in getattr(cg, "ordens", {}).items()})
    meta_f.write_text(json.dumps({"n": len(sub), "arquivos": ant["arquivos"], "ordens": ant["ordens"]}))
    return {"cg": cg, "info": info, "pasta": pasta, "alvo_escalado": info["alvo_escalado"], "s": s_sub.to_numpy()}


ESTUDO_OPTUNA = {"storage": None, "nome": None, "pasta": None}     # definido por rodar_grafos: SQLite e checkpoints no cache (retoma no trial e na época)
EPOCAS_POR_CHECKPOINT = 50


def _otimizar(objetivo, trials, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    kw = dict(storage=ESTUDO_OPTUNA["storage"], study_name=ESTUDO_OPTUNA["nome"], load_if_exists=True) if ESTUDO_OPTUNA["storage"] else {}
    estudo = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
                                 pruner=optuna.pruners.MedianPruner(), **kw)
    feitos = len([t for t in estudo.trials if t.state.name in ("COMPLETE", "PRUNED")])
    if feitos:
        print(f"    optuna: {feitos} trials já feitos; faltam {max(0, trials - feitos)}")
    if feitos < trials:
        estudo.optimize(objetivo, n_trials=trials - feitos)
    return estudo.best_trial.params


def _arq_ckpt():
    if not (ESTUDO_OPTUNA.get("storage") and ESTUDO_OPTUNA.get("pasta") and ESTUDO_OPTUNA.get("nome")):
        return None
    return Path(ESTUDO_OPTUNA["pasta"]) / "ckpt_treino" / f"{ESTUDO_OPTUNA['nome']}.pt"


def _salvar_ckpt(arq, ep, modelo, otim, melhor, estado, sem, params):
    import torch
    arq.parent.mkdir(parents=True, exist_ok=True)
    tmp = arq.with_name(arq.name + ".tmp")
    torch.save({"params": params, "ep": ep, "melhor": melhor, "estado": estado, "sem": sem,
                "modelo": modelo.state_dict(), "otim": otim.state_dict(), "rng": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp)
    tmp.replace(arq)


def _retomar_ckpt(arq, modelo, otim, params):
    # Devolve (época inicial, melhor, estado, sem). Sem arquivo, ilegível ou de outros hiperparâmetros: começa do zero.
    import torch
    inicio = (0, np.inf, None, 0)
    if arq is None or not arq.exists():
        return inicio
    try:
        ck = torch.load(arq, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"    checkpoint do treino ilegível ({e}); o treino final recomeça do zero")
        return inicio
    if ck["params"] != params:
        print("    checkpoint do treino é de outros hiperparâmetros; ignorado")
        return inicio
    modelo.load_state_dict(ck["modelo"]); otim.load_state_dict(ck["otim"])
    torch.set_rng_state(ck["rng"])
    if ck["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["rng_cuda"])
    print(f"    treino final retomado da época {ck['ep']}")
    return ck["ep"], ck["melhor"], ck["estado"], ck["sem"]


def _treinar_homo(tr_g, val_g, test_g, p, ordem, s, alvo_esc, trials, epocas_busca, epocas, paciencia, seed, device):
    import torch, schedulefree
    from model import HomoGNN
    from paratune import objective_homo
    from utilis import mape, train, evaluate
    torch.manual_seed(seed)
    params = _otimizar(lambda t: objective_homo(t, tr_g, val_g, epocas_busca, device, mape), trials, seed)
    modelo = HomoGNN(params["out_channels_layer1"], params["dropout_layer1"], params["out_channels_layer2"],
                     params["dropout_layer2"], params["lin_channels"]).to(device)
    otim = schedulefree.AdamWScheduleFree(modelo.parameters(), lr=params["lr"])
    arq = _arq_ckpt()
    ini, melhor, estado, sem = _retomar_ckpt(arq, modelo, otim, params)
    ep = ini - 1
    for ep in range(ini, epocas):
        train(modelo, device, otim, dataloader=None, data=tr_g, loss_f=mape)
        v = float(evaluate(modelo, device, otim, dataloader=None, data=val_g, loss_f=mape))   # só validação
        if v < melhor:
            melhor, estado, sem = v, copy.deepcopy(modelo.state_dict()), 0
        else:
            sem += 1
            if sem >= paciencia:
                break
        if arq is not None and (ep + 1) % EPOCAS_POR_CHECKPOINT == 0:
            _salvar_ckpt(arq, ep + 1, modelo, otim, melhor, estado, sem, params)
    modelo.load_state_dict(estado); modelo.eval(); otim.eval()
    saida = {}
    nid = np.asarray(ordem)
    for nome, g, part in (("val", val_g, 1), ("te", test_g, 2)):
        with torch.no_grad():
            pred = modelo(g.to(device))[g.mask].reshape(-1).cpu().numpy()
        y_g = g.y[g.mask].reshape(-1).cpu().numpy()
        linhas = nid[s[nid] == part]                               # linhas da tabela, na ordem dos nós
        assert len(linhas) == len(pred) and np.allclose(y_g, alvo_esc[linhas], atol=1e-5), \
            "ordem dos nós do grafo homogêneo não bate com a tabela (alvo conferido)"
        saida[nome] = pd.Series(pred, index=linhas)
    return saida, {**params, "epocas_treinadas": ep + 1, "val_mape_escalado": melhor}


def _treinar_hetero(dataset, s, alvo_esc, trials, epocas_busca, epocas, paciencia, lote, seed, device):
    import torch, schedulefree
    from torch_geometric.loader import DataLoader
    from model import HeteroGNN
    from paratune import objective_hetero
    from utilis import mape, train, evaluate
    torch.manual_seed(seed)
    tr = DataLoader(dataset["train_subgs"], batch_size=lote, shuffle=True)
    va = DataLoader(dataset["val_subgs"], batch_size=lote, shuffle=False)
    te = DataLoader(dataset["test_subgs"], batch_size=lote, shuffle=False)       # shuffle=False: ordem das linhas de teste
    nt, et = dataset["train_subgs"][0].node_types, dataset["train_subgs"][0].edge_types
    params = _otimizar(lambda t: objective_hetero(t, tr, va, nt, et, epocas_busca, device, mape), trials, seed)
    modelo = HeteroGNN(nt, et, params["dict_out_channels"], params["pois_out_channels"], params["pois_drop_out"],
                       params["target_out_channels"], params["target_drop_out"], params["road_out_channels"],
                       params["road_drop_out"], params["all_out_channels"], params["all_drop_out"]).to(device)
    otim = schedulefree.AdamWScheduleFree(modelo.parameters(), lr=params["lr"])
    arq = _arq_ckpt()
    ini, melhor, estado, sem = _retomar_ckpt(arq, modelo, otim, params)
    ep = ini - 1
    for ep in range(ini, epocas):
        train(modelo, device, otim, dataloader=tr, data=None, loss_f=mape)
        v = float(evaluate(modelo, device, otim, dataloader=va, data=None, loss_f=mape)[0])
        if v < melhor:
            melhor, estado, sem = v, copy.deepcopy(modelo.state_dict()), 0
        else:
            sem += 1
            if sem >= paciencia:
                break
        if arq is not None and (ep + 1) % EPOCAS_POR_CHECKPOINT == 0:
            _salvar_ckpt(arq, ep + 1, modelo, otim, melhor, estado, sem, params)
    modelo.load_state_dict(estado)
    saida = {}
    for nome, ld, part in (("val", va, 1), ("te", te, 2)):
        _, pred, y_g = evaluate(modelo, device, otim, dataloader=ld, data=None, loss_f=mape)
        linhas = np.where(s == part)[0]                            # a tabela original, em ordem de linha
        assert len(linhas) == len(pred) and np.allclose(y_g.numpy(), alvo_esc[linhas], atol=1e-5), \
            "ordem das previsões do grafo heterogêneo não bate com a tabela (alvo conferido)"
        saida[nome] = pd.Series(pred.numpy(), index=linhas)
    return saida, {**params, "epocas_treinadas": ep + 1, "val_mape_escalado": melhor}


class ModeloGrafo:
    # R3, R4 (GNN homogênea, distância euclidiana ou viária, sem/com POIs) e R5 (HeteroRoadNet).
    # Contrato: ajustar_e_prever(dados_hrn, sub, s_sub, cfg, seed) -> pred_val, pred_te em R$/m² (escala original),
    # indexados pelo índice da subamostra `sub`.
    variantes = ("homo_euclidiano", "homo_via", "homo_euclidiano_poi", "homo_via_poi", "hetero")

    def __init__(self, variante):
        assert variante in self.variantes
        self.nome, self.variante = f"Grafo_{variante}", variante

    def ajustar_e_prever(self, dados, sub, s_sub, cfg, seed, device=None):
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        g = params_grafos(cfg)
        s, alvo_esc, info = dados["s"], dados["alvo_escalado"], dados["info"]
        if self.variante == "hetero":
            dataset = torch.load(dados["pasta"] / "hetero_travel_length.pt", weights_only=False)
            pred, params = _treinar_hetero(dataset, s, alvo_esc, g["trials"], g["epocas_busca"], g["epocas"], g["paciencia"], g["lote"], seed, device)
        else:
            arq, chave = HRN_VARIANTES[self.variante]
            tr_g, val_g, test_g = torch.load(dados["pasta"] / arq, weights_only=False)
            pred, params = _treinar_homo(tr_g, val_g, test_g, None, dados["cg"].ordens[chave], s, alvo_esc,
                                         g["trials"], g["epocas_busca"], g["epocas"], g["paciencia"], seed, device)
        pos = sub.index.to_numpy()
        pv, pt = reverter_alvo(pred["val"].to_numpy(), info), reverter_alvo(pred["te"].to_numpy(), info)
        return {"pred_val": pd.Series(pv, index=pos[pred["val"].index.to_numpy()]),
                "pred_te": pd.Series(pt, index=pos[pred["te"].index.to_numpy()]), "params": params}


def ModeloEspacialClassico(nome):
    # GWR e krigagem estão implementados na seção 7 (ModeloGWR, ModeloKrigagem) e rodam no executor.
    return {"GWR": ModeloGWR, "Krigagem": ModeloKrigagem}[nome]()


def rodar_grafos(df, cfg, representacoes, modelos, divisao, rep_i, variantes=None, pasta=None, tags=None):
    # Constrói os grafos da divisão/repetição numa subamostra, treina as variantes pedidas e roda a referência tabular
    # (R0 e R1 com LightGBM) na mesma subamostra e partição. Devolve (resultados_grafos, previsoes_grafos, previsoes_ref).
    preparar_hrn()
    pasta = pasta or cfg.get("pasta_grafos", "grafos_cache")
    variantes = variantes or list(ModeloGrafo.variantes)
    seed = cfg["seed"] + rep_i
    s = dividir(df, divisao, cfg, seed)
    sub, s_sub = dados_para_hrn(df, s, cfg, cfg.get("grafo_max_linhas"), seed)
    sub_dir = Path(pasta) / f"{divisao}_{rep_i}_{len(sub)}"
    res_dir = Path(pasta) / "resultados_grafos"; res_dir.mkdir(parents=True, exist_ok=True)
    arq_v = lambda v: res_dir / f"{divisao}_{rep_i}_{len(sub)}_{v}.pkl"
    pend = [v for v in variantes if not arq_v(v).exists()]
    linhas, prev = [], {}
    y_va, y_te = sub.loc[s_sub == 1, cfg["col_alvo"]], sub.loc[s_sub == 2, cfg["col_alvo"]]
    for v in variantes:                                   # o que já terminou é lido do disco
        if v not in pend:
            lin, pt = pickle.load(open(arq_v(v), "rb"))
            linhas.append(lin); prev[(divisao, rep_i, v, "GNN")] = pt
    t_g = time.time()                                     # construção dos grafos: uma vez por divisão/repetição
    dados = construir_hrn(sub, s_sub, cfg, sub_dir, pend, tags) if pend else None
    tempo_grafos = round(time.time() - t_g, 1)
    if pend:
        print(f"    grafos prontos em {tempo_grafos:.0f} s")
    ESTUDO_OPTUNA["storage"] = f"sqlite:///{Path(pasta).resolve() / 'optuna.db'}"
    ESTUDO_OPTUNA["pasta"] = Path(pasta).resolve()
    for v in pend:
        t0 = time.time()
        ESTUDO_OPTUNA["nome"] = f"{divisao}_{rep_i}_{len(sub)}_{v}"
        r = ModeloGrafo(v).ajustar_e_prever(dados, sub, s_sub, cfg, seed)
        pv, pt = r["pred_val"].loc[y_va.index], r["pred_te"].loc[y_te.index]
        prev[(divisao, rep_i, v, "GNN")] = pt
        m_te, m_va = metricas(y_te.to_numpy(), pt.to_numpy()), metricas(y_va.to_numpy(), pv.to_numpy())
        linhas.append({"divisao": divisao, "repeticao": rep_i, "representacao": v, "modelo": "GNN", "n_amostra": len(sub),
                       "melhores_params": json.dumps(r["params"], default=str), "tempo_s": round(time.time() - t0, 1), "tempo_grafos_s": tempo_grafos,
                       **{"teste_" + k: x for k, x in m_te.items()}, **{"val_" + k: x for k, x in m_va.items()}})
        pickle.dump((linhas[-1], pt), open(arq_v(v), "wb"))      # salva já, variante a variante
        print(f"    {v}: MAPE de teste {m_te['MAPE']:.2f} | validação {m_va['MAPE']:.2f} | {linhas[-1]['tempo_s']:.0f} s")
        if _arq_ckpt() is not None:
            _arq_ckpt().unlink(missing_ok=True)
    # referência tabular na mesma subamostra e partição
    DIVISAO_PRONTA[seed] = s_sub
    cfg_ref = dict(cfg, divisoes=["pronta"], n_repeticoes=1, seed=seed, checkpoint=False)
    reps = {k: v for k, v in representacoes.items() if k in ("R0_coords", f"R1_h3r{cfg['h3_resolucoes'][-1]}")}
    comb = [(k, "LightGBM") for k in reps]
    res_ref, prev_ref = executar_sem_tocar_duan(sub, cfg_ref, reps, modelos, comb)
    try:
        res_ref = salvar_referencia_grafos(pasta, divisao, rep_i, sub, linhas, prev, prev_ref, res_ref, cfg)[0]
    except Exception as e:                                # a comparação é complementar: não derruba uma execução de horas
        print(f"    referência tabular não salva ({type(e).__name__}: {e})")
    return pd.DataFrame(linhas), prev, prev_ref, res_ref


def comparar_grafos(prev_grafo, prev_ref, sub, cfg, n_boot=2000):
    # delta = MAPE(GNN) - MAPE(referência tabular) em pp, por cluster (grupo_coord), na mesma subamostra e partição.
    alvo = sub[cfg["col_alvo"]]
    cl = pd.Series(sub["grupo_coord"].to_numpy() if "grupo_coord" in sub.columns else np.arange(len(sub)), index=sub.index)   # sem grupo_coord: cada linha é um cluster
    linhas = []
    for kg, pg in prev_grafo.items():
        for kr, pr in prev_ref.items():
            idx = pg.index.intersection(pr.index); y = alvo.loc[idx].to_numpy()
            d = 100 * (ape(y, pg.loc[idx].to_numpy()) - ape(y, pr.loc[idx].to_numpy()))
            r = bootstrap_cluster_pareado(d, np.zeros(len(d)), cl.loc[idx].to_numpy(), n=n_boot, seed=cfg["seed"])
            linhas.append({"grafo": kg[2], "referencia": f"{kr[2]} · {kr[3]}", "delta_MAPE_pp(GNN - tabular)": round(r["delta"], 3),
                           "ic95": f"[{r['ic95'][0]:.3f}; {r['ic95'][1]:.3f}]", "n_teste": len(idx)})
    return pd.DataFrame(linhas)


def salvar_referencia_grafos(pasta, divisao, rep_i, sub, linhas, prev, prev_ref, res_ref, cfg):
    # Guarda, por (divisão, repetição), a referência tabular da mesma subamostra e a diferença GNN - tabular com IC por bootstrap em cluster.
    # Devolve (referencia, comparacao), as duas já identificadas por divisão e repetição.
    ref = res_ref.assign(divisao=divisao, repeticao=rep_i, n_amostra=len(sub))
    gnn = {l["representacao"]: l for l in linhas}
    mape_ref = {f"{r.representacao} · {r.modelo}": r.teste_MAPE for r in ref.itertuples()}
    cmp = comparar_grafos(prev, prev_ref, sub, cfg, n_boot=cfg.get("n_boot", 2000))
    cmp.insert(0, "divisao", divisao); cmp.insert(1, "repeticao", rep_i)
    cmp["teste_MAPE_GNN"] = cmp["grafo"].map(lambda v: round(gnn[v]["teste_MAPE"], 3))
    cmp["teste_MAPE_referencia"] = cmp["referencia"].map(lambda k: round(mape_ref[k], 3))
    cmp["val_MAPE_GNN"] = cmp["grafo"].map(lambda v: round(gnn[v]["val_MAPE"], 3))
    pasta_ref = Path(pasta) / "referencia_tabular"; pasta_ref.mkdir(parents=True, exist_ok=True)
    pickle.dump((ref, cmp), open(pasta_ref / f"{divisao}_{rep_i}_{len(sub)}.pkl", "wb"))
    return ref, cmp


def carregar_referencias_grafos(cfg):
    # Lê o que rodar_grafos já gravou (sem calcular nada): (referência tabular, comparação GNN x tabular), todas as repetições.
    pasta_ref = Path(cfg.get("pasta_grafos", "grafos_cache")) / "referencia_tabular"
    pares = [pickle.load(open(p, "rb")) for p in sorted(pasta_ref.glob("*.pkl"))] if pasta_ref.exists() else []
    if not pares:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat([p[0] for p in pares], ignore_index=True), pd.concat([p[1] for p in pares], ignore_index=True)


# 9.5 Executor dos grafos: prioridade, retomada e orçamento de tempo
def plano_grafos(cfg):
    # Ordem: repetição 0 de todas as divisões, variante barata primeiro (R3 -> R4 -> R5); só então as repetições seguintes.
    ordem_v = [v for v in ("homo_euclidiano", "homo_via", "homo_euclidiano_poi", "homo_via_poi", "hetero") if v in cfg["grafos_variantes"]]
    plano = []
    for rep in sorted(cfg["grafos_repeticoes"]):
        for v in ordem_v:
            for d in cfg["grafos_divisoes"]:
                plano.append((d, rep, v))
    return plano


def estado_grafos(cfg, n=None):
    res_dir = Path(cfg.get("pasta_grafos", "grafos_cache")) / "resultados_grafos"
    feitos = {p.stem for p in res_dir.glob("*.pkl")} if res_dir.exists() else set()
    linhas = []
    for d, rep, v in plano_grafos(cfg):
        ok = any(f.startswith(f"{d}_{rep}_") and f.endswith(f"_{v}") for f in feitos)
        linhas.append({"divisao": d, "repeticao": rep, "variante": v, "feito": ok})
    return pd.DataFrame(linhas)


def executar_grafos(df, cfg, representacoes, modelos):
    if not cfg.get("rodar_grafos"):
        print("rodar_grafos = False: nada a fazer. Estado atual:"); display(estado_grafos(cfg)); return None
    import torch                                # só aqui: sem torch instalado, rodar_grafos = False não deve quebrar
    if not torch.cuda.is_available():
        raise RuntimeError("Sem GPU. No Colab: Ambiente de execução > Alterar o tipo de ambiente de execução > GPU.")
    t_ini, lim = time.time(), (cfg.get("grafos_orcamento_min") or 1e9) * 60
    est = estado_grafos(cfg); print(f"{int(est.feito.sum())}/{len(est)} (divisão, repetição, variante) já concluídos")
    todas_linhas, todas_prev, todas_ref = [], {}, []
    ja = set()
    for d, rep, v in plano_grafos(cfg):
        if (d, rep) in ja: continue
        # agrupa as variantes pendentes da mesma (divisão, repetição) numa chamada (a malha é construída uma vez)
        var = [x for (dd, rr, x) in plano_grafos(cfg) if dd == d and rr == rep]
        ja.add((d, rep))
        if time.time() - t_ini > lim:
            print(f"orçamento de {cfg['grafos_orcamento_min']} min atingido; parando antes de {d} rep {rep}. Tudo salvo."); break
        print(f"\n--- {d} | repetição {rep} | variantes: {var} ---")
        lin, prev, prev_ref, res_ref = rodar_grafos(df, cfg, representacoes, modelos, d, rep, variantes=var)
        todas_linhas.append(lin); todas_prev.update(prev); todas_ref.append(res_ref)
    out = pd.concat(todas_linhas, ignore_index=True) if todas_linhas else pd.DataFrame()
    if len(out):
        display(out[[c for c in ("divisao", "repeticao", "representacao", "n_amostra", "teste_MAPE", "val_MAPE", "tempo_s", "tempo_grafos_s") if c in out.columns]])
    return out


def carregar_resultados_grafos(cfg):
    # Lê tudo que já foi calculado (sem treinar nada) e devolve uma tabela por (divisão, repetição, variante).
    res_dir = Path(cfg.get("pasta_grafos", "grafos_cache")) / "resultados_grafos"
    linhas = [pickle.load(open(p, "rb"))[0] for p in sorted(res_dir.glob("*.pkl"))] if res_dir.exists() else []
    return pd.DataFrame(linhas)
