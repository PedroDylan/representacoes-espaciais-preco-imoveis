"""Integração com o repositório do HeteroRoadNet: grafos, GNNs e executor (seção 9)."""

import copy
import json
import pickle
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .ambiente import display
from .config import CONFIG
from .divisoes import DIVISAO_PRONTA, celulas_h3, dividir
from .estatistica import ape, bootstrap_cluster_pareado, metricas
from .executor import executar_sem_tocar_duan
from .modelos import ModeloGWR, ModeloKrigagem


HRN_COMMIT = "015ae0d918ff5614a5797e6e8631a3fe075ae498"


HRN_VARIANTES = {                       # variante -> (arquivo gerado pelo ComparisonG, chave em ComparisonG.ordens)
    "homo_euclidiano":     ("homo_euclidean_data.pt",     (False, False)),
    "homo_via":            ("homo_length_data.pt",        (False, True)),
    "homo_euclidiano_poi": ("homo_euclidean_poi_data.pt", (True, False)),
    "homo_via_poi":        ("homo_length_poi_data.pt",    (True, True)),
    # ablação: o mesmo grafo sem nenhuma aresta (cada imóvel só enxerga as próprias variáveis); reaproveita o arquivo da versão com arestas
    "homo_euclidiano_sem_arestas":     ("homo_euclidean_data.pt",     (False, False)),
    "homo_euclidiano_poi_sem_arestas": ("homo_euclidean_poi_data.pt", (True, False)),
}


def _arquivo_da_variante(v):
    return "hetero_travel_length.pt" if v == "hetero" else HRN_VARIANTES[v][0]


def sem_arestas(g):
    # Mesmo grafo, nós e variáveis, sem nenhuma aresta. A GCN passa a aplicar só as camadas lineares a cada imóvel (os laços próprios
    # continuam), isto é, uma rede neural comum sobre as mesmas variáveis.
    g = g.clone()
    g.edge_index = g.edge_index[:, :0]
    g.edge_attr = g.edge_attr[:0]
    return g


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
        _gravar_pickle(df, arq)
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
        def dump_road_subg_dataset(self, exclude_node_group_attrs, edge_group_attrs):
            # Igual ao do repositório, exceto na lista de atributos por tipo de nó. O original lê só a primeira linha do graph.json.gz e dá
            # KeyError se ela não tiver nós de algum tipo (por exemplo, um imóvel cujo raio não alcança nenhum nó da malha).
            # Aqui cada tipo vem da primeira linha em que aparece; quando a primeira linha já tem os três, o resultado é o mesmo.
            import gzip
            import rustworkx as rx
            import torch
            from graphoperation import to_pyg
            tipos = ("road", "pois", "target")
            arq = self.save_p + "/graph.json.gz"
            dataset = {"train_subgs": [], "val_subgs": [], "test_subgs": []}
            node_group_attrs = {}
            with gzip.open(arq, "rt", encoding="utf-8") as file:
                for line in file:
                    subg = rx.parse_node_link_json(json.loads(line))
                    for n in subg.nodes():
                        if n["node_label"] not in node_group_attrs:
                            l = list(set(n.keys()).difference(exclude_node_group_attrs))
                            node_group_attrs[n["node_label"]] = (["x", "y", "train_price"] if n["node_label"] == "target" else ["x", "y"]) + l
                    if all(t in node_group_attrs for t in tipos):
                        break
            faltam = [t for t in tipos if t not in node_group_attrs]
            if faltam:
                raise RuntimeError(f"{arq} não tem nós do tipo {faltam} em nenhuma linha (arquivo vazio ou incompleto?)")
            reshape_dict = {t: len(node_group_attrs[t]) for t in tipos}
            for e in edge_group_attrs:
                with gzip.open(arq, "rt", encoding="utf-8") as file:
                    for line in file:
                        subg = rx.parse_node_link_json(json.loads(line))
                        data = to_pyg(subg, "hetero", node_group_attrs=node_group_attrs, edge_group_attr=e,
                                      reshape_dict=reshape_dict, scaler=self.scalers, scaler_label=e)
                        if data.graph_type == 0:
                            dataset["train_subgs"].append(data)
                        elif data.graph_type == 1:
                            dataset["val_subgs"].append(data)
                        elif data.graph_type == 2:
                            dataset["test_subgs"].append(data)
                        else:
                            raise KeyError(f"tipo de grafo desconhecido: {data.graph_type}")
                torch.save(dataset, self.save_p + "/hetero_travel_" + e + ".pt")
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


def _copiar_para(origem, destino, tentativas=3):
    # Copia por um arquivo temporário, confere o tamanho e só então renomeia: uma queda no meio não deixa um .pt truncado que o cache aceitaria.
    origem, destino = Path(origem), Path(destino)
    tmp = destino.with_name(destino.name + ".tmp")
    for t in range(tentativas):
        try:
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origem, tmp)
            if tmp.stat().st_size != origem.stat().st_size:
                raise OSError(f"tamanho diferente depois da cópia ({tmp.stat().st_size} != {origem.stat().st_size})")
            tmp.replace(destino)
            return
        except OSError as e:
            if t == tentativas - 1:
                raise
            print(f"    cópia de {destino.name} falhou ({e}); nova tentativa em 30 s")
            time.sleep(30)


def _gravar_pickle(obj, destino):
    # Grava no disco local e leva ao destino (Drive) pela cópia conferida, com novas tentativas: escrever aos poucos no Drive derrubou a execução antes.
    import pickle
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t) / Path(destino).name
        with open(tmp, "wb") as f:
            pickle.dump(obj, f)
        _copiar_para(tmp, destino)


def construir_hrn(sub, s_sub, cfg, pasta, variantes, tags=None):
    # Gera os arquivos do repositório (grafos) para esta divisão/repetição. Cache em `pasta`.
    # A construção roda no disco local da máquina (o graph.json.gz tem centenas de MB, escritos aos poucos); só os .pt finais vão para `pasta`.
    import torch
    pasta = Path(pasta); pasta.mkdir(parents=True, exist_ok=True)
    dataload_f, info = fabrica_dataload(sub, s_sub, cfg)
    meta_f = pasta / "meta.json"
    if meta_f.exists():                               # cache: grafos já construídos nesta divisão/repetição
        m = json.loads(meta_f.read_text())
        faltam = [v for v in variantes if not (pasta / (m["arquivos"].get(v) or _arquivo_da_variante(v))).exists()]
        if not faltam and m["n"] == len(sub):
            dataload_f()                              # recalcula só `info` (barato); não toca na malha
            class _CG: pass
            cg = _CG(); cg.ordens = {tuple(json.loads(k)): v for k, v in m["ordens"].items()}
            print(f"    grafos lidos do cache ({pasta.name})")
            return {"cg": cg, "info": info, "pasta": pasta, "alvo_escalado": info["alvo_escalado"], "s": s_sub.to_numpy()}
    CG = _classe_comparison()
    local = Path(tempfile.gettempdir()) / "grafos_build" / pasta.name
    shutil.rmtree(local, ignore_errors=True); local.mkdir(parents=True)
    cg = CG(tags or HRN_TAGS, dataload_f, tolerance=30, adaptive_radius=True, steiner_tree=True, save_p=str(local))
    construtos = []
    if any(v.startswith("homo") for v in variantes): construtos.append("homo")
    if "hetero" in variantes: construtos.append("hetero")
    if construtos:
        cg.main(graph_const=construtos, exclude_node_group_attrs=atributos_ignorados(cg, CG))
    for f in sorted(local.glob("*.pt")):
        _copiar_para(f, pasta / f.name)
    arq = {v: _arquivo_da_variante(v) for v in variantes}
    ant = json.loads(meta_f.read_text()) if meta_f.exists() else {"arquivos": {}, "ordens": {}}
    ant["arquivos"].update(arq)
    ant["ordens"].update({json.dumps(list(k)): list(map(int, v)) for k, v in getattr(cg, "ordens", {}).items()})
    (local / "meta.json").write_text(json.dumps({"n": len(sub), "arquivos": ant["arquivos"], "ordens": ant["ordens"]}))
    _copiar_para(local / "meta.json", meta_f)            # por último: é o que marca o cache como completo
    shutil.rmtree(local, ignore_errors=True)
    return {"cg": cg, "info": info, "pasta": pasta, "alvo_escalado": info["alvo_escalado"], "s": s_sub.to_numpy()}


SEMENTES_GNN = {}     # (divisão, repetição, variante) -> DataFrame com as previsões de teste de cada semente do treino final (uma coluna por semente)

ESTUDO_OPTUNA = {"storage": None, "nome": None, "pasta": None, "drive": None}
# definido por rodar_grafos: "pasta" é o disco local (SQLite do Optuna e checkpoints; o SQLite direto no Drive deu 'disk I/O error' depois de horas);
# "drive" é a pasta de cache, que recebe uma cópia depois de cada trial e de cada checkpoint, e de onde se retoma numa sessão nova.
EPOCAS_POR_CHECKPOINT = 50


def _espelhar(arq, rel):
    # Cópia no Drive, sem derrubar a execução: se falhar, avisa e segue só com a cópia local.
    d = ESTUDO_OPTUNA.get("drive")
    if not d:
        return True
    try:
        _copiar_para(arq, Path(d) / rel, tentativas=2)
        return True
    except OSError as e:
        print(f"    aviso: a cópia de {rel} para o Drive falhou ({e}); segue com a cópia local")
        return False


def _espelhar_optuna(*_):
    # Instantâneo consistente do SQLite local (API de backup) enviado ao Drive. Serve de callback do Optuna: roda depois de cada trial.
    import contextlib
    import sqlite3
    if not ESTUDO_OPTUNA.get("drive"):
        return
    local = Path(ESTUDO_OPTUNA["pasta"]) / "optuna.db"
    snap = local.with_name("optuna.instantaneo.db")
    snap.unlink(missing_ok=True)
    try:
        with contextlib.closing(sqlite3.connect(local)) as a, contextlib.closing(sqlite3.connect(snap)) as b:
            a.backup(b)
    except sqlite3.Error as e:
        print(f"    aviso: instantâneo do banco do Optuna falhou ({e})")
        return
    if _espelhar(snap, "optuna.db"):
        try:                                              # um journal antigo no Drive não pertence a esta versão do banco
            (Path(ESTUDO_OPTUNA["drive"]) / "optuna.db-journal").unlink(missing_ok=True)
        except OSError:
            pass


def _restaurar_optuna(drive, local):
    # Começo de uma sessão nova: traz o banco do Drive para o disco local e confere a integridade. Sem cópia, ou estragada, começa vazio.
    import contextlib
    import sqlite3
    drive, local = Path(drive), Path(local)
    local.mkdir(parents=True, exist_ok=True)
    if (local / "optuna.db").exists():                    # mesma sessão: a cópia local é a mais recente
        return
    if not (drive / "optuna.db").exists():
        return
    motivo = None
    try:
        for nome in ("optuna.db", "optuna.db-journal"):  # o journal vai junto: o SQLite o usa para desfazer uma gravação cortada
            if (drive / nome).exists():
                _copiar_para(drive / nome, local / nome)
        with contextlib.closing(sqlite3.connect(local / "optuna.db")) as con:
            resultado = con.execute("PRAGMA integrity_check").fetchone()[0]
        if resultado != "ok":
            motivo = resultado
    except Exception as e:
        motivo = f"{type(e).__name__}: {e}"
    if motivo is None:
        print("    banco do Optuna trazido do Drive")
        return
    print(f"    aviso: o banco do Optuna no Drive está estragado ({motivo}); os trials da variante em andamento recomeçam")
    for nome in ("optuna.db", "optuna.db-journal"):
        (local / nome).unlink(missing_ok=True)
    try:
        (drive / "optuna.db").rename(drive / f"optuna.db.estragado-{int(time.time())}")
        (drive / "optuna.db-journal").unlink(missing_ok=True)
    except OSError:
        pass


def _trazer_do_drive(rel, destino):
    d = ESTUDO_OPTUNA.get("drive")
    if not d or Path(destino).exists() or not (Path(d) / rel).exists():
        return
    try:
        _copiar_para(Path(d) / rel, destino, tentativas=2)
    except OSError as e:
        print(f"    aviso: não consegui trazer {rel} do Drive ({e}); o treino final recomeça do zero")


def _otimizar(objetivo, trials, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    kw = dict(storage=ESTUDO_OPTUNA["storage"], study_name=ESTUDO_OPTUNA["nome"], load_if_exists=True) if ESTUDO_OPTUNA["storage"] else {}
    estudo = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
                                 pruner=optuna.pruners.MedianPruner(), **kw)
    _espelhar_optuna()                                    # o estudo recém-criado também vai ao Drive
    feitos = len([t for t in estudo.trials if t.state.name in ("COMPLETE", "PRUNED")])
    if feitos:
        print(f"    optuna: {feitos} trials já feitos; faltam {max(0, trials - feitos)}")
    if feitos < trials:
        estudo.optimize(objetivo, n_trials=trials - feitos, callbacks=[_espelhar_optuna])
    return estudo.best_trial.params


def _arq_ckpt(k=0):
    # Um checkpoint por semente do treino final: a semente 0 mantém o nome de sempre; as outras levam o sufixo _s<k>.
    if not (ESTUDO_OPTUNA.get("storage") and ESTUDO_OPTUNA.get("pasta") and ESTUDO_OPTUNA.get("nome")):
        return None
    sufixo = "" if k == 0 else f"_s{k}"
    return Path(ESTUDO_OPTUNA["pasta"]) / "ckpt_treino" / f"{ESTUDO_OPTUNA['nome']}{sufixo}.pt"


def _trazer_ckpts(n_sementes):
    for k in range(n_sementes):
        arq = _arq_ckpt(k)
        if arq is not None:
            _trazer_do_drive(f"ckpt_treino/{arq.name}", arq)


def _limpar_ckpts(n_sementes):
    # A variante terminou: os checkpoints de todas as sementes (local e no Drive) saem.
    for k in range(n_sementes):
        arq = _arq_ckpt(k)
        if arq is None:
            continue
        arq.unlink(missing_ok=True)
        try:
            (Path(ESTUDO_OPTUNA["drive"]) / "ckpt_treino" / arq.name).unlink(missing_ok=True)
        except (OSError, TypeError):
            pass


def _salvar_ckpt(arq, ep, modelo, otim, melhor, estado, sem, params):
    import torch
    arq.parent.mkdir(parents=True, exist_ok=True)
    tmp = arq.with_name(arq.name + ".tmp")
    torch.save({"params": params, "ep": ep, "melhor": melhor, "estado": estado, "sem": sem,
                "modelo": modelo.state_dict(), "otim": otim.state_dict(), "rng": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp)
    tmp.replace(arq)
    _espelhar(arq, f"ckpt_treino/{arq.name}")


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


def _sementes_finais(treinar, params, seed, n_sementes):
    # A busca de hiperparâmetros roda uma vez. O treino final repete com n_sementes sementes e os mesmos hiperparâmetros; a primeira
    # continua o gerador da busca, como antes (n_sementes = 1 reproduz o resultado anterior) e as demais partem de seed + 1000 * k.
    import torch
    saidas, infos = [], []
    for k in range(max(1, int(n_sementes))):
        if k > 0:
            torch.manual_seed(seed + 1000 * k)
        o, i = treinar(k)
        saidas.append({"val": o["val"], "te": o["te"]}); infos.append(i)
    info = {**params, **infos[0]}
    if len(saidas) > 1:
        info["sementes_epocas_treinadas"] = [i["epocas_treinadas"] for i in infos]
        info["sementes_val_mape_escalado"] = [i["val_mape_escalado"] for i in infos]
    return {**saidas[0], "sementes": saidas}, info


def _treino_final_homo(params, tr_g, val_g, test_g, ordem, s, alvo_esc, epocas, paciencia, device, k=0):
    import torch, schedulefree
    from model import HomoGNN
    from utilis import mape, train, evaluate
    modelo = HomoGNN(params["out_channels_layer1"], params["dropout_layer1"], params["out_channels_layer2"],
                     params["dropout_layer2"], params["lin_channels"]).to(device)
    otim = schedulefree.AdamWScheduleFree(modelo.parameters(), lr=params["lr"])
    arq = _arq_ckpt(k)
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
    return saida, {"epocas_treinadas": ep + 1, "val_mape_escalado": melhor}


def _treinar_homo(tr_g, val_g, test_g, p, ordem, s, alvo_esc, trials, epocas_busca, epocas, paciencia, seed, device, n_sementes=1):
    import torch
    from paratune import objective_homo
    from utilis import mape
    torch.manual_seed(seed)
    params = _otimizar(lambda t: objective_homo(t, tr_g, val_g, epocas_busca, device, mape), trials, seed)
    return _sementes_finais(lambda k: _treino_final_homo(params, tr_g, val_g, test_g, ordem, s, alvo_esc, epocas, paciencia, device, k),
                            params, seed, n_sementes)


def _treino_final_hetero(params, tr, va, te, nt, et, s, alvo_esc, epocas, paciencia, device, k=0):
    import torch, schedulefree
    from model import HeteroGNN
    from utilis import mape, train, evaluate
    modelo = HeteroGNN(nt, et, params["dict_out_channels"], params["pois_out_channels"], params["pois_drop_out"],
                       params["target_out_channels"], params["target_drop_out"], params["road_out_channels"],
                       params["road_drop_out"], params["all_out_channels"], params["all_drop_out"]).to(device)
    otim = schedulefree.AdamWScheduleFree(modelo.parameters(), lr=params["lr"])
    arq = _arq_ckpt(k)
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
    return saida, {"epocas_treinadas": ep + 1, "val_mape_escalado": melhor}


def _treinar_hetero(dataset, s, alvo_esc, trials, epocas_busca, epocas, paciencia, lote, seed, device, n_sementes=1):
    import torch
    from torch_geometric.loader import DataLoader
    from paratune import objective_hetero
    from utilis import mape
    torch.manual_seed(seed)
    tr = DataLoader(dataset["train_subgs"], batch_size=lote, shuffle=True)
    va = DataLoader(dataset["val_subgs"], batch_size=lote, shuffle=False)
    te = DataLoader(dataset["test_subgs"], batch_size=lote, shuffle=False)       # shuffle=False: ordem das linhas de teste
    nt, et = dataset["train_subgs"][0].node_types, dataset["train_subgs"][0].edge_types
    params = _otimizar(lambda t: objective_hetero(t, tr, va, nt, et, epocas_busca, device, mape), trials, seed)
    return _sementes_finais(lambda k: _treino_final_hetero(params, tr, va, te, nt, et, s, alvo_esc, epocas, paciencia, device, k),
                            params, seed, n_sementes)


class ModeloGrafo:
    # R3, R4 (GNN homogênea, distância euclidiana ou viária, sem/com POIs) e R5 (HeteroRoadNet).
    # Contrato: ajustar_e_prever(dados_hrn, sub, s_sub, cfg, seed) -> pred_val, pred_te em R$/m² (escala original),
    # indexados pelo índice da subamostra `sub` (semente 0), e "sementes": a lista com as previsões de todas as sementes do treino final.
    variantes = ("homo_euclidiano", "homo_via", "homo_euclidiano_poi", "homo_via_poi",
                 "homo_euclidiano_sem_arestas", "homo_euclidiano_poi_sem_arestas", "hetero")

    def __init__(self, variante):
        assert variante in self.variantes
        self.nome, self.variante = f"Grafo_{variante}", variante

    def ajustar_e_prever(self, dados, sub, s_sub, cfg, seed, device=None):
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        g = params_grafos(cfg)
        n_sem = max(1, int(cfg.get("grafos_sementes") or 1))
        s, alvo_esc, info = dados["s"], dados["alvo_escalado"], dados["info"]
        if self.variante == "hetero":
            dataset = torch.load(dados["pasta"] / "hetero_travel_length.pt", weights_only=False)
            pred, params = _treinar_hetero(dataset, s, alvo_esc, g["trials"], g["epocas_busca"], g["epocas"], g["paciencia"], g["lote"], seed, device, n_sem)
        else:
            arq, chave = HRN_VARIANTES[self.variante]
            tr_g, val_g, test_g = torch.load(dados["pasta"] / arq, weights_only=False)
            if self.variante.endswith("_sem_arestas"):
                tr_g, val_g, test_g = sem_arestas(tr_g), sem_arestas(val_g), sem_arestas(test_g)
            pred, params = _treinar_homo(tr_g, val_g, test_g, None, dados["cg"].ordens[chave], s, alvo_esc,
                                         g["trials"], g["epocas_busca"], g["epocas"], g["paciencia"], seed, device, n_sem)
        pos = sub.index.to_numpy()
        volta = lambda x: pd.Series(reverter_alvo(x.to_numpy(), info), index=pos[x.index.to_numpy()])
        sementes = [{"pred_val": volta(x["val"]), "pred_te": volta(x["te"])} for x in pred["sementes"]]
        return {"pred_val": sementes[0]["pred_val"], "pred_te": sementes[0]["pred_te"], "params": params, "sementes": sementes}


def ModeloEspacialClassico(nome):
    # GWR e krigagem estão implementados na seção 7 (ModeloGWR, ModeloKrigagem) e rodam no executor.
    return {"GWR": ModeloGWR, "Krigagem": ModeloKrigagem}[nome]()


def metricas_sementes(y, P):
    # Média, entre as sementes, das métricas de cada semente (a diferença entre dois modelos, a média das diferenças por semente). Devolve também
    # o desvio-padrão do MAPE entre as sementes (0 com uma semente só).
    ms = [metricas(np.asarray(y, float), P[c].to_numpy()) for c in P.columns]
    medias = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    return medias, (float(np.std([m["MAPE"] for m in ms], ddof=1)) if len(ms) > 1 else 0.0)


def matriz_sementes(chave, previsao):
    # Previsões de teste de todas as sementes da GNN `chave` = (divisão, repetição, variante). Se o registro não tem a chave, ou tem outra
    # coisa na coluna da semente 0 (resto de outra execução), usa só a previsão recebida, como uma semente.
    P = SEMENTES_GNN.get(chave)
    if P is not None and P.index.equals(previsao.index) and np.allclose(P.iloc[:, 0].to_numpy(), previsao.to_numpy(), equal_nan=True):
        return P
    return previsao.to_frame(0)


def ape_sementes(y, P):
    # APE de cada semente, em matriz (imóveis x sementes)
    return np.column_stack([ape(y, P[c].to_numpy()) for c in P.columns])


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
    n_sem = max(1, int(cfg.get("grafos_sementes") or 1))
    for v in variantes:                                   # o que já terminou é lido do disco
        if v not in pend:
            obj = pickle.load(open(arq_v(v), "rb"))       # (linha, previsão da semente 0) ou, desde as sementes, (linha, semente 0, todas as sementes)
            lin, pt = obj[0], obj[1]
            SEMENTES_GNN[(divisao, rep_i, v)] = obj[2] if len(obj) > 2 else pt.to_frame(0)
            linhas.append(lin); prev[(divisao, rep_i, v, "GNN")] = pt
    t_g = time.time()                                     # construção dos grafos: uma vez por divisão/repetição
    dados = construir_hrn(sub, s_sub, cfg, sub_dir, pend, tags) if pend else None
    tempo_grafos = round(time.time() - t_g, 1)
    if pend:
        print(f"    grafos prontos em {tempo_grafos:.0f} s")
    local_opt = Path(tempfile.gettempdir()) / "grafos_local"
    _restaurar_optuna(Path(pasta).resolve(), local_opt)
    ESTUDO_OPTUNA["storage"] = f"sqlite:///{local_opt / 'optuna.db'}"
    ESTUDO_OPTUNA["pasta"] = local_opt
    ESTUDO_OPTUNA["drive"] = Path(pasta).resolve()
    for v in pend:
        t0 = time.time()
        ESTUDO_OPTUNA["nome"] = f"{divisao}_{rep_i}_{len(sub)}_{v}"
        _trazer_ckpts(n_sem)
        r = ModeloGrafo(v).ajustar_e_prever(dados, sub, s_sub, cfg, seed)
        pt_sem = pd.concat([x["pred_te"].loc[y_te.index] for x in r["sementes"]], axis=1, keys=range(len(r["sementes"])))
        pv_sem = pd.concat([x["pred_val"].loc[y_va.index] for x in r["sementes"]], axis=1, keys=range(len(r["sementes"])))
        pt = pt_sem[0]                                          # semente 0: a previsão "única" de sempre
        SEMENTES_GNN[(divisao, rep_i, v)] = pt_sem
        prev[(divisao, rep_i, v, "GNN")] = pt
        m_te, dp_te = metricas_sementes(y_te, pt_sem)           # média das métricas por semente
        m_va, dp_va = metricas_sementes(y_va, pv_sem)
        linhas.append({"divisao": divisao, "repeticao": rep_i, "representacao": v, "modelo": "GNN", "n_amostra": len(sub),
                       "melhores_params": json.dumps(r["params"], default=str), "tempo_s": round(time.time() - t0, 1), "tempo_grafos_s": tempo_grafos,
                       **{"teste_" + k: x for k, x in m_te.items()}, **{"val_" + k: x for k, x in m_va.items()},
                       "n_sementes": pt_sem.shape[1], "teste_MAPE_dp_sementes": dp_te, "val_MAPE_dp_sementes": dp_va})
        _gravar_pickle((linhas[-1], pt, pt_sem), arq_v(v))      # salva já, variante a variante
        extra = f" (dp {dp_te:.2f} entre {pt_sem.shape[1]} sementes)" if pt_sem.shape[1] > 1 else ""
        print(f"    {v}: MAPE de teste {m_te['MAPE']:.2f}{extra} | validação {m_va['MAPE']:.2f} | {linhas[-1]['tempo_s']:.0f} s")
        _limpar_ckpts(len(r["sementes"]))
    # referência tabular na mesma subamostra e partição
    DIVISAO_PRONTA[seed] = s_sub
    cfg_ref = dict(cfg, divisoes=["pronta"], n_repeticoes=1, seed=seed, checkpoint=False)
    reps = {k: v for k, v in representacoes.items() if k in ("R0_coords", f"R1_h3r{cfg['h3_resolucoes'][-1]}")}
    comb = [(k, "LightGBM") for k in reps]
    res_ref, prev_ref = executar_sem_tocar_duan(sub, cfg_ref, reps, modelos, comb)
    try:
        res_ref = salvar_referencia_grafos(pasta, divisao, rep_i, sub, linhas, prev, prev_ref, res_ref, cfg)[0]
    except Exception as e:
        if cfg.get("fase") == "confirmatorio":            # sem as previsões por execução não há análise H1 a H3: para aqui; o que terminou fica salvo
            raise
        print(f"    referência tabular não salva ({type(e).__name__}: {e})")   # na exploratória a comparação é complementar e não derruba uma execução de horas
    return pd.DataFrame(linhas), prev, prev_ref, res_ref


def _clusters(sub, cfg=None):
    # clusters do bootstrap: grupo_coord (padrão) ou célula H3 de resolução cfg["bootstrap_h3_res"] (bootstrap_cluster = "h3");
    # sem a coluna grupo_coord, cada linha é um cluster
    if cfg and cfg.get("bootstrap_cluster") == "h3":
        return pd.Series(celulas_h3(sub, cfg.get("bootstrap_h3_res", 8)), index=sub.index)
    return pd.Series(sub["grupo_coord"].to_numpy() if "grupo_coord" in sub.columns else np.arange(len(sub)), index=sub.index)


def comparar_arestas(prev, sub, cfg, n_boot=2000):
    # Efeito do grafo: delta = MAPE(com arestas) - MAPE(sem arestas), em pp, na mesma subamostra, mesma partição e mesmas variáveis.
    # Positivo = as arestas pioram o resultado; negativo = ajudam. IC por bootstrap em cluster. Com várias sementes, o APE de cada imóvel
    # é a média das sementes (o delta é a média dos deltas por semente).
    alvo, cl = sub[cfg["col_alvo"]], _clusters(sub, cfg)
    por_nome = {k[2]: (k, p) for k, p in prev.items()}
    linhas = []
    for base in ("homo_euclidiano", "homo_euclidiano_poi"):
        if base not in por_nome or base + "_sem_arestas" not in por_nome:
            continue
        (kc, pc), (ks, ps) = por_nome[base], por_nome[base + "_sem_arestas"]
        Pc, Ps = matriz_sementes(kc[:3], pc), matriz_sementes(ks[:3], ps)
        idx = Pc.index.intersection(Ps.index); y = alvo.loc[idx].to_numpy()
        a_c, a_s = ape_sementes(y, Pc.loc[idx]).mean(axis=1), ape_sementes(y, Ps.loc[idx]).mean(axis=1)
        r = bootstrap_cluster_pareado(100 * (a_c - a_s), np.zeros(len(idx)), cl.loc[idx].to_numpy(), n=n_boot, seed=cfg["seed"])
        linhas.append({"variante": base, "delta_MAPE_pp(com arestas - sem arestas)": round(r["delta"], 3),
                       "ic95": f"[{r['ic95'][0]:.3f}; {r['ic95'][1]:.3f}]", "n_teste": len(idx), "n_sementes": Pc.shape[1],
                       "teste_MAPE_com_arestas": round(100 * float(np.mean(a_c)), 3), "teste_MAPE_sem_arestas": round(100 * float(np.mean(a_s)), 3)})
    return pd.DataFrame(linhas)


def comparar_grafos(prev_grafo, prev_ref, sub, cfg, n_boot=2000):
    # delta = MAPE(GNN) - MAPE(referência tabular) em pp, por cluster, na mesma subamostra e partição. Com várias sementes, o APE de cada
    # imóvel é a média das sementes (o delta é a média dos deltas por semente).
    alvo, cl = sub[cfg["col_alvo"]], _clusters(sub, cfg)
    linhas = []
    for kg, pg in prev_grafo.items():
        Pg = matriz_sementes(kg[:3], pg)
        for kr, pr in prev_ref.items():
            idx = Pg.index.intersection(pr.index); y = alvo.loc[idx].to_numpy()
            d = 100 * (ape_sementes(y, Pg.loc[idx]).mean(axis=1) - ape(y, pr.loc[idx].to_numpy()))
            r = bootstrap_cluster_pareado(d, np.zeros(len(d)), cl.loc[idx].to_numpy(), n=n_boot, seed=cfg["seed"])
            linhas.append({"grafo": kg[2], "referencia": f"{kr[2]} · {kr[3]}", "delta_MAPE_pp(GNN - tabular)": round(r["delta"], 3),
                           "ic95": f"[{r['ic95'][0]:.3f}; {r['ic95'][1]:.3f}]", "n_teste": len(idx), "n_sementes": Pg.shape[1]})
    return pd.DataFrame(linhas)


def salvar_referencia_grafos(pasta, divisao, rep_i, sub, linhas, prev, prev_ref, res_ref, cfg):
    # Guarda, por (divisão, repetição), a referência tabular da mesma subamostra, a diferença GNN - tabular e o efeito das arestas
    # (com IC por bootstrap em cluster). Devolve (referencia, comparacao, arestas), já identificadas por divisão e repetição.
    ref = res_ref.assign(divisao=divisao, repeticao=rep_i, n_amostra=len(sub))
    gnn = {l["representacao"]: l for l in linhas}
    mape_ref = {f"{r.representacao} · {r.modelo}": r.teste_MAPE for r in ref.itertuples()}
    cmp = comparar_grafos(prev, prev_ref, sub, cfg, n_boot=cfg.get("n_boot", 2000))
    cmp.insert(0, "divisao", divisao); cmp.insert(1, "repeticao", rep_i)
    cmp["teste_MAPE_GNN"] = cmp["grafo"].map(lambda v: round(gnn[v]["teste_MAPE"], 3))
    cmp["teste_MAPE_referencia"] = cmp["referencia"].map(lambda k: round(mape_ref[k], 3))
    cmp["val_MAPE_GNN"] = cmp["grafo"].map(lambda v: round(gnn[v]["val_MAPE"], 3))
    abl = comparar_arestas(prev, sub, cfg, n_boot=cfg.get("n_boot", 2000))
    if len(abl):
        abl.insert(0, "divisao", divisao); abl.insert(1, "repeticao", rep_i)
    pasta_ref = Path(pasta) / "referencia_tabular"; pasta_ref.mkdir(parents=True, exist_ok=True)
    _gravar_pickle((ref, cmp, abl), pasta_ref / f"{divisao}_{rep_i}_{len(sub)}.pkl")
    gnn_p = {l["representacao"]: matriz_sementes((divisao, rep_i, l["representacao"]), prev[(divisao, rep_i, l["representacao"], "GNN")])
             for l in linhas if (divisao, rep_i, l["representacao"], "GNN") in prev}
    if gnn_p:                                             # previsões de teste de cada GNN (todas as sementes) e das referências, para a análise por execução
        idx = next(iter(gnn_p.values())).index
        pasta_prev = Path(pasta) / "previsoes_execucao"; pasta_prev.mkdir(parents=True, exist_ok=True)
        _gravar_pickle({"divisao": divisao, "repeticao": rep_i, "n_amostra": len(sub), "y": sub.loc[idx, cfg["col_alvo"]],
                        "cluster": _clusters(sub, cfg).loc[idx], "gnn": gnn_p,
                        "ref": {f"{k[2]} · {k[3]}": p.loc[idx].to_frame(0) for k, p in prev_ref.items()}},
                       pasta_prev / f"{divisao}_{rep_i}_{len(sub)}.pkl")
    return ref, cmp, abl


def carregar_referencias_grafos(cfg):
    # Lê o que rodar_grafos já gravou (sem calcular nada): (referência tabular, comparação GNN x tabular, efeito das arestas), todas as repetições.
    pasta_ref = Path(cfg.get("pasta_grafos", "grafos_cache")) / "referencia_tabular"
    pares = [pickle.load(open(p, "rb")) for p in sorted(pasta_ref.glob("*.pkl"))] if pasta_ref.exists() else []
    juntar = lambda i: pd.concat([p[i] for p in pares if len(p[i])], ignore_index=True) if any(len(p[i]) for p in pares) else pd.DataFrame()
    return juntar(0), juntar(1), juntar(2)


# 9.5 Executor dos grafos: prioridade, retomada e orçamento de tempo
def plano_grafos(cfg):
    # Ordem: repetição 0 de todas as divisões, variante barata primeiro (R3 -> R4 -> R5); só então as repetições seguintes.
    # Cada divisão pode ter as próprias repetições em grafos_repeticoes_por_divisao; as demais usam grafos_repeticoes.
    ordem_v = [v for v in ("homo_euclidiano", "homo_via", "homo_euclidiano_poi", "homo_via_poi", "homo_euclidiano_sem_arestas",
                           "homo_euclidiano_poi_sem_arestas", "hetero") if v in cfg["grafos_variantes"]]
    reps_de = lambda d: (cfg.get("grafos_repeticoes_por_divisao") or {}).get(d, cfg["grafos_repeticoes"])
    plano = []
    for rep in sorted({r for d in cfg["grafos_divisoes"] for r in reps_de(d)}):
        for v in ordem_v:
            for d in cfg["grafos_divisoes"]:
                if rep in reps_de(d):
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
