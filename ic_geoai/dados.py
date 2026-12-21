"""Carga dos dados, geração de cidades sintéticas e POIs do OpenStreetMap (seção 3)."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG


def para_xy(lat, lon, lat0, lon0):
    # Projeção equiretangular local, em metros. Suficiente para a escala de uma cidade.
    x = (np.asarray(lon) - lon0) * 111_320 * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * 110_574
    return x, y


def gerar_cidade_sintetica(n=2500, seed=0, centro=(-12.0, -45.0)):
    # Cidade fictícia com estrutura espacial conhecida. Os coeficientes são arbitrários.
    rng = np.random.default_rng(seed)
    lat0, lon0 = centro                          # centro arbitrário no demo
    def sortear_pontos(m):
        lat = lat0 + rng.normal(0, 0.035, m)
        lon = lon0 + rng.normal(0, 0.035, m)
        return lat, lon
    lat, lon = sortear_pontos(n)
    x, y = para_xy(lat, lon, lat0, lon0)
    campo = (0.9 * np.exp(-(np.hypot(x - 600, y + 400) / 2500) ** 2)
             + 0.25 * np.sin(x / 1800) * np.cos(y / 2200))
    area = rng.lognormal(4.3, 0.35, n)
    quartos = np.clip(np.round(area / 30 + rng.normal(0, 0.6, n)), 1, 5)
    dias = rng.integers(0, 3 * 365, n)
    log_preco = (11.5 + campo + 0.9 * np.log(area / 70) + 0.03 * quartos
                 + 0.00025 * dias + rng.normal(0, 0.18, n))
    imoveis = pd.DataFrame({
        "lat": lat, "lon": lon, "preco": np.exp(log_preco),
        "data": pd.Timestamp("2022-01-01") + pd.to_timedelta(dias, unit="D"),
        "area_m2": area, "quartos": quartos,
        # unidade administrativa grosseira: grade de 2,5 km
        "bairro": [f"B{int(i)}_{int(j)}" for i, j in zip(np.floor(x / 2500), np.floor(y / 2500))],
    })
    # POIs: mais frequentes onde o campo espacial é alto
    lat_c, lon_c = sortear_pontos(4 * n)
    xc, yc = para_xy(lat_c, lon_c, lat0, lon0)
    campo_c = (0.9 * np.exp(-(np.hypot(xc - 600, yc + 400) / 2500) ** 2)
               + 0.25 * np.sin(xc / 1800) * np.cos(yc / 2200))
    manter = rng.random(len(lat_c)) < 1 / (1 + np.exp(-3 * (campo_c - 0.2)))
    pois = pd.DataFrame({
        "lat": lat_c[manter], "lon": lon_c[manter],
        "categoria": rng.choice(["comercio", "servico", "lazer"], manter.sum(), p=[0.5, 0.3, 0.2]),
    })
    return imoveis.sort_values("data").reset_index(drop=True), pois.reset_index(drop=True)


def carregar_melbourne():
    # Precisa de internet e de acesso ao Kaggle. Ainda não testado com os dados reais.
    # Reproduz a limpeza do loader do repositório: terrenos com área > 0, remoção de nulos e
    # duplicatas de coordenada, filtro por z-score do alvo e ordenação por data.
    # O alvo do repositório é preço por m² de terreno; mantemos o mesmo para a etapa de reprodução.
    import kagglehub
    from scipy import stats
    caminho = kagglehub.dataset_download("dansbecker/melbourne-housing-snapshot")
    raw = pd.read_csv(caminho + "/melb_data.csv", encoding_errors="ignore")
    raw = raw[raw["Landsize"] > 0]
    d = pd.DataFrame({
        "lat": raw["Lattitude"], "lon": raw["Longtitude"],
        "preco": raw["Price"] / raw["Landsize"],
        "data": pd.to_datetime(raw["Date"], dayfirst=True),
        "bairro": raw["Suburb"],
        "area_m2": raw["BuildingArea"], "quartos": raw["Rooms"], "terreno_m2": raw["Landsize"],
        "banheiros": raw["Bathroom"], "vagas": raw["Car"], "ano": raw["YearBuilt"],
    }).dropna()
    d = d.drop_duplicates(subset=["lat", "lon"], keep="last")
    z = stats.zscore(d["preco"])
    d = d[(z < 5) & (z > -2)]
    return d.sort_values("data").reset_index(drop=True)


def preparar_df(df):
    df = df.copy().reset_index(drop=True)
    lat0, lon0 = df["lat"].median(), df["lon"].median()
    df["x"], df["y"] = para_xy(df["lat"], df["lon"], lat0, lon0)
    return df


def adicionar_grupos(df, casas=0):
    # grupo_coord: id da coordenada projetada (x, y arredondados a 10**-casas m). Imóveis na mesma coordenada = mesmo grupo.
    chave = list(zip(np.round(df["x"].to_numpy(), casas), np.round(df["y"].to_numpy(), casas)))
    df = df.copy()
    df["grupo_coord"] = pd.factorize(pd.Series(chave, index=df.index))[0].astype(str)
    n = df.groupby("grupo_coord").size()
    print(f"grupo_coord: {len(n)} coordenadas distintas | unidades por coordenada: média {n.mean():.2f}, "
          f"mediana {n.median():.0f}, máx. {n.max()}")
    return df


def _achar_pasta_dados(nome_csv="dados_abertos_itbi_transacoes_imobiliarias.csv"):
    # Procura o CSV nos lugares usuais: Colab (/content), pasta content/ ao lado do notebook (VS Code) e a pasta atual.
    # Se não achar, devolve o primeiro candidato; a mensagem de erro de carregar_fortaleza lista todos.
    base = Path.cwd()
    candidatos = [Path("/content/drive/MyDrive/IC_geoai/dados"), Path("/content"), base / "content", base, base.parent / "content", base / "dados"]
    for c in candidatos:
        if (c / nome_csv).exists():
            return c
    return candidatos[0] if "google.colab" in sys.modules and candidatos[0].parent.exists() else (candidatos[1] if "google.colab" in sys.modules else candidatos[2])


def _numero(s):
    # Converte para número. Aceita formato brasileiro ("R$ 1.234,56") quando houver vírgula decimal no texto.
    # Atenção: um texto como "1.234" (sem vírgula) é lido como 1,234, não como mil duzentos e trinta e quatro.
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.replace(r"[R$\s]", "", regex=True)
    br = t.str.contains(",", regex=False)
    t = t.where(~br, t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    return pd.to_numeric(t, errors="coerce")


def deflacionar(valor, datas, serie):
    # Leva o valor para reais do último mês da série. `serie`: colunas "mes" (AAAA-MM) e "indice".
    idx = serie.sort_values("mes").set_index("mes")["indice"].astype(float)
    mes = pd.to_datetime(datas).dt.strftime("%Y-%m")
    return valor * (idx.iloc[-1] / mes.map(idx))


def _nome_coluna(texto):
    return "".join(ch if ch.isalnum() else "_" for ch in str(texto).strip().lower())


def listar_colunas_tipo(raw, pasta="saidas", max_valores=8):
    # Procura no CSV colunas que possam separar casa de apartamento, para escolher FORTALEZA["col_tipo"]. Grava saidas/colunas_candidatas_tipo.md.
    chaves = ("TIPO", "CATEG", "NATUREZA", "ESPECIE", "UNIDADE", "FINALIDADE", "DESTINO", "CLASSE", "SITUACAO")
    linhas = []
    for c in raw.columns:
        if any(k in str(c).upper() for k in chaves):
            vc = raw[c].astype(str).value_counts(dropna=False)
            linhas.append({"coluna": c, "n_valores": int(len(vc)), "mais_comuns": "; ".join(f"{i} ({v})" for i, v in vc.head(max_valores).items())})
    tab = pd.DataFrame(linhas)
    Path(pasta).mkdir(parents=True, exist_ok=True)
    texto = ("# Colunas candidatas a tipo do imóvel (casa/apartamento)\n\n" +
             (tab.to_markdown(index=False) if len(tab) else "Nenhuma coluna com nome sugestivo. Colunas do arquivo: " + ", ".join(map(str, raw.columns))) +
             "\n\nSe alguma separar casa de apartamento, aponte FORTALEZA['col_tipo'] para ela. Sem isso, o notebook usa o proxy pela fração ideal.\n")
    (Path(pasta) / "colunas_candidatas_tipo.md").write_text(texto)
    print("tipo do imóvel: sem FORTALEZA['col_tipo']; candidatas no CSV ->", (tab["coluna"].tolist() if len(tab) else "nenhuma"), "(veja saidas/colunas_candidatas_tipo.md)")
    return tab


def aparar_alvo(treino, teste, col, q=(0.005, 0.995)):
    # Quantis calculados só no treino; filtra só o treino; o teste fica intacto.
    lo, hi = treino[col].quantile(q)
    return treino[treino[col].between(lo, hi)], teste, (float(lo), float(hi))


def baixar_ipca_sgs(destino="ipca_indice.csv"):
    # IPCA mensal (SGS/BCB, série 433) -> CSV com colunas mes (AAAA-MM) e indice (acumulado). Conferir o código da série.
    import urllib.request, io
    url = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados?formato=csv"
    bruto = urllib.request.urlopen(url, timeout=60).read().decode("latin-1")
    s = pd.read_csv(io.StringIO(bruto), sep=";", decimal=",")
    s["data"] = pd.to_datetime(s["data"], dayfirst=True)
    s["indice"] = (1 + s["valor"] / 100).cumprod()
    out = pd.DataFrame({"mes": s["data"].dt.strftime("%Y-%m"), "indice": s["indice"]})
    out.to_csv(destino, index=False)
    return destino


def _sensibilidade_ausentes(antes, depois, essenciais, pasta="saidas"):
    # Compara registros removidos por campo ausente com os mantidos (valor/m², bairros, ano).
    mantidos = antes.loc[depois.index]
    linhas = []
    for campo in essenciais:
        falta = antes[campo].isna()
        if not falta.any():
            continue
        for nome, g in (("removidos", antes[falta]), ("mantidos", mantidos)):
            vm2 = (g["valor"] / g["area_m2"]).replace([np.inf, -np.inf], np.nan)
            linhas.append({"campo_ausente": campo, "grupo": nome, "n": len(g),
                           "valor_m2_medio": round(vm2.mean(), 1) if vm2.notna().any() else np.nan,
                           "n_bairros": g["bairro"].nunique(),
                           "bairros_mais_comuns": ", ".join(g["bairro"].value_counts().head(3).index),
                           "ano_medio": round(g["data"].dt.year.mean(), 2) if g["data"].notna().any() else np.nan})
    tab = pd.DataFrame(linhas)
    Path(pasta).mkdir(exist_ok=True)
    Path(pasta).mkdir(parents=True, exist_ok=True)
    (Path(pasta) / "sensibilidade_ausentes.md").write_text(
        "# Sensibilidade aos campos ausentes\n\n" + (tab.to_markdown(index=False) if len(tab) else "Nenhum campo ausente.") + "\n")
    return tab


def carregar_fortaleza(cfg_f):
    # Devolve (imóveis, relatório de qualidade, lista de colunas de atributos).
    from pyproj import Transformer
    caminho = Path(cfg_f["caminho"])
    if not caminho.exists():
        raise FileNotFoundError(
            f"CSV de Fortaleza não encontrado em {caminho.resolve()}. Pasta de trabalho: {Path.cwd()}. "
            f"Coloque o arquivo em uma destas pastas ou ajuste FORTALEZA['caminho']: "
            f"/content, {Path.cwd() / 'content'}, {Path.cwd()}")
    if caminho.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(caminho)
    elif caminho.suffix.lower() == ".parquet":
        raw = pd.read_parquet(caminho)
    else:
        raw = pd.read_csv(caminho, **cfg_f["leitura"])
    usadas = [cfg_f[k] for k in ("col_x", "col_y", "col_valor", "col_data", "col_bairro", "col_area",
                                 "col_id_imovel", "col_construcao", "col_uso")]
    usadas += list(cfg_f["atributos"].values()) + list(cfg_f["categoricas"].values())
    if cfg_f.get("col_tipo"):
        usadas.append(cfg_f["col_tipo"])
    faltando = [c for c in usadas if c not in raw.columns]
    if faltando:
        raise KeyError(f"Colunas não encontradas no arquivo: {faltando}. Colunas disponíveis: {list(raw.columns)}")

    # coordenadas: projetadas (metros) -> graus
    x, y = _numero(raw[cfg_f["col_x"]]), _numero(raw[cfg_f["col_y"]])
    ok = x.notna() & y.notna()
    lon, lat = pd.Series(np.nan, index=raw.index), pd.Series(np.nan, index=raw.index)
    lon_ok, lat_ok = Transformer.from_crs(cfg_f["crs_origem"], "EPSG:4326", always_xy=True).transform(
        x[ok].to_numpy(), y[ok].to_numpy())
    lon[ok], lat[ok] = lon_ok, lat_ok

    data = pd.to_datetime(raw[cfg_f["col_data"]], dayfirst=True, errors="coerce")
    construcao = pd.to_datetime(raw[cfg_f["col_construcao"]], dayfirst=True, errors="coerce")
    col_dt = cfg_f.get("col_data_transacao")
    data_trans = (pd.to_datetime(raw[col_dt], dayfirst=True, errors="coerce") if col_dt and col_dt in raw.columns
                  else pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]"))
    d = pd.DataFrame({
        "lat": lat, "lon": lon, "valor": _numero(raw[cfg_f["col_valor"]]), "data": data,
        "bairro": raw[cfg_f["col_bairro"]].astype(str), "id_imovel": raw[cfg_f["col_id_imovel"]].astype(str),
        "area_m2": _numero(raw[cfg_f["col_area"]]),
        "idade_anos": ((data - construcao).dt.days / 365.25).clip(lower=0),
        "uso": raw[cfg_f["col_uso"]].astype(str), "data_transacao": data_trans,
        "venal": _numero(raw["VL_VENAL"]) if "VL_VENAL" in raw.columns else np.nan,     # razão declarado/venal
    })
    for nome, c in cfg_f["atributos"].items():
        d[nome] = _numero(raw[c])
    if cfg_f.get("col_tipo"):                                    # tipo do imóvel (item 9)
        d["tipo_imovel"] = raw[cfg_f["col_tipo"]].astype(str).str.strip()
        CONFIG["tipo_origem"] = f"coluna:{cfg_f['col_tipo']}"
    elif "fracao_ideal" in d:                                    # proxy: fração ideal < 1 = unidade de um condomínio (prédio); = 1 = imóvel isolado
        d["tipo_imovel"] = np.where(d["fracao_ideal"] < 0.999, "unidade_em_condominio", "imovel_isolado")
        CONFIG["tipo_origem"] = "proxy:fracao_ideal"
        listar_colunas_tipo(raw, CONFIG.get("pasta_saidas", "saidas"))
    else:
        d["tipo_imovel"] = "nao_disponivel"
        CONFIG["tipo_origem"] = "indisponivel"
    cats = {nome: raw[c] for nome, c in cfg_f["categoricas"].items()}
    for nome, serie in cats.items():
        d["_cat_" + nome] = serie

    log = [("registros no arquivo", 0, len(d))]
    def filtrar(nome, mascara):
        nonlocal d
        antes = len(d)
        d = d[mascara(d)]
        log.append((nome, antes - len(d), len(d)))

    lim, caixa = cfg_f["limites"], cfg_f["caixa"]
    if cfg_f.get("usos"):
        filtrar("uso do imóvel fora da lista", lambda x: x["uso"].isin(cfg_f["usos"]))
    filtrar("coordenadas ausentes", lambda x: x["lat"].notna() & x["lon"].notna())
    essenciais = (["valor", "data", "area_m2", "idade_anos"] + list(cfg_f["atributos"])
                  + ["_cat_" + n for n in cats])
    _antes_aus = d.copy()
    filtrar("campos essenciais ausentes", lambda x: x[essenciais].notna().all(axis=1))
    _sensibilidade_ausentes(_antes_aus, d, essenciais, CONFIG.get("pasta_saidas", "saidas"))
    filtrar("valor abaixo do mínimo", lambda x: x["valor"] >= lim["valor_min"])
    filtrar("área fora dos limites", lambda x: x["area_m2"].between(lim["area_min"], lim["area_max"]))
    filtrar("fora da caixa do município", lambda x: x["lat"].between(*caixa["lat"]) & x["lon"].between(*caixa["lon"]))
    if CONFIG.get("alvo") == "deflacionado" and not cfg_f.get("deflator_csv"):
        raise ValueError("CFG.alvo='deflacionado' exige FORTALEZA['deflator_csv'] (CSV mes,indice). "
                         "Use baixar_ipca_sgs() ou forneça a série.")
    if cfg_f.get("deflator_csv"):
        # fator_defl leva o valor de cada mês para reais do último mês da série. Só deflaciona o alvo com CFG.alvo = "deflacionado";
        # a coluna fica sempre disponível para a sensibilidade em 8.10 (treinar deflacionado e medir no nominal).
        fator = deflacionar(pd.Series(1.0, index=d.index), d["data"], pd.read_csv(cfg_f["deflator_csv"]))
        d = d.assign(fator_defl=fator)
        filtrar("sem índice de deflação para o mês", lambda x: x["fator_defl"].notna())
        if CONFIG.get("alvo") == "deflacionado":
            d = d.assign(valor=d["valor"] * d["fator_defl"])
    d = d.assign(preco=d["valor"] / d["area_m2"] if cfg_f["alvo_modo"] == "valor_por_m2" else d["valor"])
    if not CONFIG.get("corte_quantis_apos_split"):       # v4: quantis na base inteira (contamina o teste)
        lo, hi = d["preco"].quantile(lim["quantis_alvo"])
        filtrar("alvo extremo (quantis)", lambda x: x["preco"].between(lo, hi))
    d = d.sort_values("data")
    if cfg_f["coordenadas_duplicadas"] == "manter_ultima":
        filtrar("coordenada duplicada (mantida a mais recente)", lambda x: ~x.duplicated(subset=["lat", "lon"], keep="last"))

    cols_atributos = ["area_m2", "idade_anos"] + list(cfg_f["atributos"])
    if cfg_f.get("incluir_tempo"):
        d["tempo_meses"] = (d["data"] - d["data"].min()).dt.days / 30.44
        cols_atributos.append("tempo_meses")
    for nome in cats:
        dummies = pd.get_dummies(d["_cat_" + nome], prefix=nome, dtype=float)
        dummies.columns = [_nome_coluna(c) for c in dummies.columns]
        d = pd.concat([d, dummies], axis=1)
        cols_atributos += list(dummies.columns)
    if CONFIG.get("usar_tipo"):
        dum = pd.get_dummies(d["tipo_imovel"], prefix="tipo", dtype=float)
        dum.columns = [_nome_coluna(c) for c in dum.columns]
        d = pd.concat([d, dum], axis=1)
        cols_atributos += list(dum.columns)
    d = d.drop(columns=["valor", "uso"] + ["_cat_" + n for n in cats]).reset_index(drop=True)
    return d, pd.DataFrame(log, columns=["etapa", "removidos", "restantes"]), cols_atributos


def _dados_fortaleza(pasta_dados):
    return {
        "caminho": str(pasta_dados / "dados_abertos_itbi_transacoes_imobiliarias.csv"),
        "leitura": {"sep": ";", "decimal": ",", "encoding": "latin-1"},
        # colunas do arquivo de ITBI (conferidas no CSV de janeiro de 2022 a fevereiro de 2026)
        "col_x": "XSIRGAS2000", "col_y": "YSIRGAS2000", "crs_origem": "EPSG:31984",   # SIRGAS 2000 / UTM 24S
        "col_valor": "VL_BASE_CALCULO",
        "col_data": "DATA_CADASTRAMENTO_GI_IMOVEL",
        "col_bairro": "BAIRRO",
        "col_area": "AREA_EDIFICADA",
        "col_id_imovel": "INSCRICAO_IMOVEL",
        "col_construcao": "DATA_CONSTRUCAO",
        "col_uso": "TIPO_USO_IMOVEL", "usos": ["Residencial"],          # None para usar todos os usos
        "col_tipo": None,                         # coluna com casa/apartamento, se o CSV tiver (veja saidas/colunas_candidatas_tipo.md); None = proxy pela fração ideal
        "col_data_transacao": "DATA_DA_TRANSACAO_ITBI",   # opcional: só para medir a defasagem em relação à data de cadastro (não entra em features nem em divisões)
        "atributos": {"area_terreno_m2": "AREA_TERRENO", "qtd_frentes": "QTD_FRENTES", "fracao_ideal": "FRACAO_IDEAL"},
        "categoricas": {"padrao": "PADRAO_CONSTRUCAO"},                 # viram colunas 0/1
        "incluir_tempo": True,                    # atributo tempo_meses (meses desde o início da base)
        "alvo_modo": "valor_por_m2",              # "valor_por_m2" ou "valor"
        "limites": {"valor_min": 10_000, "area_min": 15, "area_max": 1_000, "quantis_alvo": (0.005, 0.995)},
        "caixa": {"lat": (-4.00, -3.60), "lon": (-38.75, -38.30)},      # caixa generosa em torno do município
        "coordenadas_duplicadas": "manter_todas",  # ou "manter_ultima" (descarta cerca de 76% das linhas)
        "deflator_csv": None,                     # CSV com colunas mes (AAAA-MM) e indice; None = sem deflação
        "pois_csv": None,                         # CSV de POIs já baixados (lat, lon, categoria); None = baixar do OSM
        "pois_cache": str(pasta_dados / "pois_fortaleza.csv"),       # resultado final do download
        "pois_blocos": str(pasta_dados / "pois_blocos"),             # pasta onde cada bloco baixado é gravado
        "pois_n_blocos": 3,                       # o município é baixado em 3 x 3 partes
        "pois_fallback_sintetico": False,         # False: se o OSM falhar, para com erro (não segue com POIs sintéticos). Rode a célula de novo para retomar.
    }


PASTA_DADOS = _achar_pasta_dados()
FORTALEZA = _dados_fortaleza(PASTA_DADOS)


def configurar_fortaleza():
    global PASTA_DADOS
    PASTA_DADOS = _achar_pasta_dados()
    FORTALEZA.clear()
    FORTALEZA.update(_dados_fortaleza(PASTA_DADOS))


class ErroConfiguracaoPOIs(Exception):
    # Erro de configuração (cache incompatível, nenhum POI encontrado). Nunca é tratado como "OSM fora do ar".
    pass


CATEGORIAS_POI = ["comercio", "alimentacao", "educacao", "saude", "transporte", "lazer", "servicos"]


TAGS_POI = {"amenity": True, "shop": True, "leisure": True, "public_transport": "platform", "highway": "bus_stop"}


def classificar_poi(g):
    # Recebe o GeoDataFrame do OSM e devolve a categoria de cada elemento (ou NaN, se não interessar).
    def col(nome):
        return g[nome] if nome in g.columns else pd.Series(np.nan, index=g.index, dtype=object)
    amen, loja, lazer, pt, via = (col(n) for n in ("amenity", "shop", "leisure", "public_transport", "highway"))
    regras = [   # a primeira regra que casar vence
        ("transporte", (pt == "platform") | (via == "bus_stop") | (amen == "bus_station")),
        ("saude", amen.isin(["hospital", "clinic", "doctors", "dentist", "pharmacy"])),
        ("educacao", amen.isin(["school", "kindergarten", "college", "university"])),
        ("alimentacao", amen.isin(["restaurant", "cafe", "fast_food", "bar", "pub", "food_court", "ice_cream"])),
        ("servicos", amen.isin(["bank", "atm", "post_office", "police", "fire_station", "townhall",
                                "courthouse", "community_centre", "place_of_worship"])),
        ("lazer", lazer.notna() | amen.isin(["cinema", "theatre", "nightclub", "arts_centre"])),
        ("comercio", loja.notna() | (amen == "marketplace")),
    ]
    cat = pd.Series(np.nan, index=g.index, dtype=object)
    for nome, mascara in reversed(regras):
        cat[mascara] = nome
    return cat


def _baixar_bloco(caixa, tentativas, pausa_s):
    import osmnx as ox
    try:
        from osmnx._errors import InsufficientResponseError
    except ImportError:
        from osmnx.errors import InsufficientResponseError
    vazio = pd.DataFrame(columns=["osm_id", "lat", "lon", "categoria"])
    for t in range(1, tentativas + 1):
        try:
            g = ox.features.features_from_bbox(caixa, TAGS_POI)
            break
        except InsufficientResponseError:
            return vazio                                          # bloco sem nenhum elemento
        except Exception as e:
            if t == tentativas:
                raise
            print(f"falha ({type(e).__name__}); nova tentativa em {pausa_s}s ({t}/{tentativas})", end=" ... ")
            time.sleep(pausa_s)
    g = g[~g.index.duplicated()]
    g = g.assign(categoria=classificar_poi(g))
    g = g[g["categoria"].notna()]
    if g.empty:
        return vazio
    pontos = g.geometry.representative_point()                    # ponto dentro do polígono (prédios, parques)
    ids = [f"{elemento}_{i}" for elemento, i in g.index]
    return pd.DataFrame({"osm_id": ids, "lat": pontos.y.to_numpy(), "lon": pontos.x.to_numpy(),
                         "categoria": g["categoria"].to_numpy()})


def baixar_pois_osm(bbox, n_blocos=3, pasta_blocos=None, tentativas=3, pausa_s=30):
    # bbox = (oeste, sul, leste, norte), em graus. Baixa em n_blocos x n_blocos partes e grava cada parte em disco.
    # Se a sessão cair, uma nova chamada continua de onde parou. Exige osmnx >= 2.0.
    # Não testado contra o servidor real do OSM.
    import osmnx as ox
    if int(ox.__version__.split(".")[0]) < 2:
        raise RuntimeError("É preciso osmnx >= 2.0 (a ordem do bbox e os nomes das colunas mudaram): pip install -U osmnx")
    ox.settings.requests_timeout = 300
    oeste, sul, leste, norte = bbox
    lons, lats = np.linspace(oeste, leste, n_blocos + 1), np.linspace(sul, norte, n_blocos + 1)
    meta = {"bbox": [round(float(v), 5) for v in bbox], "n_blocos": n_blocos, "tags": TAGS_POI}
    if pasta_blocos:
        pasta = Path(pasta_blocos)
        pasta.mkdir(parents=True, exist_ok=True)
        arq_meta = pasta / "meta.json"
        if arq_meta.exists() and json.loads(arq_meta.read_text()) != meta:
            raise ErroConfiguracaoPOIs(f"A pasta {pasta} foi gerada com outro bbox, outro número de blocos ou outras tags. "
                                       "Apague a pasta ou use outra.")
        arq_meta.write_text(json.dumps(meta))
    partes = []
    for i in range(n_blocos):
        for j in range(n_blocos):
            arq = Path(pasta_blocos) / f"bloco_{i}_{j}.csv" if pasta_blocos else None
            if arq is not None and arq.exists():
                partes.append(pd.read_csv(arq))
                continue
            print(f"bloco {i * n_blocos + j + 1}/{n_blocos ** 2}", end=" ... ")
            parte = _baixar_bloco((lons[j], lats[i], lons[j + 1], lats[i + 1]), tentativas, pausa_s)
            print(f"{len(parte)} POIs")
            if arq is not None:
                parte.to_csv(arq, index=False)
            partes.append(parte)
    partes = [p for p in partes if len(p)]
    if not partes:
        raise ErroConfiguracaoPOIs("Nenhum POI foi encontrado. Confira o bbox (oeste, sul, leste, norte, em graus) e as tags.")
    pois = pd.concat(partes, ignore_index=True).drop_duplicates("osm_id")
    return pois[["lat", "lon", "categoria", "osm_id"]].reset_index(drop=True)


def bbox_dos_imoveis(df, margem=0.01):
    # Caixa (oeste, sul, leste, norte) que cobre os imóveis, com uma margem de cerca de 1 km.
    return (df["lon"].min() - margem, df["lat"].min() - margem, df["lon"].max() + margem, df["lat"].max() + margem)


def gerar_pois_sinteticos(imoveis, n=1000, seed=42):
    # Só para continuar o fluxo quando o OSM está indisponível. Os pontos são aleatórios e não carregam informação
    # sobre a cidade: qualquer resultado da R1 obtido com eles não tem valor científico.
    rng = np.random.default_rng(seed)
    lat_c, lon_c = imoveis["lat"].median(), imoveis["lon"].median()
    raio = int(np.hypot(imoveis["x"], imoveis["y"]).max()) + 2000
    pois = pd.DataFrame({
        "lat": lat_c + rng.normal(0, raio / 111_000, n),
        "lon": lon_c + rng.normal(0, raio / (111_000 * np.cos(np.radians(lat_c))), n),
        "categoria": rng.choice(CATEGORIAS_POI, n),
        "osm_id": [f"sintetico_{i}" for i in range(n)],
    })
    pois.attrs["sintetico"] = True
    return pois


def obter_pois(imoveis, cfg_f):
    # Usa o arquivo de POIs ou o cache, se existirem; senão baixa do OSM (em blocos, com retomada).
    for caminho in (cfg_f.get("pois_csv"), cfg_f.get("pois_cache")):
        if caminho and Path(caminho).exists():
            print("POIs lidos de", caminho)
            return pd.read_csv(caminho)
    try:
        pois = baixar_pois_osm(bbox_dos_imoveis(imoveis), cfg_f.get("pois_n_blocos", 3), cfg_f.get("pois_blocos"))
    except ErroConfiguracaoPOIs:
        raise                                         # erro de configuração: nunca esconder
    except Exception as e:                            # falha de rede ou do servidor (ex.: 502 Gateway Timeout)
        if not cfg_f.get("pois_fallback_sintetico", False):
            raise
        print(f"\nAviso: falha ao baixar os POIs do OSM ({type(e).__name__}: {e}).")
        print("Os blocos já baixados ficam salvos, e uma nova execução continua de onde parou.")
        print("Seguindo com POIs sintéticos (aleatórios). Eles não são gravados no cache.")
        return gerar_pois_sinteticos(imoveis)
    if cfg_f.get("pois_cache"):
        Path(cfg_f["pois_cache"]).parent.mkdir(parents=True, exist_ok=True)
        pois.to_csv(cfg_f["pois_cache"], index=False)
    return pois


def resumo_pois(pois):
    return pois["categoria"].value_counts().rename("POIs").to_frame()
