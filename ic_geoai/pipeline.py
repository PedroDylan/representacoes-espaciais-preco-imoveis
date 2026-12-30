"""Fluxo completo do notebook, na mesma ordem das células, dividido em etapas."""

import json
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .ambiente import display, instalar_dependencias_grafos
from .analises import (
    _md, auditoria_efeito, comparar_pares, erro_por_segmento, exp_blocos_codificacao, grafico_mape, mapa_erro_h3,
    memo_disco, moran_residuos, resumir, verificar_pareamento, verificar_sanidade,
)
from .complementares import (
    _salvar_md, _tentar, decomposicao_variacao, defasagem_datas, delta_por_janela, descricao_tipo,
    erro_por_observaveis, exp_alvo_deflacionado, exp_fallback_te, exp_sensibilidade_corte, exp_tipo_atributo,
    ganho_da_localizacao, mape_na_faixa, sensibilidade_margem, tabela_janelas,
)
from .config import CONFIG, FASES, PERFIS, preparar_pastas
from .confirmatoria import escrever_confirmatoria
from .dados import (
    FORTALEZA, adicionar_grupos, baixar_pois_osm, bbox_dos_imoveis, carregar_fortaleza, carregar_melbourne,
    configurar_fortaleza, gerar_cidade_sintetica, obter_pois, preparar_df, resumo_pois,
)
from .divisoes import DIVISAO_PRONTA, dividir
from .estatistica import (
    calibracao_decis, comparar_pares_v5, iaao, moran_variantes, quintis_previstos, tabela_q1,
)
from .executor import corrigir_checkpoint_pois, executar_experimento, montar_combinacoes, retomar_execucao
from .grafos import carregar_referencias_grafos, carregar_resultados_grafos, executar_grafos
from .modelos import MODELOS, registrar_modelos
from .representacoes import montar_representacoes
from .saidas import config_json, gerar_saidas, salvar_execucao
from .testes import testes_grafos, testes_itens_2_9, testes_v5


def etapa_preparar(sobrescritas=None):
    """Pastas, perfil, dados, representações e combinações a executar."""
    CONFIG.update(sobrescritas or {})
    preparar_pastas(CONFIG)
    configurar_fortaleza()
    log_qualidade = None

    cidade = CONFIG["cidade"]
    CONFIG.update(PERFIS[cidade])
    CONFIG.update(FASES.get(CONFIG.get("fase"), {}))   # fase confirmatória: janelas, sementes e inferência do PROTOCOLO.md
    if CONFIG["modo"] == "fumaca":                   # teste rápido de todo o fluxo: 5.000 linhas, 1 repetição, 1 modelo
        CONFIG.update(amostra=5000, n_repeticoes=1, n_iter_busca=3, n_boot=200, grafos_repeticoes=[0],
                      grafos_repeticoes_por_divisao={"blocos_h3": [0]})
        MODELOS_ATIVOS = ["Ridge"]
    else:
        MODELOS_ATIVOS = ["Ridge", "RandomForest", "LightGBM", "XGBoost"]

    if cidade == "demo":
        imoveis, pois = gerar_cidade_sintetica()
    elif cidade == "melbourne":
        imoveis = carregar_melbourne()
        pois = baixar_pois_osm(bbox_dos_imoveis(imoveis), n_blocos=3, pasta_blocos="pois_melbourne_blocos")
    elif cidade == "fortaleza":
        imoveis, log_qualidade, CONFIG["cols_atributos"] = carregar_fortaleza(FORTALEZA)
        display(log_qualidade)
    else:
        raise ValueError(f"cidade desconhecida: {cidade}")

    imoveis = preparar_df(imoveis)
    if CONFIG.get("grupo_coord"):
        imoveis = adicionar_grupos(imoveis, 0)

    # POIs: download em blocos, com cache e retomada. Se o OSM falhar (ex.: 502 Gateway Timeout) e o fallback estiver
    # ligado em FORTALEZA["pois_fallback_sintetico"], o fluxo continua com POIs sintéticos, marcados abaixo.
    CONFIG["pois_sinteticos"] = False
    if cidade == "fortaleza":
        pois = obter_pois(imoveis, FORTALEZA)
        CONFIG["pois_sinteticos"] = bool(pois.attrs.get("sintetico", False))

    if CONFIG.get("amostra"):
        imoveis = (imoveis.sample(n=min(CONFIG["amostra"], len(imoveis)), random_state=CONFIG["seed"])
                          .sort_values(CONFIG["col_data"]).reset_index(drop=True))

    print(f"cidade={cidade} | {len(imoveis)} imóveis | {len(pois)} POIs | {len(CONFIG['cols_atributos'])} atributos")
    print("POIs por categoria:", resumo_pois(pois)["POIs"].to_dict())
    if cidade == "fortaleza":
        print("alvo (R$/m² ou valor), quantis:", imoveis["preco"].quantile([.01, .25, .5, .75, .99]).round(0).to_dict())
    if CONFIG["pois_sinteticos"]:
        print("\n" + "!" * 78)
        print("Atenção: os POIs desta execução são sintéticos (aleatórios). Os resultados da R1 não têm valor científico.")
        print("!" * 78)

    display(imoveis.head())

    registrar_modelos(CONFIG)

    for tipo in CONFIG["divisoes"]:
        s = dividir(imoveis, tipo, CONFIG, CONFIG["seed"])
        print(tipo, s.value_counts(normalize=True).sort_index().round(3).to_dict())

    REPRESENTACOES = montar_representacoes(CONFIG, pois)

    COMBINACOES_TABULARES = montar_combinacoes(CONFIG, MODELOS_ATIVOS)
    print(f"{len(COMBINACOES_TABULARES)} combinações (representação, modelo) por divisão e repetição")

    return SimpleNamespace(imoveis=imoveis, pois=pois, log_qualidade=log_qualidade, MODELOS_ATIVOS=MODELOS_ATIVOS,
                           REPRESENTACOES=REPRESENTACOES, COMBINACOES_TABULARES=COMBINACOES_TABULARES)


def etapa_tabulares(estado):
    """Seção 8: execução das combinações tabulares."""
    imoveis, REPRESENTACOES, COMBINACOES_TABULARES = estado.imoveis, estado.REPRESENTACOES, estado.COMBINACOES_TABULARES
    corrigir_checkpoint_pois()

    if CONFIG.get("checkpoint") and CONFIG.get("modo") != "fumaca":
        retomar_execucao(CONFIG, imoveis)

    t0 = time.time()
    resultados, previsoes = executar_experimento(imoveis, CONFIG, REPRESENTACOES, MODELOS, COMBINACOES_TABULARES)
    print(f"\ntempo total: {time.time() - t0:.0f} s | {len(resultados)} execuções registradas")
    estado.resultados = resultados
    estado.previsoes = previsoes


def etapa_analises(estado):
    """Seções 8.1 a 8.8: verificações, comparações e diagnósticos."""
    imoveis, pois, resultados, previsoes, REPRESENTACOES = estado.imoveis, estado.pois, estado.resultados, estado.previsoes, estado.REPRESENTACOES
    verificar_sanidade(imoveis, pois, CONFIG)

    testes_v5()

    tabela, media, dp = resumir(resultados)

    display(tabela)

    grafico_mape(media, dp)

    verificar_pareamento(CONFIG)

    comparacao = comparar_pares(previsoes, imoveis, CONFIG, resultados) if CONFIG["bootstrap"] != "cluster" else pd.DataFrame(columns=["divisao"])
    for d, g in comparacao.groupby("divisao"):
        print(f"\n=== {d} | referência (menor MAPE de validação): {g['referencia'].iloc[0]} ===")
        display(g.sort_values("dif_MAPE_pp").head(8).drop(columns=["divisao", "referencia"]))

    # 8.3b Comparação com bootstrap por cluster, delta agregado e equivalência
    if CONFIG["bootstrap"] == "cluster":
        comp = memo_disco("comp_v6", lambda: comparar_pares_v5(previsoes, imoveis, CONFIG, resultados), previsoes, imoveis, CONFIG)
        display(comp)
    else:
        comp = comparar_pares(previsoes, imoveis, CONFIG, resultados)

    for d in CONFIG["divisoes"]:
        print(f"\n=== {d} ===")
        display(moran_residuos(previsoes, imoveis, CONFIG, d))

    # 8.4b Moran com k = 4, 8, 16 e pesos por inverso da distância, sobre o erro médio por grupo_coord
    MORAN_V = pd.DataFrame()
    if CONFIG["moran_variantes"]:
        MORAN_V = memo_disco("moran_v", lambda: pd.concat([moran_variantes(previsoes, imoveis, CONFIG, d) for d in CONFIG["divisoes"]], ignore_index=True), previsoes, imoveis, CONFIG)
        display(MORAN_V.groupby(["divisao", "variante"])["I_medio"].describe()[["count", "mean", "min", "max"]])

    val_medio = resultados.groupby(["divisao", "representacao", "modelo"])["val_MAPE"].mean()
    for d in CONFIG["divisoes"]:
        rep_nome, mod = val_medio.xs(d, level="divisao").idxmin()
        geral = resultados[(resultados.divisao == d) & (resultados.representacao == rep_nome) & (resultados.modelo == mod)]
        print(f"\n=== {d} | {rep_nome} · {mod} | viés geral no teste: {geral['teste_VIES'].mean():+.2f}% | MAPE: {geral['teste_MAPE'].mean():.2f}% ===")
        for por, titulo in (("preco", "por faixa de preço real (R$/m² ou valor)"), ("dist_centro", "por faixa de distância ao centro (km)")):
            print(f"-- {titulo}")
            display(erro_por_segmento(previsoes, imoveis, CONFIG, d, rep_nome, mod, por=por))

    # 8.5b Calibração por quintil previsto, inclinação e IAAO
    CALIB = {}
    if CONFIG["calibracao_iaao"]:
        chave = ["divisao", "representacao", "modelo"]
        val = resultados.groupby(chave)["val_MAPE"].mean()
        for divisao in CONFIG["divisoes"]:
            if divisao not in val.index.get_level_values(0):
                continue
            ref = val.xs(divisao, level="divisao").idxmin()
            ps = [previsoes[k] for k in previsoes if k[0] == divisao and k[2:] == ref]
            pred = pd.concat(ps); y = imoveis.loc[pred.index, CONFIG["col_alvo"]]
            tab_prev = quintis_previstos(y, pred, "previsto"); tab_real = quintis_previstos(y, pred, "real")
            dec, incl = calibracao_decis(y, pred)
            CALIB[divisao] = {"ref": ref, "quintis_previstos": tab_prev, "quintis_reais": tab_real, "decis": dec,
                              "inclinacao": incl, "iaao": iaao(y, pred), "q1": tabela_q1(imoveis, y, pred, CONFIG)}
            print(f"\n=== {divisao} | referência (validação): {ref} ===")
            print("por quintil do valor previsto"); display(tab_prev)
            print("por quintil do valor real"); display(tab_real)
            print(f"inclinação de y ~ y_hat: {incl:.3f} | IAAO: " + ", ".join(f"{k}={v:.3f}" for k, v in CALIB[divisao]["iaao"].items()))
            print("Q1 do valor real:", CALIB[divisao]["q1"])


    d0 = CONFIG["divisoes"][0]                       # primeira divisão configurada
    melhor = resultados.groupby(["divisao", "representacao", "modelo"])["val_MAPE"].mean().xs(d0, level="divisao").idxmin()   # melhor par pela validação
    mapa_erro_h3(previsoes, imoveis, CONFIG, (d0, 0, *melhor))

    if CONFIG["auditoria_hrn"]:
        display(auditoria_efeito(imoveis, CONFIG))

    if CONFIG["diag_codificacao"]:
        _ = exp_blocos_codificacao(imoveis, CONFIG, REPRESENTACOES, MODELOS)
        print(open(Path(CONFIG["pasta_saidas"]) / "diag_codificacao.md").read())
    estado.tabela = tabela
    estado.media = media
    estado.dp = dp
    estado.comp = comp
    estado.comparacao = comparacao
    estado.MORAN_V = MORAN_V
    estado.CALIB = CALIB


def etapa_complementares(estado):
    """Seção 8.10."""
    imoveis, resultados, previsoes, comp, REPRESENTACOES = estado.imoveis, estado.resultados, estado.previsoes, estado.comp, estado.REPRESENTACOES
    testes_itens_2_9()

    # 8.10 Execução das análises complementares
    COMPL = {}
    if CONFIG.get("analises_complementares"):
        print("=== 8.10: reanálise das previsões salvas ===")
        COMPL["janelas"] = _tentar("janelas", tabela_janelas, imoveis, CONFIG, resultados)
        if COMPL["janelas"] is not None and len(COMPL["janelas"]):
            display(COMPL["janelas"])
        COMPL["defasagem"] = _tentar("defasagem", defasagem_datas, imoveis, CONFIG)
        if COMPL["defasagem"]:
            for k, v in COMPL["defasagem"].items():
                print(f"-- defasagem: {k}"); display(v)
        COMPL["faixa"] = _tentar("faixa de quantis", mape_na_faixa, previsoes, imoveis, CONFIG, resultados)
        if COMPL["faixa"] is not None:
            display(COMPL["faixa"].groupby("divisao")[["MAPE_todo", "MAPE_na_faixa", "pct_teste_fora"]].mean().round(2))
        gl = _tentar("ganho da localização", lambda: memo_disco("ganho_loc_v1", lambda: ganho_da_localizacao(previsoes, imoveis, CONFIG, resultados), previsoes, imoveis, CONFIG))
        if gl is not None:
            COMPL["ganho_loc"], COMPL["ganho_decomp"] = gl
            print("-- ganho da localização: quanto do ganho vem só de ter coordenadas"); display(COMPL["ganho_decomp"])
        COMPL["delta_janela"] = _tentar("delta por janela", delta_por_janela, previsoes, imoveis, CONFIG, resultados)
        if COMPL["delta_janela"] is not None and len(COMPL["delta_janela"]):
            for d_, g_ in COMPL["delta_janela"].groupby("divisao"):
                print(f"-- {d_}: diferença pareada por janela (pp de MAPE; positivo = referência erra menos)"); display(g_.sort_values("media_pp").head(8).drop(columns="divisao"))
        COMPL["margem"] = _tentar("margem", sensibilidade_margem, comp if isinstance(comp, pd.DataFrame) else None, CONFIG["margens_equiv_pp"])
        if COMPL["margem"] is not None:
            print("-- sensibilidade da margem de equivalência (a margem deve ser definida a priori e justificada)"); display(COMPL["margem"])
        COMPL["decomp_var"] = _tentar("decomposição", decomposicao_variacao, resultados)
        if COMPL["decomp_var"] is not None and len(COMPL["decomp_var"]):
            print("-- decomposição da variação do MAPE de teste (efeito da janela removido)"); display(COMPL["decomp_var"])
        COMPL["tipo"] = _tentar("descrição do tipo", descricao_tipo, imoveis, CONFIG)
        if COMPL["tipo"] is not None:
            print("-- tipo do imóvel"); display(COMPL["tipo"])
        COMPL["segmentos"] = {}
        for d_ in CONFIG["divisoes"]:
            if d_ not in resultados["divisao"].values:
                continue
            ref_ = resultados[resultados.divisao == d_].groupby(["representacao", "modelo"])["val_MAPE"].mean().idxmin()
            COMPL["segmentos"][d_] = _tentar(f"segmentos {d_}", erro_por_observaveis, previsoes, imoveis, CONFIG, d_, *ref_)
        blocos = []
        for d_, seg in COMPL["segmentos"].items():
            for nome_, t_ in (seg or {}).items():
                blocos.append((f"{d_} | {nome_}", t_))
        if blocos:
            _salvar_md("erro_por_segmentos.md", "Erro por segmentos observáveis (referência de cada divisão, escolhida pela validação)", blocos)
            d0_ = next(iter(COMPL["segmentos"]))
            for nome_, t_ in (COMPL["segmentos"][d0_] or {}).items():
                print(f"-- {d0_} | {nome_}"); display(t_)
        _salvar_md("janelas_e_defasagem.md", "Janelas temporais, tamanhos e defasagem de datas", [
            ("janelas (taxas 70/10/20: a janela de teste tem metade da fração de teste)", COMPL["janelas"] if COMPL["janelas"] is not None else "indisponível"),
            *[(f"defasagem: {k}", v) for k, v in (COMPL["defasagem"] or {}).items()]])
        _salvar_md("ganho_da_localizacao.md", "Ganho da localização sobre a base sem localização (R_nenhuma)", [
            ("decomposição do ganho", COMPL.get("ganho_decomp", "indisponível")), ("comparações pareadas (bootstrap por cluster, Holm)", COMPL.get("ganho_loc", "indisponível"))])
        _salvar_md("estatistica_complementar.md", "Diferenças por janela, margem de equivalência e decomposição da variação", [
            ("diferença pareada por janela (referência x demais)", COMPL["delta_janela"] if COMPL["delta_janela"] is not None else "indisponível"),
            ("sensibilidade da margem de equivalência", COMPL["margem"] if COMPL["margem"] is not None else "indisponível"),
            ("decomposição da variação (modelo, representação, interação)", COMPL["decomp_var"] if COMPL["decomp_var"] is not None else "indisponível"),
            ("MAPE no teste inteiro e na faixa de quantis do treino", COMPL["faixa"] if COMPL["faixa"] is not None else "indisponível")])
        print("saídas em", CONFIG["pasta_saidas"])
    else:
        print("analises_complementares = False: nada a fazer (ligue em CFG para rodar a Seção 8.10).")

    if CONFIG.get("sens_reexecutar"):
        print("\n=== 8.10: sensibilidades que retreinam (árvores, poucas repetições) ===")
        SENS = {}
        SENS["corte"] = _tentar("corte do alvo", exp_sensibilidade_corte, imoveis, CONFIG, REPRESENTACOES, MODELOS)
        SENS["deflacao"] = _tentar("alvo deflacionado", exp_alvo_deflacionado, imoveis, CONFIG, REPRESENTACOES, MODELOS)
        SENS["tipo_attr"] = _tentar("tipo como atributo", exp_tipo_atributo, imoveis, CONFIG, REPRESENTACOES, MODELOS)
        SENS["fallback"] = _tentar("fallback da codificação", exp_fallback_te, imoveis, CONFIG, REPRESENTACOES, MODELOS)
        blocos = []
        if SENS["corte"] is not None:
            blocos.append(("Item 2: corte do alvo (A = protocolo; B = v4, corte antes da divisão; D = sem corte)", SENS["corte"])); display(SENS["corte"])
        if SENS["deflacao"] is not None:
            blocos.append(("Item 8: alvo deflacionado, métricas na escala nominal", SENS["deflacao"])); display(SENS["deflacao"])
        if SENS["tipo_attr"] is not None:
            blocos += [("Item 9: tipo do imóvel como atributo (geral)", SENS["tipo_attr"][0]), ("Item 9: erro por tipo", SENS["tipo_attr"][1])]; display(SENS["tipo_attr"][0])
        if SENS["fallback"] is not None:
            blocos.append(("Item 4: fallback da codificação com preço (blocos H3)", SENS["fallback"])); display(SENS["fallback"])
        if blocos:
            _salvar_md("sensibilidades_reexecutadas.md", "Sensibilidades que retreinam (modelos de árvore, poucas repetições)", blocos)
    else:
        print("sens_reexecutar = False: sensibilidades que retreinam não rodaram (ligue em CFG para rodar).")
    estado.COMPL = COMPL


def etapa_salvar(estado):
    """Seções 8.7 e 8.9: salva a execução e gera as saídas."""
    imoveis, resultados, previsoes, comp, CALIB, MORAN_V, log_qualidade = estado.imoveis, estado.resultados, estado.previsoes, estado.comp, estado.CALIB, estado.MORAN_V, estado.log_qualidade
    pasta = salvar_execucao(resultados, previsoes, CONFIG)
    print("salvo em", pasta)

    # executa apenas se houver resultados desta sessão

    gerar_saidas(resultados, previsoes, imoveis, CONFIG, log_qualidade if CONFIG["cidade"] == "fortaleza" else None,
                 comp, CALIB, MORAN_V)
    print("saídas em", CONFIG["pasta_saidas"], "e docs/diferencas_v4_nova.md")
    estado.pasta = pasta


def etapa_grafos(estado):
    """Seção 9: grafos e GNNs."""
    imoveis, REPRESENTACOES = estado.imoveis, estado.REPRESENTACOES
    if CONFIG.get("rodar_grafos"):
        instalar_dependencias_grafos()
    DIVISAO_PRONTA.clear()

    if CONFIG.get("rodar_grafos"):
        testes_grafos()
    else:
        print("testes_grafos pulado (CFG.rodar_grafos = False).")

    RESULTADOS_GRAFOS = executar_grafos(imoveis, CONFIG, REPRESENTACOES, MODELOS)
    TAB_GRAFOS = carregar_resultados_grafos(CONFIG)
    if len(TAB_GRAFOS):
        print("\nGNNs concluídas (média entre repetições, MAPE de teste):")
        display(TAB_GRAFOS.groupby(["divisao", "representacao"])["teste_MAPE"].agg(["mean", "std", "count"]).round(2))
    else:
        print("Nenhum resultado de GNN no cache ainda.")
    REF_GRAFOS, CMP_GRAFOS, ARESTAS_GRAFOS = carregar_referencias_grafos(CONFIG)
    cluster = (f"células H3 de resolução {CONFIG.get('bootstrap_h3_res', 8)}" if CONFIG.get("bootstrap_cluster") == "h3"
               else "coordenada (grupo_coord)")
    sementes = (f" Cada GNN foi treinada com {CONFIG['grafos_sementes']} sementes (mesmos hiperparâmetros); o APE de cada imóvel é a média das sementes."
                if CONFIG.get("grafos_sementes", 1) > 1 else "")
    if len(CMP_GRAFOS):
        print("\nGNN x referência tabular, mesma subamostra e partição (delta = MAPE da GNN - MAPE do LightGBM, em pp):")
        display(CMP_GRAFOS)
        resumo = (CMP_GRAFOS.groupby(["grafo", "referencia"])["delta_MAPE_pp(GNN - tabular)"]
                  .agg(delta_medio_pp="mean", dp="std", n_repeticoes="count").round(3).reset_index())
        (Path(CONFIG["pasta_saidas"]) / "grafos_vs_tabular.md").write_text(
            "# GNN x referência tabular (mesma subamostra e mesma partição)\n\n"
            "delta = MAPE de teste da GNN - MAPE de teste do LightGBM, em pontos percentuais; positivo = a GNN erra mais. "
            "O IC 95% vem de bootstrap por clusters de " + cluster + " sobre as linhas de teste da subamostra." + sementes + "\n\n"
            + _md(CMP_GRAFOS, index=False) + "\n\n## Média entre repetições\n\n" + _md(resumo, index=False) + "\n", encoding="utf-8")
    else:
        print("Sem comparação GNN x tabular no cache ainda.")
    if len(ARESTAS_GRAFOS):
        print("\nEfeito das arestas (mesma subamostra, partição e variáveis; delta = MAPE com arestas - MAPE sem arestas, em pp):")
        display(ARESTAS_GRAFOS)
        resumo_a = (ARESTAS_GRAFOS.groupby("variante")["delta_MAPE_pp(com arestas - sem arestas)"]
                    .agg(delta_medio_pp="mean", dp="std", n_repeticoes="count").round(3).reset_index())
        (Path(CONFIG["pasta_saidas"]) / "grafos_efeito_das_arestas.md").write_text(
            "# Efeito das arestas nas GNNs homogêneas\n\n"
            "Cada linha compara a GNN com o grafo de vizinhança e a mesma rede sem nenhuma aresta (mesmas variáveis, mesma partição, mesma subamostra). "
            "delta = MAPE com arestas - MAPE sem arestas, em pontos percentuais; positivo = o grafo piora, negativo = o grafo ajuda. "
            "O IC 95% vem de bootstrap por clusters de " + cluster + "." + sementes + "\n\n"
            + _md(ARESTAS_GRAFOS, index=False) + "\n\n## Média entre repetições\n\n" + _md(resumo_a, index=False) + "\n", encoding="utf-8")
    estado.RESULTADOS_GRAFOS = RESULTADOS_GRAFOS
    estado.TAB_GRAFOS = TAB_GRAFOS
    estado.REF_GRAFOS = REF_GRAFOS
    estado.CMP_GRAFOS = CMP_GRAFOS
    estado.ARESTAS_GRAFOS = ARESTAS_GRAFOS


def etapa_entrega(estado):
    """Junta os arquivos da execução em um .zip."""
    TAB_GRAFOS = estado.TAB_GRAFOS

    pasta_exec = sorted([p for p in Path(CONFIG["pasta_saida"]).iterdir() if p.is_dir() and p.name[:8].isdigit()])[-1]
    destino = Path(CONFIG["pasta_saida"]) / "entrega.zip"
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for nome in ("config.json", "resultados.csv"):
            z.write(pasta_exec / nome, f"{pasta_exec.name}/{nome}")
        for f in sorted(Path(CONFIG["pasta_saidas"]).glob("*.md")):
            z.write(f, f"saidas/{f.name}")
        pg = Path(CONFIG.get("pasta_grafos", "grafos_cache")) / "resultados_grafos"
        for f in sorted(pg.glob("*.pkl")) if pg.exists() else []:
            z.write(f, f"resultados_grafos/{f.name}")
        if not TAB_GRAFOS.empty:
            z.writestr("resultados_grafos.csv", TAB_GRAFOS.to_csv(index=False))
        for nome, tab in (("referencia_tabular_mesma_amostra.csv", getattr(estado, "REF_GRAFOS", pd.DataFrame())),
                          ("grafos_vs_tabular.csv", getattr(estado, "CMP_GRAFOS", pd.DataFrame())),
                          ("grafos_efeito_das_arestas.csv", getattr(estado, "ARESTAS_GRAFOS", pd.DataFrame()))):
            if not tab.empty:
                z.writestr(nome, tab.to_csv(index=False))
        if (pasta_exec / "previsoes_teste.csv").exists():
            z.write(pasta_exec / "previsoes_teste.csv", f"{pasta_exec.name}/previsoes_teste.csv")
        marca = Path(CONFIG["pasta_saida"]) / "pois_origem.txt"
        if marca.exists():
            z.write(marca, "pois_origem.txt")
    print("POIs sintéticos nesta sessão:", CONFIG.get("pois_sinteticos"))
    print("Pasta da execução:", pasta_exec)
    print("Arquivo gerado:", destino.resolve(), f"({destino.stat().st_size/1e6:.1f} MB)")


def etapa_confirmatoria(estado):
    """Hipóteses H1 a H3 do PROTOCOLO.md, a partir das previsões por execução que as GNNs já gravaram."""
    por_ex, resumo = escrever_confirmatoria(CONFIG)
    if len(resumo):
        print(f"\nH1 a H3, métrica primária {CONFIG.get('metrica_primaria')} (delta em pp; positivo = o primeiro modelo erra mais):")
        display(resumo[["metrica", "hipotese", "divisao", "n_execucoes", "delta_medio_pp", "dp_entre_execucoes_pp", "ic95_bootstrap",
                        "p_bootstrap", "p_holm", "decisao"]].round(4))
    estado.CONFIRMATORIA_POR_EXECUCAO, estado.CONFIRMATORIA = por_ex, resumo


def etapa_entrega_confirmatoria(estado):
    """Junta o que a fase confirmatória gerou em um .zip, sem tocar na entrega da fase exploratória."""
    destino = Path(CONFIG["pasta_saida"]) / "entrega_confirmatoria.zip"
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("config.json", json.dumps(config_json(CONFIG, {"fase": "confirmatorio"}), indent=2, default=str))
        for f in sorted(Path(CONFIG["pasta_saidas"]).glob("*")):
            if f.suffix in (".md", ".csv"):
                z.write(f, f"saidas/{f.name}")
        pg = Path(CONFIG.get("pasta_grafos", "grafos_cache"))
        for sub in ("resultados_grafos", "previsoes_execucao", "referencia_tabular"):
            for f in sorted((pg / sub).glob("*.pkl")) if (pg / sub).exists() else []:
                z.write(f, f"{sub}/{f.name}")
        for nome, tab in (("resultados_grafos.csv", getattr(estado, "TAB_GRAFOS", pd.DataFrame())),
                          ("referencia_tabular_mesma_amostra.csv", getattr(estado, "REF_GRAFOS", pd.DataFrame())),
                          ("grafos_vs_tabular.csv", getattr(estado, "CMP_GRAFOS", pd.DataFrame())),
                          ("grafos_efeito_das_arestas.csv", getattr(estado, "ARESTAS_GRAFOS", pd.DataFrame()))):
            if not tab.empty:
                z.writestr(nome, tab.to_csv(index=False))
    print("Arquivo gerado:", destino.resolve(), f"({destino.stat().st_size/1e6:.1f} MB)")


def executar_confirmatorio(sobrescritas=None):
    """Fase confirmatória: só as GNNs e a referência tabular na mesma subamostra, com as janelas e as sementes do protocolo."""
    estado = etapa_preparar({**(sobrescritas or {}), "fase": "confirmatorio"})
    etapa_grafos(estado)
    etapa_confirmatoria(estado)
    etapa_entrega_confirmatoria(estado)
    return estado


def executar(sobrescritas=None):
    if (sobrescritas or {}).get("fase") == "confirmatorio":
        return executar_confirmatorio(sobrescritas)
    estado = etapa_preparar(sobrescritas)
    etapa_tabulares(estado)
    etapa_analises(estado)
    etapa_complementares(estado)
    etapa_salvar(estado)
    etapa_grafos(estado)
    etapa_entrega(estado)
    return estado
