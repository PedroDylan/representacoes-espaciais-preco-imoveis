"""Salvamento da execução e geração das saídas (seções 8.7 e 8.9)."""

import json
import subprocess
import time
from pathlib import Path

import h3
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .analises import _md, resumir
from .estatistica import METRICAS, metricas
from . import executor


def versao_do_codigo():
    # Hash do commit do código que gera a execução e se a árvore tinha mudanças sem commit; {} fora de um repositório git.
    raiz = Path(__file__).resolve().parent.parent
    def git(*a):
        r = subprocess.run(["git", "-C", str(raiz), *a], capture_output=True, text=True, timeout=20)
        if r.returncode:
            raise RuntimeError(r.stderr.strip())
        return r.stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "arvore_limpa": git("status", "--porcelain", "--untracked-files=no") == ""}
    except Exception:
        return {}


def config_json(cfg, extra_protocolo=None):
    # Conteúdo do config.json: configuração, versões das bibliotecas, protocolo e versão do código.
    versoes = {"numpy": np.__version__, "pandas": pd.__version__, "h3": h3.__version__,
               "lightgbm": lgb.__version__, "xgboost": xgb.__version__}
    protocolo = {"referencia_do_pareamento": "menor MAPE de validacao", "correcao_multiplas_comparacoes": "Holm",
                 "moran_permutacoes": 499, "metricas": METRICAS, **(extra_protocolo or {})}
    return {"config": cfg, "versoes": versoes, "protocolo": protocolo, "codigo": versao_do_codigo()}


def salvar_execucao(res, previsoes, cfg):
    import sys
    pasta = Path(cfg["pasta_saida"]) / time.strftime("%Y%m%d_%H%M%S")
    pasta.mkdir(parents=True, exist_ok=True)
    res.to_csv(pasta / "resultados.csv", index=False)
    longo = pd.concat([s.rename("pred").to_frame().assign(divisao=k[0], repeticao=k[1], representacao=k[2], modelo=k[3])
                       for k, s in previsoes.items()])
    longo = longo.rename_axis("idx").reset_index()
    if executor.PREVISOES_DUAN:                              # sensibilidade: previsão com o fator de Duan
        duan = pd.concat([s.rename("pred_duan").to_frame().assign(divisao=k[0], repeticao=k[1], representacao=k[2], modelo=k[3])
                          for k, s in executor.PREVISOES_DUAN.items()]).rename_axis("idx").reset_index()
        longo = longo.merge(duan, on=["idx", "divisao", "repeticao", "representacao", "modelo"], how="left")
    longo.to_csv(pasta / "previsoes_teste.csv", index=False)
    (pasta / "config.json").write_text(json.dumps(config_json(cfg), indent=2, default=str))
    if "google.colab" in sys.modules and not str(pasta.resolve()).startswith("/content/drive"):
        print("Atenção: esta pasta fica no disco local do Colab e será apagada quando a sessão terminar. "
              "Use empacotar_resultados(pasta) para baixar um .zip ou aponte pasta_saida para o Google Drive.")
    return pasta


def empacotar_resultados(pasta):
    # Compacta a pasta da execução em .zip e, no Colab, inicia o download.
    import shutil
    arquivo = shutil.make_archive(str(pasta), "zip", str(pasta))
    try:
        from google.colab import files
        files.download(arquivo)
    except ImportError:
        pass
    return arquivo


# 8.9 Consistência e geração das saídas
def testar_consistencia(resultados, previsoes, df, cfg, tol=1e-9):
    chave = ["divisao", "repeticao", "representacao", "modelo"]
    assert not resultados.duplicated(chave).any(), "execuções duplicadas em resultados"
    for k, s in previsoes.items():
        assert not s.index.duplicated().any(), f"índices duplicados em {k}"
        lin = resultados[(resultados[chave] == pd.Series(dict(zip(chave, k)))).all(axis=1)]
        assert len(lin) == 1, f"{k}: {len(lin)} linhas em resultados"
        m = metricas(df.loc[s.index, cfg["col_alvo"]].to_numpy(), s.to_numpy())
        assert abs(m["MAPE"] - lin["teste_MAPE"].iloc[0]) <= tol and abs(m["VIES"] - lin["teste_VIES"].iloc[0]) <= tol, f"{k}: métricas não batem"
    dt = df[cfg["col_data"]]
    for div in {k[0] for k in previsoes if k[0].startswith("temporal_movel")}:
        ant = None
        for rep in sorted({k[1] for k in previsoes if k[0] == div}):
            idx = next(s.index for k, s in previsoes.items() if k[0] == div and k[1] == rep)
            if ant is not None:
                assert dt[idx].max() <= dt[ant].min(), f"{div}: janelas fora de ordem na repetição {rep}"
            ant = idx
    return True


def gerar_saidas(resultados, previsoes, df, cfg, log_qualidade=None, comp=None, calib=None, moran_v=None,
                 caminho_v4="resultados_v4/resultados.csv"):
    pasta = Path(cfg["pasta_saidas"]); pasta.mkdir(parents=True, exist_ok=True); Path("docs").mkdir(exist_ok=True)
    testar_consistencia(resultados, previsoes, df, cfg)
    tab_iv, media, dp = resumir(resultados)
    (pasta / "tabela_IV_resultados.md").write_text("# Tabela IV (média ± dp das repetições, teste)\n\n" + _md(tab_iv.reset_index(), index=False) + "\n")
    if log_qualidade is not None:
        (pasta / "tabela_I_funil.md").write_text("# Tabela I: funil de qualidade (global)\n\n" + _md(log_qualidade, index=False) +
            "\n\n## Corte de quantis do alvo, por divisão e repetição (só treino)\n\n" +
            _md(resultados.groupby(["divisao", "repeticao"])[["n_treino", "n_val", "n_teste", "q_lo", "q_hi", "q_removidos_treino",
                                                                 "descartados_buffer", "descartados_coord"]].first().reset_index(), index=False) + "\n")
    if comp is not None and len(comp):
        (pasta / "tabela_V_comparacoes.md").write_text("# Tabela V: comparações com a referência (validação)\n\n" + _md(comp, index=False) + "\n")
    if calib:
        txt = "# Tabelas VI-VII: calibração, viés e IAAO (referência de cada divisão)\n"
        for d, c in calib.items():
            txt += f"\n## {d} | {c['ref']}\n\n### por quintil do valor previsto\n\n{_md(c['quintis_previstos'], index=False)}\n\n" \
                   f"### por quintil do valor real\n\n{_md(c['quintis_reais'], index=False)}\n\n" \
                   f"inclinação de y ~ y_hat: {c['inclinacao']:.4f}\n\nIAAO: " + ", ".join(f"{k}={v:.4f}" for k, v in c["iaao"].items()) + \
                   f"\n\nQ1 do valor real: {c['q1']}\n"
        (pasta / "tabelas_VI_VII_calibracao.md").write_text(txt)
    if moran_v is not None and len(moran_v):
        (pasta / "moran.md").write_text("# Moran (erro médio por grupo_coord)\n\n" + _md(moran_v, index=False) + "\n")
    # v4 x nova
    dif = None
    if Path(caminho_v4).exists():
        v4 = pd.read_csv(caminho_v4).groupby(["divisao", "representacao", "modelo"])["teste_MAPE"].mean().rename("MAPE_v4")
        nv = resultados.groupby(["divisao", "representacao", "modelo"])["teste_MAPE"].mean().rename("MAPE_nova")
        dif = pd.concat([v4, nv], axis=1).dropna().assign(diferenca_pp=lambda t: t["MAPE_nova"] - t["MAPE_v4"]).round(3).reset_index()
        (pasta / "tabela_v4_vs_nova.md").write_text("# MAPE de teste médio: v4 x nova (mesmas divisões nominais; as divisões mudaram)\n\n" + _md(dif, index=False) + "\n")
    # números citados no texto, com a origem
    chave = ["divisao", "representacao", "modelo"]
    val, teste = resultados.groupby(chave)["val_MAPE"].mean(), resultados.groupby(chave)["teste_MAPE"].mean()
    linhas = ["# Números do texto (todos lidos de resultados.csv desta execução)\n"]
    for d in cfg["divisoes"]:
        if d not in val.index.get_level_values(0): continue
        ref = val.xs(d, level="divisao").idxmin(); melhor = teste.xs(d, level="divisao").idxmin()
        linhas.append(f"- {d}: referência pela validação = {ref[0]} + {ref[1]} (MAPE val {val[(d, *ref)]:.2f}; MAPE teste {teste[(d, *ref)]:.2f}); "
                      f"menor MAPE de teste = {melhor[0]} + {melhor[1]} ({teste[(d, *melhor)]:.2f})  [origem: resultados.csv, groupby divisao/representacao/modelo]")
        r = resultados[resultados["divisao"] == d]
        linhas.append(f"  tamanhos médios: treino {r['n_treino'].mean():.0f}, val {r['n_val'].mean():.0f}, teste {r['n_teste'].mean():.0f}  [origem: colunas n_* de resultados.csv]")
    (pasta / "numeros_do_texto.md").write_text("\n".join(linhas) + "\n")
    # diferenças v4 x nova (sem interpretação)
    if dif is not None:
        melhores = dif.sort_values("diferenca_pp").iloc[[0, -1]]
        (Path("docs") / "diferencas_v4_nova.md").write_text(
            "# Diferenças v4 x nova (geradas automaticamente, sem interpretação)\n\n"
            f"Combinações comparáveis: {len(dif)}. Diferença média de MAPE (nova - v4): {dif['diferenca_pp'].mean():.3f} pp.\n\n"
            "Maior queda e maior alta:\n\n" + _md(melhores, index=False) +
            "\n\nSe a conclusão principal do artigo mudar, o texto precisa ser revisado.\n")
    return pasta
