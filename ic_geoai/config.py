"""Configuração do experimento (seções 2 e 2.1 do notebook)."""

import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)


@dataclass
class Cfg:
    """Configuração do experimento. As flags novas têm como padrão o comportamento da v4."""
    cidade: str = "fortaleza"                    # "demo", "melbourne" ou "fortaleza"
    col_alvo: str = "preco"
    col_data: str = "data"
    col_unidade: str = "bairro"
    cols_atributos: list = field(default_factory=lambda: ["area_m2", "quartos"])
    divisoes: list = field(default_factory=lambda: ["temporal_movel", "blocos_h3"])
    taxas: tuple = (0.7, 0.1, 0.2)
    h3_res_blocos: int = 8
    h3_resolucoes: list = field(default_factory=lambda: [8, 9])
    n_repeticoes: int = 5
    n_iter_busca: int = 20
    seed: int = 42
    transformar_alvo: str = "log"
    n_boot: int = 2000
    amostra: int = None
    pasta_saida: str = "resultados"
    # modo de execução
    modo: str = "fumaca"                         # "fumaca" (5.000 linhas, 1 repetição, 1 modelo) ou "completo"
    checkpoint: bool = False                     # grava cada combinação concluída e retoma de onde parou
    # flags novas; o padrão reproduz o comportamento da v4
    grupo_coord: bool = False                    # coluna grupo_coord (imóveis com a mesma coordenada = 1 grupo)
    corte_quantis_apos_split: bool = False       # quantis do alvo calculados só no treino
    buffer_h3_k: int = 0                         # anel de células H3 descartado entre blocos
    te_folds: str = "aleatorio"                  # "aleatorio" (v4) ou "agrupado" (dobras respeitam o split)
    baselines: bool = False                      # kNN, spline+Ridge, R_nenhuma, mesmo orçamento de busca
    duan_smearing: bool = False
    r6_componente_conexa: bool = False
    bootstrap: str = "registro"                  # "registro" (v4) ou "cluster"
    tost: bool = False
    margem_equiv_pp: float = None                # definida a priori, nunca escolhida pelo teste
    calibracao_iaao: bool = False                # calibração por quintil previsto, COD/PRD/PRB
    moran_variantes: bool = False
    auditoria_hrn: bool = False
    alvo: str = "nominal"                        # "nominal" ou "deflacionado" (exige série em FORTALEZA["deflator_csv"])
    buffer_h3_res: int = 9                       # resolução H3 em que o buffer é medido
    r6_treino_mesmo_procedimento: bool = False   # treino da R6 usa a média de vizinhos de outros nós, como val/teste
    orcamento_igual: bool = False                # n_iter = min(n_iter_igual, tamanho da grade) para todos os modelos
    n_iter_igual: int = 12
    knn_ks: list = field(default_factory=lambda: [5, 10, 20])
    rodar_gwr_krig: bool = False                 # GWR e krigagem na tabela principal
    moran_ks: list = field(default_factory=lambda: [4, 8, 16])
    pasta_saidas: str = "saidas"
    gwr_krig_max_treino: int = 10000             # subamostra do treino para GWR e krigagem
    grafo_max_linhas: int = 5000                 # seção 9: subamostra para as GNNs (matriz de distâncias O(N²))
    te_m: float = 10.0                           # suavização do codificador (sensibilidade: 5, 10, 50)
    usar_drive: bool = True                      # no Colab, monta o Drive e grava resultados e caches lá (sobrevive à sessão)
    retomar_de: str = None                       # pasta ou .zip de uma execução anterior (checkpoint.pkl ou resultados.csv + previsoes_teste.csv)
    rodar_grafos: bool = True                    # seção 9 (GNN): exige GPU; False = só prepara as funções
    grafos_divisoes: list = field(default_factory=lambda: ["temporal_movel", "blocos_h3"])
    grafos_repeticoes: list = field(default_factory=lambda: [0, 1, 2])   # repetições (0 = a primeira janela temporal) para as quais as GNNs são treinadas
    grafos_repeticoes_por_divisao: dict = field(default_factory=lambda: {"blocos_h3": [0]})   # divisão -> repetições, quando diferem de grafos_repeticoes
    grafos_variantes: list = field(default_factory=lambda: ["homo_euclidiano", "homo_via", "homo_euclidiano_poi", "homo_via_poi",
                                                           "homo_euclidiano_sem_arestas", "homo_euclidiano_poi_sem_arestas", "hetero"])
    grafos_orcamento_min: float = None           # para com folga depois deste tempo (minutos); o que terminou fica salvo
    diag_codificacao: bool = False               # experimento diagnóstico da codificação em blocos H3 + sensibilidades
    # fase confirmatória (PROTOCOLO.md); os padrões abaixo reproduzem a execução exploratória
    fase: str = "exploratorio"                   # "exploratorio" ou "confirmatorio" (aplica FASES["confirmatorio"] e usa pastas próprias)
    janela_frac: float = None                    # largura da janela de teste da origem móvel, como fração dos dados (None = taxas[2] / 2)
    min_treino_frac: float = 0.3                 # a origem móvel para antes de deixar menos que esta fração dos dados no treino
    grafos_sementes: int = 1                     # sementes do treino final de cada GNN (a busca do Optuna roda uma vez; 3 no protocolo confirmatório)
    bootstrap_cluster: str = "coord"             # cluster do bootstrap nas comparações das GNNs: "coord" (grupo_coord) ou "h3"
    bootstrap_h3_res: int = 8                    # resolução H3 quando bootstrap_cluster = "h3"
    metrica_primaria: str = "MAPE"               # métrica das hipóteses H1 a H3 ("MdAPE" no protocolo confirmatório)
    # revisão metodológica (itens 2 a 9); o padrão não altera o protocolo
    te_fallback: str = None                      # codificação com preço: None = categoria não vista recebe a média global; "pai" = média suavizada da célula-mãe
    te_pai_res: int = None                       # resolução da célula-mãe (None = h3_res_blocos - 1)
    usar_tipo: bool = False                      # tipo do imóvel (coluna do CSV ou proxy) como atributo; muda o protocolo, por isso o padrão é False
    analises_complementares: bool = False        # Seção 8.10: reanálise das previsões salvas (sem retreinar)
    sens_reexecutar: bool = False                # Seção 8.10: sensibilidades que retreinam modelos de árvore (corte do alvo, deflação, tipo, fallback)
    sens_modelos: list = field(default_factory=lambda: ["LightGBM"])
    sens_divisoes: list = field(default_factory=lambda: ["temporal_movel", "blocos_h3"])
    sens_n_rep: int = 2
    margens_equiv_pp: list = field(default_factory=lambda: [0.1, 0.25, 0.5, 1.0])
    def to_dict(self):
        d = asdict(self); d["taxas"] = tuple(d["taxas"]); return d


CFG = Cfg()


CONFIG = CFG.to_dict()                           # o restante do notebook continua lendo o dicionário CONFIG


# Desvios do perfil na fase confirmatória (PROTOCOLO.md, seções 3 a 6). Janelas de 5% dos dados: 10 janelas deixam pelo menos 40% no treino.
FASES = {
    "confirmatorio": dict(
        janela_frac=0.05,
        grafos_divisoes=["temporal_movel", "blocos_h3"],
        grafos_repeticoes=list(range(10)),
        grafos_repeticoes_por_divisao={"blocos_h3": [0, 1, 2]},
        grafos_sementes=3,
        bootstrap_cluster="h3", bootstrap_h3_res=8,
        metrica_primaria="MdAPE",
    ),
}


def preparar_pastas(cfg):
    base = None
    if cfg.get("usar_drive") and "google.colab" in sys.modules:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            base = Path("/content/drive/MyDrive/IC_geoai")
        except Exception as e:
            print("Drive não montado; seguindo com o disco local (some quando a sessão acaba):", e)
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
        cfg["pasta_saida"] = str(base / "resultados")
        cfg["pasta_grafos"] = str(base / "grafos_cache")
        cfg["pasta_saidas"] = str(base / "saidas")
    else:
        cfg.setdefault("pasta_grafos", "grafos_cache")
    def sufixar(chaves, sufixo):                          # idempotente: CONFIG sobrevive a mais de uma chamada na mesma sessão
        for k in chaves:
            atual = str(cfg[k]).rstrip("/\\")
            cfg[k] = atual if sufixo in atual else atual + sufixo
    if cfg.get("fase") == "confirmatorio":                # janelas diferentes: o cache dos grafos e as saídas da exploratória não servem
        sufixar(("pasta_grafos", "pasta_saidas"), "_confirmatorio")
    if cfg.get("modo") == "fumaca":                       # o teste rápido usa pastas próprias, sem misturar com a execução completa
        sufixar(("pasta_saida", "pasta_grafos", "pasta_saidas"), "_fumaca")
    for k in ("pasta_saida", "pasta_grafos"):
        Path(cfg[k]).mkdir(parents=True, exist_ok=True)
    print("resultados e checkpoint:", cfg["pasta_saida"], "| cache dos grafos:", cfg["pasta_grafos"])


PERFIS = {
    "demo": {},
    "melbourne": dict(cols_atributos=["area_m2", "quartos", "terreno_m2", "banheiros", "vagas", "ano"],
                      n_repeticoes=5, n_iter_busca=20, n_boot=2000, h3_res_blocos=7, amostra=None),
    # perfil "fortaleza" = protocolo da execução completa v4 (config.json: 5 repetições, 20 combinações, 5000 bootstraps)
    "fortaleza": dict(n_repeticoes=5, n_iter_busca=12, n_boot=5000, h3_res_blocos=7, amostra=None,
                      divisoes=["temporal_movel", "temporal_movel_excl", "blocos_h3", "grupo_coord", "grupos_imovel"],
                      checkpoint=True, grupo_coord=True, corte_quantis_apos_split=True,
                      buffer_h3_k=1, buffer_h3_res=9, te_folds="agrupado", baselines=True, duan_smearing=True,
                      orcamento_igual=True, r6_componente_conexa=True, r6_treino_mesmo_procedimento=True,
                      bootstrap="cluster", tost=True, margem_equiv_pp=0.25,   # margem a confirmar
                      calibracao_iaao=True, moran_variantes=True, auditoria_hrn=False, diag_codificacao=True, rodar_gwr_krig=True,
                      analises_complementares=True, sens_reexecutar=False),   # sens_reexecutar retreina árvores (poucas repetições): ligue quando quiser
}
