# Comparação de representações espaciais na previsão de preços de imóveis

Experimento da iniciação científica em GeoAI. A pergunta é: qual representação espacial e qual modelo preveem com menor erro o preço de imóveis? Os dados reais são as transações de ITBI de Fortaleza e os POIs do OpenStreetMap.

Todo o código está em um notebook, `comparacao_representacoes.ipynb`, feito para rodar no Google Colab.

## Histórico

Cada commit é uma versão do notebook (v5 a v12), com uma tag por versão. Para abrir uma versão específica:

```
git checkout v9
git checkout main   # para voltar
```

As versões anteriores à v5 não foram guardadas, e os notebooks estão sem outputs.

| Tag | Mudança principal |
|---|---|
| v5 | primeira versão do histórico: dados, divisões, representações, modelos, estatística e adaptadores das GNNs |
| v6 | remove célula avulsa de compactação das previsões |
| v7 | decisão da Tabela V usa Holm; célula para refazer só o GWR |
| v8 | POIs sintéticos desligados por padrão; célula para refazer só a R1 |
| v9 | checkpoint automático, entrega em .zip e seção 9 fora do "Executar tudo" |
| v10 | Drive persistente, retomada de execuções e executor das GNNs |
| v11 | saídas auxiliares vão para a pasta de saídas configurada |
| v12 | POIs do OSM compatíveis com osmnx 2 e com cache em disco |

## Como rodar

1. Abrir o notebook no Colab.
2. O perfil `demo` roda com dados sintéticos e serve só para testar a estrutura; os números dele não têm valor científico.
3. O perfil `fortaleza` precisa do CSV `dados_abertos_itbi_transacoes_imobiliarias.csv` (dados abertos da Prefeitura de Fortaleza), na pasta `content/` ou na pasta do notebook.
4. A seção 9 (GNNs R3 a R5) precisa de GPU e usa o código do [HeteroRoadNet](https://github.com/ArmonGo/HeteroRoadNet), que o notebook clona em um commit fixo.

5. A fase confirmatória do `PROTOCOLO.md` roda só as GNNs e a referência tabular, com 10 janelas temporais de 5%, 3 partições por blocos H3 e 3 sementes por GNN: `python rodar.py --modo completo --fase confirmatorio`. O notebook já vem com `"fase": "confirmatorio"` em `OPCOES`; para repetir a exploratória, tire essa chave. Ela usa pastas próprias (`grafos_cache_confirmatorio` e `saidas_confirmatorio`), grava `confirmatoria_H1_H3.csv` e `.md` e gera `entrega_confirmatoria.zip`. Só deve rodar depois que o orientador aprovar o protocolo.

Os dados e os resultados das execuções não ficam no repositório.

## Créditos

As GNNs R3, R4 e R5 (seção 9 do notebook) usam o código do HeteroRoadNet, dos autores do artigo citado abaixo. Esse código não está neste repositório: o notebook o clona de [ArmonGo/HeteroRoadNet](https://github.com/ArmonGo/HeteroRoadNet) no commit [`015ae0d`](https://github.com/ArmonGo/HeteroRoadNet/tree/015ae0d918ff5614a5797e6e8631a3fe075ae498), fixado para que os resultados sejam reproduzíveis. A licença e os direitos desse código são dos autores.

Referência:

```bibtex
@article{guo2026heteroroadnet,
  author    = {Guo, Yameng and vanden Broucke, Seppe},
  title     = {HeteroRoadNet: A Heterogenous Road-based Graph Neural Network Approach for Property Price Prediction},
  journal   = {ACM Transactions on Spatial Algorithms and Systems},
  volume    = {12},
  number    = {3},
  articleno = {13},
  year      = {2026},
  doi       = {10.1145/3785326}
}
```
