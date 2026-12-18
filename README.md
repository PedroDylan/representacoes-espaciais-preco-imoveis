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

Os dados e os resultados das execuções não ficam no repositório.
