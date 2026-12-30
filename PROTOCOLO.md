# Protocolo do estudo

Representações espaciais e modelos para prever preços de imóveis em Fortaleza

Versão 0.1, 30/12/2026. Em revisão com o orientador. Este arquivo entra no repositório antes de qualquer nova execução, para que o histórico do git mostre que as regras foram definidas antes dos resultados novos.

## 1. Pergunta

Queremos saber qual representação espacial e qual modelo preveem com menos erro o preço dos imóveis em Fortaleza e, em especial, se as GNNs (as homogêneas e a heterogênea, baseada no HeteroRoadNet) erram menos que árvores de decisão que usam coordenadas.

## 2. Dados e alvo

Usamos os dados abertos de ITBI de Fortaleza, com cadastramentos de 03/01/2022 a 03/02/2026. O arquivo tem 94.970 linhas, e 70.185 são de uso residencial, o único uso que entra no estudo. Os pontos de interesse e a malha viária vêm do OpenStreetMap.

O alvo é a base de cálculo do ITBI (`VL_BASE_CALCULO`) dividida pela área edificada (`AREA_EDIFICADA`), ou seja, reais por metro quadrado construído. Tratamos esse valor como o valor de mercado segundo a Sefin, que pode vir da avaliação fiscal ou do valor declarado. Decidimos não perguntar à Sefin qual regra valeu em cada linha. `VL_VENAL` e `VL_LANCAMENTO_IPTU` não são alvos, e o valor venal também não entra como atributo.

Isso traz uma limitação que vamos declarar no artigo: em parte das linhas, a base de cálculo pode refletir a estimativa do fisco e não o preço pago, e os modelos podem acabar aprendendo parte da regra de avaliação. A comparação entre os modelos continua valendo, mas o resultado não deve ser lido como preço de mercado puro.

O corte do alvo por quantis é calculado só no treino, e a validação e o teste ficam íntegros. Duas sensibilidades acompanham o resultado principal: corte antes da divisão e nenhum corte. Nas divisões temporais usamos a data de cadastramento (`DATA_CADASTRAMENTO_GI_IMOVEL`). A data da transação existe em cerca de 11% das linhas e serve só para medir a defasagem.

## 3. Divisões e execuções

Temos dois tipos de divisão. Na temporal móvel, a execução k usa a k-ésima janela de teste contando do fim da série (a 0 é a mais recente), com a validação logo antes do teste e o treino em tudo o que vem antes. Na divisão por blocos H3, os blocos espaciais são disjuntos entre treino, validação e teste.

As GNNs rodam em uma subamostra de cerca de 5.000 linhas por execução, por causa do tamanho das matrizes de distância. Os modelos tabulares são comparados nas mesmas linhas.

Já fizemos, de forma exploratória, 3 janelas temporais (0, 1 e 2) e 1 partição por blocos H3, na execução `20261229_212232` (tag `v13`, que marca o código dessa execução junto com este protocolo). Para a parte confirmatória propomos de 8 a 10 janelas temporais e 3 partições por blocos H3, com 3 sementes de treino por GNN e os hiperparâmetros que o Optuna já escolheu. Esses números ainda dependem do orientador.

## 4. Hipóteses

As três hipóteses são bilaterais: queremos saber se há diferença, e a direção esperada vem da exploração.

- H1. A GNN heterogênea e o LightGBM com coordenadas (R0) têm erros diferentes. Esperamos que a heterogênea erre mais.
- H2. A GNN heterogênea e a homogênea com POIs e sem arestas têm erros diferentes. Esperamos que a heterogênea erre menos. Esse contraste isola o efeito da estrutura de grafo.
- H3. Nas homogêneas euclidianas, com e sem POIs, ter arestas muda o erro. Esperamos que erre mais ou igual.

Formulamos H1 a H3 depois de ver as 4 execuções exploratórias. Por isso só as execuções novas valem como confirmatórias, e todo o resto é exploratório.

## 5. Métricas

Como métrica principal propomos o erro percentual absoluto mediano (MdAPE), porque o MAPE tem cauda pesada neste conjunto: poucos imóveis com erro enorme movem a média. Reportamos também o MAPE, para comparar com a literatura, e ainda PE10, PE20, MAE, RMSE e viés.

## 6. Análise

Comparamos dois modelos pela diferença de erro imóvel a imóvel, nas mesmas linhas de teste, com IC95 por bootstrap em grupos e 5.000 reamostragens. Hoje o grupo é a coordenada, e propomos trocar pelo bloco H3 r8. A unidade de inferência é a execução: a estimativa final é a média das diferenças entre execuções, com IC por bootstrap entre elas. O IC por imóveis fica como complemento.

Aplicamos a correção de Holm só a H1, H2 e H3. Os demais contrastes saem sem correção e identificados como exploratórios. Rejeitamos a hipótese nula quando o p-valor ajustado é menor que 0,05, e só falamos em empate quando a diferença cabe na margem de equivalência, que ainda precisa ser definida em pontos percentuais.

Falta ajustar o código. Hoje o bootstrap pareado calcula a diferença de médias, e para usar a MdAPE como métrica principal ele precisa ser estendido para a mediana.

## 7. Regras de conduta

Nenhuma execução é descartada depois que o resultado aparece. Se o Colab cair, refazemos com a mesma configuração e as mesmas sementes. Qualquer mudança depois do congelamento vai em um commit próprio, com justificativa, e entra na lista de desvios. Cada execução nova vai salvar o `config.json` com o hash do commit, o que o código ainda não faz. Os resultados exploratórios não entram como confirmatórios.

## 8. Limitações conhecidas

São poucas execuções, e elas não são independentes porque os treinos se sobrepõem. O IC cobre só a amostragem do teste, e a variação por semente e por hiperparâmetros só entra nas execuções novas. A validação é ruidosa, com 500 a 625 linhas na subamostra. O custo da subamostra de cerca de 5.000 linhas foi medido só nos tabulares (cerca de 1,3 pp no LightGBM). A heterogênea difere das homogêneas em mais do que a estrutura de grafo, porque muda também a arquitetura, os tipos de nó e o espaço de busca. Ficam de fora outras cidades, como São Paulo, e outras arquiteturas.

## 9. Perguntas para o orientador

1. H1 a H3 respondem à pergunta do TCC e do artigo?
2. Usamos a MdAPE como métrica principal ou o MAPE?
3. Qual margem de equivalência (± pp) conta como empate?
4. Quantas janelas e partições novas rodamos? Cada execução nova da heterogênea leva cerca de 2 h de GPU, mais 35 a 60 min para montar o grafo.
