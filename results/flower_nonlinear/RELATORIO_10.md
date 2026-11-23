# Auditoria – Flower real com processo gerador linear e não linear

Sementes: [7, 42, 123, 202, 777]. Rodadas: 30. Épocas locais: 3.
3 BSs, 3 usuários/BS, 5.000 TTIs/usuário; 70/15/15; teste não consultado.
Não linearidade: gamma=0.9; realimentação quadrática centrada.

## Métricas finais, por semente
| cenario   |   seed | modelo   |     MAE |    RMSE |    N |   rodadas |
|:----------|-------:|:---------|--------:|--------:|-----:|----------:|
| linear    |      7 | RIDGE    | 1.5797  | 2.09178 | 6750 |        30 |
| linear    |      7 | MLP      | 1.59526 | 2.11373 | 6750 |        30 |
| nonlinear |      7 | RIDGE    | 1.56993 | 2.11552 | 6750 |        30 |
| nonlinear |      7 | MLP      | 1.548   | 2.07307 | 6750 |        30 |
| linear    |     42 | RIDGE    | 1.56667 | 2.0705  | 6750 |        30 |
| linear    |     42 | MLP      | 1.58474 | 2.10597 | 6750 |        30 |
| nonlinear |     42 | RIDGE    | 1.57096 | 2.10192 | 6750 |        30 |
| nonlinear |     42 | MLP      | 1.53956 | 2.05704 | 6750 |        30 |
| linear    |    123 | RIDGE    | 1.60207 | 2.10973 | 6750 |        30 |
| linear    |    123 | MLP      | 1.61126 | 2.13874 | 6750 |        30 |
| nonlinear |    123 | RIDGE    | 1.58593 | 2.13128 | 6750 |        30 |
| nonlinear |    123 | MLP      | 1.56267 | 2.10298 | 6750 |        30 |
| linear    |    202 | RIDGE    | 1.62519 | 2.13957 | 6750 |        30 |
| linear    |    202 | MLP      | 1.61911 | 2.15843 | 6750 |        30 |
| nonlinear |    202 | RIDGE    | 1.58163 | 2.15695 | 6750 |        30 |
| nonlinear |    202 | MLP      | 1.56296 | 2.12436 | 6750 |        30 |
| linear    |    777 | RIDGE    | 1.52726 | 2.02126 | 6750 |        30 |
| linear    |    777 | MLP      | 1.54444 | 2.057   | 6750 |        30 |
| nonlinear |    777 | RIDGE    | 1.54711 | 2.09369 | 6750 |        30 |
| nonlinear |    777 | MLP      | 1.54711 | 2.06082 | 6750 |        30 |

## Resumo por cenário e arquitetura
| cenario   | modelo   |   media |    desvio |   n_sementes |
|:----------|:---------|--------:|----------:|-------------:|
| linear    | MLP      | 1.59096 | 0.0292635 |            5 |
| linear    | RIDGE    | 1.58018 | 0.0370414 |            5 |
| nonlinear | MLP      | 1.55206 | 0.0103527 |            5 |
| nonlinear | RIDGE    | 1.57111 | 0.0150627 |            5 |

## Interação arquitetura × cenário
|   seed |      linear |   nonlinear |   interacao_nao_linear_menos_linear | inversao_Ridge_para_MLP   |
|-------:|------------:|------------:|------------------------------------:|:--------------------------|
|      7 |  0.0155556  |  -0.0219259 |                          -0.0374815 | True                      |
|     42 |  0.0180741  |  -0.0314074 |                          -0.0494815 | True                      |
|    123 |  0.00918519 |  -0.0232593 |                          -0.0324444 | True                      |
|    202 | -0.00607407 |  -0.0186667 |                          -0.0125926 | False                     |
|    777 |  0.0171852  |   0         |                          -0.0171852 | False                     |

Interação média: -0.02984

## Diagnósticos por estação (validação)
|                      |   media |   variancia |   dispersao |     acf1 |
|:---------------------|--------:|------------:|------------:|---------:|
| ('linear', 'BS1')    | 1.61893 |     1.83072 |     1.13056 | 0.310071 |
| ('linear', 'BS2')    | 3.91671 |     4.85318 |     1.2311  | 0.386432 |
| ('linear', 'BS3')    | 5.98498 |     7.36744 |     1.23319 | 0.39439  |
| ('nonlinear', 'BS1') | 1.6216  |     2.31014 |     1.42445 | 0.4893   |
| ('nonlinear', 'BS2') | 3.96222 |     7.36509 |     1.82805 | 0.646352 |
| ('nonlinear', 'BS3') | 6.08098 |    11.074   |     1.82305 | 0.648286 |

## Limitações
- Dados sintéticos, sem calibração por rede real.
- Modificar a dinâmica altera também dispersão e autocorrelação; a causalidade da não linearidade isolada não foi testada.
- Cinco sementes são cinco séries sintéticas, não cinco redes independentes.
- Flower real aqui significa simulação com ClientApp/ServerApp, não implantação física.
- Comparações entre Flower e FedAvg manual podem divergir devido à política de sementes/otimizadores.
- A avaliação final em teste continua reservada.