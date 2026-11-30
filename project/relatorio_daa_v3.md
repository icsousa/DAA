# Previsão do Escalão Etário a partir do Inquérito Nacional de Saúde 2019

**Dados e Aprendizagem Automática 2026/27 — Trabalho Prático**

**Grupo grupo_mei_70:** Ivo Costa Sousa (pg63976) · João Afonso Almeida Sousa (pg62405) · Ricardo Eusebio Cerqueira (pg64022)

> Resultados obtidos com o notebook `project/projeto_daa.ipynb`, executado a 30/11/2026 com todas as bibliotecas opcionais (XGBoost, PyTorch e SHAP). Protocolo: validação cruzada estratificada de 5 folds (`SEED = 2026`) e Macro F1 calculada sobre as previsões *out-of-fold* (OOF). Esta versão substitui a v2 (`relatorio_daa_v2.md`), que tinha os valores por preencher, e a v1 (`relatorio_daa.md`), que vinha de uma execução sem XGBoost, PyTorch e SHAP. As duas ficam na pasta como histórico.
>
> **Nota importante:** a submissão desta execução teve **0.46** no leaderboard público do Kaggle, abaixo dos **0.48** da submissão anterior. A secção 10 analisa esta regressão e justifica a escolha da submissão final.

---

## 1. Introdução

O objetivo é prever o escalão etário (`AGE_RANGE`) de cada indivíduo entre **16 classes**, dos 15–17 anos aos 85+, a partir de 237 variáveis do INS 2019. Essas variáveis cobrem a demografia, a situação de trabalho, a saúde, as doenças crónicas, a autonomia e os estilos de vida. O trabalho tem também dois objetivos de análise: identificar **anomalias epidemiológicas**, ou seja, pessoas cujo perfil parece mais velho ou mais novo do que a idade real, e **caracterizar cada escalão**.

A métrica é a **Macro F1**: todas as classes pesam o mesmo, independentemente do número de indivíduos que têm.

| | Treino | Teste |
|---|---|---|
| Linhas | 10 962 | 3 655 |
| Colunas | 237 (+ alvo) | 236 |

---

## 2. Compreensão dos dados

### 2.1 Distribuição do alvo
As classes estão desequilibradas. Os escalões 15–17 (207 pessoas) e 18–19 (172) têm cerca de 5–6× menos indivíduos do que os 60–64 (1 062). Com Macro F1, errar sistematicamente as classes pequenas custa tanto como errar as grandes, por isso todos os modelos usam pesos por classe (`class_weight='balanced'` ou `sample_weight`).

| Escalão | 15–17 | 18–19 | 20–24 | 25–29 | 30–34 | 35–39 | 40–44 | 45–49 | 50–54 | 55–59 | 60–64 | 65–69 | 70–74 | 75–79 | 80–84 | 85+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n | 207 | 172 | 399 | 377 | 449 | 647 | 859 | 862 | 905 | 1014 | 1062 | 1040 | 1000 | 823 | 650 | 496 |

### 2.2 Codificação das respostas
Quase todas as colunas vêm como **texto** (por exemplo, `"Sim"`, `"Nenhuma dificuldade"`). Nas colunas numéricas aparecem códigos especiais:

| Código | Ocorrências | Significado | Tratamento |
|---|---|---|---|
| `Não aplicável` | 6 301 | A pergunta **não foi feita** (regra de salto) | Valor próprio (-1 ou categoria) |
| `Sem resposta` | 1 802 | O inquirido não respondeu | Valor próprio (-2 ou categoria) |
| `>= 25`, `>=3`, `>=7`, `>= 60` | 232 | Valor truncado no topo | Convertido para o número |

`Não aplicável` **não é um valor em falta**: diz por que caminho do questionário a pessoa passou, e isso depende muito da idade.

### 2.3 Regras de salto do questionário (achado principal)
Para cada variável, procurámos os escalões em que a resposta é **sempre** `Não aplicável`, e encontrámos 48 variáveis nesta situação. As mais relevantes são:

| Módulo | Variáveis | Só perguntado a… |
|---|---|---|
| Cuidados pessoais e tarefas domésticas | `PC1A–E`, `HA1A–G`, `IN15` | **≥ 55 anos** |
| Escolaridade/trabalho | `IN2`, `IN3` | ≥ 20 anos |
| Atividade profissional | `JOBSTAT_COD`, `JOBISCO_COD`, `LOCNACE_COD`, `FT_PT`, `AW1` | 18–74 anos |
| Módulo NT | `NT1`, `NT2`, `IN20`–`IN28` | < 60 anos (parcial) |
| Tabaco | `SK2`, `IN49`, `IN4` | < 80 anos |

**Consequência:** `PC1A == 'Não aplicável'` separa **perfeitamente** as classes 0–8 (< 55) das classes 9–15 (≥ 55). O modelo nunca confunde estes dois blocos. Isto é um **artefacto do desenho do inquérito**, não uma característica de saúde. É informação legítima para a competição, mas deve ser tido em conta ao interpretar o modelo.

---

## 3. Alterações ao dataset

Todas as transformações estão registadas na tabela `CHANGES` do notebook (secção 2.5) e no ficheiro `alteracoes_dataset.csv`:

| # | Etapa | Alteração | Colunas | Motivo |
|---|---|---|---|---|
| 1 | Limpeza | Remoção de identificadores | `PID`, `HHID` | Não descrevem o indivíduo; risco de overfitting (cada `HHID` é único e não há agregados partilhados entre treino e teste) |
| 2 | Limpeza | Remoção de colunas constantes | `PROXY`, `COUNTRY` | Um único valor em todo o dataset |
| 3 | Tipos | Conversão texto → número | 41 colunas (ex.: `BM1`, `BM2`, `PE*`) | > 95% dos valores são numéricos |
| 4 | Tipos | `Não aplicável` → -1, `Sem resposta` → -2 | colunas numéricas | Manter a informação do salto como valor próprio |
| 5 | Tipos | `>= 25` → 25 (e análogos) | colunas truncadas | Valor truncado no topo |
| 6 | Tipos | Texto → categoria (NaN → `"NA"`) | 191 colunas | Variáveis qualitativas do inquérito |
| 7 | Feature eng. | `BMI` = peso / altura² | `BM1`, `BM2` → `BMI` | O IMC é mais interpretável do que peso e altura separados |
| 8 | Feature eng. | Nº de doenças crónicas | `CD1A–P` → `N_CHRONIC` | Resumo da carga de doença |
| 9 | Feature eng. | Nº de limitações em tarefas | `PC1*`, `HA1*` → `N_LIMIT` | Resumo da perda de autonomia |
| 10 | Feature eng. | Nº de respostas `Não aplicável` | todas → `N_NAO_APLICAVEL` | Captura o percurso no questionário |
| 11 | Feature eng. | Indicador do módulo ≥ 55 anos | `PC1A` → `MODULO_55PLUS` | Fronteira exata dos 55 anos |
| 12 | Codificação | `OrdinalEncoder` + NaN → -3 | categóricas | Decision Tree, Random Forest e Bagging só aceitam números |
| 13 | Codificação | One-hot (`min_frequency=10`) + `StandardScaler` | todas → 1 031 colunas | Logistic Regression, SVM e MLP precisam de escalas comparáveis |
| 14 | Codificação | Categorias nativas | categóricas | Boosting (HGB, XGBoost) trata categorias e NaN internamente |
| 15 | Desequilíbrio | `class_weight='balanced'` / `sample_weight` | `AGE_RANGE` | As classes pequenas pesam o mesmo na Macro F1 |

Resumo das variáveis novas (treino): IMC médio 26.3 (mediana 25.8), 2.6 doenças crónicas em média, 0.75 limitações, 64.8 respostas `Não aplicável` por pessoa (de 29 a 104) e 55.5% das pessoas no módulo ≥ 55 anos.

---

## 4. Relações entre as variáveis e a idade

Medimos a força da relação de cada variável com o escalão com a **informação mútua** (que capta relações não lineares e funciona com categorias) e com a **correlação de Spearman** (relações monótonas nas variáveis numéricas).

**Principais relações encontradas:**

1. **Ciclo de vida profissional (`MAINSTAT`):** o emprego passa de 0.5% aos 15–17 anos para um máximo de 87% aos 35–39. A reforma sobe de 7% (55–59) para 31% (60–64) e 72% (65–69), e chega a cerca de 90% a partir dos 70.
2. **Estado civil (`MARSTALEGAL`):** a viuvez é quase nula até aos 50 e sobe para 16% (65–69), 40% (75–79) e 64% (85+).
3. **Escolaridade (`HATLEVEL`):** há um efeito geracional. O ensino superior chega aos 34% nos 25–29 e desce para 5% nos 85+. Sem qualquer escolaridade estão menos de 1% até aos 44 anos e 47% nos 85+.
4. **Saúde:** o número médio de doenças crónicas sobe de forma monótona, de 0.5–0.7 para 4.3–4.4. A hipertensão passa de cerca de 1% para 65% (80–84), a diabetes de 0% para 29% e a saúde má ou muito má de 0.5% para 43%.
5. **Autonomia:** a dificuldade em andar sobe de 1% para 43% e a limitação severa de 0.5% para 32% (85+).
6. **Estilos de vida:**
   - o tabaco diário tem um pico entre os 25 e os 45 anos (cerca de 22–24%) e desce para 1% depois dos 80;
   - o álcool diário cresce até aos 60–69 (28%);
   - a fruta diária aumenta com a idade (de 39–48% para 75%).
7. **Rendimento:** os mais jovens estão mais vezes no 1.º quintil (64% nos 15–17), porque vivem em agregados com estudantes ou sem rendimentos próprios.
8. **IMC:** sobe até aos 65–69 (27.5) e desce nos mais velhos (25.7 nos 85+).
9. **Composição do agregado** (`HH_ACT`, `HH_INACT`, `HHTYPE`, `PARTNERS`, nº de crianças): viver com os pais, com filhos pequenos, sozinho ou em casal reformado é muito típico de cada idade.

**Redundância:** as variáveis do mesmo módulo (por exemplo `PC1A–E` e `HA1A–G`) estão muito correlacionadas entre si, por isso a importância divide-se entre elas.

---

## 5. Features mais relevantes

Combinámos três métodos (aula 7), porque cada um tem enviesamentos próprios:

- **Informação mútua:** relação direta com a idade, independente do modelo.
- **MDI (Mean Decrease in Impurity) da Random Forest:** específica do modelo e calculada no treino. Favorece variáveis com muitas categorias.
- **Permutation importance do HistGradientBoosting:** independente do modelo e calculada em validação. Mede a queda da Macro F1 quando se baralha cada variável.

| Rank | Variável | Significado | MI | MDI | Permutação |
|---|---|---|---|---|---|
| 1 | `MAINSTAT` | Condição perante o trabalho | 15 | **1** | 2 |
| 2 | `HH_ACT` | Nº de ativos no agregado | 18 | 6 | 7 |
| 3 | `MARSTALEGAL` | Estado civil | 23 | 4 | 6 |
| 4 | `HATLEVEL` | Escolaridade | 26 | 3 | 4 |
| 5 | `PC1A` | Cuidados pessoais (módulo ≥ 55) | 13 | 19 | **1** |
| 6 | `IN15` | Filtro do módulo ≥ 55 | 12 | 22 | 11 |
| 7 | `HHTYPE` | Tipo de agregado | 24 | 24 | 5 |
| 8 | `JOBSTAT_COD` | Situação na profissão | 16 | 10 | 28 |
| 9 | `HH_INACT` | Nº de inativos no agregado | 51 | **2** | 3 |
| 10 | `HA1C` | Tarefas domésticas (módulo ≥ 55) | **2** | 30 | 24 |

Seguem-se `PA7_NAC`, `PARTNERS`, `N_NAO_APLICAVEL` (uma das features criadas, 7.ª no MDI), `JOBISCO_COD` e `IN24`. Nesta execução o notebook também gera os gráficos **SHAP** do modelo de boosting (secção 6), que confirmam a mesma hierarquia ao nível de cada previsão.

**Conclusão:** a idade é prevista sobretudo pela **idade "social"**, isto é, pelo trabalho, pelo estado civil, pela escolaridade e pela composição do agregado, e pelo **percurso no questionário**. As variáveis de saúde estão relacionadas com a idade, mas pesam menos, porque variam muito entre pessoas da mesma idade.

---

## 6. Modelos experimentados

Todos os modelos foram avaliados com o mesmo protocolo: **StratifiedKFold com 5 folds** e Macro F1 calculada sobre as previsões *out-of-fold*. As previsões do teste são a média dos 5 modelos dos folds.

| Modelo | Aula | Configuração |
|---|---|---|
| Decision Tree | PL5 | `GridSearchCV` → `max_depth=10`, `min_samples_leaf=20` |
| Logistic Regression | PL4 | One-hot + normalização, `C=0.05` |
| Random Forest | PL6–7 | 400 árvores, `min_samples_leaf=3`, `max_features='sqrt'` |
| Bagging (Decision Trees) | PL6 | Árvores com `max_depth=14`, `max_samples=0.8` |
| HistGradientBoosting | PL6 | `learning_rate=0.06`, até 600 iterações, early stopping |
| XGBoost | PL6 | 700 árvores, `max_depth=6`, categorias nativas |
| MLP (PyTorch) | PL8 | 1031 → 256 → 64 → 16, ReLU + Dropout 0.3, Adam (`lr=1e-3`, `weight_decay=1e-4`), `CrossEntropyLoss` com pesos por classe, early stopping (paciência 8) |
| SVM | PL10 | One-hot + normalização; RBF com `C=3`, `gamma='scale'` (secção 6.1) |
| LR / RF / HGB afinados | — | `RandomizedSearchCV` (secção 6.2) |
| Soft Voting | PL6 | Média de probabilidades dos 3 melhores modelos individuais |
| **Stacking** | PL6 | `LogisticRegression` (`C=0.05`, balanced) sobre o log das probabilidades de **todos os 11 modelos** base |

O MLP segue a estrutura da aula 8, com duas melhorias tiradas das conclusões dos modelos M1–M5:
- **sem `Softmax` na última camada**, porque a `CrossEntropyLoss` já o aplica;
- **todas as variáveis normalizadas**, porque a normalização parcial do M3 prejudicou os resultados.

Nesta execução o MLP passou a ser treinado em PyTorch (antes era uma alternativa do sklearn), com *dropout* e pesos por classe na função de perda. A Macro F1 subiu de 0.419 para **0.450**.

### 6.1 Support Vector Machine (aula 10)
O SVC procura a fronteira com a maior margem entre classes; com o kernel RBF a fronteira pode ser não linear. Usa a mesma representação da Logistic Regression (one-hot + `StandardScaler`), porque é sensível à escala.

Como o custo de treino cresce aproximadamente com o quadrado do nº de exemplos, a afinação foi feita numa **subamostra estratificada de 3 000 pessoas** com 3 folds.

**1. Curva de validação para `C`** (kernel RBF):

| `C` | 0.1 | 0.3 | 1 | **3** | 10 | 30 |
|---|---|---|---|---|---|---|
| F1 treino | 0.175 | 0.518 | 0.800 | 0.976 | 1.000 | 1.000 |
| F1 validação | 0.124 | 0.315 | 0.374 | **0.387** | 0.377 | 0.377 |

Com `C` pequeno o modelo é demasiado regularizado (*underfitting*). A partir de `C = 10` decora o treino (F1 = 1.0) e a validação desce: é o *overfitting* clássico.

**2. `GridSearchCV`** com kernel RBF (`C` ∈ {1, 3, 10}, `gamma` ∈ {scale, 3·10⁻⁴, 10⁻³}) e kernel linear (`C` ∈ {0.01, 0.1}):

| Combinação | Macro F1 (3 folds) |
|---|---|
| **RBF, `C=3`, `gamma=scale`** | **0.387 ± 0.023** |
| RBF, `C=10`, `gamma=scale` | 0.377 ± 0.021 |
| Linear, `C=0.01` | 0.377 ± 0.029 |
| RBF, `C=10`, `gamma=0.001` | 0.376 ± 0.021 |
| RBF, `C=1`, `gamma=scale` | 0.374 ± 0.027 |

O kernel linear fica perto do RBF, o que indica que grande parte da separação já é linear no espaço one-hot (coerente com o bom resultado da Logistic Regression).

**3.** O modelo escolhido foi treinado no treino completo com os mesmos 5 folds dos outros modelos. Em vez de `probability=True` (que treina o SVC mais 5 vezes para calibrar), a `decision_function` é convertida em pseudo-probabilidades com *softmax*; o meta-modelo do Stacking volta a calibrar estas pontuações.

**Resultado:** Macro F1 OOF = **0.440 ± 0.007**, ao nível do Bagging, mas é o modelo mais lento (1 459 s, cerca de 24 minutos).

### 6.2 Afinação de hiperparâmetros com `RandomizedSearchCV`
Para além da Decision Tree (`GridSearchCV`) e da SVM, afinámos os três modelos com mais hiperparâmetros relevantes. O `RandomizedSearchCV` experimenta combinações aleatórias de um espaço de procura; com o mesmo orçamento cobre melhor os hiperparâmetros contínuos do que uma grelha. A pesquisa usa 3 folds com uma partição **diferente** da avaliação final, para reduzir o otimismo de afinar e avaliar nos mesmos cortes.

| Modelo | Espaço de procura | Comb. | Melhores valores | Antes | Depois | Ganho |
|---|---|---|---|---|---|---|
| Logistic Regression | `C` ∈ log-uniforme [0.005, 1] | 6 | `C = 0.045` | 0.4278 | 0.4271 | −0.0007 |
| Random Forest | `max_features`, `min_samples_leaf`, `max_depth`, `criterion` | 8 | `max_features=0.3`, `min_samples_leaf=2`, `max_depth=None`, `gini` | 0.4264 | **0.4478** | **+0.0214** |
| HistGradientBoosting | `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`, `max_features` | 8 | `lr=0.031`, `max_leaf_nodes=15`, `min_samples_leaf=10`, `l2=2.59`, `max_features=0.5` | 0.4565 | **0.4644** | +0.0079 |

**Leitura:**
- **Random Forest:** o maior ganho vem de `max_features = 0.3` em vez de `sqrt` (≈ 15 de 237 variáveis). Com mais variáveis por divisão, as poucas variáveis decisivas (secção 5) entram em mais árvores.
- **HistGradientBoosting:** árvores mais pequenas (15 folhas), taxa de aprendizagem mais baixa, mais regularização L2 e amostragem de variáveis. É um modelo mais conservador e também o **mais estável** entre folds (±0.0065).
- **Logistic Regression:** o `C = 0.05` inicial já estava praticamente no ótimo.

**Limitação:** o orçamento de pesquisa é pequeno (6–8 combinações) por causa do tempo de treino.

---

## 7. Resultados

### 7.1 Comparação global

| # | Modelo | Família | Macro F1 | ± folds | Accuracy | Erro médio (classes) | Tempo |
|---|---|---|---|---|---|---|---|
| 🥇 | **Stacking (LR)** | Ensemble de modelos | **0.470** | — | **0.477** | **0.71** | — |
| 2 | Voting (top-3) | Ensemble de modelos | 0.465 | — | 0.473 | 0.73 | — |
| 3 | XGBoost | Boosting | 0.464 | 0.010 | 0.472 | 0.74 | 913 s |
| 4 | HistGradientBoosting (afinado) | Boosting | 0.464 | **0.007** | 0.470 | 0.74 | 328 s |
| 5 | HistGradientBoosting | Boosting | 0.457 | 0.007 | 0.466 | 0.76 | 238 s |
| 6 | MLP (PyTorch) | Rede neuronal | 0.450 | 0.011 | 0.453 | 0.75 | 92 s |
| 7 | Random Forest (afinado) | Bagging | 0.448 | 0.009 | 0.462 | 0.77 | 100 s |
| 8 | Bagging (DT) | Bagging | 0.440 | 0.013 | 0.447 | 0.82 | 41 s |
| 9 | SVM | Kernel | 0.440 | 0.007 | 0.447 | 0.78 | 1 459 s |
| 10 | Logistic Regression | Linear | 0.428 | 0.009 | 0.436 | 0.82 | 140 s |
| 11 | Logistic Regression (afinada) | Linear | 0.427 | 0.010 | 0.436 | 0.82 | 163 s |
| 12 | Random Forest | Bagging | 0.426 | 0.008 | 0.443 | 0.82 | 37 s |
| 13 | **Decision Tree** | Árvore | **0.395** | 0.017 | 0.390 | 0.98 | 3 s |

Com pesos por classe otimizados para a Macro F1 (secção 7.8), o **Stacking chega a 0.479**. Este é o modelo da nova submissão.

### 7.2 Melhor modelo: Stacking
- É o melhor em **5 dos 16 escalões** (empatado com o MLP) e **nunca é o pior**.
- Tem o menor erro médio: 0.71 classes, ou seja, cerca de 3.5 anos.
- **Mas o ganho sobre o melhor modelo individual encolheu:** +0.006 nesta execução (0.470 vs 0.464), contra +0.017 na execução anterior (0.474 vs 0.457). Os modelos base melhoraram (XGBoost, HGB afinado, MLP), mas o Stacking ficou **pior** do que antes (0.474 → 0.470). A secção 10 discute porquê.

### 7.3 Melhores modelos individuais: XGBoost e HistGradientBoosting afinado
- Empatam em 0.464. O HGB afinado é **mais estável** (±0.0065 contra ±0.0097) e **quase 3× mais rápido** (328 s contra 913 s), por isso é a melhor escolha individual na prática.
- O XGBoost é o melhor nos 15–17 (0.855) e nos 45–49 (0.423).
- Os dois tratam nativamente as variáveis categóricas e os `Não aplicável`, e captam interações entre variáveis.

### 7.4 Pior modelo: Decision Tree
- É o pior em **11 dos 16 escalões** e tem a maior variância entre folds (±0.017).
- Uma única árvore com profundidade 10 não consegue separar 16 classes tão próximas: ou é demasiado simples, ou sobreajusta.
- Mesmo assim, é a base dos modelos melhores. O Bagging de árvores sobe para 0.440, a Random Forest afinada para 0.448 e o Boosting para 0.464, o que mostra o valor dos ensembles.

### 7.5 Outros resultados
- **MLP (0.450):** a versão PyTorch com *dropout* subiu 0.03 face à execução anterior e é agora o melhor modelo em **5 escalões** (18–19, 30–34, 55–59, 80–84, 85+). Ao mesmo tempo é o pior nos 15–17: é o modelo com o comportamento mais diferente dos outros, o que o torna útil num ensemble.
- **SVM (0.440):** fica ao nível do Bagging, mas custa 24 minutos. Não ganha em nenhum escalão.
- **Logistic Regression (0.428):** é surpreendentemente competitiva, porque grande parte da informação está em variáveis categóricas com relações quase monótonas com a idade.
- **Voting (top-3, 0.465):** junta XGBoost, HGB afinado e HGB, três modelos de boosting muito parecidos. Por isso ganha só +0.0003 sobre o melhor deles. Num ensemble, a **diversidade** importa mais do que a qualidade individual.

### 7.6 Melhores e piores modelos por escalão

| Escalão | Melhor modelo | F1 | Pior modelo | F1 | F1 médio |
|---|---|---|---|---|---|
| 15–17 | XGBoost | **0.855** | MLP | 0.745 | 0.809 |
| 18–19 | MLP | 0.424 | Random Forest (afinado) | 0.287 | 0.343 |
| 20–24 | Voting (top-3) | 0.598 | Random Forest | 0.432 | 0.519 |
| 25–29 | Stacking | 0.403 | Decision Tree | 0.300 | 0.361 |
| 30–34 | MLP | 0.296 | Random Forest | 0.204 | **0.255** |
| 35–39 | HGB (afinado) | 0.367 | Decision Tree | 0.299 | 0.343 |
| 40–44 | Random Forest (afinado) | 0.361 | Decision Tree | 0.244 | 0.324 |
| 45–49 | XGBoost | 0.423 | Decision Tree | 0.315 | 0.374 |
| 50–54 | Stacking | 0.662 | Decision Tree | 0.522 | 0.621 |
| 55–59 | MLP | **0.681** | Decision Tree | 0.601 | 0.658 |
| 60–64 | Stacking | 0.652 | Decision Tree | 0.556 | 0.615 |
| 65–69 | Stacking | 0.559 | Decision Tree | 0.423 | 0.494 |
| 70–74 | Random Forest (afinado) | 0.404 | Logistic Regression (afinada) | 0.329 | 0.360 |
| 75–79 | Stacking | 0.295 | Decision Tree | 0.216 | **0.268** |
| 80–84 | MLP | 0.345 | Decision Tree | 0.251 | 0.308 |
| 85+ | MLP | 0.499 | Decision Tree | 0.337 | 0.453 |

Vitórias por modelo: Stacking 5, MLP 5, XGBoost 2, Random Forest afinado 2, Voting 1, HGB afinado 1.

**Escalões mais fáceis:**
- **15–17 (0.81 de média):** quase todos são estudantes, sem emprego e com o 3.º ciclo como escolaridade máxima.
- **50–64 (0.62–0.66):** estão junto à fronteira exata dos 55 anos (regra de salto) e à transição para a reforma.

**Escalões mais difíceis:**
- **30–34, 40–44, 75–79 e 80–84 (0.26–0.33):** ficam no meio de cada bloco, onde nada muda de forma marcada em 5 anos (emprego estável, ou reforma já consolidada).
- **18–19:** é uma classe pequena e muito parecida com os 20–24.

### 7.7 Porque é que a Macro F1 fica perto de 0.5
Um modelo ao acaso teria uma Macro F1 de cerca de 0.06 (1/16). O modelo final (Stacking com pesos) raramente erra por muito:

| Critério | Resultado |
|---|---|
| Escalão exato | 48% |
| Erro de 1 escalão no máximo (±5 anos) | **87%** |
| Erro de 2 escalões no máximo (±10 anos) | **97%** |
| Erro médio | 0.69 escalões (≈ 3.5 anos) |

Se as classes forem agrupadas, as mesmas previsões têm:

| Agrupamento | Macro F1 |
|---|---|
| 16 escalões de 5 anos | 0.48 |
| 8 grupos de 10 anos (pares de escalões vizinhos) | 0.65 |
| 4 fases (15–19, 20–49, 50–69, 70+) | 0.84 |

O modelo identifica bem a **fase da vida**. A dificuldade está em distinguir 5 anos dentro da mesma fase, onde os perfis se sobrepõem.

### 7.8 Modelo final: pesos por classe
A Macro F1 não é maximizada pelo `argmax` das probabilidades. Multiplicámos as probabilidades do Stacking por um peso por classe (procura coordenada, 3 passagens, pesos entre 0.5 e 2.0) e escolhemos os pesos que maximizam a Macro F1 OOF:

| | 15–17 | 18–19 | 20–24 | 25–29 | 30–34 | 35–39 | 40–44 | 45–49 | 50–54 | 55–59 | 60–64 | 65–69 | 70–74 | 75–79 | 80–84 | 85+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| peso | 0.8 | 0.8 | 1.3 | 0.8 | 1.0 | 1.2 | 1.3 | 1.1 | 1.0 | 0.7 | 0.8 | 0.7 | 1.0 | 1.1 | 1.0 | 0.8 |

Macro F1 OOF: 0.470 → **0.479** (+0.009). **Atenção:** estes 16 pesos são escolhidos e avaliados nas **mesmas** previsões OOF, por isso o 0.479 é otimista. Esta é uma das causas prováveis da diferença para o Kaggle (secção 10).

---

## 8. Anomalias epidemiológicas

**Método:**
1. Calculamos a idade prevista esperada a partir das probabilidades *out-of-fold* do Stacking: $\hat{a} = \sum_k p_k \cdot k$. Como são OOF, o modelo nunca viu a idade real dessa pessoa.
2. O desvio bruto $\hat{a} - a$ sofre de **regressão para a média**: os mais novos de cada bloco são puxados para cima e os mais velhos para baixo. Por isso, o desvio é **padronizado dentro de cada escalão real** (z-score).
3. Uma anomalia é um caso com $|z| > 2$.

**Resultado:** **210 perfis envelhecidos** e **248 perfis atipicamente jovens** (458 no total, 4.2% de 10 962).

| Indicador (diferença em pp face aos pares da mesma idade) | Envelhecidos | Jovens |
|---|---|---|
| Reformado | **+18.3** | **−17.9** |
| Dificuldade em andar | **+16.1** | −5.9 |
| Severamente limitado | **+15.9** | −3.3 |
| Saúde má/muito má | **+15.6** | −6.3 |
| Viúvo | +12.0 | −10.5 |
| Sem escolaridade | +8.9 | −7.3 |
| Hipertensão | +7.4 | **−11.7** |
| Diabetes | +6.4 | −2.2 |
| Depressão | +4.2 | −2.8 |
| Colesterol | −1.3 | **−8.4** |
| Ensino superior | −7.6 | −1.7 |
| Empregado | **−12.3** | +1.3 |
| 1.º quintil de rendimento | −1.6 | **+12.1** |
| Fruta diária | +0.4 | **−12.0** |
| Fuma diariamente | −1.0 | +2.2 |
| Mulher | −7.5 | −11.2 |

**Interpretação:**
- **Perfis envelhecidos:** pessoas com reforma antecipada, incapacidade, limitações de mobilidade, pior saúde e menos escolaridade. Correspondem a um **envelhecimento biológico e social precoce**. O caso mais extremo (z = 13.1) é uma pessoa de 55–59 anos prevista como 85+, incapacitada para o trabalho, com saúde má, 3 doenças crónicas e 6 limitações.
- **Perfis jovens:** menos doença cardiovascular e metabólica, mas mais pobreza, menos fruta e mais homens. Um perfil "jovem" **nem sempre significa boa saúde**: pode refletir uma situação socioeconómica típica de idades mais novas (por exemplo, desempregados de 50–54 anos previstos como 20–24), ou ainda não ter diagnósticos registados.
- Alguns casos extremos podem ser **erros de registo** da idade ou respostas *proxy*.

### 8.1 Validação com um autoencoder (aula 9)
O método acima depende do classificador. Para o validar usámos um método **não supervisionado, que nunca vê a idade**: um autoencoder 1031 → 128 → **16** → 128 → 1031 (`MLPRegressor` do sklearn, com a mesma ideia do autoencoder em PyTorch da aula). A rede aprende a comprimir o perfil de cada pessoa num espaço latente de 16 números e a reconstruí-lo; os perfis raros ficam com um **erro de reconstrução** maior. O erro é padronizado dentro de cada escalão real e são assinalados tantos casos como no método do classificador (458).

| Resultado | Valor |
|---|---|
| Épocas (early stopping) / erro médio de reconstrução | 8 / 0.122 |
| Taxa base de anomalias AE | 4.2% |
| % de anomalias AE entre envelhecidos / jovens / normais | **11.9%** / 6.0% / 4.0% |
| Lift (anómalos do classificador vs taxa base) | **2.1×** |
| Casos confirmados pelos dois métodos | 40 de 458 (25 envelhecidos e 15 jovens) |
| Correlação de Spearman entre \|z\| e z_AE | 0.03 |

**Leitura:**
- Os **envelhecidos** são quase 3× mais vezes anómalos para o autoencoder do que a média: não são ruído do modelo, são perfis que também são raros vistos sem a idade.
- Os **jovens** são só 1.4× mais anómalos: muitos são perfis comuns, só que típicos de outra idade. Ou seja, a anomalia está na relação com a idade, não no perfil em si.
- A concordância global é **modesta** (40 casos, correlação quase nula): os dois métodos medem coisas diferentes. O autoencoder apanha sobretudo **perfis de má saúde** (saúde má +16 pp, limitação severa +16 pp, dificuldade em andar +15 pp, depressão +10 pp), em qualquer idade.
- Os 25 envelhecidos confirmados pelos dois métodos são o grupo mais claro: dificuldade em andar **+48 pp**, limitação severa **+41 pp**, saúde má **+32 pp** e diabetes **+17 pp** face aos pares.
- O espaço latente, projetado em 2D com PCA, mostra um gradiente de idade claro, apesar de a rede nunca ter visto a idade.
- **Limitação:** o autoencoder parou ao fim de 8 épocas; uma rede treinada mais tempo pode separar melhor os perfis raros.

### 8.2 Subtipos de anomalias: K-Means e K-Medoids (aula 9)
Os envelhecidos e os jovens foram agrupados separadamente pelas diferenças face aos pares da mesma idade. O nº de grupos foi escolhido pelo coeficiente de silhueta (k = 2 a 6), e o K-Means foi comparado com o K-Medoids (centros que são pessoas reais, mais robusto a outliers) com o *Adjusted Rand Index*.

| Tipo | n | k escolhido | Silhueta K-Means | Silhueta K-Medoids | ARI K-Means vs K-Medoids |
|---|---|---|---|---|---|
| Envelhecidos | 210 | 2 | 0.149 | 0.124 | 0.41 |
| Jovens | 248 | 4 | 0.128 | 0.102 | 0.19 |

| Subtipo | n | Δ doenças crónicas | Δ IMC | Principais diferenças face aos pares |
|---|---|---|---|---|
| envelhecido-1 | 144 | −0.2 | +0.5 | Reformado +22 pp; Viúvo +10 pp; Mulher −9 pp; Colesterol −7 pp |
| envelhecido-2 | 66 | **+2.0** | −0.4 | Saúde má/muito má **+62 pp**; Dificuldade em andar **+61 pp**; Severamente limitado **+56 pp**; Sem escolaridade +26 pp |
| jovem-1 | 51 | −2.4 | −1.6 | Hipertensão −41 pp; Empregado +36 pp; Viúvo −34 pp; Reformado −33 pp |
| jovem-2 | 40 | −0.4 | **+6.6** | Obesidade IMC≥30 **+81 pp**; 1.º quintil +18 pp; Reformado −14 pp; Mulher −13 pp |
| jovem-3 | 20 | +1.7 | +2.6 | Saúde má/muito má +59 pp; Reformado −53 pp; Severamente limitado +50 pp; 1.º quintil +45 pp |
| jovem-4 | 137 | −0.5 | −2.0 | Obesidade −18 pp; Fruta diária −15 pp; Mulher −12 pp; 1.º quintil +11 pp |

**Leitura:**
- **Envelhecidos:** dois subtipos claros. O **envelhecido-1** é um envelhecimento "social" (reforma e viuvez antes do tempo, saúde normal). O **envelhecido-2** é um envelhecimento **biológico**: mais 2 doenças crónicas, muito pior saúde, mobilidade e escolaridade.
- **Jovens:** o **jovem-1** é o perfil "saudável e ativo" (empregado, sem hipertensão). O **jovem-2** e o **jovem-3** mostram que um perfil jovem pode esconder risco: obesidade e pobreza no primeiro, má saúde e limitação sem reforma no segundo (provavelmente pessoas doentes que ainda não se reformaram).
- As silhuetas são baixas (< 0.25): os subtipos sobrepõem-se e devem ser lidos como **tendências**, não como grupos bem separados. O K-Means e o K-Medoids concordam razoavelmente nos envelhecidos (ARI 0.41) e pouco nos jovens (0.19), o que reforça esta cautela.

### 8.3 DBSCAN no espaço latente (aula 9)
O DBSCAN marca como **ruído** os pontos fora de zonas densas, o que o torna um detetor de perfis atípicos por si só. Foi aplicado ao espaço latente do autoencoder (16 dimensões, padronizado), com `min_samples` = 32 e ε escolhido pelo gráfico das distâncias ao k-ésimo vizinho (percentil 95).

**Resultado:** 1 cluster e **327 pontos de ruído (3.0%)**. O ruído é 2.9% entre os envelhecidos, 2.8% entre os jovens e 3.0% entre os normais, ou seja, o DBSCAN **não distingue** as anomalias do classificador. Em contrapartida, **22% das anomalias do autoencoder** são ruído para o DBSCAN (7× a taxa base): os dois métodos não supervisionados concordam entre si, porque ambos medem a raridade do perfil e não a relação com a idade.

### 8.4 Os grupos naturais coincidem com a idade?
Um K-Means com k = 7 no espaço latente foi comparado com as 7 fases de vida da secção 9. **ARI com as fases = 0.147; ARI com os 16 escalões = 0.074.** Um ARI baixo, mas acima de 0, confirma o que os modelos supervisionados mostraram: a idade organiza parte da variação dos perfis, mas outros fatores (situação socioeconómica, saúde) criam grupos que atravessam várias idades. Isto explica também porque é difícil separar escalões vizinhos.

---

## 9. Caracterização dos escalões

| Fase | Escalões | Perfil |
|---|---|---|
| **Estudantes** | 15–19 | Sem emprego (0.5–10%), 1.º quintil de rendimento (55–64%), quase sem doenças crónicas (≤ 0.7), pouco tabaco (3–9%) e álcool, IMC ≈ 22.5 |
| **Entrada na vida ativa** | 20–29 | O emprego sobe de 46% para 75%, o ensino superior chega ao máximo (34%), o tabaco diário fica entre 20% e 24% |
| **Adultos ativos** | 30–49 | Emprego entre 82% e 87%, doenças crónicas a subir (0.9 → 1.6), hipertensão e colesterol começam a aparecer (4–18%), o IMC passa os 25 |
| **Pré-reforma** | 50–59 | O emprego desce para 68%, a hipertensão vai a 28–34%, a diabetes passa de 8% para 12%, o álcool diário chega a 25% |
| **Transição para a reforma** | 60–69 | A reforma passa de 31% para 72%, a hipertensão de 45% para 52%, o colesterol fica entre 39% e 48%, há mais viuvez (12–16%) |
| **Idosos** | 70–79 | A reforma chega a 89–90%, a viuvez vai a 27–40%, a saúde má a 24–35%, as doenças crónicas a 3.8–4.3, o tabaco fica perto de 3–4% |
| **Muito idosos** | 80+ | Viuvez entre 53% e 64%, 43–47% sem escolaridade, dificuldade em andar entre 30% e 43%, limitação severa entre 23% e 32%, IMC a descer (26.6 → 25.7) |

---

## 10. Submissões no Kaggle: a regressão de 0.48 para 0.46

### 10.1 Resultados

| Data | Ficheiro | Modelo | Macro F1 CV (OOF) | Macro F1 Kaggle (público) |
|---|---|---|---|---|
| out. 2026 | `submission_v1_hgb_blend.csv` | HGB blend (1.ª versão) | — | **0.46** |
| nov. 2026 | `submission/submission_stacking_lr.csv` | Stacking (LR, 6 modelos) + pesos por classe | 0.486 | **0.48** |
| 30/11/2026 | `submission_stacking_lr_pesos_20261130.csv` | Stacking (LR, 11 modelos) + pesos por classe | 0.479 | **0.46** |

A nova submissão **regrediu 0.02** no leaderboard público, apesar de juntar mais modelos e modelos individualmente melhores. A diferença entre a validação e o Kaggle também aumentou: era de cerca de −0.006 e passou para cerca de −0.02.

### 10.2 O que mudou entre as duas submissões
Comparámos as duas folhas de submissão linha a linha:
- **80%** das 3 655 previsões são iguais e **97.6%** diferem no máximo um escalão. As duas submissões discordam quase só em escalões vizinhos, exatamente onde a Macro F1 é mais sensível.
- As maiores trocas são entre 75–79 e 80–84 (88 pessoas passaram de 75–79 para 80–84), entre 40–44 e 35–39/45–49 (46 + 46) e entre 65–69 e 70–74 (41).
- A distribuição prevista do teste mudou: o 80–84 passou de 4.6% para 7.8% das previsões (no treino é 5.9%) e o 75–79 de 9.4% para 7.2% (treino 7.5%). O 65–69 continua sub-previsto nas duas (6.5–7.4% contra 9.5% no treino).

### 10.3 Causas prováveis
1. **A própria validação já previa a descida.** O Stacking novo tem 0.470 OOF (0.479 com pesos), contra 0.474 (0.486 com pesos) do anterior. Não houve uma melhoria que "desapareceu" no Kaggle: o modelo novo já era ligeiramente pior em validação cruzada, e o leaderboard ampliou essa diferença.
2. **Stacking com demasiados modelos redundantes.** O meta-modelo passou de 6 para 11 modelos base (DT, LR, RF, Bagging, HGB e MLP, mais XGBoost, SVM e as três versões afinadas), ou seja, de 96 para 176 variáveis de entrada (16 log-probabilidades por modelo). Vários são quase cópias uns dos outros: HGB e HGB afinado, LR e LR afinada, RF e RF afinada, XGBoost. Variáveis muito correlacionadas tornam os coeficientes do meta-modelo instáveis e favorecem *overfitting* às previsões OOF. Prova disso é que o Stacking só ganha +0.006 ao melhor modelo individual, contra +0.017 antes.
3. **Pesos por classe afinados nos mesmos dados em que são avaliados.** Os 16 pesos (secção 7.8) são escolhidos para maximizar a Macro F1 OOF e depois avaliados nessas mesmas previsões. O ganho (+0.009) é otimista. Pequenas mudanças de peso deslocam muitas pessoas entre escalões vizinhos (por exemplo 75–79 → 80–84), e isso pode não se repetir no teste.
4. **Diferença entre as entradas do meta-modelo no treino e no teste.** No treino, o meta-modelo vê as probabilidades OOF de **um** modelo por fold; no teste vê a **média** dos 5 modelos dos folds, que é mais suave e menos extrema. Com mais modelos (e com a SVM, cujas pseudo-probabilidades vêm de um *softmax* das pontuações), esta diferença de calibração acumula-se.
5. **Afinação com pouco orçamento.** O `RandomizedSearchCV` (6–8 combinações) escolhe a melhor de poucas tentativas. Parte do ganho dos modelos afinados pode ser sorte da partição, e esses modelos entram no Stacking.
6. **Ruído do leaderboard público.** O leaderboard público usa só uma parte do teste. Entre folds de cerca de 2 200 pessoas, a Macro F1 dos nossos modelos varia ±0.007–0.010, e as classes pequenas (15–17, 18–19) têm poucas dezenas de casos. Uma diferença de 0.02 é, por isso, em parte ruído. Mas como a validação aponta no mesmo sentido (ponto 1), não é *só* ruído.

### 10.4 Que submissão fica como final
**Escolhemos como submissão final a anterior, `submission_stacking_lr.csv` (0.48 no público).** É a melhor nos dois critérios que temos: Macro F1 OOF (0.486 contra 0.479) e leaderboard público (0.48 contra 0.46). Escolher a nova só por ter "mais modelos" seria ignorar a evidência.

Se o Kaggle permitir escolher duas submissões para o leaderboard privado, a segunda deve ser **diferente** da primeira, para diversificar o risco. Como a nova coincide em 80% com a anterior, uma alternativa mais útil é um modelo individual robusto (HGB afinado, 0.464 OOF e o mais estável), a testar antes no público.

### 10.5 Próximas experiências (até ao fecho, a 1 de janeiro de 2027)
- **Stacking com menos modelos e mais diversos:** por exemplo XGBoost, HGB afinado, MLP, Logistic Regression e Random Forest afinada, sem as versões duplicadas nem a SVM.
- **Afinar os pesos por classe em validação cruzada aninhada** (escolher os pesos num conjunto de folds e avaliá-los noutro), ou submeter também o Stacking **sem** pesos, para medir o seu efeito real no Kaggle.
- **Meta-modelo com mais regularização** (por exemplo `C` menor) ou um meta-modelo mais simples (média ponderada das probabilidades).
- Registar sempre a Macro F1 OOF e a do Kaggle de cada submissão em `registo_submissoes.csv`, para ver se o desvio entre as duas se mantém estável.

---

## 11. Conclusões e trabalho futuro

**Conclusões principais:**
1. **Melhor modelo em validação: Stacking**, com Macro F1 OOF de 0.470, ou 0.479 com pesos por classe. **Mas** o Stacking anterior, com menos modelos, foi melhor tanto em validação (0.486) como no Kaggle (0.48 contra 0.46), e é a submissão final.
2. **Melhores modelos individuais:** XGBoost e HistGradientBoosting afinado (0.464). O HGB afinado é o mais estável e 3× mais rápido.
3. **Pior modelo:** a Decision Tree (0.395). Os ensembles corrigem a sua variância.
4. **A afinação ajudou sobretudo a Random Forest** (+0.021, com `max_features = 0.3`) e o HGB (+0.008). Na Logistic Regression não mudou nada.
5. **A SVM** ficou ao nível do Bagging (0.440) e é o modelo mais caro. A curva de validação mostra bem a passagem de *underfitting* para *overfitting* com `C`.
6. **Mais modelos não é melhor:** juntar modelos redundantes ao Stacking baixou o resultado. A diversidade conta mais do que o número.
7. **A idade "social" prevê melhor do que a "biológica":** as variáveis mais importantes são o trabalho, o estado civil, a escolaridade e o agregado familiar. A saúde é um sinal mais fraco.
8. **As regras de salto do questionário** dão fronteiras exatas aos 55 anos (e aproximadas aos 20, 60, 75 e 80). Ajudam o modelo, mas são um artefacto do inquérito.
9. **Os erros quase sempre caem num escalão vizinho:** 87% das previsões ficam a ±5 anos da idade real.
10. **Anomalias:** 210 perfis envelhecidos, associados a incapacidade, reforma precoce e pior saúde, e 248 perfis jovens, que nem sempre correspondem a melhor saúde. O autoencoder confirma sobretudo os envelhecidos (lift 2.8×), e o K-Means separa um envelhecimento "social" de um "biológico".

**Trabalho futuro:**
- As experiências de submissão da secção 10.5.
- Aproveitar a **ordem** das classes: juntar ao ensemble um modelo de regressão ordinal.
- Criar mais features ao nível do módulo do questionário, como contagens de `Não aplicável` por módulo.
- Usar SHAP para explicar individualmente cada anomalia.

**Recomendações:**
- **Para a interpretação dos modelos:** as regras de salto do questionário dão ao modelo fronteiras "gratuitas" (por exemplo, aos 55 anos). Para estudar a idade biológica, deve treinar-se também uma versão do modelo **sem** as variáveis de filtro (`PC1*`, `HA1*`, `IN15`, `N_NAO_APLICAVEL`, `MODULO_55PLUS`) e comparar as anomalias.
- **Para a saúde pública:** os envelhecidos do subtipo "biológico" (envelhecido-2) e os confirmados pelos dois métodos juntam incapacidade, dificuldade em andar, baixa escolaridade e pior saúde autoavaliada. São candidatos naturais a programas de prevenção do envelhecimento precoce e de apoio à autonomia antes dos 65 anos.
- **Os perfis "jovens" não são sinónimo de boa saúde:** os subtipos jovem-2 e jovem-3 associam-se a obesidade, pobreza e má saúde. Podem indicar subdiagnóstico (menos contacto com o sistema de saúde), e não ausência de doença.
- **Para a qualidade dos dados:** os casos mais extremos (|z| > 6) devem ser verificados como possíveis erros de registo da idade ou respostas por terceiros (*proxy*) antes de qualquer conclusão epidemiológica.

---

## 12. Reprodução

1. Python ≥ 3.10 e `pip install -r requirements.txt`. As bibliotecas `xgboost`, `shap`, `torch` e `scikit-learn-extra` são opcionais: sem elas o notebook usa alternativas do sklearn e indica-o no output. Os números deste relatório vêm de uma execução **com** XGBoost, PyTorch e SHAP.
2. Colocar `dataset_train.csv`, `dataset_test_X.csv` e `example_submission_10.csv` em `project/datasets/`.
3. Abrir `project/projeto_daa.ipynb` e correr todas as células por ordem (*Run All*). Todas as partições e modelos usam `SEED = 2026`.
4. O notebook grava a submissão (`submission_<modelo>_pesos_<data>.csv`, com a função `criar_submissao()` da secção 9), o registo `registo_submissoes.csv` e as tabelas usadas neste relatório: `comparacao_modelos.csv`, `melhor_pior_por_escalao.csv`, `alteracoes_dataset.csv`, `anomalias_oof.csv` e `subtipos_anomalias.csv`.
5. Tempo desta execução: cerca de 75 minutos de treino. As partes mais lentas são a SVM (secção 4.8, ~24 min), o XGBoost (secção 4.6, ~15 min) e a afinação com `RandomizedSearchCV` (secção 4.9, ~14 min).
