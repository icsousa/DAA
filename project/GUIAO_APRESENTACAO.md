# Guião da apresentação — GRUPO_MEI_70

**Previsão do escalão etário a partir do INS 2019 · DAA 2026/27**

Tempo total: **10 minutos**, cerca de 3 min 20 s por pessoa. Apresentação: `apresentacao_daa.html` (18 slides).

| Parte | Quem | Slides | Tema | Tempo |
|---|---|---|---|---|
| 1 | **Ivo Costa Sousa** | 1–6 | Problema, dados, preparação e features | ~3 min 15 s |
| 2 | **João Afonso Almeida Sousa** | 7–11 | Modelos e resultados | ~3 min 20 s |
| 3 | **Ricardo Eusébio Cerqueira** | 12–18 | Anomalias, fases de vida, Kaggle e conclusões | ~3 min 25 s |

> O texto é uma base para dizer por palavras vossas, não para ler. As frases a **negrito** são as que não podem faltar.

---

## Parte 1 — Ivo Costa Sousa (slides 1 a 6)

### Slide 1 · Título (~15 s)
> Bom dia. Somos o grupo MEI 70: eu sou o Ivo, e comigo estão o João e o Ricardo. O nosso trabalho é prever o escalão etário de uma pessoa a partir das respostas ao Inquérito Nacional de Saúde de 2019. Vou começar pelo problema e pelos dados, o João apresenta os modelos e o Ricardo as anomalias e as conclusões.

### Slide 2 · O problema (~35 s)
> Temos cerca de 11 mil pessoas no treino e 3 655 no teste do Kaggle, com 237 variáveis cada uma, e queremos prever um de **16 escalões, dos 15–17 aos 85+**. A métrica é a **Macro F1**: cada escalão pesa o mesmo, por isso não basta acertar nas classes grandes.
> Além da competição, o enunciado pede duas análises: encontrar pessoas cujo perfil parece mais velho ou mais novo do que a idade real, e caracterizar cada escalão.
> As classes estão desequilibradas: os 15–17 e os 18–19 têm cerca de cinco vezes menos pessoas do que os 60–64. Por isso, **todos os modelos usam pesos por classe**.

### Slide 3 · "Não aplicável" não é um valor em falta (~40 s)
> Este foi o achado mais importante da exploração. O questionário tem regras de salto: algumas perguntas só são feitas a certas idades. Encontrámos **48 variáveis que são sempre "Não aplicável" em certos escalões**.
> Por exemplo, as perguntas sobre cuidados pessoais e tarefas domésticas só são feitas a partir dos 55 anos. Por isso, **`PC1A` igual a "Não aplicável" separa perfeitamente quem tem menos de 55 de quem tem 55 ou mais**.
> Isto é um artefacto do desenho do inquérito, não uma característica de saúde. É legítimo usá-lo na competição, mas temos de o ter em conta quando interpretamos o modelo. Foi por isso que **mantivemos "Não aplicável" e "Sem resposta" como valores próprios**, em vez de os tratar como valores em falta.

### Slide 4 · Alterações ao dataset (~40 s)
> Fizemos 15 transformações e registámos todas numa tabela no notebook, com o motivo de cada uma.
> - **Limpeza:** removemos os identificadores e as duas colunas constantes.
> - **Tipos:** convertemos 41 colunas de texto para número, codificámos os códigos especiais e tratámos as restantes 191 como categorias.
> - **Feature engineering:** criámos 5 variáveis, entre elas o IMC, o número de doenças crónicas, o número de limitações e o número de respostas "Não aplicável", que resume o percurso no questionário.
> - **Codificação por família de modelos:** ordinal para as árvores, one-hot e normalização para a regressão logística, o MLP e a SVM, e categorias nativas para o boosting.

### Slide 5 · O que muda com a idade (~35 s)
> Na exploração, os sinais mais fortes vêm do ciclo de vida e não da saúde. O emprego vai de quase zero aos 15–17 para 87% aos 35–39. A reforma passa de 7% aos 55–59 para 90% depois dos 70. A viuvez chega a 64% nos 85+. A escolaridade mostra um efeito geracional.
> A saúde também muda: o número médio de doenças crónicas sobe de 0.5 para 4.4. Mas varia muito entre pessoas da mesma idade.

### Slide 6 · Features mais relevantes (~30 s)
> Para medir a importância das variáveis combinámos três métodos: a informação mútua, a importância MDI da Random Forest e a permutation importance do boosting. Os gráficos SHAP confirmam a mesma hierarquia.
> A conclusão é que **a idade é prevista sobretudo pela idade "social"**: a situação perante o trabalho, o estado civil, a escolaridade e o agregado familiar. **E também pelo percurso no questionário**, com o `PC1A` em primeiro lugar na permutação.
> Passo agora ao João, que vai mostrar os modelos.

---

## Parte 2 — João Afonso Almeida Sousa (slides 7 a 11)

### Slide 7 · Modelos experimentados (~45 s)
> Testámos modelos de todas as aulas: Decision Tree, Logistic Regression, Random Forest, Bagging, HistGradientBoosting, XGBoost, um MLP em PyTorch e uma SVM. Por cima destes, fizemos Voting e Stacking.
> **Todos foram avaliados da mesma forma: validação cruzada estratificada com 5 folds e Macro F1 calculada sobre as previsões out-of-fold.** Assim, cada pessoa é prevista por um modelo que nunca a viu.
> Afinámos os hiperparâmetros com GridSearchCV e RandomizedSearchCV. O maior ganho foi na Random Forest, de 0.426 para 0.448, só por usar 30% das variáveis em cada divisão em vez da raiz quadrada. Na SVM, a curva de C mostra bem a passagem de underfitting para overfitting.

### Slide 8 · Comparação global (~45 s)
> Este gráfico resume tudo. **O melhor é o Stacking, com 0.470**, que é uma regressão logística sobre as probabilidades de todos os modelos. Com pesos por classe chega a 0.479.
> **Os melhores modelos individuais são o XGBoost e o HistGradientBoosting afinado, empatados em 0.464.** O HGB é mais estável e quase três vezes mais rápido.
> **O pior é a Decision Tree, com 0.395.** Mesmo assim, é a base dos melhores: em bagging sobe para 0.44 e em boosting para 0.464.
> Um ponto importante: o Stacking anterior, só com 6 modelos, tinha 0.474. **Juntar mais modelos não melhorou o resultado.**

### Slide 9 · Melhores e piores, e porquê (~40 s)
> - **Stacking:** é o melhor em 5 dos 16 escalões e nunca é o pior. Mas a vantagem sobre o melhor modelo individual é só de 0.006, porque muitos dos modelos base são quase cópias uns dos outros.
> - **Boosting:** são os melhores modelos isolados, porque tratam as categorias e os "Não aplicável" nativamente.
> - **MLP:** é o mais diferente dos outros. É o melhor em 5 escalões e o pior nos 15–17, e é exatamente isso que o torna útil num ensemble.
> - **Voting:** junta três boostings parecidos e quase não ganha nada.
> - **SVM:** fica ao nível do Bagging, mas demora 24 minutos.
> - **Decision Tree:** é a pior em 11 dos 16 escalões.
>
> A lição é que **num ensemble a diversidade conta mais do que a qualidade de cada modelo**.

### Slide 10 · Escalões fáceis e difíceis (~30 s)
> Por escalão, os mais fáceis são os 15–17, com F1 de 0.81, porque quase todos são estudantes. Também são fáceis os 50–64, por estarem junto à fronteira dos 55 anos e à passagem para a reforma.
> Os mais difíceis estão no meio de cada fase da vida: 30–34, 40–44, 75–79 e 80–84. Aí nada muda de forma marcada em cinco anos.

### Slide 11 · Porque é que a Macro F1 fica perto de 0.5 (~40 s)
> Um valor de 0.48 pode parecer baixo, mas um modelo ao acaso teria 0.06. **O modelo raramente erra por muito: 87% das previsões ficam a um escalão ou menos da idade real, ou seja, a mais ou menos 5 anos.**
> Se agruparmos as classes, as mesmas previsões dão 0.65 com grupos de 10 anos e 0.84 com 4 fases da vida. **O modelo acerta a fase da vida; o difícil é distinguir 5 anos dentro da mesma fase.**
> O Ricardo vai agora mostrar o que os erros do modelo nos dizem sobre as pessoas.

---

## Parte 3 — Ricardo Eusébio Cerqueira (slides 12 a 18)

### Slide 12 · Anomalias epidemiológicas (~45 s)
> Usámos as previsões para encontrar anomalias. Para cada pessoa calculamos a idade esperada a partir das probabilidades out-of-fold do Stacking, por isso o modelo nunca viu a idade real dela.
> Como há regressão para a média, padronizámos o desvio dentro de cada escalão real. **Uma anomalia é um desvio superior a dois desvios-padrão: encontrámos 210 perfis envelhecidos e 248 atipicamente jovens.**
> **Os envelhecidos estão mais vezes reformados, têm mais dificuldade em andar e pior saúde: é um envelhecimento precoce.** Os jovens têm menos hipertensão, mas mais pobreza e comem menos fruta. **Parecer jovem nem sempre é ter boa saúde.**

### Slide 13 · Autoencoder (~35 s)
> Para confirmar que estas anomalias não são só ruído do classificador, usámos um autoencoder, que nunca vê a idade. Os perfis raros são os que ele reconstrói pior.
> **11.9% dos envelhecidos são também anómalos para o autoencoder, quase o triplo da taxa base de 4.2%. Por isso os envelhecidos são perfis realmente raros.** Os jovens, pelo contrário, têm perfis comuns, só que típicos de outra idade.
> O DBSCAN e o K-Means no espaço latente mostram que a idade organiza só parte da variação dos perfis.

### Slide 14 · Subtipos de anomalias (~35 s)
> Com K-Means e K-Medoids separámos subtipos. Nos envelhecidos há dois. O primeiro é social: reforma e viuvez antes do tempo, mas com saúde normal. O segundo é biológico: muito pior saúde e mobilidade, com mais duas doenças crónicas.
> **Este segundo grupo é o mais relevante para a saúde pública, porque junta incapacidade e má saúde antes dos 65 anos.** Nos jovens há grupos com obesidade e pobreza, o que pode indicar subdiagnóstico.

### Slide 15 · Sete fases de vida (~20 s)
> Para caracterizar os escalões, resumimos o perfil em sete fases: estudantes, entrada na vida ativa, adultos ativos, pré-reforma, transição para a reforma, idosos e muito idosos. Cada fase tem uma assinatura clara em emprego, saúde e situação familiar.

### Slide 16 · Kaggle (~40 s)
> No Kaggle, a submissão anterior, um Stacking com 6 modelos e pesos por classe, teve **0.48**. A nova, com 11 modelos, desceu para **0.46**.
> **A própria validação já previa esta descida**: o Stacking novo era pior em validação cruzada. As causas mais prováveis são três: modelos redundantes no Stacking, que tornam o meta-modelo instável; pesos por classe afinados nos mesmos dados em que são avaliados; e algum ruído do leaderboard público.
> **Por isso, a submissão final é a anterior**, porque é melhor nos dois critérios.

### Slide 17 · Conclusões (~30 s)
> Em resumo:
> - Os ensembles ganham, mas **mais modelos não é melhor: a diversidade conta mais**.
> - O boosting é o melhor modelo isolado.
> - A idade social prevê melhor do que a biológica, e o questionário revela a idade através das regras de salto.
> - Os erros são pequenos: 87% das previsões ficam a mais ou menos 5 anos.
> - As anomalias têm significado, com envelhecimento social e biológico.

### Slide 18 · Perguntas (~5 s)
> Obrigado. Estamos disponíveis para perguntas.

---

## Respostas preparadas

### 1. "Como chegaram a esse valor?"

**Quem responde:** o João (modelos), com o Ricardo para a parte do Kaggle.

**Resposta curta (30 s):**
> O 0.48 é a Macro F1 no leaderboard público do Kaggle da nossa melhor submissão: um Stacking com 6 modelos e pesos por classe. Em validação cruzada esse modelo tinha 0.486, por isso o valor do Kaggle está muito perto do que esperávamos. Isso mostra que a nossa validação é fiável.

**Se pedir o processo, passo a passo:**
1. **Preparação:** 15 alterações ao dataset (slide 4), com uma codificação diferente para cada família de modelos.
2. **Modelos base:** treinámos 6 modelos (Decision Tree, Logistic Regression, Random Forest, Bagging, HistGradientBoosting e MLP) com **validação cruzada estratificada de 5 folds** e `SEED = 2026`. Cada pessoa do treino recebe probabilidades **out-of-fold**, ou seja, previstas por um modelo que não a viu.
3. **Stacking:** uma `LogisticRegression` aprende a combinar as 16 probabilidades de cada modelo, 96 entradas no total. Treina-se sobre as previsões OOF, por isso nunca vê previsões feitas sobre os próprios dados de treino.
4. **Pesos por classe:** a Macro F1 não é maximizada pelo `argmax`. Multiplicámos a probabilidade de cada classe por um peso entre 0.5 e 2, escolhido por procura coordenada para maximizar a Macro F1 OOF. Passou de 0.474 para 0.486.
5. **Teste:** em cada fold, o modelo prevê o teste. A previsão final é a **média dos 5 modelos dos folds**, a que aplicamos os pesos.
6. **Submissão:** a função `criar_submissao()` verifica o formato contra o exemplo do Kaggle (3 655 linhas, classes de 0 a 15) e regista a Macro F1 OOF de cada submissão.

**Se perguntar porque não usaram a submissão nova:**
> A nova tinha mais modelos, mas era pior em validação (0.479 contra 0.486) e no Kaggle (0.46 contra 0.48). Escolhemos pelos dados, não pelo número de modelos.

**Números para ter de cabeça:**

| | Valor |
|---|---|
| Kaggle, submissão final | **0.48** |
| CV da mesma submissão | 0.486 com pesos, 0.474 sem pesos |
| Melhor modelo individual | XGBoost e HGB afinado, 0.464 |
| Acaso | ≈ 0.06 |
| Previsões a ±1 escalão | 87% |

### 2. "O que vão fazer a seguir?"

**Quem responde:** o Ricardo (é quem fecha a apresentação).

> **Atenção:** a competição fecha a 1 de janeiro e a apresentação é a 11–13 de janeiro. Se alguma destas experiências já tiver sido feita até lá, digam o resultado em vez de a apresentarem como plano.

**Resposta curta (30 s):**
> O passo mais claro é corrigir o que causou a descida no Kaggle. Queremos um Stacking com menos modelos e mais diversos, e pesos por classe afinados sem otimismo. Depois disso, aproveitar a ordem das classes e estudar a idade biológica sem as regras de salto do questionário.

**Se pedir mais detalhe:**
1. **Stacking mais pequeno e diverso:** XGBoost, HGB afinado, MLP, Logistic Regression e Random Forest afinada, sem as versões repetidas nem a SVM. Menos entradas correlacionadas tornam o meta-modelo mais estável.
2. **Pesos por classe sem otimismo:** escolhê-los em validação cruzada aninhada, ou seja, afinar num conjunto de folds e avaliar noutro. Também submeter o Stacking sem pesos, para medir o efeito real dos pesos.
3. **Meta-modelo mais regularizado:** um `C` menor, ou uma média ponderada das probabilidades em vez de uma regressão logística.
4. **Usar a ordem das classes:** juntar ao ensemble um modelo de regressão ordinal, porque errar por um escalão é muito melhor do que errar por dez.
5. **Idade biológica:** treinar uma versão do modelo sem as variáveis de filtro do questionário (`PC1*`, `HA1*`, `IN15`, `N_NAO_APLICAVEL`, `MODULO_55PLUS`) e comparar as anomalias. Assim medimos a idade pela saúde e não pelo percurso no inquérito.
6. **Explicar cada anomalia com SHAP** e verificar os casos mais extremos (|z| > 6) como possíveis erros de registo.

---

## Dicas para o dia
- Ensaiem com cronómetro: se passarem dos 10 minutos, encurtem os slides 5, 10 e 15, que são os menos críticos.
- Abram o ficheiro HTML no browser antes de começar e usem **F** para ecrã inteiro e as setas para avançar.
- A passagem entre pessoas está no fim dos slides 6 e 11.
