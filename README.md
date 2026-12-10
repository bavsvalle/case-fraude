# Classificação de Fraude em Transações de Cartão

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Pandas](https://img.shields.io/badge/Pandas-black?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)

## 🎯 Sobre o projeto

**O problema:** Cerca de 4% das transações de cartão são fraude. Cada fraude não detectada vira prejuízo, mas cada alarme falso gera custo de revisão e atrito com o cliente. Quem opera a prevenção precisa decidir quanto risco aceitar, e não só se o modelo acerta.

**O que o projeto entrega:** Um classificador que dá uma nota de risco a cada transação e um limiar de alerta escolhido pelo custo de negócio. O modelo aprende com o histórico de 2025 (523.525 transações com rótulo) e classifica janeiro de 2026, um mês que ele nunca viu. Um uso plausível é a fila de revisão de uma equipe antifraude: o modelo prioriza o que analisar primeiro. Os dados parecem simulados e não há cliente real, então esse uso é um cenário, não um caso aplicado.

**O resultado:** Gradient boosting com PR-AUC de 0,625 e ROC-AUC de 0,946 em dezembro (mês de teste). No limiar escolhido, ele pega 64% das fraudes de dezembro (recall) e 58% dos alertas são fraude de fato (precisão). Em janeiro de 2026, 2.634 de 44.451 transações (5,93%) foram sinalizadas.

**Ressalvas:** o custo de 10 por alarme falso é uma suposição, o recall caiu de 80% para 64% de novembro para dezembro porque o padrão de fraude no e-commerce mudou, e janeiro não pôde ser validado (sem rótulo). Veja Limitações.

---

## 📖 Como foi feito

### Dados
Os dados de entrada **não estão incluídos neste repositório**. O notebook espera dois arquivos CSV com as colunas abaixo; o de janeiro de 2026 é igual ao de 2025, sem a coluna `flag_fraude`.

| Arquivo | Linhas | Período |
|---|---|---|
| `transacoes_historico_2025.csv` | 523.525 (3,9% de fraude) | 01/01/2025 a 31/12/2025 |
| `transacoes_jan2026.csv` | 44.451 | janeiro de 2026 (sem rótulo) |

| Coluna | Descrição | Usada no modelo |
|---|---|---|
| `datahora_transacao` | data e hora da transação (a hora vira a variável `hour`) | sim |
| `valor_transacao` | valor da compra | sim |
| `tipo_estabelecimento` | categoria: E-commerce, Food & Beverage, Fuel, Pharmacy, Retail, Supermarket | sim |
| `nome_estabelecimento` | um dos 10 estabelecimentos | sim |
| `cidade` | uma das 7 cidades | sim |
| `device_type` | `desktop`, `mobile` ou `tablet` | sim |
| `is_new_device` | indica dispositivo novo | sim |
| `flag_fraude` | **alvo**: a transação foi fraude (só no histórico) | rótulo |
| `nome_cliente`, `codigo_postal` | identificam o cliente e quase um valor por linha (o modelo decoraria indivíduos) | não |
| `turno`, `valor_categoria`, `cidade_regiao` | versões agrupadas de hora, valor e cidade | não |
| `score_interno`, `temperatura_celsius` | sem sinal na análise exploratória | não |

### Abordagem
1. **Exploração (2025):** hora do dia, tipo de estabelecimento, dispositivo novo e valor da compra separam fraude de compra normal; histórico do cliente, score interno, temperatura e dia da semana não. Em dezembro, a fraude no e-commerce depois das 20h passou de ~15% para ~60%.
2. **Divisão por tempo:** treino em jan–out, validação em novembro e teste em dezembro, sem embaralhar, porque o modelo será usado em um mês futuro.
3. **Três candidatos, mesmas variáveis, mesma métrica (PR-AUC):** regressão logística, gradient boosting (`HistGradientBoostingClassifier`) e árvore de decisão. A árvore primeiro cresce sem limite para mostrar o overfitting e depois é ajustada com `GridSearchCV` e `TimeSeriesSplit` só em jan–out.
4. **Limiar pelo custo de negócio:** o limiar (0,27) maximiza a economia líquida: valor das fraudes pegas menos o custo dos alarmes falsos (custo assumido: 10 por alarme). Como novembro foi usado para escolhê-lo, suas métricas são otimistas; dezembro é a leitura honesta.
5. **Modelo final:** gradient boosting retreinado com todo o 2025 e aplicado a janeiro de 2026.

---

## 📊 Resultados

![E-commerce, 20h–23h: taxa de fraude por mês](figures/eda_dezembro.png)

*A taxa de fraude no e-commerce à noite fica perto de 15% até novembro e salta para ~60% em dezembro: o padrão mudou e o modelo precisa aguentar isso.*

![Economia líquida por limiar e curva precisão-recall](figures/limiar.png)

*O limiar de 0,27 maximiza a economia líquida (fraude evitada menos custo dos alarmes falsos), na validação de novembro.*

| Modelo | PR-AUC nov (validação) | PR-AUC dez (teste) | ROC-AUC dez |
|---|---|---|---|
| Aleatório (referência) | 0,037 | 0,054 | 0,500 |
| Árvore de decisão, sem limite | 0,284 | 0,247 | 0,682 |
| Regressão logística | 0,503 | 0,460 | 0,850 |
| Árvore de decisão ajustada (`max_depth=12`, `min_samples_leaf=100`) | 0,636 | 0,584 | 0,889 |
| **Gradient boosting (escolhido)** | **0,655** | **0,625** | **0,946** |

No limiar 0,27 (fraude como classe positiva):

| Conjunto | Acurácia | Precisão | Recall | F1 | Especificidade |
|---|---|---|---|---|---|
| Treino (jan–out) | 0,966 | 0,535 | 0,808 | 0,644 | 0,972 |
| Validação (nov) | 0,965 | 0,517 | 0,799 | 0,628 | 0,971 |
| Teste (dez) | 0,956 | 0,584 | 0,640 | 0,611 | 0,974 |

- A acurácia engana: responder sempre "não é fraude" já dá ~96%. Vale ler precisão, recall e F1 da classe fraude.
- A árvore sem ajuste decora o treino (PR-AUC 1,000 no treino, 0,284 em novembro); o ajuste resolve (0,688 e 0,636).
- O gradient boosting vence nos dois meses. A árvore ajustada fica 0,019 atrás em novembro e 0,041 em dezembro, ou seja, perde mais quando o padrão muda.
- O recall cai de 0,80 para 0,64 de novembro para dezembro, principalmente no e-commerce (36,5% das fraudes pegas, contra 81,3% nos outros tipos).

---

## ⚠️ Limitações
- O custo de 10 por alarme falso é uma suposição; o limiar deve ser reajustado com números reais da operação.
- O limiar foi escolhido com o modelo treinado até outubro e reaproveitado no modelo final, treinado com todo o 2025.
- Só a árvore foi ajustada com busca em grade (e o melhor `max_depth` dela é o maior valor da grade). Os parâmetros do gradient boosting foram definidos à mão e validados em um único mês.
- Os rótulos de janeiro são desconhecidos, então janeiro não foi validado. O modelo sinaliza pouco e-commerce às 20h–21h, exatamente onde dezembro mudou.
- Com um ano de dados, não dá para separar sazonalidade de uma mudança pontual. Os padrões são muito limpos, o que sugere dados simulados.

## 📁 Estrutura do repositório
```
case-fraude/
├── src/
│   └── case_fraude.ipynb   notebook com toda a análise
├── data/                   CSVs de entrada (não incluídos, veja Dados acima)
├── figures/                gráficos gerados pelo notebook
├── output/                 CSV de janeiro classificado, gerado pelo notebook
├── requirements.txt        bibliotecas Python
└── README.md
```

## ⚙️ Como rodar
Requer Python 3.11 ou mais novo. Baixe os dois CSVs e coloque-os em `data/`, na raiz do repositório (ao lado de `src/`; colocá-los junto do notebook, dentro de `src/`, também funciona) e rode:

```
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && jupyter notebook src/case_fraude.ipynb
```

No Windows (PowerShell): `python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt; jupyter notebook src/case_fraude.ipynb`. Se o PowerShell bloquear a ativação, rode antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

Rode todas as células (alguns minutos, cerca de 4 GB de memória livre). O notebook cria `figures/` e `output/` na raiz do repositório; nesta última fica o arquivo de janeiro classificado, com as colunas `fraud_probability` (nota do modelo) e `flag_fraude` (True = sinalizada).

Os resultados podem variar na terceira casa decimal conforme as versões das bibliotecas. No Windows, um `RuntimeWarning` sobre o event loop pode aparecer e é inofensivo. Se acentos ou decimais ficarem errados ao abrir o CSV de saída no Excel, use Dados > De Texto/CSV (UTF-8, separador decimal: ponto).
