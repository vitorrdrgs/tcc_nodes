# Documentação do Script trainer.py

Este módulo orquestra o processo de aprendizado da Neural ODE. O objetivo do script é ajustar os pesos (parâmetros $\theta$) da rede neural para que, ao integrarmos o campo vetorial gerado por ela, as trajetórias resultantes se sobreponham o máximo possível às trajetórias empíricas (dados de treino).

---

## 1. Imports (Linhas 15 a 32)

* Importam os módulos do projeto, divididos por responsabilidade: 
    * annotations
    * typing (`Callable`, `Dict`, `Tuple`, etc.)
    * time
    * numpy
    * torch
    * torch.nn
    * torch.optim
    * odeint
    * odeint_adjoint

---

## 2. Seleção do Solver (Linhas 35 a 37)

* Define a função `select_solver`, que escolhe qual motor de integração e retropropagação será usado com base no argumento booleano `adjoint`.

---

## 3. Configuração Inicial do Treino (Linhas 40 a 116)

* **Linhas 100 e 101**: Define o hardware (CPU ou GPU) se não tiver sido passado explicitamente.
* **Linhas 103 a 109**: Envia o modelo para o hardware correto e define a função de perda (Loss). Se nenhuma for fornecida, cria uma função interna `mse_loss` que calcula o Erro Quadrático Médio (MSE). O MSE compara o quão longe a predição está do alvo e eleva ao quadrado para penalizar erros grandes.
* **Linhas 112 a 116**: Converte os arrays do NumPy para tensores do PyTorch (`torch.float32`) e já os envia para a GPU/CPU.

---

## 4. Otimizador e Variáveis de Controle (Linhas 107 a 118)

* **Linha 119**: Instancia o otimizador Adam (`optim.Adam`), responsável por atualizar os pesos da rede utilizando a taxa de aprendizado (`lr`).
* **Linhas 121 a 128**: Cria o dicionário `history` para guardar as curvas de perda de treino (e validação). Inicializa o `best_val_loss` com infinito (`float('inf')`) para o controle de early stopping.

---

## 5. Loop de Épocas e Criação de Mini-batches (Linhas 130 a 155)

* **Linhas 131 a 147**: Inicia o loop que rodará `num_epochs` vezes. Calcula o tempo decorrido e estima o tempo restante (ETA), imprimindo essas informações dinamicamente no terminal.
* **Linha 149**: Coloca o modelo em modo de treino (`model.train()`), ativando o rastreamento de gradientes.
* **Linhas 151 a 155**: Implementa a lógica de Mini-batching. 
  * Mistura aleatoriamente os índices das $N$ trajetórias (`np.random.permutation`).
  * Corta esses índices em pequenos pacotes do tamanho de `batch_size`.
  * Inicia as variáveis que vão somar o erro total daquela época.

---

## 6. Forward e Backward Pass (Linhas 156 a 171)

* Para cada mini-batch, o algoritmo faz:
  * **Linhas 160 e 161**: Pega apenas a condição inicial das trajetórias do batch (`y0_batch`) e as trajetórias reais completas para usar de alvo (`target_traj`).
  * **Linha 163**: Zera os gradientes residuais do otimizador (`optimizer.zero_grad()`).
  * **Linhas 164 a 166 (Forward)**: Chama o solver numérico. Ele pega o $y_0$, o modelo de campo vetorial e o vetor de tempo, e resolve a equação diferencial, gerando as trajetórias preditas (`pred_traj`).
  * **Linhas 167 e 168 (Backward)**: Calcula o MSE entre a predição e o alvo, e chama `loss.backward()`. É aqui que a retropropagação da derivada acontece. Em seguida, `optimizer.step()` ajusta os pesos da rede.

---

## 7. Validação e Early Stopping (Linhas 177 a 195)

* **Linhas 177 a 179**: Verifica se é o momento de avaliar a validação (baseado no `val_freq`). Se for, muda o modelo para modo de avaliação (`model.eval()`) e desliga o rastreamento de gradientes (`with torch.no_grad()`).
* **Linhas 181 a 185**: Resolve a equação diferencial para todo o conjunto de validação de uma vez só e calcula a perda, adicionando o resultado ao histórico.
* **Linhas 188 a 195**: Lógica da "Paciência" (Early Stopping). Se a perda de validação foi a menor até agora, o modelo salva esse novo recorde e zera a contagem de épocas sem melhoria. Se piorou, a contagem aumenta. Se o limite (`patience`) for atingido, o loop de treino é quebrado prematuramente (`break`) para evitar Overfitting.