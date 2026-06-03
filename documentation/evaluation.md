# Documentação do Script evaluation.py

Este módulo é responsável por quantificar o desempenho do modelo Neural ODE após o treinamento. Ele recebe as trajetórias geradas pela rede neural e as compara com as trajetórias reais, calculando métricas de erro para validar o quão bem a rede aprendeu a dinâmica do sistema.

---

## 1. Imports (Linhas 10 a 24)

* Importam os módulos do projeto, divididos por responsabilidade: 
    * annotations
    * typing (`Callable`, `Dict`, `Tuple`, etc.)
    * numpy
    * torch
    * odeint
    * odeint_adjoint

---

## 2. Seleção de Solver (Linhas 27 e 28)

* Define a mesma função utilitária `select_solver` vista no módulo de treino, garantindo consistência na escolha do integrador (`odeint` ou `odeint_adjoint`) durante a fase de teste.

---

## 3. Cálculo de Erros (`compute_errors`) (Linhas 31 a 59)

Esta função realiza a matemática pesada da avaliação, comparando os tensores tridimensionais de predição e alvo.

* **Linha 31**: A assinatura define que a função recebe dois tensores no formato `(T, N, D)` (Tempo, Número de Trajetórias, Dimensão do Estado) e retorna dois vetores unidimensionais de tamanho `N`, contendo o erro individual de cada trajetória avaliada.
* **Linhas 50 e 51**: 
  * Calcula a diferença ao quadrado entre a predição e o alvo (`sq_diff`).
  * A operação `mean(axis=(0, 2))` tira a média dos erros ao longo do tempo (eixo 0) e das variáveis de estado (eixo 2). O resultado é o MSE médio isolado para cada uma das $N$ trajetórias.
* **Linhas 55 a 58 (Erro Relativo $L_2$)**:
  * As funções `np.linalg.norm` com `axis=(0, 2)` calculam a norma $L_2$ (distância euclidiana) dos tensores ao longo do tempo e do espaço de estados.
  * O uso de `np.maximum(target_norm, 1e-8)` serve para evitar a divisão por zero, caso alguma trajetória alvo seja perfeitamente zero na origem.

---

## 4. Avaliação do Modelo (`evaluate_model`) (Linhas 62 a 125)

Esta é a função principal do módulo, que orquestra a passagem dos dados de teste pelo modelo e compila as estatísticas finais.

* **Linhas 62 a 70**: Define os parâmetros de entrada. O argumento `batch_size` permite avaliar o modelo em pedaços menores caso o conjunto de teste seja muito grande para caber na memória da GPU de uma só vez.
* **Linhas 97 a 100**: Verifica o hardware e, muito importante, invoca `model.eval()`. Isso avisa ao PyTorch que o modelo não está mais aprendendo, desativando comportamentos estocásticos que só devem ocorrer no treino.
* **Linhas 102 a 104**: Seleciona o solver e converte os dados do NumPy para tensores do PyTorch na memória do dispositivo escolhido.
* **Linhas 106 a 108**: Ajusta o tamanho do lote. Se não for especificado, ele assume que tentará processar todas as $N$ trajetórias simultaneamente.
* **Linha 111**: Este comando desliga o grafo computacional (Autograd), garantindo que o PyTorch não gaste tempo ou memória calculando gradientes para o backpropagation.
* **Linhas 112 a 116**: 
  * Itera sobre os dados usando o tamanho do lote (batch).
  * Isola a condição inicial `y0` do lote atual.
  * O solver integra a Neural ODE do tempo inicial ao final, gerando as previsões (`pred`).
  * Copia as previsões de volta para a CPU e as armazena no array NumPy `preds`.
* **Linhas 118 a 124**: Passa as matrizes completas para a função `compute_errors`. Em seguida, extrai a Média (`mean`) e o Desvio Padrão (`std`) dos erros de todas as trajetórias, empacotando os resultados finais em um dicionário `metrics` que será salvo e exibido no final do experimento.