# Documentação do Script lotka_volterra.py

Este documento descreve detalhadamente o script responsável por orquestrar o experimento completo do modelo Neural ODE aplicado ao sistema dinâmico de Lotka-Volterra. O pipeline abrange desde a geração de dados sintéticos até o treinamento, avaliação e visualização dos resultados.

---

## 1. Imports (Linhas 1 a 27)

* Importam os módulos do projeto, divididos por responsabilidade: 
    * annotations
    * argparse
    * datetime
    * numpy
    * torch
    * sys
    * os
    * O modelo físico original (`lotka_volterra`);
    * Funções de geração e separação de dados (`generate_trajectories`, `split_trajectories`, `save_dataset`);
    * A arquitetura da rede (`NeuralODEFunc`);
    * A lógica de treinamento (`train_neural_ode`);
    * Métricas e gráficos (`evaluate_model`, `plot_time_series`, etc.);
    * Funções utilitárias (`set_seed`, `get_device`).

---

## 2. Função Principal e Configuração do Experimento (Linhas 30 a 43)

* **Linha 30**: Define a função principal do script, que recebe os argumentos do terminal (`args`) e não retorna nada (`None`).
* **Linhas 32 e 33**: Garantem a reprodutibilidade fixando a seed randômica e definem em qual hardware o modelo vai rodar (CPU ou GPU), utilizando as funções utilitárias.
* **Linhas 36 e 37**: Capturam o momento exato em que o script é iniciado no formato `Ano-Mês-Dia_Hora-Minuto-Segundo` e criam uma string `experiment_name` para identificar unicamente esta execução.
* **Linhas 39 e 40**: Constroem os caminhos de diretório onde os resultados serão salvos. Cria-se o diretório base do experimento (`experiment_dir`) e um subdiretório para os dados (`experiment_data_dir`).
* **Linhas 42 e 43**: Criam fisicamente as pastas no sistema operacional. O parâmetro `exist_ok=False` para o `experiment_dir` garante que não vamos sobrescrever um experimento que acabou de ser criado no mesmo segundo.

---

## 3. Geração de Dados Sintéticos (Linhas 50 a 65)

* **Linha 50**: Cria um gerador de números aleatórios moderno do NumPy (`rng = np.random.default_rng(args.seed)`).
* **Linhas 51 a 53**: Sorteiam condições iniciais $x_0$ e $y_0$ utilizando uma distribuição uniforme dentro dos limites definidos pelos argumentos (`x0_min` a `y0_max`). O tamanho é igual ao número total de trajetórias que queremos simular. A função `np.stack` junta esses vetores em uma matriz de formato `(num_trajectories, 2)`.
<p align="center">
  <img src="initial_conditions_main.png" alt="Description">
</p>

* **Linhas 54 a 60**: Chama a função que resolve o sistema de Lotka-Volterra matematicamente. Passamos a função dinâmica, o tempo inicial e final (`t_span`), o número de pontos de observação (`n_points`), as condições iniciais geradas e os parâmetros do sistema presa-predador ($\alpha, \beta, \delta, \gamma$).
* **Linha 62**: Divide as trajetórias geradas em conjuntos de Treinamento, Validação e Teste, baseando-se nas proporções passadas por argumento.
* **Linhas 64 e 65**: Constroem o caminho do arquivo e salvam o conjunto de dados (`save_dataset`) em formato `.npz` no disco.

---

## 4. Definição e Treinamento do Modelo (Linhas 68 a 88)

* **Linhas 68 a 72**: Instancia a classe `NeuralODEFunc`. Como estamos modelando um sistema de 2 variáveis (presas e predadores), o `input_dim` é 2. A arquitetura interna (camadas ocultas) e a função de ativação são configuradas dinamicamente via argumentos (`args.hidden_dims`, `args.activation`). Esta classe atuará como o $f(z, t, \theta)$ que define a derivada na Neural ODE.
* **Linhas 75 a 88**: Chama a rotina de treinamento. Aqui, o modelo aprende a alinhar suas predições de campo vetorial com os dados empíricos. Passamos os dados de treino e validação, o vetor de tempo `t_eval`, além dos hiperparâmetros de treinamento como número de épocas, tamanho do lote (`batch_size`), taxa de aprendizado (`lr`), o resolvedor numérico da ODE (`solver`), o uso ou não do método Adjoint para retropropagação e paciência para o early stopping. O retorno `history` contém as curvas de perda (loss).

---

## 5. Avaliação, Métricas e Salvamento (Linhas 90 a 114)

* **Linhas 91 a 99**: Inicia a etapa de avaliação utilizando o conjunto de dados não visto (Teste). A função `evaluate_model` roda as predições finais calculando o Erro Quadrático Médio (MSE) e o erro relativo para mensurar a acurácia.
* **Linha 104**: Salva os "pesos" da rede neural (os parâmetros aprendidos $\theta$) em um arquivo `.pt`. Com isso, o modelo não precisa ser treinado novamente para ser utilizado.
* **Linha 106**: Salva o histórico de métricas de treinamento (curvas de aprendizado) como arrays do NumPy, o que será útil posteriormente para plotar gráficos de loss vs épocas.
* **Linhas 108 a 114**: Abre (ou cria) um arquivo de texto `metrics.txt` no modo de escrita (`"w"`) e escreve um pequeno relatório contendo o timestamp do experimento e as médias e desvios das métricas avaliadas.

---

## 6. Visualização Gráfica (Linhas 117 a 136)
* **Linhas 118 a 120**: Pega o vetor de tempo e extrai a primeira trajetória do conjunto de teste (`datasets['test'][:, 0, :]`) para servir de referência visual (Trajetória Verdadeira).
* **Linha 122**: Coloca o modelo em modo de avaliação, desativando comportamentos específicos de treino (como Dropout ou BatchNorm).
* **Linha 123**: Desliga o cálculo de gradientes do PyTorch. Isso economiza memória e acelera o processamento, já que não precisamos calcular derivadas para retropropagação durante a etapa de visualização.
* **Linha 125**: Transforma a condição inicial da trajetória de teste (`true_traj[0]`) em um tensor do PyTorch, garantindo que o tipo flutuante e o hardware (CPU/GPU) estejam corretos.
* **Linhas 127 a 129**: Importa localmente a função `_select_solver` e seleciona o integrador apropriado. Se `args.adjoint` for verdadeiro, usa `odeint_adjoint`, caso contrário, usa o `odeint` padrão do pacote `torchdiffeq`. Calcula a predição chamando o solver em cima da nossa função modelada, com a condição inicial e vetor de tempo.
* **Linha 130**: Traz o tensor predito de volta para CPU (se estiver na GPU) e converte para um array NumPy.
* **Linhas 132 a 136**: Chama as três funções de plotagem principais para visualizar os resultados:
    1.  `plot_time_series`: Compara as curvas temporais da presa e do predador reais vs preditas.
    2.  `plot_phase_portrait`: Mostra o retrato de fase (Gráfico de Presa vs Predador).
    3.  `plot_vector_field`: Exibe o campo de vetores aprendido pela Neural ODE, mostrando como a rede compreendeu as dinâmicas de fluxo no espaço 2D.

---

## 7. Bloco de Ponto de Entrada (Linhas 139 a 175)

* **Linha 140**: Instancia o objeto que vai mapear os parâmetros da linha de comando para o script.
* **Linhas 142 a 173**: Aqui são definidos, um a um, todos os parâmetros que controlam o experimento. Eles estão divididos logicamente em blocos de "Geração de Dados" (ex: número de trajetórias, parâmetros do modelo Lotka-Volterra), "Hiperparâmetros do Modelo" (ex: dimensões ocultas e ativação), "Hiperparâmetros de Treino" (ex: *epochs*, *batch size*, taxa de aprendizado e paciência) e "Parâmetros Diversos" (ex: *seed*, uso de GPU e flag de plotagem). O argumento `default` estabelece o valor que será usado caso o usuário não passe nada explicitamente.
* **Linhas 174 e 175**: Lê os argumentos digitados no terminal (`parser.parse_args()`) e os envia para a função `main(args)`, dando início ao fluxo do programa.