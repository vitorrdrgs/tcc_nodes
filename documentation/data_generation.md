# Documentação do Script data_generation.py

Este módulo é responsável por toda a esteira de dados do projeto. Ele contém funções para gerar trajetórias sintéticas a partir de equações diferenciais conhecidas (usando integração numérica clássica), dividir esses dados em conjuntos de aprendizado e salvar/carregar os arquivos de forma eficiente no disco.

---

## 1. Imports (Linhas 18 a 22)

* Importam os módulos do projeto, divididos por responsabilidade: 
    * annotations
    * typing (`Callable`, `Dict`, `Tuple`, etc.)
    * numpy
    * solve_ivp

---

## 2. Geração de Trajetórias (`generate_trajectories`) (Linhas 25 a 103)

Esta é a função central do módulo. Ela simula o sistema físico repetidas vezes, partindo de diferentes pontos iniciais, para gerar as trajetorias que a rede neural utilizará para aprender o sistema depois.

### Entendendo as Dimensões dos Dados
Para entender o fluxo, é fundamental dominar o significado de duas estruturas matriciais principais usadas aqui:

* **Matriz `(N, D)` - Condições Iniciais**: 
  * `N` é o número de trajetórias distintas que queremos simular (ex: 20 experimentos diferentes).
  * `D` é a dimensionalidade do estado do sistema. No Lotka-Volterra `D = 2` (ex: presas e predadores). Portanto, uma matriz `(20, 2)` contém 20 pares iniciais diferentes.
* **Tensor `(T, N, D)` - Trajetórias Finais**: 
  * Este é um tensor 3D. 
  * `T` é o número de passos de tempo (ex: 10.000 pontos capturados do segundo 0 ao segundo 40).
  * `N` é o índice da trajetória.
  * `D` é a variável de estado.
  * O PyTorch e os solvers de Neural ODEs exigem que a dimensão do tempo `T` seja a primeira, facilitando a iteração passo a passo no tempo durante o treinamento. O formato `(T, N, D)` diz: "No instante de tempo t, qual é o estado D de todos os N experimentos simultaneamente?".

### Linha a Linha da Função
* **Linhas 25 a 34**: Define a assinatura da função, recebendo a função matemática do sistema, intervalo de tempo, quantidade de pontos, as condições iniciais e os parâmetros físicos (opcionais). Os parâmetros do integrador numérico `rtol` (tolerância relativa) e `atol` (tolerância absoluta) são definidos com valores bem rígidos (`1e-13` e `1e-14`) para garantir que os dados sintéticos gerados sejam "perfeitos" e sem ruído de aproximação do SciPy.
* **Linhas 75 a 78**: Garante que o dicionário de parâmetros exista (caso não seja passado) e formata as condições iniciais para terem pelo menos duas dimensões usando `np.atleast_2d`.
* **Linha 79 e 80**: Extrai `N` (`n_trajectories`) e `D` (`state_dim`) da matriz de condições iniciais. Em seguida, gera o vetor de tempo global `t_eval` com `T` passos igualmente espaçados.
* **Linha 82**: Pré-aloca um tensor tridimensional de zeros com o formato `(T, N, D)` onde os resultados serão armazenados.
* **Linha 85**: Inicia um loop sobre cada condição inicial `y0` iterando de `0` até `N-1`.
* **Linhas 76 e 77**: Define um wrapper chamado `func`. O SciPy espera que a equação diferencial receba apenas `(t, y)`. Este wrapper injeta os parâmetros extras (como $\alpha, \beta$, etc.) para dentro da função original.
* **Linhas 90 a 98**: Chama o integrador `solve_ivp` do SciPy. O parâmetro crucial aqui é `t_eval=t_eval`. O integrador interno normalmente dá passos de tempo irregulares, mas forçamos ele a nos devolver as respostas exatamente nos pontos da nossa grade temporal. Isso é obrigatório para que todas as trajetórias formem um tensor alinhado no tempo.
* **Linhas 99 e 100**: Levanta uma exceção (`RuntimeError`) se o resolvedor numérico falhar em integrar alguma trajetória.
* **Linha 101**: O resultado do SciPy (`sol.y`) vem no formato `(D, T)`. A transposição (`.T`) o transforma em `(T, D)`. Inserimos isso na fatia correta do tensor final usando `trajectories[:, idx, :]`.
* **Linha 103**: Retorna o vetor de tempo universal `t_eval` e o tensor 3D de dados.

---

## 3. Divisão de Trajetórias (`split_trajectories`) (Linhas 106 a 161)

* **Linha 106 a 113**: Assinatura da função. Recebe o tensor tridimensional e as proporções de separação para treino e validação, com uma opção de embaralhar (`shuffle`).
* **Linhas 139 a 142**: Configura o gerador de números aleatórios utilizando uma *seed* (se fornecida) para que o embaralhamento seja reprodutível.
* **Linhas 144 a 147**: Extrai as dimensões do tensor e cria um array de índices de `0` a `N-1`. Se `shuffle=True`, a ordem desses índices é embaralhada aleatoriamente. É importante notar que embaralhamos o eixo `N` (trajetórias), não o eixo `T` (tempo), pois o fluxo temporal não pode ser quebrado nas EDOs.
* **Linhas 149 a 161**: Calcula as quantidades inteiras de trajetórias que vão para cada conjunto, fatia a lista de índices e usa essas fatias para criar um dicionário separando o tensor original nas chaves `train`, `val` e `test`.

---

## 4. Persistência de Dados (`save_dataset` e `load_dataset`) (Linhas 164 a 206)

* **`save_dataset`**: Recebe o caminho do arquivo, o vetor temporal e o dicionário de datasets gerado no split. Usa `np.savez_compressed` para empacotar e comprimir todas as matrizes num único arquivo binário `.npz`. O formato do SciPy salvará o vetor `t` e os tensores nomeados (ex: array `train`).
* **`load_dataset`**: Faz o processo inverso. Abre o arquivo `.npz`, extrai o vetor tempo `t` e reconstrói o dicionário com os arrays de `train`, `val` e `test`, retornando esses elementos prontos para uso.