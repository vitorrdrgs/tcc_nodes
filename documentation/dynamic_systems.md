# Documentação do Script dynamic_systems.py

Este módulo atua como o "mundo real" do experimento. Ele contém as definições matemáticas exatas das equações diferenciais ordinárias (ODEs) que governam os sistemas físicos e biológicos estudados. Essas funções são usadas primordialmente pelo gerador de dados (`solve_ivp` do SciPy) para criar as trajetórias sintéticas, servindo como a verdade absoluta (*ground truth*) que a rede neural tentará aprender.

---

## 1. Imports (Linhas 16 a 17)

* Importa `Tuple` da biblioteca `typing` e numpy

---

## 2. Sistema Lotka-Volterra (`lotka_volterra`) (Linhas 19 a 45)

Esta função implementa o modelo presa-predador, que descreve a dinâmica biológica de duas espécies interagindo.

* **Linhas 19 a 23**: A assinatura da função define os parâmetros de entrada. Ela recebe o tempo `t`, o estado atual do sistema como um array NumPy e os quatro parâmetros do modelo ($\alpha, \beta, \delta, \gamma$), já preenchidos com valores padrão que garantem um comportamento oscilatório (órbitas fechadas no espaço de fase).
  * Nota sobre o tempo `t`: Mesmo que o sistema seja autônomo (não dependa explicitamente do relógio para mudar suas regras), o parâmetro `t` é obrigatório na assinatura da função porque o integrador `solve_ivp` do SciPy sempre envia o tempo como primeiro argumento.
* **Linha 42**: Desempacota o array `state` em duas variáveis independentes: $x$ (população de presas) e $y$ (população de predadores).
* **Linhas 43 e 44**: Calcula as derivadas do estado em relação ao tempo, aplicando diretamente as equações diferenciais do Lotka-Volterra:
  * Taxa de variação das presas: 
    $$\frac{dx}{dt} = \alpha x - \beta x y$$
  * Taxa de variação dos predadores: 
    $$\frac{dy}{dt} = \delta x y - \gamma y$$
* **Linha 45**: Reempacota as derivadas calculadas `[dxdt, dydt]` em um novo array NumPy e o retorna. Este array representa o vetor de direção do sistema naquele exato ponto no espaço e no tempo.

---

## 3. Oscilador de Van der Pol (`van_der_pol`) (Linhas 48 a 69)

Esta função implementa um famoso oscilador com amortecimento não linear, diferente do pêndulo simples (que é linear e conserva energia), o oscilador de Van der Pol dissipa energia em grandes amplitudes e gera energia em pequenas amplitudes, convergindo para um ciclo limite estável.

* **Linha 48**: Recebe o tempo `t`, o vetor de estado `state` e o parâmetro $\mu$ (`mu`), que controla a força da não linearidade e do amortecimento. Quando $\mu = 0$, o sistema se reduz a um oscilador harmônico simples (como um sistema massa-mola ideal).
* **Linha 66**: Desempacota o `state` nas variáveis espaciais $x$ (posição) e $y$ (velocidade).
* **Linhas 67 e 68**: Calcula o campo vetorial derivando as regras do sistema:
  * A derivada da posição é simplesmente a velocidade:
    $$\frac{dx}{dt} = y$$
  * A derivada da velocidade (aceleração) embute o comportamento de amortecimento não linear do sistema:
    $$\frac{dy}{dt} = \mu (1 - x^2) y - x$$
* **Linha 69**: Retorna o vetor de derivadas `[dxdt, dydt]`, empacotado em um array NumPy flutuante, pronto para ser consumido pelo integrador numérico.