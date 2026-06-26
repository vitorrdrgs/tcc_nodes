# Documentação do Script models.py

Este módulo define a arquitetura da rede neural que será usada para aproximar o campo vetorial do sistema dinâmico. Em termos práticos, a classe definida aqui atua como a função $f(t, y, \theta)$ dentro da equação fundamental das Neural ODEs: $\frac{dy}{dt} = f(t, y, \theta)$.

A rede é construída utilizando o PyTorch e segue uma estrutura padrão projetada para ser 100% compatível com a biblioteca `torchdiffeq`.

---

## 1. Imports (Linhas 14 a 18)

* Importam os módulos do projeto, divididos por responsabilidade: 
    * annotations
    * typing (`Callable`, `Dict`, `Tuple`, etc.)
    * torch
    * torch.nn (contém todos os blocos de construção de redes neurais)

---

## 2. Função Auxiliar de Ativação (Linhas 21 a 39)

* **Linhas 21 a 39**: Define a função `_activation_from_string`, que atua como um tradutor de funções de ativação. 
* Ela recebe uma string amigável (como `'tanh'` ou `'relu'`), converte para letras minúsculas (linha 27) e retorna a respectiva classe do PyTorch (ex: `nn.Tanh`).

---

## 3. Classe `NeuralODEFunc` - Construtor (Linhas 65 a 89)

Esta classe herda de `nn.Module`, o que significa que o PyTorch a reconhece oficialmente como um modelo de rede neural, rastreando todos os seus pesos (parâmetros $\theta$) para o cálculo do gradiente.

* **Linhas 65 a 69**: O método inicializador `__init__` recebe as dimensões de entrada (`input_dim`), a estrutura das camadas ocultas (`hidden_dims`), a ativação escolhida e a dimensão de saída. Se `output_dim` não for especificado, ele assume que é igual à entrada (o padrão para derivadas de estado completo).
* **Linhas 70 a 82**: Constrói um Multi-Layer Perceptron (MLP) dinamicamente. Ele cria uma lista vazia `layers` e itera sobre as dimensões passadas em `hidden_dims`. Para cada dimensão, adiciona uma camada linear (`nn.Linear`) seguida da função de ativação instanciada. Por fim, adiciona a camada de saída e empacota tudo na variável `self.net` usando o contêiner `nn.Sequential`.
* **Linhas 85 a 89 (Inicialização de Pesos)**: Este é um passo crucial para Neural ODEs. O código percorre todas as camadas geradas. Se encontrar uma camada linear, ele inicializa os pesos dela usando a técnica `kaiming_uniform_` com um valor bem pequeno (`a=0.01`) e zera os biases. 
  * Isso é feito, porque se a rede neural começar com pesos muito grandes aleatórios, as derivadas calculadas nas primeiras épocas serão gigantes. O solver da ODE tentará dar passos de tempo minúsculos para não errar a integração, travando o treinamento.

---

## 4. Método Forward (Linhas 91 a 109)

* **Linhas 91 a 109**: O método `forward` define como os dados passam pela rede. A assinatura obrigatoriamente pede `(t, y)`, porque o solver `odeint` do PyTorch sempre vai enviar o tempo atual $t$ e o estado atual $y$.
* **Linha 97**: A rede retorna simplesmente `self.net(y)`.
  * Nós ignoramos o t, pois neste experimento (como o Lotka-Volterra), o sistema é autônomo. Isso significa que as regras da física não mudam de acordo com o tempo.
  * Se o sistema não fosse autônomo: As linhas 106-108 do comentário explicam que, se o sistema dependesse explicitamente do tempo (por exemplo, em um pêndulo, uma força externa empurrando o pêndulo periodicamente a cada 2 segundos), precisariamos concatenar o tensor de tempo $t$ junto ao estado $y$ na dimensão de entrada antes de passá-los para a `self.net`.