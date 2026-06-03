# Documentação do Script utils.py

Este documento descreve o módulo utilitário do projeto, responsável por fornecer funções auxiliares fundamentais para a execução dos experimentos com Neural ODEs. O foco principal deste arquivo é garantir a reprodutibilidade dos resultados e facilitar o gerenciamento de hardware (seleção entre CPU/GPU), centralizando essas rotinas para evitar duplicação de código ao longo do TCC.

---

## 1. Imports (Linhas 9 a 12)

* Importam os módulos do projeto, divididos por responsabilidade: 
    * annotations
    * random
    * numpy
    * torch

---

## 2. Função de Reprodutibilidade (Linhas 15 a 21)

* **Linha 15**: Define a função `set_seed`, que recebe um número inteiro (`seed`) e não retorna nada (`None`). Seu objetivo é fixar as "sementes" dos geradores de números aleatórios, garantindo que o experimento produza exatamente os mesmos resultados toda vez que for executado.
* **Linha 17**: Fixa a semente para as operações aleatórias básicas do Python.
* **Linha 18**: Fixa a semente para o NumPy, o que afeta diretamente o nosso sorteio de condições iniciais e as divisões de dataset no módulo de geração de dados.
* **Linha 19**: Fixa a semente para as operações e inicialização de tensores em CPU no PyTorch (importante para garantir que os pesos da Neural ODE inicializem da mesma forma).
* **Linhas 20 e 21**: Realiza uma checagem de hardware. Se houver uma placa de vídeo (GPU) disponível com suporte a CUDA, ele força que a semente aleatória também seja fixada em todas as GPUs detectadas (`manual_seed_all`), mantendo o determinismo mesmo no processamento acelerado.

---

## 3. Seleção de Dispositivo (Linhas 24 a 28)

* **Linha 24**: Define a função `get_device`, que aceita um parâmetro booleano `prefer_gpu` (cujo comportamento padrão é `True`) e retorna um objeto do tipo `torch.device`.
* **Linhas 26 e 27**: Executa um fluxo condicional: se a preferência for usar a GPU e o PyTorch detectar que há aceleração CUDA disponível na máquina, a função retorna o dispositivo apontando para `'cuda'`.
* **Linha 28**: Atua como um fallback. Se o usuário explicitamente pedir para não usar a GPU ou se a máquina não possuir uma placa de vídeo compatível, a função garante que o modelo será alocado na `'cpu'`.