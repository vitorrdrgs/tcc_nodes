# TODO: Atualizar README

# Neural ODEs para Sistemas Dinâmicos

Este repositório contém uma implementação de Neural
Ordinary Differential Equations (Neural ODEs) destinada a servir de
material de apoio para um trabalho de conclusão de curso (TCC).

## Estrutura de pastas

```
tcc_neural_odes/
├── src/                 # Código-fonte reutilizável
│   ├── dynamic_systems.py   # Equações Lotka–Volterra e Van der Pol
│   ├── data_generation.py   # Rotinas para gerar dados sintéticos e separar em conjuntos
│   ├── models.py            # Redes neurais usadas como campos vetoriais
│   ├── trainer.py           # Funções de treino de Neural ODE com PyTorch
│   ├── evaluation.py        # Métricas e visualizações
│   └── utils.py             # Funções auxiliares (semente, dispositivo)
├── experiments/         # Scripts para rodar experimentos completos
│   ├── lotka_volterra.py   # Treino, avaliação e visualização para Lotka–Volterra
│   ├── van_der_pol.py      # Treino, avaliação e visualização para Van der Pol
│   └── generalization.py   # Teste de generalização em condições iniciais não vistas
├── data/                # Diretório onde datasets são salvos
├── results/             # Modelos treinados, métricas e gráficos
├── notebooks/           # Jupyter notebooks para exploração
├── requirements.txt     # Dependências do projeto
└── README.md            # Este arquivo
```

## Dependências

As principais dependências são `numpy`, `scipy`, `torch`, `torchdiffeq` e
`matplotlib`. Para instalá‑las, execute:

```bash
pip install -r requirements.txt
```

## Uso

1. **Gerar e treinar em Lotka–Volterra**
   
   ```bash
   cd experiments
   python lotka_volterra.py --num_trajectories 50 --epochs 3000 --plot
   ```
   
   Isto gera trajetórias sintéticas do sistema presa–predador,
   divide‑as em treino/validação/teste, treina um modelo de Neural ODE
   com uma MLP e salva resultados em `results/lotka_volterra`.

2. **Gerar e treinar em Van der Pol**
   
   ```bash
   python van_der_pol.py --num_trajectories 50 --mu 3.0 --epochs 3000 --plot
   ```

3. **Teste de generalização**
   
   Após treinar um modelo, use o script de generalização para
   avaliar o desempenho em condições iniciais fora do intervalo de
   treino. Por exemplo:

   ```bash
   python generalization.py --system lotka_volterra \
       --model_dir ../results/lotka_volterra \
       --model_file lotka_volterra_model.pt \
       --x0_min 1.5 --x0_max 2.5 --y0_min 1.5 --y0_max 2.5 --plot
   ```

## Personalização

Os scripts aceitam diversos parâmetros para controlar a geração de dados
(número de trajetórias, intervalo de tempo, pontos por trajetória,
intervalo de condições iniciais), os hiperparâmetros de treino (tamanho
do lote, número de épocas, taxa de aprendizagem, dimensões da rede,
método de integração) e o comportamento de avaliação (tamanho do lote
na avaliação, opção de utilizar o método adjunto).

## Observações

* Os códigos foram escritos para serem didáticos e de fácil
  modificação. Comentários e docstrings explicam o papel de cada
  função e classe.
* O pacote `torchdiffeq` é obrigatório para a integração das ODEs
  durante o treino. Certifique‑se de instalá‑lo antes de executar os
  scripts.
* Os experimentos podem demandar tempo computacional significativo
  dependendo dos hiperparâmetros escolhidos. Para testes rápidos,
  reduza o número de trajetórias ou o número de épocas.