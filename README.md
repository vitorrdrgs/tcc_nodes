# TCC — Neural ODEs, operador de Koopman e identificação de campos vetoriais

Este repositório reúne o código de apoio do trabalho de conclusão de curso (TCC),
organizado em **três frentes**:

| Frente | Pasta(s) | O que faz |
| --- | --- | --- |
| **1. Neural ODEs e Koopman NODEs** | `src/`, `experiments/`, `documentation/` | Aprende o campo vetorial de sistemas clássicos (Lotka–Volterra e Van der Pol) com Neural ODEs e com Koopman NODEs, a partir de dados sintéticos. |
| **2. Aplicação em *car-following*** | `aplicacao_carros/` | Identifica, a partir de dados reais (highD / FollowNet), o campo vetorial que descreve a resposta longitudinal de um veículo seguidor. |
| **3. Koopman polinomial e "cirurgia" de campo vetorial** | `koopman_polinomial_cirurgia/` | Constrói campos polinomiais com um ciclo limite artificial e os reconstrói via Koopman/EDMD (ligação com o 16º problema de Hilbert). |

As frentes 2 e 3 são **notebooks independentes**, cada um com seu próprio
`requirements.txt`; a frente 1 usa os scripts e o pacote `src/`.

## Estrutura de pastas

```
tcc_nodes/
├── src/                          # Código-fonte reutilizável (frente 1)
│   ├── dynamic_systems.py        # Equações de Lotka–Volterra e Van der Pol
│   ├── data_generation.py        # Geração de dados sintéticos, divisão treino/val/teste, salvar/carregar
│   ├── models.py                 # Rede neural usada como campo vetorial (NeuralODEFunc)
│   ├── trainer.py                # Treino de Neural ODE com torchdiffeq
│   ├── evaluation.py             # Métricas e gráficos (séries, plano de fase, campo vetorial)
│   ├── koopman_models.py         # Koopman NODE: MLP, dinâmica linear no espaço latente (KoopmanNODE)
│   ├── koopman_trainer.py        # Treino do Koopman NODE
│   ├── koopman_evaluation.py     # Avaliação do Koopman NODE (inclui dinâmica latente)
│   ├── vector_field_trainer.py   # Regressão direta do campo vetorial (sem solver de EDO no treino)
│   └── utils.py                  # Semente e seleção de dispositivo
│
├── experiments/                  # Scripts de experimentos completos (frente 1)
│   ├── lotka_volterra.py         # Neural ODE em Lotka–Volterra
│   ├── van_der_pol.py            # Neural ODE em Van der Pol
│   ├── koopman_lotka_volterra.py # Koopman NODE em Lotka–Volterra
│   ├── koopman_van_der_pol.py    # Koopman NODE em Van der Pol
│   ├── generalization.py         # Generalização para condições iniciais não vistas
│   └── modelo_com_dados.py       # Regressão do campo a partir de um CSV (colunas x,y,dx,dy)
│
├── documentation/                # Explicações linha a linha dos módulos base
│   ├── data_generation.md
│   ├── dynamic_systems.md
│   ├── evaluation.md
│   ├── lotka_volterra.md
│   ├── models.md
│   ├── trainer.md
│   ├── utils.md
│   └── initial_conditions_main.png
│
├── aplicacao_carros/             # Frente 2: car-following com dados reais
│   ├── aplicacao_final_car_following.ipynb
│   └── requirements.txt
│
├── koopman_polinomial_cirurgia/  # Frente 3: Koopman polinomial + cirurgia de campo
│   ├── cirurgia_campo_vetorial.ipynb
│   ├── koopman_hilbert.ipynb
│   └── requirements.txt
│
├── requirements.txt              # Dependências da frente 1 (src/ e experiments/)
├── .gitignore
└── README.md                     # Este arquivo
```

As pastas `data/` e `results/` **não fazem parte do repositório**: são criadas durante
a execução (os scripts gravam em `../results/<data-hora>_<experimento>/`) e estão no
`.gitignore`. Os notebooks também geram saídas próprias, descritas nas seções abaixo.

> Os arquivos em `documentation/` cobrem os módulos base (`src/` sem a parte Koopman e
> o script `lotka_volterra.py`). Os módulos `koopman_*` e `vector_field_trainer.py`
> seguem a mesma estrutura dos equivalentes e ainda não têm documento próprio.

## Dependências

Cada frente tem seu próprio arquivo de dependências. Recomenda-se um ambiente virtual
separado para cada uma.

| Frente | Arquivo | Principais pacotes |
| --- | --- | --- |
| 1. NODEs | `requirements.txt` | `numpy`, `scipy`, `torch`, `torchdiffeq`, `matplotlib` |
| 2. Carros | `aplicacao_carros/requirements.txt` | `torch`, `numpy`, `pandas`, `scipy`, `matplotlib`, `requests`, `ipykernel` |
| 3. Cirurgia/Koopman | `koopman_polinomial_cirurgia/requirements.txt` | `numpy`, `scipy`, `pandas`, `sympy`, `matplotlib`, `ipympl`, `ipywidgets`, `ipykernel` |

Instalação (exemplo para a frente 1):

```bash
pip install -r requirements.txt
```

Para as outras frentes, rode o mesmo comando apontando para o `requirements.txt` da
respectiva pasta. Esses dois arquivos são listas completas de pacotes (saída de
`pip freeze`) com versões fixadas; se alguma versão não estiver disponível na sua
plataforma, instale os pacotes principais da tabela acima sem fixar a versão.

---

## Frente 1 — Neural ODEs e Koopman NODEs (`src/` + `experiments/`)

Todos os scripts devem ser executados de dentro de `experiments/`:

```bash
cd experiments
```

1. **Neural ODE em Lotka–Volterra**

   ```bash
   python lotka_volterra.py --num_trajectories 50 --n_points 10000 --epochs 3000 --plot
   ```

   Gera trajetórias sintéticas do sistema presa–predador, divide-as em
   treino/validação/teste, treina uma Neural ODE com uma MLP e salva os resultados em
   `../results/<data-hora>_lotka_volterra/`.

2. **Neural ODE em Van der Pol**

   ```bash
   python van_der_pol.py --num_trajectories 50 --n_points 10000 --mu 3.0 --epochs 3000 --plot
   ```

3. **Koopman NODE (Lotka–Volterra e Van der Pol)**

   ```bash
   python koopman_lotka_volterra.py --latent_dim 10 --epochs 2000
   python koopman_van_der_pol.py --mu 2.0 --epochs 2000
   ```

   O modelo aprende uma dinâmica **linear** em um espaço latente de dimensão
   `--latent_dim`, no espírito do operador de Koopman. Além das métricas e gráficos
   usuais, a avaliação inclui a dinâmica no espaço latente.

4. **Teste de generalização**

   Após treinar um modelo, avalie-o em condições iniciais fora do intervalo de treino:

   ```bash
   python generalization.py --system lotka_volterra \
       --model_path ../results/<data-hora>_lotka_volterra/lotka_volterra_model.pt \
       --x0_min 1.5 --x0_max 2.5 --y0_min 1.5 --y0_max 2.5 --plot --n_points 10000
   ```

5. **Regressão direta do campo a partir de um CSV**

   ```bash
   python modelo_com_dados.py --csv_path caminho/para/dados.csv --plot
   ```

   Lê pontos e derivadas de um CSV com colunas `x,y,dx,dy`, treina a rede por
   regressão supervisionada (`MSE(f_θ(x,y), F(x,y))`, sem solver de EDO no treino) e,
   depois, usa o campo aprendido dentro de uma Neural ODE para simular trajetórias.

### Personalização

Os scripts aceitam parâmetros para a geração de dados (número de trajetórias,
intervalo de tempo, pontos por trajetória, condições iniciais, parâmetros do sistema),
para o treino (tamanho do lote, épocas, taxa de aprendizagem, camadas e ativação da
rede, método de integração, *early stopping*) e para a avaliação (tamanho do lote,
método adjunto). Use `python <script>.py --help` para ver todas as opções.

---

## Frente 2 — Aplicação em *car-following* (`aplicacao_carros/`)

Notebook: `aplicacao_final_car_following.ipynb`.

Em vez de escolher uma equação e estimar seus parâmetros, o notebook pergunta **qual
classe flexível de campo vetorial identifica melhor, a partir de dados reais, a
resposta longitudinal observada em episódios de *car-following***. O estado é
`X = (s, v_F)` (espaçamento e velocidade do seguidor) e a velocidade do líder `v_L`
entra como controle exógeno: `Ẋ = F_θ(t, X, u)`.

- **Dados:** splits padrão highD preparados pelo FollowNet. O notebook baixa os
  arquivos `.npy` do Figshare automaticamente (é preciso ter internet na primeira
  execução) para `data_followNet/`.
- **Famílias de modelos comparadas:** `FreeControlled`, `FreeMLP`, `FreeAugmented`
  (com estado latente) e `FreePeriodicPolynomial`, com busca de arquitetura/ativação
  feita **somente na validação**.
- **Treino:** pré-treino local por derivadas (setas) seguido de *fine tuning* por
  trajetórias (*rollout*) com currículo de horizonte e *early stopping*.
- **Avaliação:** o conjunto de teste só é usado no final, com comparação pareada por
  episódio (RMSE, métricas de segurança/TTC, testes estatísticos, bootstrap), além da
  visualização do campo aprendido e de uma biblioteca de casos representativos.
- **Redescoberta cinemática:** a identidade `ṡ = v_L − v_F` não é imposta na perda;
  ela é verificada depois como teste de que o modelo a recuperou dos dados.
- **Saídas:** figuras em `figures_free_vector_fields/` e *checkpoints* dos modelos.
- **Hardware:** usa GPU (CUDA) quando disponível; o notebook também funciona em CPU,
  porém mais lentamente.

```bash
cd aplicacao_carros
pip install -r requirements.txt
jupyter lab aplicacao_final_car_following.ipynb
```

---

## Frente 3 — Koopman polinomial e cirurgia de campo vetorial (`koopman_polinomial_cirurgia/`)

Os dois notebooks formam um pipeline: o primeiro **gera os dados**, o segundo
**reconstrói o campo** a partir deles.

1. **`cirurgia_campo_vetorial.ipynb`** — constrói um campo híbrido a partir de um campo
   original (por padrão, um foco atrator com um ciclo limite repulsor em `r = 1`):
   - mantém o campo original na região externa;
   - aplica **inversão temporal + reflexão em `y`** na bola interna e conecta as duas
     regiões com uma transição suave (`smoothstep`);
   - cria um **ciclo limite interno exato**, de raio configurável (`R_FALSO`);
   - a região externa a amostrar é **desenhada livremente com o mouse** (modos
     `lasso`/`poligono`; `MODO_SELECAO` = `"interativo"`, `"arquivo"` ou
     `"demonstracao"`), o que exige `ipympl`/`ipywidgets`;
   - exporta em `saida_cirurgia_lasso/`: `original_esparso.csv`, `hibrido_esparso.csv`,
     `hibrido_completo.csv`, `ciclo_falso.csv` e `regiao_selecionada.json`.

2. **`koopman_hilbert.ipynb`** — lê `saida_cirurgia_lasso/hibrido_completo.csv` e
   reconstrói o campo vetorial como **polinômio** (dicionário de monômios de grau
   `D = 5`, por padrão) via formulação de Koopman/EDMD, com regressão *ridge*
   ponderada e robusta (Huber/IRLS), variante com *convex hull* e opção STLSQ. Ao final,
   mostra os polinômios obtidos (`sympy`), o campo reconstruído, *streamplots*,
   trajetórias para frente e para trás no tempo e o erro nos pontos de treino.

> **Ordem de execução:** rode `cirurgia_campo_vetorial.ipynb` primeiro. O
> `koopman_hilbert.ipynb` procura o CSV em `./saida_cirurgia_lasso/`, então ambos os
> notebooks devem ser executados a partir de `koopman_polinomial_cirurgia/`.

```bash
cd koopman_polinomial_cirurgia
pip install -r requirements.txt
jupyter lab
```

---

## Observações

* Os códigos foram escritos para serem didáticos e de fácil modificação; comentários
  e docstrings explicam o papel de cada função e classe.
* A frente 1 depende de `torchdiffeq` para integrar as EDOs durante o treino;
  instale-o antes de executar os scripts.
* Os experimentos podem demandar tempo computacional significativo conforme os
  hiperparâmetros. Para testes rápidos, reduza o número de trajetórias ou de épocas.
* `data/`, `results/`, `venv/` e `__pycache__/` estão no `.gitignore`. Os diretórios
  gerados pelos notebooks (`data_followNet/`, `figures_free_vector_fields/` e
  `saida_cirurgia_lasso/`) não estão listados lá.
