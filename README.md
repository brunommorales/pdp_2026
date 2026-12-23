# pdp_2026

Código para medir **quanta energia, tempo e qualidade clínica** custa treinar um classificador
de retinopatia diabética em GPUs NVIDIA. Comparamos sete formas de treinar o mesmo problema,
de 1 a 8 GPUs, e registramos a energia gasta pelas GPUs em cada época.

Todas as abordagens passam pelo mesmo motor de treino. Mudam só o modelo, o framework e as
otimizações de execução. Assim, uma diferença de energia vem da decisão testada, e não de
detalhes de implementação.

## As sete abordagens

| Abordagem | Framework | Modelo | Precisão | Execução |
|---|---|---|---|---|
| `pytorch_base` | PyTorch | InceptionV3 | FP32 (TF32) | eager |
| `pytorch_opt` | PyTorch | InceptionV3 | BF16 | `torch.compile` + channels_last |
| `tensorflow_base` | TensorFlow | InceptionV3 | FP32 (TF32) | sem XLA |
| `tensorflow_opt` | TensorFlow | InceptionV3 | BF16 | XLA |
| `hybrid` | PyTorch | CvT-13 | FP32 (TF32) | eager |
| `hybrid_opt` | PyTorch | CvT-13 + redução de tokens | BF16 | `torch.compile` |
| `retfound_green` | PyTorch | RETFound-Green (ViT-S/14, 392 px) | BF16 | eager |

Todas seguem a mesma receita (`approaches/_common.env`): 200 épocas, lote de 96 imagens por
GPU, AdamW, warmup seguido de cosseno e o mesmo aumento de dados.

## Versões

| Tag | Conteúdo |
|---|---|
| `v2.0-pdp` | código da v2, o mesmo que está na `main` |
| `v1.1-pos-dissertacao` | código antigo (v1) com as correções feitas depois da bateria |
| `v1.0-dissertacao` | código antigo (v1) como rodou na bateria da dissertação |

Para usar uma versão antiga: `git checkout v1.0-dissertacao`.

## Arquivos principais

| Caminho | Para que serve |
|---|---|
| `engine/train_pt.py`, `engine/train_tf.py` | o motor de treino, em PyTorch e em TensorFlow |
| `engine/common.py` | argumentos, amostrador, escalonador de LR e métricas dos dois motores |
| `engine/data_cache.py` | lê os TFRecords e decodifica as imagens uma única vez por nó |
| `engine/gpu_energy.py` | mede energia e utilização das GPUs (contador NVML) |
| `engine/models_pt.py`, `engine/cvt.py` | modelos PyTorch: InceptionV3, CvT-13 (com redução de tokens) e RETFound-Green |
| `approaches/*.env` | a receita de cada abordagem |
| `run_v2.srm` | job Slurm que treina uma célula (abordagem × dataset × número de GPUs) |
| `submit_v2.sh` | submete várias células de uma vez |
| `tools/incontainer.sh` | roda qualquer comando dentro do container, com as mesmas pastas do job |
| `tools/preparo_dados/` | transforma imagens e rótulos em TFRecords |
| `analise/` | relatórios de energia até atingir a meta clínica |
| `cruzado/` | treina num dataset e testa no outro |
| `xai/` | mapas de explicabilidade (Grad-CAM) |
| `tests/` | testes do motor e diagnósticos de hardware |
| `baterias/`, `run_b*.sh` | automação das baterias completas no nosso cluster (SDumont) |

## Organizando as pastas

O código espera morar numa pasta chamada **`v2`**, dentro de uma pasta de projeto que também
guarda os dados, os containers e os pesos. Por isso, clone assim:

```bash
mkdir hcpa && cd hcpa
git clone https://github.com/brunommorales/pdp_2026.git v2
mkdir -p data containers/$(uname -m) weights_cache logs
```

No fim, a pasta do projeto fica assim:

```
hcpa/                          ← pasta do projeto: rode tudo daqui
├── v2/                        ← este repositório
├── data/
│   └── meu_dataset/           ← TFRecords de cada dataset (veja abaixo)
├── containers/<arquitetura>/  ← x86_64 ou aarch64
│   ├── hcpa-pt.sif            ← container PyTorch
│   ├── hcpa-tf.sif            ← container TensorFlow
│   ├── site-pt/  site-tf/     ← pacotes Python extras (entram no PYTHONPATH)
│   └── ldextra/               ← libcuda para o Triton (pode ficar vazia)
├── weights_cache/             ← pesos pré-treinados (o treino roda sem internet)
├── retfound_green/weights/    ← checkpoint do RETFound-Green
└── logs/
```

## O que você precisa

- **GPU NVIDIA**, **Singularity/Apptainer** e, para os jobs, **Slurm**.
- **Containers**: usamos as imagens NGC da NVIDIA de PyTorch e de TensorFlow, salvas como
  `hcpa-pt.sif` e `hcpa-tf.sif`. Os pacotes que não vêm nelas ficam em `site-pt/` e `site-tf/`.
  Por exemplo:

  ```bash
  pip install --target containers/$(uname -m)/site-pt timm tfrecord scikit-learn nvidia-ml-py
  pip install --target containers/$(uname -m)/site-tf tf_keras tfrecord scikit-learn nvidia-ml-py
  ```

- **Pesos pré-treinados**. O treino roda offline, então os pesos precisam estar no disco antes:

  | Onde | O quê | Usado por |
  |---|---|---|
  | `weights_cache/hf/` | cache do Hugging Face com `inception_v3.tf_in1k` (timm) | `pytorch_*` |
  | `weights_cache/keras/` | InceptionV3 ImageNet do Keras | `tensorflow_*` |
  | `weights_cache/cvt/cvt-13-384-22k/pytorch_model.bin` | CvT-13 (`microsoft/cvt-13-384-22k`) | `hybrid*` |
  | `retfound_green/weights/retfoundgreen_statedict.pth` | RETFound-Green | `retfound_green` |

  Os dois primeiros se preenchem sozinhos na primeira vez que o modelo é carregado com
  internet, com `HF_HOME=weights_cache/hf` e `KERAS_HOME=weights_cache/keras`.

## Usando um dataset público

O motor não tem nada fixo sobre um dataset. Ele lê qualquer pasta dentro de `data/` que siga o
formato abaixo, e o nome da pasta vira o nome do dataset (`DATASET=meu_dataset`).

### O formato

```
data/meu_dataset/
├── train00-100.tfrec   train00-100.tfrec.idx
├── train01-100.tfrec   train01-100.tfrec.idx
├── ...
├── val00-100.tfrec     val00-100.tfrec.idx
└── test00-100.tfrec    test00-100.tfrec.idx
```

- Os nomes começam com `train`, `val` (ou `valid`) e `test`. Os três conjuntos são obrigatórios:
  a validação escolhe o limiar e o teste fica intocado até o fim.
- Cada `.tfrec` tem ao lado o seu índice `.tfrec.idx`.
- Cada registro guarda a imagem em JPEG no campo `imagem` e o rótulo em `retinopatia`:
  **0** = sem retinopatia referenciável (graus 0 e 1), **1** = referenciável (graus 2 a 4).
  O campo `image_name` é opcional e aparece nos arquivos de escores.
- As imagens já vêm recortadas no fundo de olho e quadradas (usamos 299 × 299). O motor
  redimensiona para o tamanho de cada modelo.

### Do zero, em três passos

Os três scripts usados aqui são Python puro: não precisam de GPU nem de TensorFlow.

1. **Prepare as imagens.** Recorte o fundo de olho, centralize, redimensione para 299 × 299 e
   salve tudo como JPEG numa pasta. Na mesma pasta, crie um `manifest.csv`:

   ```csv
   imagem,retinopatia,grupo
   10_left.jpeg,0,10
   10_right.jpeg,1,10
   ```

   `grupo` identifica o paciente, para que os dois olhos da mesma pessoa caiam no mesmo
   conjunto. Se o dataset não tiver identificador de paciente, repita o nome da imagem.

2. **Divida em treino, validação e teste**, por paciente e mantendo a proporção de positivos:

   ```bash
   python3 v2/tools/preparo_dados/split_manifest.py \
       --manifest imagens/manifest.csv --out imagens --ratios 0.591,0.104,0.304 --seed 42
   ```

   Isso grava `labels_train.csv`, `labels_val.csv` e `labels_test.csv`. Se o dataset já tem
   uma divisão oficial (o DDR tem), pule este passo e escreva esses três arquivos você mesmo,
   com as colunas `imagem,retinopatia`.

3. **Gere os TFRecords** direto na pasta de dados e confira os índices:

   ```bash
   python3 v2/tools/preparo_dados/build_tfrec_from_csv.py --images imagens --out data/meu_dataset
   python3 v2/tools/preparo_dados/make_tfrec_idx.py --dir data/meu_dataset --check
   ```

Pronto: é só usar `DATASET=meu_dataset` nos comandos abaixo.

`prepare_eyepacs_dataset.py` e `build_ddr_dataset.py` são os scripts que usamos para o
EyePACS e o DDR. Eles dependem de uma função de recorte (`resize_and_center_fundus`) que não
está neste repositório. Use-os como referência para o passo 1.

## Rodando

Todos os comandos partem da pasta do projeto (`hcpa/`).

### Teste rápido, sem Slurm

`tools/incontainer.sh` abre o container com as mesmas pastas que o job usa
(`/v2` = código, `/data` = `data/`, `/w` = `weights_cache/`):

```bash
# confere o motor numa GPU
v2/tools/incontainer.sh pt python3 /v2/tests/test_engine.py

# treino curto do pytorch_opt: 2 épocas de 20 passos
source v2/approaches/_common.env && source v2/approaches/pytorch_opt.env
v2/tools/incontainer.sh pt python3 /v2/engine/train_pt.py \
    --approach pytorch_opt --data_dir /data/meu_dataset --dataset meu_dataset \
    --results_dir /v2/results/teste/run_0 --epochs 2 --max_steps 20 "${ENGINE_ARGS[@]}"
```

Para outra abordagem PyTorch, troque `pytorch_opt` nas duas linhas. As abordagens TensorFlow
rodam pelo job abaixo, que lança um processo por GPU com `engine/tf_launch.py`.

### Um job no Slurm

`run_v2.srm` treina uma célula inteira. Ele copia o dataset para o disco local do nó, mede a
energia e grava tudo em `v2/results/`.

```bash
sbatch --nodes=1 --ntasks-per-node=1 --gpus-per-node=1 --cpus-per-gpu=12 --time=06:00:00 \
    --export=ALL,PROJECT_DIR=$PWD,APPROACH=pytorch_opt,DATASET=meu_dataset,NGPUS=1,HCPA_MIN_POWER_LIMIT=0 \
    v2/run_v2.srm
```

Variáveis que você pode passar no `--export`:

| Variável | Padrão | O que faz |
|---|---|---|
| `APPROACH` | (obrigatória) | uma das sete abordagens |
| `DATASET` | `all-tfrec-v2` | nome da pasta em `data/` |
| `NGPUS` | `1` | total de GPUs; com mais de um nó, divide igualmente entre eles |
| `EPOCHS` | `200` | número de épocas |
| `RUN_START`, `RUN_END` | `0`, `0` | quais execuções rodar (`run_0`, `run_1`, ...) |
| `BASE_SEED` | `42` | a semente de cada execução é `BASE_SEED + número da execução` |
| `SEEDS_FILE` | (vazio) | arquivo com uma semente por linha, no lugar de `BASE_SEED` |
| `LR_SCALE` | `sqrt` | como o LR cresce com o número de GPUs: `sqrt`, `linear` ou `none` |
| `EXTRA_ARGS` | (vazio) | argumentos extras do motor, como `"--max_steps 20"` |
| `TAG_SUFFIX` | (vazio) | separa um experimento avulso numa pasta própria |
| `HCPA_MIN_POWER_LIMIT` | `300` | o job recusa GPUs com limite de potência abaixo disso (W). Use `0` em GPUs menores |

Bom saber:

- O job precisa de espaço livre no disco local do nó (`$SLURM_TMPDIR` ou `/tmp`): cerca de
  11 vezes o tamanho do dataset, mais 4 GB.
- Uma execução que já terminou é pulada. Dá para ressubmeter sem medo de duplicar.
- `submit_v2.sh` submete várias abordagens de uma vez, mas está configurado para o SDumont
  (partições `ict-gh200`/`ict-h100` e conta `avalgpu`). Em outro cluster, ajuste essas linhas.
- `run_b*.sh` e `baterias/` automatizam as baterias completas no SDumont.

## Onde ficam os resultados

Cada execução fica em `v2/results/<abordagem>/<gpu>_<N>gpu_<dataset>/run_<k>/`:

- `<modelo>-<k>.csv`: uma linha por época, com tempo, energia e potência de treino e de
  validação, AUC, sensibilidade e especificidade. A última linha (`final_test`) traz o
  teste e a energia da execução inteira;
- `run_meta.json` e `node_meta_node*.json`: configuração, GPUs, limite de potência e potência ociosa;
- `scores_test.csv` e `scores_val_best.csv`: o escore de cada imagem;
- `lr_steps.csv`, `args.txt` e `engine_snapshot.tgz`, com o código que de fato rodou.

Para gerar os relatórios de energia até a meta clínica a partir de `v2/results`:

```bash
v2/tools/incontainer.sh pt python3 /v2/analise/relatorio.py --testes
```

A saída vai para `v2/analise/saida_testes/`. A análise conhece os nossos dois datasets
(`all-tfrec-v2` = HCPA e `ddr_eyepacs` = DDR). Para usar outro, acrescente-o nos
dicionários `DS` e `ALVO_POR_DATASET` de `analise/dados.py`.
