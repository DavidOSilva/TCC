# Segmentação de manchas de óleo em imagens SAR

Projeto de pesquisa para segmentar manchas de óleo em imagens SAR do conjunto Trujillo–Acatitla. O repositório reúne carregadores de dados, implementações de modelos de segmentação, treinamento com validação cruzada e ferramentas de avaliação e visualização. O fluxo de trabalho principal está nos notebooks.

## Conteúdo

- `data/`: leitura de imagens e máscaras GeoTIFF em patches e aumento de dados.
- `models/`: adaptadores para U-Net e SegFormer com diferentes bibliotecas.
- `trainer/`: laço de treinamento, early stopping e métricas binárias.
- `utils/`: avaliação, validação cruzada e visualizações.
- `notebooks/training.ipynb`: configuração e execução do treinamento e avaliação.
- `notebooks/plotting.ipynb`: geração de gráficos e comparação de predições.
- `notebooks/statistics.ipynb`: estatísticas do conjunto de dados.
- `notebooks/sandbox.ipynb`: experimentos e análises exploratórias.

## Requisitos

Use Python com Jupyter e instale as bibliotecas importadas pelos notebooks e módulos. Entre as dependências centrais estão PyTorch, torchvision, MONAI, segmentation-models-pytorch, Rasterio, NumPy, scikit-learn, Matplotlib e tqdm. As versões devem ser compatíveis com o ambiente de hardware (CPU ou CUDA) usado no treinamento.

Este repositório ainda não define um ambiente reproduzível em `requirements.txt`, `pyproject.toml` ou Conda. Para executar o projeto, configure essas dependências no ambiente local antes de abrir os notebooks.

## Dados

Os dados não são versionados aqui. O carregador espera, para cada diretório raiz, a seguinte estrutura:

```text
<raiz>/
├── Images/
│   ├── No oil/*.tif
│   ├── Oil/*.tif
│   └── Lookalike/*.tif
└── Mask/
    ├── No oil/*.tif
    ├── Oil/*.tif
    └── Lookalike/*.tif
```

Cada imagem deve ter uma máscara correspondente com o mesmo prefixo de nome. O notebook de treinamento configura os caminhos em `ROOT_PATHS`; atualize essa lista para os diretórios disponíveis na sua máquina. Os caminhos absolutos atualmente gravados nos notebooks são específicos de um ambiente e servem apenas como referência.

O `TrujilloDataset` divide as imagens em patches (`patchSize`) e redimensiona cada patch (`resamplingSize`). Por padrão, lê as duas bandas SAR (`VH` e `VV`), sem normalização; essas opções podem ser ajustadas na inicialização do dataset.

## Executar o fluxo principal

1. Configure o ambiente Python e instale as dependências necessárias.
2. Disponibilize os dados na estrutura descrita acima e ajuste `ROOT_PATHS` em `notebooks/training.ipynb`.
3. Abra o notebook a partir da raiz do repositório para que os imports (`data`, `models`, `trainer` e `utils`) sejam resolvidos.
4. Revise os parâmetros no início do notebook, como `K_FOLDS`, `BATCH_SIZE`, `PATCH_SIZE`, `RESAMPLING_SIZE`, modelo e semente aleatória.
5. Execute as células na ordem. O notebook treina os folds, salva checkpoints e logs em `checkpoints/`, resume os resultados e avalia o melhor fold no conjunto de teste.
6. Use `notebooks/plotting.ipynb` para visualizar resultados e predições. Ajuste também nele os caminhos de checkpoints e dados quando necessário.

O treinamento pode exigir bastante memória e uma GPU compatível com CUDA. Para uma execução em CPU, revise no notebook as configurações de dispositivo e o número de workers.

## Artefatos gerados

Treinamentos criam checkpoints `.pth`, logs e gráficos. Esses arquivos ficam em `checkpoints/` e são ignorados pelo Git por serem artefatos locais, potencialmente grandes. Resultados auxiliares podem ser gravados em `outputs/`, também ignorado.

## Estado do projeto

Este é um repositório de pesquisa orientado a notebooks. Os notebooks contêm experimentos e saídas salvas; confira os parâmetros e caminhos de cada execução antes de reutilizá-los.
