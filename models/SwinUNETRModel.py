from monai.networks.nets import SwinUNETR

class SwinUNETRModel:
    """
    Wrapper para o SwinUNETR do MONAI.
 
    Arquitetura baseada em Swin Transformer para segmentação volumétrica
    (3-D por padrão) ou 2-D quando spatial_dims=2.
 
    Ref: Hatamizadeh et al., "Swin UNETR: Swin Transformers for Semantic
    Segmentation of Brain Tumors in MRI Images"
    https://arxiv.org/abs/2201.01266
 
    Parâmetros principais
    ----------------------
    img_size : int | tuple[int, ...]
        Tamanho espacial da entrada. Ex.: (128, 128, 128) para 3-D ou
        (512, 512) para 2-D. Deve ser divisível por 32.
    in_channels : int
        Canais de entrada (ex.: 4 para MRI multi-modal).
    out_channels : int
        Número de classes de saída.
    depths : tuple[int, ...]
        Número de blocos Swin por estágio do encoder (padrão (2,2,2,2)).
    num_heads : tuple[int, ...]
        Número de cabeças de atenção por estágio (padrão (3,6,12,24)).
    feature_size : int
        Dimensão do embedding base; duplica a cada estágio (padrão 24).
    norm_name : str
        Normalização: 'instance' (padrão) ou 'batch'.
    drop_rate : float
        Dropout nas projeções MLP (padrão 0.0).
    attn_drop_rate : float
        Dropout na atenção (padrão 0.0).
    dropout_path_rate : float
        Stochastic depth rate (padrão 0.0).
    normalize : bool
        Normaliza os patches de entrada (padrão True).
    use_checkpoint : bool
        Gradient checkpointing para economizar memória (padrão False).
    spatial_dims : int
        2 para segmentação 2-D, 3 para volumétrica (padrão 3).
    downsample : str
        Método de downsampling: 'merging' ou 'mergingv2' (padrão 'merging').
    use_v2 : bool
        Usar variante SwinUNETR v2 com blocos residuais adicionais
        (padrão False).
    """
 
    def __init__(
        self,
        img_size=(512, 512),
        in_channels: int = 2,
        out_channels: int = 1,
        
        spatial_dims: int = 2,                 # 2 para 2-D, 3 para volumétrico
        
        feature_size: int = 24,
        depths: tuple = (2, 2, 2, 2),
        num_heads: tuple = (3, 6, 12, 24),
        
        norm_name: str = "instance",           # 'instance' ou 'batch'
        
        drop_rate: float = 0.15,
        attn_drop_rate: float = 0.15,
        dropout_path_rate: float = 0.15,
        
        normalize: bool = True,
        use_checkpoint: bool = False,
        
        downsample: str = "merging",           # 'merging' ou 'mergingv2'
        use_v2: bool = False,
    ):
        self.params = {
            "img_size": img_size,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "depths": depths,
            "num_heads": num_heads,
            "feature_size": feature_size,
            "norm_name": norm_name,
            "drop_rate": drop_rate,
            "attn_drop_rate": attn_drop_rate,
            "dropout_path_rate": dropout_path_rate,
            "normalize": normalize,
            "use_checkpoint": use_checkpoint,
            "spatial_dims": spatial_dims,
            "downsample": downsample,
            "use_v2": use_v2,
        }
 
    def getModel(self):
        return SwinUNETR(**self.params)