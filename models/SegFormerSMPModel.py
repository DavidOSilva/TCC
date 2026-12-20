import segmentation_models_pytorch as smp

class SegFormerSMPModel:
 
    def __init__(
        self,
        encoder_name: str = "mit_b1", #mit_b3
        encoder_depth: int = 5,
        encoder_weights: str = None, #None, 'imagenet'
        decoder_segmentation_channels: int = 256,
        in_channels: int = 2,
        classes: int = 1,
        activation=None,                       # None, 'sigmoid', 'softmax2d'
        upsampling: int = 4,
        aux_params=None,
    ):
        self.params = {
            "encoder_name": encoder_name,
            "encoder_depth": encoder_depth,
            "encoder_weights": encoder_weights,
            "decoder_segmentation_channels": decoder_segmentation_channels,
            "in_channels": in_channels,
            "classes": classes,
            "activation": activation,
            "upsampling": upsampling,
            "aux_params": aux_params,
        }
 
    def getModel(self):
        return smp.Segformer(**self.params)