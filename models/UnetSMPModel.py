import segmentation_models_pytorch as smp

class UNetSMPModel:
    def __init__(self,
                    encoder_name="tu-resnetv2_50x1_bit.goog_in21k", #resnet50, efficientnet-b5
                    encoder_weights=True, #'imagenet'
                    in_channels=2,
                    classes=1,
                    encoder_depth=5,
                    decoder_channels = (256, 128, 64, 32, 16),
                    decoder_use_batchnorm=True,
                    decoder_attention_type=None, #'scse'
                    aux_params=None,
    ):
        
        self.params = {
            "encoder_name": encoder_name,
            "encoder_weights": encoder_weights,
            "in_channels": in_channels,
            "classes": classes,
            "encoder_depth": encoder_depth,
            "decoder_channels": decoder_channels,
            "decoder_use_batchnorm": decoder_use_batchnorm,
            "decoder_attention_type": decoder_attention_type,
            "aux_params": aux_params
        }

    def getModel(self): return smp.Unet(**self.params)