import segmentation_models_pytorch as smp

class UNetSMPModel:
    def __init__(self,
                    encoder_name='efficientnet-b5', #resnet50
                    encoder_weights='imagenet',
                    in_channels=2,
                    classes=1,
                    encoder_depth=4,
                    decoder_channels = (128, 64, 32, 16),
                    decoder_use_batchnorm=True,
                    decoder_attention_type=None, #'scse'
                    aux_params=None,
    ):
        
        # self.config = {
        #     "MODEL_ARCH": "Unet",
        #     "ENCODER": encoder_name,
        #     "ENCODER_WEIGHTS": encoder_weights,
        #     "IN_CHANNELS": in_channels,
        #     "CLASSES": classes,
        #     "ENCODER_DEPTH": encoder_depth,
        #     "DECODER_CHANNELS": decoder_channels,
        #     "DECODER_USE_BATCHNORM": decoder_use_batchnorm,
        #     # "ACTIVATION": activation,
        #     # "AUX_PARAMS": aux_params
        # }
        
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
    
    # def freezeEncoderInitialLayers(self):
    #     for name, param in self.model.encoder.named_parameters():
    #         if any(layer in name for layer in ["conv1", "bn1", "layer1"]): param.requires_grad = False
    #         else: param.requires_grad = True