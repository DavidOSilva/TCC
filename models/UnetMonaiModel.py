from monai.networks.nets import UNet

class UNetMonaiModel:
    def __init__(self,
                 spatial_dims=2,
                 in_channels=2,
                 out_channels=1,
                 channels=(16, 32, 64, 128, 256, 512, 1024),
                 strides=(2, 2, 2, 2, 2, 2),
                 kernel_size=3,
                 up_kernel_size=3,
                 num_res_units=0,
                 act='RELU',
                 norm='INSTANCE',
                 dropout=0.0,
                 bias=True):
        
        self.params = {
            "spatial_dims": spatial_dims,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "channels": channels,
            "strides": strides,
            "kernel_size": kernel_size,
            "up_kernel_size": up_kernel_size,
            "num_res_units": num_res_units,
            "act": act,
            "norm": norm,
            "dropout": dropout,
            "bias": bias
        }

    def getModel(self): return UNet(**self.params)