from ..backend import Backend
from ._base_layer import BaseLayer

from ..optimizers._adam import Adam
from ..initializers._he import He

from ._conv import Conv
from ..activations.relu import Relu

class MyAttention:
    def __init__(
            self, filter_num, backend: Backend = None, 
            optimizer = Adam, learning_rate = 0.001, initializer = He, 
            **opt_params
    ):
        self.backend = backend
        self.learning_rate = learning_rate
        self.optimizer = optimizer(learning_rate=learning_rate, backend=self.backend, **opt_params)

        self.filter_num = filter_num

        params = initializer((1, filter_num), backend=self.backend) # (1, FN)
        params = self.backend.reshape(params, (filter_num, 1, 1)) # (FN, 1, 1)
        self.params = [params]


    def forward(self, x, target_axis, **kwargs):
        # (N, FN, H, W)
        _, _, H, W = x.shape
        params = self.backend.repeat(self.params[0], repeats=H, axis=1) # (FN, H, 1)
        params = self.backend.repeat(params, repeats=W, axis=2) # (FN, H, W)

        return self.backend.multiply(x, self.params[0])

    def backward(self, dout, **kwargs):
        N, _, _, _ = dout.reshape
        dout = self.backend.sum(dout, axis=3) # (N, FN, H, 1)
        dout = self.backend.sum(dout, axis=2) # (N, FN, 1, 1)
        dout = self.backend.sum(dout, axis=0) / N # (1, FN, 1, 1)
        dout = self.backend.reshape(dout, (self.filter_num, 1, 1)) # (FN, 1, 1)


class Recurrent_CNN(BaseLayer):
    def __init__(self, filter_num, filter_height, filter_width, stride=1, pad=1, 
                 backend: Backend = None, optimizer = Adam, learning_rate=0.001,  
                 initializer = He, **opt_params):
        super().__init__(backend, optimizer, learning_rate, **opt_params)

        self.h1 = None
        self.h2 = None
        self.c = None

        self.attention1

        self.conv1 = Conv(
            filter_num=filter_num, filter_channels=filter_num, filter_height=filter_height, filter_width=filter_width, 
            stride=stride, pad=pad, initializer=initializer, optimizer=optimizer, learning_rate=learning_rate, 
            backend=self.backend, **opt_params
        )
        self.relu1 = Relu(backend=self.backend)
        self.conv2 = Conv(
            filter_num=filter_num, filter_channels=filter_num, filter_height=filter_height, filter_width=filter_width, 
            stride=stride, pad=pad, initializer=initializer, optimizer=optimizer, learning_rate=learning_rate, 
            backend=self.backend, **opt_params
        )
        self.relu2 = Relu(backend=self.backend)


    