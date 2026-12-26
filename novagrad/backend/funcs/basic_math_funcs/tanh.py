from ...backend import Backend
from ...array import Array
from ...function import Function

class Tanh(Function):
    def forward(self, x):
        y = self.Be.be.tanh(x)
        return y

    def backward(self, gy):
        from .sech import sech
        x, = self.inputs
        gx = gy * sech(x)
        return gx

def tanh(x):
    return Tanh()(x)