from ...backend import Backend
from ...array import Array
from ...function import Function

class Sech(Function):
    def forward(self, x):
        y = 1 / self.Be.be.cosh(x)
        return y

    def backward(self, gy):
        from .tanh import tanh
        x, = self.inputs
        gx = gy * (-sech(x) * tanh(x))
        return gx

def sech(x):
    return Sech()(x)