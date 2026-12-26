from ..backend import Backend
from ..array import Array
from ..function import Function

class Exp(Function):
    def forward(self, x):
        y = self.Be.be.exp(x)
        return y

    def backward(self, gy):
        x, = self.inputs
        gx = gy * exp(x)
        return gx


def exp(x):
    return Exp()(x)