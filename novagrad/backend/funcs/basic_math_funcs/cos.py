from ...backend import Backend
from ...array import Array
from ...function import Function

class Cos(Function):
    def forward(self, x):
        y = self.Be.be.cos(x)
        return y

    def backward(self, gy):
        from .sin import sin
        x, = self.inputs
        gx = gy * -sin(x)
        return gx


def cos(x):
    return Cos()(x)