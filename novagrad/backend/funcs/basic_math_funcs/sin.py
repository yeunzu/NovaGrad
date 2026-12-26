from ...backend import Backend
from ...array import Array
from ...function import Function

class Sin(Function):
    def forward(self, x):
        y = self.Be.be.sin(x)
        return y

    def backward(self, gy):
        from .cos import cos
        x, = self.inputs
        gx = gy * cos(x)
        return gx


def sin(x):
    return Sin()(x)