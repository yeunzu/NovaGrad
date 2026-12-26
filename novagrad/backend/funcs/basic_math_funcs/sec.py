from ...backend import Backend
from ...array import Array
from ...function import Function

class Sec(Function):
    def forward(self, x):
        y = 1 / self.Be.be.cos(x)
        return y

    def backward(self, gy):
        from .tan import tan
        x, = self.inputs
        gx = gy * (sec(x) * tan(x))
        return gx

def sec(x):
    return Sec()(x)