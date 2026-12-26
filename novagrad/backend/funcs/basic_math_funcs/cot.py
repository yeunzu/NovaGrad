from ...backend import Backend
from ...array import Array
from ...function import Function

class Cot(Function):
    def forward(self, x):
        y = 1 / self.Be.be.tan(x)
        return y

    def backward(self, gy):
        from .csc import csc
        x, = self.inputs
        gx = gy * (-(csc(x)*2))
        return gx

def cot(x):
    return Cot()(x)