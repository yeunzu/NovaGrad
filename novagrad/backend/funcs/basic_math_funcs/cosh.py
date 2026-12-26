from ...backend import Backend
from ...array import Array
from ...function import Function

class Cosh(Function):
    def forward(self, x):
        y = self.Be.be.cosh(x)
        return y

    def backward(self, gy):
        from .sinh import sinh
        x, = self.inputs
        gx = gy * sinh(x)
        return gx

def cosh(x):
    return Cosh()(x)