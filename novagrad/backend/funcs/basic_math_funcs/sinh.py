from ...backend import Backend
from ...array import Array
from ...function import Function

class Sinh(Function):
    def forward(self, x):
        y = self.Be.be.sinh(x)
        return y

    def backward(self, gy):
        from .cosh import cosh
        x, = self.inputs
        gx = gy * cosh(x)
        return gx

def sinh(x):
    return Sinh()(x)