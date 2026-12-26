from ...backend import Backend
from ...array import Array
from ...function import Function

class Csch(Function):
    def forward(self, x):
        y = 1 / self.Be.be.sinh(x)
        return y

    def backward(self, gy):
        from .coth import coth
        x, = self.inputs
        gx = gy * (-csch(x) * coth(x))
        return gx

def csch(x):
    return Csch()(x)