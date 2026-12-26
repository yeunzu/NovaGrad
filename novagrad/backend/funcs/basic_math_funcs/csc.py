from ...backend import Backend
from ...array import Array
from ...function import Function

class Csc(Function):
    def forward(self, x):
        y = 1 / self.Be.be.sin(x)
        return y

    def backward(self, gy):
        from .cot import cot
        x, = self.inputs
        gx = gy * (-csc(x) * cot(x))
        return gx

def csc(x):
    return Csc()(x)
