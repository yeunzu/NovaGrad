from ...backend import Backend
from ...array import Array
from ...function import Function

class Coth(Function):
    def forward(self, x):
        y = 1 / self.Be.be.tanh(x)
        return y

    def backward(self, gy):
        from .csch import csch
        x, = self.inputs
        gx = gy * (-(csch(x)**2))
        return gx

def coth(x):
    return Coth()(x)