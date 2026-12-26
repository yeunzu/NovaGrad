from ...backend import Backend
from ...array import Array
from ...function import Function

class Tan(Function):
    def forward(self, x):
        y = self.Be.be.tan(x)
        return y

    def backward(self, gy):
        from .cos import cos
        x, = self.inputs
        gx = gy * 1/(cos(x)**2) # d/dx tan(x) = 1/(cos(x)^2)
        return gx

def tan(x):
    return Tan()(x)