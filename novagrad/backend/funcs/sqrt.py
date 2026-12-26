from ..backend import Backend
from ..array import Array
from ..function import Function

class Sqrt(Function):
    def forward(self, x):
        y = self.Be.be.sqrt(x)
        return y

    def backward(self, gy):
        x, = self.inputs
        gx = gy * 1/(2*sqrt(x))
        return gx

def sqrt(x):
    return Sqrt()(x)