from ..backend import Backend
from ..array import Array
from ..function import Function

class Matmul(Function):
    def forward(self, x, W):
        y = self.Be.be.matmul(x, W)
        return y

    def backward(self, gy):
        x, W = self.inputs
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        return gx, gW

def matmul(x, W):
    return Matmul()(x, W)