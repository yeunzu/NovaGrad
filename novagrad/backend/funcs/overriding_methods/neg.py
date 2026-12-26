from ...backend import Backend
from ...array import Array
from ...function import Function, as_array
from ..sumTo_broadcastTo import sum_to

class Neg(Function):
    def forward(self, x): #type:ignore
        return -x

    def backward(self, gy): #type:ignore
        return -gy

def neg(x):
    return Neg()(x)