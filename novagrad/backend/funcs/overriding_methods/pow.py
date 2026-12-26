from ...backend import Backend
from ...array import Array
from ...function import Function, as_array
from ..sumTo_broadcastTo import sum_to

class Pow(Function):
    def __init__(self, c):
        self.c = c

    def forward(self, x): #type:ignore
        y = x**self.c
        return y

    def backward(self, gy): #type:ignore
        x, = self.inputs
        c = self.c
        gx = c * x ** (c-1) * gy # y=x^n -> dy/dx = n*x^(n-1)
        return gx

def pow(x, c):
    return Pow(c)(x)