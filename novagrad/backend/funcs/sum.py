from ..backend import Backend
from ..array import Array
from ..function import Function
from .utils import reshape_sum_backward
from .sumTo_broadcastTo import broadcast_to

class Sum(Function):
    def __init__(self, axis, keepdims):
        self.axis = axis
        self.keepdims  = keepdims

    def forward(self, x):
        self.x_shape = x.shape
        y = x.sum(axis=self.axis, keepdims=self.keepdims)
        return y

    def backward(self, gy):
        gy = reshape_sum_backward(gy, self.x_shape, self.axis, self.keepdims)
        gx = broadcast_to(gy, self.x_shape)
        return gx


def sum(x, axis=None, keepdims=False):
    return Sum(axis, keepdims)(x)