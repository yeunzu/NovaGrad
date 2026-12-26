from ...backend import Backend
from ...array import Array
from ...function import Function, as_array
from ..sumTo_broadcastTo import sum_to, broadcast_to

class Add(Function):
    def forward(self, x0, x1): #type:ignore
        self.x0_shape, self.x1_shape = x0.shape, x1.shape
        y = x0 + x1
        return y

    def backward(self, gy): #type:ignore
        gx0, gx1 = gy, gy
        if self.x0_shape != self.x1_shape:
            gx0 = sum_to(gx0, self.x0_shape)
            gx1 = sum_to(gx1, self.x1_shape)
        return gx0, gx1

def add(x0, x1):
    x1 = as_array(x1)
    return Add()(x0, x1)