from ...backend import Backend
from ...array import Array
from ...function import Function, as_array
from ..sumTo_broadcastTo import sum_to

class Mul(Function):
    def forward(self, x0, x1): #type:ignore
        y = x0 * x1
        return y

    def backward(self, gy): #type:ignore
        x0, x1 = self.inputs # 부모 클래스에서 가져옴. 얘네들은 Array객체
        gx0 = gy * x1 # gy도 Array 객체일거라 같은 Array 객체끼리의 연산임
        gx1 = gy * x0
        if x0.shape != x1.shape:
            gx0 = sum_to(gx0, x0.shape)
            gx1 = sum_to(gx1, x1.shape)
        return gx0, gx1

def mul(x0, x1):
    x1 = as_array(x1)
    return Mul()(x0, x1)