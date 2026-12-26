from ..backend import Backend
from ..array import Array
from ..function import Function, as_variable
from ..funcs import utils


class SumTo(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, x): #type:ignore
        self.x_shape = x.shape
        y = utils.sum_to(x, self.shape)
        return y

    def backward(self, gy): #type:ignore
        gx = broadcast_to(gy, self.x_shape)
        return gx

def sum_to(x, shape):
    if x.shape == shape:
        return as_variable(x)
    return SumTo(shape)(x)


#====================

class BroadcastTo(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, x): #type:ignore
        self.x_shape = x.shape
        # xp = dezero.cuda.get_array_module(x) # 인수로 제공된 배열의 타입에 따라 np모듈 또는 cupy모듈을 전달.
        # y = xp.broadcast_to(x, self.x_shape) # 위에서 전달받은 모듈에서 제공하는 브로드케스트 메서드
        # 주석처리된 위 코드는 아래와 같이 고침. 모듈 추상화를 하려고 Backend를 만들어 쓰는거니 그걸 활용하게끔.
        y = self.Be.be.broadcast_to(x, self.shape) #type:ignore
        return y

    def backward(self, gy): #type:ignore
        gx = sum_to(gy, self.x_shape)
        return gx

def broadcast_to(x, shape):
    if x.shape == shape:
        return as_variable(x)
    return BroadcastTo(shape)(x)