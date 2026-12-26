from ..backend import Backend
from ..array import Array
from ..function import Function

class Transpose(Function):
    def __init__(self, axes=None):
        self.axes = axes

    def forward(self, x):
        if self.Be._be_name == 'mlx':
            if self.axes == None:
                y = x.transpose() # mlx에서 mx객체.transpose(None)이면 런타임에러가 나서 별도로 처리
        else:
            y = x.transpose(self.axes)
        return y

    def backward(self, gy):
        if self.axes is None:
            return transpose(gy)

        axes_len = len(self.axes)
        inv_axes = tuple(self.Be.be.argsort([ax % axes_len for ax in self.axes]))
        return transpose(gy, inv_axes)

def trasnpose(x, axes=None):
    return Transpose(axes)(x)