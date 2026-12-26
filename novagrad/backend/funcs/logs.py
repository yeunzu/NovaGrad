from ..backend import Backend
from ..array import Array
from ..function import Function
import math

# TODO: 로그함수는 0보다 큰 범위에서 정의되므로, 입력값 범위에 대한 검사 로직 추가 필요
# 추가로, 로그함수는 각 미분식이 수학적으로 맞는 식인지 검산 필요ㅌ 
class Log(Function):
    def forward(self, x):
        y = self.Be.be.log(x)
        return y

    def backward(self, gy):
        x, = self.inputs
        gx = gy * 1/x
        return gx

def log(x):
    return Log()(x)


class Log10(Function):
    def forward(self, x):
        y = self.Be.be.log10(x)
        return y

    def backward(self, gy):
        x, = self.inputs
        gx = gy * 1/(x*math.log(10))
        return gx

def log10(x):
    return Log10()(x)



class Log2(Function):
    def forward(self, x):
        y = self.Be.be.log2(x)
        return y

    def backward(self, gy):
        x, = self.inputs
        gx = gy * 1/(x*math.log(2))

def log2(x):
    return Log2()(x)