from ..backend import Backend
from ..array import Array
from ..function import Function
from .sumTo_broadcastTo import sum_to

class Multiply(Function):
    def forward(self, a, b):
        y = self.Be.be.multiply(a, b)
        return y

    def backward(self, gy):
        # TODO: 원소곱 연산 역전파 이게 구현이 맞는지 테스트 필요.
        a, b, = self.inputs
        da = multiply(gy, b)
        db = multiply(gy, a)

        # 브로드케스트 대응
        if a.shape != da.shape:
            da = sum_to(da, a.shape)
        if b.shape != db.shape:
            db = sum_to(db, b.shape)
        return da, db


def multiply(a, b):
    return Multiply()(a, b)
