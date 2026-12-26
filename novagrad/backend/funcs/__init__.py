

from ..array import Array
from ..backend import Backend

def as_array(x):
    if not isinstance(x, Array):
        return Backend.array(x)
class Function:
    def __call__(self, *inputs):
        inputs = [as_array(x) for x in inputs]
        # 순전파 (메인 처리)
        xs = [x.data for x in inputs] # type: ignore
        ys = self.forward(*xs)
        if not isinstance(ys, tuple):
            ys = (ys, )
        outputs = [Array(as_array(y)) for y in ys]


        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, x):
        raise NotImplementedError()

    def backward(self, gy):
        raise NotImplementedError()