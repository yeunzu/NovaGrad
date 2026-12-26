from .backend import Backend
from .array import Array
import weakref

def as_array(x):
    '''
    객체가 Array객체가 아니면 Backend를 통해 Array로 만듦
    '''
    if not isinstance(x, Array):
        be = Backend()
        return be.array(x)
    return x

def as_variable(obj):
    '''
    객체가 Array객체가 아니면 Array로 씌움
    '''
    if isinstance(obj, Array):
        return obj
    return Array(obj)

class Function:
    Be: Backend
    def __call__(self, *inputs):
        inputs = [as_variable(x) for x in inputs]

        xs = [x.data for x in inputs]
        ys = self.forward(*xs)
        if not isinstance(ys, tuple):
            ys = (ys,)
        outputs = [as_array(y) for y in ys]
        from ._config import Config # 순환임포트 방지
        if Config.enable_backprop: # 역전파 활성화 시
            self.generation = max([x.generation for x in inputs]) # 입력 중 가장 큰 것의 세대수를 취함
            for output in outputs:
                output.set_creator(self)
            self.inputs = inputs
            self.outputs = [weakref.ref(output) for output in outputs]

        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, xs):
        raise NotImplementedError()

    def backward(self, gys):
        raise NotImplementedError()