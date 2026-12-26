from ..backend import Backend
from ..array import Array
from ..function import Function

class Reshape(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, x): # type:ignore # 인수는 아마 Array객체 하나 일 것.
        self.x_shape = x.shape
        y = self.Be.be.reshape(x, shape=self.shape) # Function에 지정된 Be에서, 현재 연산 백엔드 라이브러리(be)에 있는 reshape 메서드를 사용. 
        # 위에서 인수로 x.data가 아니라 x를 그대로 전달한 것은, 이미 날 것의 배열(mx.array/jnp.array/np.array)을 전달받았기 때문
        # 날 것을 전달받게 된 이유는 Function 클래스에서 xs = [x.data for x in inputs] 코드에서 x.data로 날 것을 추출하기 때문
        # 결국 날 것을 처리하기에 반환도 Array로 씌우지 않은 날 것을 반환
        return y

    def backward(self, gys):
        return reshape(gys, self.x_shape)


def reshape(x, shape):
    if x.shape == shape:
        from ..function import as_variable
        return as_variable(x)
    return Reshape(shape)(x)