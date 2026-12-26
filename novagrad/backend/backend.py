from __future__ import annotations
from typing import TYPE_CHECKING, Any

import numpy as np
from random import randint

import weakref

# import contextlib
# from ._config import Config # 여기에 Config 임포트를 넣으면 순환임포트 문제 발생. 하여, 하단 Function 클래스의 메서드 내부에서 Config를 임포트.

try:
    import mlx.core as mx
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

_DTYPE_MAP = {
    'numpy': {
        'FP32': np.float32,
        'FP16': np.float16,
        'BF16': np.float32,  # numpy는 bf16 미지원 → fp32 fallback
        'INT32': np.int32,
        'INT64': np.int64,
        'INT8' : np.int8, 
        'UINT8' : np.uint8, 
        'UINT32' : np.uint32, 
    },
    'mlx': {
        'FP32': mx.float32       if MLX_AVAILABLE else None,  # type: ignore
        'FP16': mx.float16       if MLX_AVAILABLE else None,  # type: ignore
        'BF16': mx.bfloat16      if MLX_AVAILABLE else None,  # type: ignore
        'INT32': mx.int32        if MLX_AVAILABLE else None,  # type: ignore
        'INT64': mx.int64        if MLX_AVAILABLE else None,  # mlx는 int32까지만 지원, 주의 # type: ignore
        'INT8' : mx.int8         if MLX_AVAILABLE else None,  # type: ignore
        'UINT8' : mx.uint8       if MLX_AVAILABLE else None,  # type: ignore
        'UINT32' : mx.uint32     if MLX_AVAILABLE else None,  # type: ignore
    } if MLX_AVAILABLE else {},
    'jax': {
        'FP32': jnp.float32      if JAX_AVAILABLE else None,  # type: ignore
        'FP16': jnp.float16      if JAX_AVAILABLE else None,  # type: ignore
        'BF16': jnp.bfloat16     if JAX_AVAILABLE else None,  # type: ignore
        'INT32': jnp.int32       if JAX_AVAILABLE else None,  # type: ignore
        'INT64': jnp.int64       if JAX_AVAILABLE else None,  # type: ignore
        'INT8' : jnp.int8        if JAX_AVAILABLE else None,  # type: ignore
        'UINT8' : jnp.uint8      if JAX_AVAILABLE else None,  # type: ignore
        'UINT32' : jnp.uint32    if JAX_AVAILABLE else None,   # type: ignore
    } if JAX_AVAILABLE else {},
}


## ================================
## 본격적인 Backend 클래스 정의

# TODO: 수학 함수 연산에 필요한 것들 임포트 필요. 여기다 하던, Backend 메서드 안에 지연임포트 하던
if TYPE_CHECKING:
    from .array import Array
    from .function import Function


class Backend:

    # 클래스 변수 선언
    mx_status = MLX_AVAILABLE
    jx_status = JAX_AVAILABLE

    apple_status = None
    jax_status = None
    gpu_status = False
    tpu_status = False

    be = np # 기본값으로 np 넣어줌. None으로 두면 타입때문에 빨간줄 뜨는거 열받아서..
    _be_name = None

    jax_key = None # jax의 랜덤 시드키 관리
    recored_arrays = weakref.WeakSet() # 생성된 Array 객체들에 대한 약한 참조들 기록(내용물 추가 시 내용물은 약한참조로 추가, 내용물에 대한 강한참조 삭제시 자동삭제)
    
    def __init__(self):
        if self.mx_status:
            try:
                apple_device = mx.default_device() # type: ignore
                if apple_device.type == mx.DeviceType.gpu: # type: ignore
                    self.apple_status = True
            except Exception:
                pass

        if self.jx_status:
            try:
                jax_devices = jax.devices() # type: ignore
                for device in jax_devices:
                    platform = device.platform
                    if platform == 'tpu':
                        self.tpu_status = True
                    elif platform == 'gpu':
                        self.gpu_status = True

                # manage jax random seed
                start_seed = randint(0, 2**32 - 1)
                self.jax_key = jax.random.PRNGKey(start_seed) # type: ignore
            except Exception:
                pass

        if self.apple_status:
            self.be = mx  # type: ignore
            self._be_name = 'mlx'

        elif (self.tpu_status or self.gpu_status) and not(self.apple_status):
            self.be = jnp  # type: ignore
            self._be_name = 'jax'
        elif self.jx_status:
            self.be = jnp  # type: ignore
            self._be_name = 'jax'
        else:
            self.be = np
            self._be_name = 'numpy'

        # Array클래스와 Function클래스에 Backend 객체 자기자신 주입
        from .array import Array
        from .function import Function
        Array.Be = self
        Function.Be = self

    def _record_array(self, array):
        """
        Array 클래스의 __init__에서 호출되어, 
        생성된 Array 객체들을 기록해두는 곳.
        모든 객체 기록은 약한참조를 통해 기록
        """
        self.recored_arrays.add(array) # WeakSet에 Array객체를 약한참조로 추가.
        # 추가된 array는 그 객체에 대한 참조카운트=0일 시, 자동으로 record_arrays에서 삭제


    def _dtype(self, dtype_str: str):
        """
        'fp32', 'fp16, 'bf16', 'int32', 'int64' 등의 문자열을
        현재 백엔드에 맞는 dtype 객체로 변환
        """
        dtype_str = dtype_str.upper()
        table = _DTYPE_MAP.get(self._be_name, {})
        if (dtype_str not in table) or (table[dtype_str] is None):
            raise ValueError(f"Backend '{self._be_name}'은 dtype '{dtype_str}'을 지원하지 않습니다.")
        return table[dtype_str]

    def now_backend(self) -> str:
        return str(self._be_name)

    def change_backend(self, backend_kind: str):
        now_be = self._be_name

        def convert_array_data(): # 지금까지 만들어진 Array객체들의 데이터타입을 수정할 백엔드에 맞게 수정
            from .array import Array
            for array in self.recored_arrays:
                if isinstance(array, Array): # 약한참조로 바라본 array()가 실존해 Array클래스의 객체인 경우(코드 안정성을 위한 검사)
                    array.data = self.be.array(array.data) #type:ignore

        if backend_kind == 'mlx':
            if self.apple_status and (self._be_name != 'mlx'):
                import mlx.core as mx
                self.be = mx
                self._be_name = 'mlx'
                convert_array_data()
            else:
                print("MLX를 사용할 수 없거나 이미 사용 중입니다.")
                return
        elif backend_kind == 'jax':
            if self.jx_status and (self._be_name != 'jax'):
                import jax.numpy as jnp
                import jax
                self.be = jnp
                self._be_name = 'jax'
                convert_array_data()
            else:
                print("JAX를 사용할 수 없거나 이미 사용 중입니다.")
        else:
            import numpy as np
            self.be = np
            self._be_name = 'numpy'
            convert_array_data()
        print(f"기존 '{now_be}' -> '{self._be_name}'으로 변환되었음.")

    def cast(self, array, dtype_str: str): # 테스트 필요 코드
        '''
        뭐하려고 만든건진 모르겠는데, 일단은 데이터타입 바꾸는(casting) 함수인듯?
        '''
        dt = self._dtype(dtype_str)
        return array.data.astype(dt)

    def to_numpy(self, array):
        '''
        Array 객체를 ndarray 객체로 변환하는 것
        '''
        from .array import Array
        if isinstance(array, Array):
            tmp = array.data
        else:
            tmp = array
        return np.array(tmp)

    # 배열 생성 관련(무에서 유, ~_like계열 메서드는 그냥 포함)
    def array(self, x, name=None, dtype: str | None = None):
        from .array import Array
        return Array(data=x, name=name, dtype=dtype)
            
    def zeros_like(self, x, dtype: str | None = None):
        from .array import Array
        return Array(self.be.zeros_like(x.data), dtype=dtype)

    def ones_like(self, x, dtype: str | None = None):
        from .array import Array
        return Array(self.be.ones_like(x.data), dtype=dtype)

    def zeros(self, shape, dtype: str | None = None):
        from .array import Array
        return Array(self.be.zeros(shape), dtype=dtype)

    def ones(self, shape, dtype: str | None = None):
        from .array import Array
        return Array(self.be.ones(shape), dtype=dtype)

    def arange(self, start, stop, step, dtype: str | None = None):
        from .array import Array
        return Array(self.be.arange(start=start, stop=stop, step=step), dtype=dtype)

    def randn(self, shape, dtype: str | None = None):
        from .array import Array
        if self._be_name == 'mlx':
            return Array(self.be.random.normal(shape=shape), dtype=dtype)
        elif self._be_name == 'jax':
            current_key, next_key = jax.random.split(self.jax_key, 2)
            self.jax_key = next_key
            return Array(jax.random.normal(key=current_key, shape=shape), dtype=dtype)
        else:
            return Array(np.random.randn(*shape), dtype=dtype)

    def rand(self, min=0, max=1, shape=(), dtype: str | None = None): # 이거 메서드 이름 uniform으로 바꾸는게 맞지않나
        from .array import Array
        if self._be_name == 'mlx':
            return Array(self.be.random.uniform(low=min, high=max, shape=shape), dtype=dtype)
        elif self._be_name == 'jax':
            current_key, next_key = jax.random.split(self.jax_key, 2)
            self.jax_key = next_key
            return Array(jax.random.uniform(key=current_key, minval=min, maxval=max, shape=shape), dtype=dtype)
        else:
            return Array(np.random.uniform(low=min, high=max, size=shape), dtype=dtype)

    def randint(self, min, max, shape=(), dtype: str | None = None, *kwargs):
        from .array import Array
        if self._be_name == 'mlx':
            return Array(mx.random.randint(low=min, high=max, shape=list(shape)), dtype=dtype)
        elif self._be_name == 'jax':
            current_key, next_key = jax.random.split(self.jax_key, 2)
            self.jax_key = next_key
            return Array(jax.random.randint(key=current_key, minval=min, maxval=max, shape=shape), dtype=dtype)
        else:
            return Array(np.random.randint(low=min, high=max, size=shape), dtype=dtype)


    # 다른 Array 객체를 기반으로 새 Array 객체를 만드는 것들
    def copy(self, array):
        from .array import Array
        if self._be_name == 'mlx':
            return Array(self.be.array(array.data))
        else:
            return Array(self.be.copy(array.data))

    def where(self, condition, x, y):
        from .array import Array
        tmp = self.be.where(
            condition.data if isinstance(condition, Array) else condition, 
            x.data if isinstance(x, Array) else x, 
            y.data if isinstance(y, Array) else y
        )
        return Array(tmp)

    def repeat(self, array, repeats, axis, **kwargs): # WARNING: 검토필요
        from .array import Array
        return self.be.repeat(array, repeats=repeats, axis=axis) # TODO: 첫 인자에 Array 객체가 그대로 들어가는 것이 맞는지, data를 따로 꺼내어야 하는 것 아닌지 검토 필요

    def pad(self, array, pad_width, mode, **kwargs): # WARNING: 검토필요
        from .array import Array
        return self.be.pad(array, pad_width=pad_width, mode=mode, **kwargs) # TODO: 첫 인자에 Array 객체가 그대로 들어가는 것이 맞는지, data를 따로 꺼내어야 하는 것 아닌지 검토 필요


    # 각종 수학 함수들
    def sin(self, x: Array):
        from .funcs.basic_math_funcs.sin import sin
        return sin(x)

    def cos(self, x: Array):
        from .funcs.basic_math_funcs.cos import cos
        return cos(x)

    def tan(self, x: Array):
        from .funcs.basic_math_funcs.tan import tan
        return tan(x)

    def csc(self, x: Array):
        from .funcs.basic_math_funcs.csc import csc
        return csc(x)

    def sec(self, x: Array):
        from .funcs.basic_math_funcs.sec import sec
        return sec(x)

    def cot(self, x: Array):
        from .funcs.basic_math_funcs.cot import cot
        return cot(x)

    def sinh(self, x: Array):
        from .funcs.basic_math_funcs.sinh import sinh
        return sinh(x)

    def cosh(self, x: Array):
        from .funcs.basic_math_funcs.cosh import cosh
        return cosh(x)

    def tanh(self, x: Array):
        from .funcs.basic_math_funcs.tanh import tanh
        return tanh(x)

    def csch(self, x: Array):
        from .funcs.basic_math_funcs.csch import csch
        return csch(x)

    def sech(self, x: Array):
        from .funcs.basic_math_funcs.sech import sech
        return sech(x)

    def coth(self, x: Array):
        from .funcs.basic_math_funcs.coth import coth
        return coth(x)

    def exp(self, x: Array):
        from .funcs.exp import exp
        return exp(x)

    def log(self, x: Array):
        from .funcs.logs import log
        return log(x)

    def log2(self, x: Array):
        from .funcs.logs import log2
        return log2(x)

    def log10(self, x: Array):
        from .funcs.logs import log10
        return log10(x)

    def sqrt(self, x: Array):
        from .funcs.sqrt import sqrt
        return sqrt(x)


    ## tensor operation
    def reshape(self, array: Array, shape):
        from .array import Array
        from .funcs.reshape import reshape
        # return Array(self.be.reshape(array.data, shape=shape))
        return reshape(array, shape) # TODO: 이건 뭔가 잘못됨. 처음부터 수정 필요

    def transpose(self, array: Array, axes):
        from .array import Array
        return Array(self.be.transpose(array.data, axes=axes)) # TODO: 첫 인자에 Array 객체가 그대로 들어가는 것이 맞는지, data를 따로 꺼내어야 하는 것 아닌지 검토 필요


    ## calculate in my array
    def sum(self, array: Array, axis=None, keepdims=False):
        from .array import Array
        return Array(self.be.sum(array.data, axis=axis, keepdims=keepdims)) # TODO: 첫 인자에 Array 객체가 그대로 들어가는 것이 맞는지, data를 따로 꺼내어야 하는 것 아닌지 검토 필요

    # def sum_to(self, array: Array, shape): # 이게 뭐하는 함수인지와, 제 기능 하는지 보다 자세한 테스트 필요
    #     from .array import Array
    #     ndim = len(shape)
    #     lead = array.data.ndim - ndim
    #     lead_axis = tuple(range(lead))

    #     axis = tuple([i + lead for i, sx in enumerate(shape) if sx == 1])
    #     y = self.sum(lead_axis + axis, keepdims=True)
    #     if lead > 0:
    #         y.data = y.data.squeeze(lead_axis)

    #     return y

    def broadcast_to(self, array: Array, shape):
        from .array import Array
        return Array(self.be.broadcast_to(array.data, shape=shape)) # TODO: 첫 인자에 Array 객체가 그대로 들어가는 것이 맞는지, data를 따로 꺼내어야 하는 것 아닌지 검토 필요

    def average(self, array: Array, axis=None, keepdims=False):
        from .array import Array
        y = Array(self.sum(array.data, axis=axis, keepdims=keepdims)) # TODO: 첫 인자에 Array 객체가 그대로 들어가는 것이 맞는지, data를 따로 꺼내어야 하는 것 아닌지 검토 필요
        return y * (y.data.size / array.data.size)

    def mean(self, x, axis=None, keepdims=False):
        from .array import Array
        return Array(self.be.mean(x.data, axis=axis, keepdims=keepdims))

    def argmax(self, array: Array, axis=None, keepdims=False):
        from .array import Array
        return Array(self.be.argmax(array.data, axis=axis, keepdims=keepdims))

    def argmin(self, array: Array, axis=None, keepdims=False):
        from .array import Array
        return Array(self.be.argmin(array.data, axis=axis, keepdims=keepdims))
 
    def argsort(self, array: Array, axis=-1):
        from .array import Array
        return Array(self.be.argsort(array.data, axis=axis))

    def max(self, array: Array, axis=None, keepdims=False):
        return self.be.max(array, axis=axis, keepdims=keepdims)

    ## calculate with other array
    def matmul(self, x: Array, W: Array):
        from .funcs.matmul import matmul
        return matmul(x, W)

    def multiply(self, a: Array, b: Array):
        from .funcs.multiply import multiply
        return multiply(a, b)

 