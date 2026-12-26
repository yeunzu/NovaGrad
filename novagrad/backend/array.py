from .backend import Backend


class Array:
    Be: Backend
    def __init__(self, data, name=None, dtype=None):
        self.data = self.Be.be.array(data, dtype=dtype) # 백엔드에 맞는 배열 # type:ignore
        self.name = name # 객체가 가질 고유 이름
        self.grad = None # 객체의 미분값
        self.creator = None
        self.generation = 0

        self.Be._record_array(self)

    def __repr__(self) -> str:
            if self.data is None:
                return 'NovArray(None)'
    
            if self.Be._be_name == 'mlx':
                p = str(self.data)[6:]
                p = p[:-14]
                p = p.replace('\n', '\n'+' '*3)
                d = str(self.data.dtype).replace('mlx.', '').replace('core.', '')
            elif self.Be._be_name == 'jax':
                p = str(self.data)
                p = p.replace('\n', '\n'+' '*11)
                d = str(self.data.dtype)
            else:
                p = str(self.data)
                p = p.replace('\n', '\n'+' '*11)
                d = str(self.data.dtype)

                # TODO: mlx 부분은 split과 한 번의 replace로 축약하고, 나머지 jax와 numpy부분은 내용이 같으므로 통합하기
            return f'NovArray({p}, dtype={d})'

    def __len__(self):
            return len(self.data)

    def __getitem__(self, key):
        from .funcs.overriding_methods.getitem import get_item
        return get_item(self, key)

    def __array__(self, dtype=None):
        import numpy as np
        if self.Be._be_name == 'mlx':
            return np.array(self.data)
        elif self.Be._be_name == 'jax':
            return np.asarray(self.data, dtype=dtype)
        else:
            return np.asarray(self.data, dtype=dtype)

    def set_creator(self, func):
        self.creator = func
        self.generation = func.generation + 1 # 창조자가 설정되면, 세대수가 1 추가됨

    def cleargrad(self):
        self.grad = None

    def backward(self, retain_grad = False):
        if self.grad is None:
            # self.grad = Array(self.Be.ones_like(self))
            self.grad = self.Be.ones_like(self)

        funcs = []
        seen_set = set()

        def add_func(f):
            if f not in seen_set:
                funcs.append(f)
                seen_set.add(f)
                funcs.sort(key=lambda x: x.generation)

        add_func(self.creator)

        while funcs:
            f = funcs.pop()
            gys = [output().grad for output in f.outputs]
            gxs = f.backward(*gys)

            if not isinstance(gxs, tuple):
                gxs = (gxs, )

            for x, gx in zip(f.inputs, gxs):
                if x.grad is None:
                    x.grad = gx
                else:
                    x.grad = x.grad + gx

                if x.creator is not None:
                    add_func(x.creator)

            if not retain_grad:
                for y in f.outputs:
                    y().grad = None

    ## 메서드 변수화
    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    @property
    def size(self):
        return self.data.size

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self):
        from .funcs import transpose
        return transpose.trasnpose(self)


    ## 배열 메서드
    def reshape(self, shape):
        from .funcs.reshape import reshape
        return reshape(self, shape) # 자기 자신의 형상을 바꾸는 것이므로, x에 self를 넣음

    def transpose(self, axes=None):
        from .funcs import transpose
        return transpose.trasnpose(self, axes=axes)


    ## 배열 단독 연산
    def sum(self, axis=None, keepdims=False):
        from .funcs.sum import sum
        return sum(self, axis=axis, keepdims=keepdims)

    # def mean(self, axis=None, keepdims=False):
    
        
        #TODO: 마저 구현하기(자동미분 backward도 생각해야 하니 Function 상속받는 거 따로 만들고 끌어다 쓰는게 나을 듯.)


    ## 연산자 오버라이드
    def __add__(self, other):
        from .funcs.overriding_methods.add import add
        return add(self, other)

    def __radd__(self, other):
        from .funcs.overriding_methods.add import add
        return add(other, self)

    def __mul__(self, other):
        from .funcs.overriding_methods.mul import mul
        return mul(self, other)

    def __rmul__(self, other):
        from .funcs.overriding_methods.mul import mul
        return mul(other, self)

    def __neg__(self):
        from .funcs.overriding_methods.neg import neg
        return neg(self)

    def __sub__(self, other):
        from .funcs.overriding_methods.sub import sub
        return sub(self, other)

    def __rsub__(self, other):
        from .funcs.overriding_methods.sub import rsub
        return rsub(self, other)

    def __truediv__(self, other):
        from .funcs.overriding_methods.div import div
        return div(self, other)

    def __rtruediv__(self, other):
        from .funcs.overriding_methods.div import rdiv
        return rdiv(self, other)

    def __pow__(self, other):
        from .funcs.overriding_methods.pow import pow
        return pow(self, other)

    # TODO: 앞으로 추가로 등호 연산자 관련 메서드 오버라이딩 해주기
    # eq(같음), ne(다름), lt(미만), le(이하), gt(초과), ge(이상)

    def __eq__(self, other):
        # 비교 대상이 Array 객체면 내부 data끼리 비교, 아니면 객체와 직접 비교
        if isinstance(other, Array):
            tmp = self.data == other.data
            return Array(tmp)
        elif isinstance(other, int) or isinstance(other, float) or isinstance(other, complex):
            tmp = self.data == other
            return Array(tmp)
        return self == other

    __hash__ = object.__hash__
    # __eq__ 메서드 추가로 인해 Backend에서 WeakSet 작동을 위한 객체 hash처리가 불가능해짐
    # 위 코드를 통해 해시는 객체의 메모리 주소(id)를 기반으로 기본 방식을 쓰겠다고 명시함

    def __ne__(self, other):
        if isinstance(other, Array):
            tmp = self.data == other.data
            return Array(self.Be.be.where(tmp==False, True, False))
        elif isinstance(other, int) or isinstance(other, float) or isinstance(other, complex):
                tmp = self.data != other
                return Array(tmp)
        return not (self == other)

    def __lt__(self, other):
        if isinstance(other, Array):
            tmp = self.data < other.data
            return Array(tmp)
        elif isinstance(other, int) or isinstance(other, float) or isinstance(other, complex):
            tmp = self.data < other
            return Array(tmp)
        return self < other

    def __le__(self, other):
        if isinstance(other, Array):
            tmp = self.data <= other.data
            return Array(tmp)
        elif isinstance(other, int) or isinstance(other, float) or isinstance(other, complex):
            tmp = self.data <= other
            return Array(tmp)
        return self <= other

    def __gt__(self, other):
        if isinstance(other, Array):
            tmp = self.data > other.data
            return Array(tmp)
        elif isinstance(other, int) or isinstance(other, float) or isinstance(other, complex):
            tmp = self.data > other
            return Array(tmp)
        return self > other

    def __ge__(self, other):
        if isinstance(other, Array):
            tmp = self.data >= other.data
            return Array(tmp)
        elif isinstance(other, int) or isinstance(other, float) or isinstance(other, complex):
            tmp = self.data >= other
            return Array(tmp)
        return self >= other