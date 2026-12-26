from .backend import Backend
import contextlib

class Config:
    """
    '역전파 활성 모드'와 '역전파 비활성 모드'를 전환하는 구조를 구현하기 위한 클래스.
    """
    enable_backprop = True

@contextlib.contextmanager
def using_config(name, value):
    old_value = getattr(Config, name)
    setattr(Config, name, value)
    try:
        yield
    finally:
        setattr(Config, name, old_value)


def no_grad():
    return using_config('enable_backprop', False)


def test_mode():
    return using_config('train', False)