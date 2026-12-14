# SN120 liquid seat GPU pin: when SN120_PIN_GPU is set, this process and every child see only that GPU.
import os as _os
_pin = _os.environ.get("SN120_PIN_GPU")
if _pin is not None and _pin.isdecimal():
    _os.environ["CUDA_VISIBLE_DEVICES"] = _pin
    import subprocess as _sp
    _orig = _sp.Popen.__init__
    def _init(self, *a, **kw):
        env = kw.get("env")
        if env is not None:
            env = dict(env); env["CUDA_VISIBLE_DEVICES"] = _pin; env["SN120_PIN_GPU"] = _pin
            kw["env"] = env
        _os.environ["CUDA_VISIBLE_DEVICES"] = _pin
        return _orig(self, *a, **kw)
    _sp.Popen.__init__ = _init
    _orig_setitem = type(_os.environ).__setitem__
    def _setitem(self, k, v):
        if k == "CUDA_VISIBLE_DEVICES" and self is _os.environ:
            v = _pin
        return _orig_setitem(self, k, v)
    type(_os.environ).__setitem__ = _setitem
