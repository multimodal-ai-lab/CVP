"""torch.compile for the pipeline's forwards over data (config.COMPILE, on by default; CVP_COMPILE=0 turns it off).

`compiled(module, dev, what)` returns the module under torch.compile(mode="reduce-overhead") on CUDA, each call a new
CUDA-graph step (an output lives until the next call: copy it out first), or the module itself where compilation is
off or does not apply (CPU, or a twin that cvp.pipeline.convert did not build); it prints which once per `what`.

    run = compiled(twin, dev, "twin test moments"); pair = run(x)
"""
import torch

from cvp.pipeline import config

_SAID: set = set()


def _say(what: str, how: str) -> None:
    if what not in _SAID:
        _SAID.add(what)
        print(f"compile: {what}: {how}", flush=True)


def compiled(module, dev, what: str):
    """module under torch.compile (reduce-overhead) when config.COMPILE, dev is CUDA and module is a ConvertedTwin or
    a plain network (convertible=False: any module); else module itself. The choice is printed once per what."""
    from cvp.pipeline.convert import ConvertedTwin
    why = ("off (CVP_COMPILE=0)" if not config.COMPILE else "eager (not on CUDA)" if torch.device(dev).type != "cuda"
        else "eager (not a converted twin: hand-written and HF twins run eagerly)" if hasattr(module, "positions")
        and not isinstance(module, ConvertedTwin) else None)
    if why is not None:
        _say(what, why)
        return module
    _say(what, "torch.compile, mode reduce-overhead")
    fn = torch.compile(module, mode="reduce-overhead")

    def call(*args):
        torch.compiler.cudagraph_mark_step_begin()
        return fn(*args)
    return call
