"""The spec models' code that the pipeline adapters call, one <name>.py per family: cifar10, cifar100,
viltvqa, beitvqa and beitnlvr2 (the checkpoint loaders, readouts, legacy masks and students' mean models; the converter
builds their twins), the CVP layers of the HF ViT, ViLT and BEiT-3 (vit.py, vilt.py, beit3.py) and the LLM twin
(llama.py).

A model module holds its code and the module globals that code reads (its checkpoints, readout, DEVICE, ...); STATE
lists those globals and the hooks consumers swap (final_sigmoid, sigmoid_moments). A consumer sets them on the module
itself, e.g. `cvp.models.twins.viltvqa.FINAL_SIGMOID = "sampling"`.
"""
