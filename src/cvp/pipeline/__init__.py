"""The unified label-free pipeline: one adapter per model family
(cvp.pipeline.adapters), the methods (cvp.pipeline.methods) and two runnable modules, writing the one report format
(cvp.evaluation.reports):

    capture   uv run -m cvp.pipeline.capture    MC train teacher, MC test reference + MC-m curve + stored draws
                                                (sharded runs, merge, the spec port)
    run       uv run -m cvp.pipeline.run        --steps capture fit score: the capture's default steps, every method's
                                                fit, every method and metric -> reports.write_run + write_predictions

A bare run covers every registered model that has its inputs; --models / --seeds (and --methods) narrow it.
"""
