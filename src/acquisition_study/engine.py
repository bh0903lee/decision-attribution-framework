"""Experiment entry point: configurations whose 'experiment' field selects the finite-grid design are dispatched to design.py."""


def run(c, out):
    if c.get('experiment') != 'v5':
        raise ValueError('Only the finite-grid configurations of this package are supported')
    from . import design as v5
    return v5.run(c, out)
