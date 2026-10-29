"""Reuse pinned upstream CCD scratch arrays without changing kernels.

Calls sharing a workspace must be serialized on the task's ordered CUDA stream.
All scratch sizes/dtypes and every upstream launch are preserved. Only wp.empty
allocations in convex_narrowphase are replaced; wp.zeros keeps its initialization.
Installed packages remain unchanged. Enable before graph capture in a new process.
"""

import ast
import hashlib
import inspect
import textwrap
from pathlib import Path

import warp as wp
from mujoco_warp._src import collision_convex, collision_driver

UPSTREAM_SHA256 = '3fd288f0cab3f5f444924d724362fd2cd2eab1281ab2dcb6bc3b48b9b3f30b92'
ORIGINAL = collision_driver.convex_narrowphase
_installed = False


def scratch_empty(data, name, *args, **kwargs):
    """One array for each original temporary name, owned by its simulation Data."""
    cache = getattr(data, '_boya_ccd_scratch', None)
    if cache is None:
        cache = {}
        data._boya_ccd_scratch = cache
    shape = kwargs.get('shape', args[0] if args else None)
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    dtype = kwargs.get('dtype', wp.float32)
    device = wp.get_device(kwargs.get('device'))
    signature = (shape, dtype, device.alias)
    if name in cache:
        previous, array = cache[name]
        if previous != signature:
            raise RuntimeError(f'CCD scratch shape/dtype/device changed for {name}')
        return array
    array = wp.empty(*args, **kwargs)
    cache[name] = (signature, array)
    return array


class _ReuseEmpty(ast.NodeTransformer):
    def __init__(self):
        self.names = []

    def visit_Assign(self, node):
        call = node.value
        if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == 'wp' and call.func.attr == 'empty'):
            name = node.targets[0].id
            self.names.append(name)
            call.func = ast.Name(id='_boya_scratch_empty', ctx=ast.Load())
            call.args = [ast.Name(id='d', ctx=ast.Load()), ast.Constant(name), *call.args]
        return self.generic_visit(node)


def install_collision_scratch():
    global _installed
    if _installed:
        return
    path = Path(collision_convex.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        raise RuntimeError('CCD scratch reuse requires the audited MuJoCo Warp source')
    source = textwrap.dedent(inspect.getsource(ORIGINAL))
    tree = ast.parse(source)
    transform = _ReuseEmpty()
    tree = transform.visit(tree)
    if len(transform.names) != 17 or len(set(transform.names)) != 17:
        raise RuntimeError(f'Unexpected CCD scratch allocation sites: {transform.names}')
    ast.fix_missing_locations(tree)
    namespace = dict(vars(collision_convex), _boya_scratch_empty=scratch_empty)
    exec(compile(tree, str(path) + ':boya_scratch', 'exec'), namespace)
    function = namespace['convex_narrowphase']
    collision_convex.convex_narrowphase = function
    collision_driver.convex_narrowphase = function
    _installed = True


def scratch_report(data):
    arrays = getattr(data, '_boya_ccd_scratch', {})
    return {'arrays': len(arrays), 'bytes': sum(array.capacity for _, array in arrays.values()),
            'allocations': {name: {'shape': list(array.shape), 'bytes': array.capacity,
                                   'ptr': array.ptr} for name, (_, array) in arrays.items()}}
