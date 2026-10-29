import ast
import inspect
import os
import textwrap
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from mujoco_warp._src import collision_convex, collision_driver

from boya_blind_grasp import collision_scratch as scratch


def test_ast_changes_only_empty_allocation_sites():
    before = ast.parse(textwrap.dedent(inspect.getsource(scratch.ORIGINAL)))
    after = scratch._ReuseEmpty().visit(ast.parse(
        textwrap.dedent(inspect.getsource(scratch.ORIGINAL))))

    class Undo(ast.NodeTransformer):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == '_boya_scratch_empty':
                assert node.args[0].id == 'd'
                assert isinstance(node.args[1], ast.Constant)
                node.func = ast.Attribute(value=ast.Name(id='wp', ctx=ast.Load()),
                                          attr='empty', ctx=ast.Load())
                node.args = node.args[2:]
            return self.generic_visit(node)

    restored = Undo().visit(after)
    assert ast.dump(before) == ast.dump(restored)


def test_scratch_owned_by_each_data_and_rejects_changed_capacity():
    a, b = SimpleNamespace(), SimpleNamespace()
    with wp.ScopedDevice('cpu'):
        first = scratch.scratch_empty(a, 'buffer', shape=(4, 3), dtype=wp.vec3)
        assert scratch.scratch_empty(a, 'buffer', shape=(4, 3), dtype=wp.vec3) is first
        assert scratch.scratch_empty(b, 'buffer', shape=(4, 3), dtype=wp.vec3) is not first
        with pytest.raises(RuntimeError, match='shape/dtype/device'):
            scratch.scratch_empty(a, 'buffer', shape=(8, 3), dtype=wp.vec3)
    assert scratch.scratch_report(a)['arrays'] == 1


@pytest.mark.skipif(os.environ.get('BOYA_TEST_CUDA') != '1', reason='CUDA integration')
def test_same_snapshot_actions_and_rewards_before_after_reuse(object_bank, monkeypatch):
    from boya_blind_grasp.diagnostics import TaskSnapshot
    from boya_blind_grasp.warp_task import WarpTask

    monkeypatch.delenv('BOYA_COLLISION_SCRATCH', raising=False)
    monkeypatch.setattr(collision_convex, 'convex_narrowphase', scratch.ORIGINAL)
    monkeypatch.setattr(collision_driver, 'convex_narrowphase', scratch.ORIGINAL)
    monkeypatch.setattr(scratch, '_installed', False)
    env = WarpTask(object_bank, worlds=4, capture_physics=False)
    action = torch.zeros((4, 17), device=env.device)
    action[:, :16] = env.finger_limits[:, 1]
    action[:, -1] = .9
    scratch.install_collision_scratch()
    reused = collision_driver.convex_narrowphase

    def step(function):
        collision_convex.convex_narrowphase = function
        collision_driver.convex_narrowphase = function
        result = env.step(action)
        return env.qpos.clone(), env.qvel.clone(), result[1].clone(), result[4]

    # Compare one policy interval from each of 12 identical full states. Long
    # contact trajectories accumulate CUDA reduction/order rounding differences.
    for _ in range(12):
        before = TaskSnapshot.capture(env)
        expected = step(scratch.ORIGINAL)
        after = TaskSnapshot.capture(env)
        before.restore(env)
        actual = step(reused)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=2e-6)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=2e-5)
        torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=2e-6)
        for key in ('coverage', 'height', 'hold'):
            torch.testing.assert_close(actual[3][key], expected[3][key], rtol=0, atol=2e-6)
        after.restore(env)
    collision_convex.convex_narrowphase = reused
    collision_driver.convex_narrowphase = reused
    allocations = scratch.scratch_report(env.physics.data)
    assert allocations['arrays'] == 17
    pointers = [row['ptr'] for row in allocations['allocations'].values()]
    for _ in range(25):
        env.physics.mw.forward(env.physics.model, env.physics.data)
    assert pointers == [row['ptr'] for row in
                        scratch.scratch_report(env.physics.data)['allocations'].values()]


@pytest.mark.skipif(os.environ.get('BOYA_TEST_CUDA') != '1', reason='CUDA integration')
def test_prepared_source_shares_workspace_and_reset_graphs_remain_ordered(object_bank, monkeypatch):
    from boya_blind_grasp.diagnostics import TaskSnapshot
    from boya_blind_grasp.warp_task import WarpTask

    monkeypatch.setenv('BOYA_COLLISION_SCRATCH', '1')
    env = WarpTask(object_bank, worlds=4, prepared_reset_worlds=4)
    source = env._prepared_reset.source
    assert env.physics.data._boya_ccd_scratch is source.physics.data._boya_ccd_scratch
    env.reset()
    action = torch.zeros((4, 17), device=env.device)
    action[:, :16] = env.open_pose
    env.step(action)
    before = scratch.scratch_report(env.physics.data)
    for _ in range(3):
        snapshot = TaskSnapshot.capture(env)
        env.step(action)
        expected = env.qpos.clone()
        snapshot.restore(env)
        # Refill physically uses the shared scratch, without changing env state.
        source.reset()
        env.step(action)
        torch.testing.assert_close(env.qpos, expected, rtol=0, atol=3e-6)
        env.reset()
    assert scratch.scratch_report(env.physics.data) == before
