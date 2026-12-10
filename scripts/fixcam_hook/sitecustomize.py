"""PointMaze camera fix for models evaluated by the official module (the released DINO-WM and JEPA-WM checkpoints).

Put this directory first on PYTHONPATH; every interpreter, including the evaluation workers, imports it at startup.
When the benchmark's maze module is imported, MazeEnv.prepare_for_render is patched to pin the camera target to the
dataset's (3, 3, 0), the same patch as cwm.plan.wm.install_fixed_camera. Nothing else changes.
"""
import importlib.abc
import importlib.util
import sys

TARGET = "evals.simu_env_planning.envs.pointmaze_env.maze_model"
PM_LOOKAT = (3.0, 3.0, 0.0)


def _patch(module):
    env_cls = module.MazeEnv
    if getattr(env_cls, "_cwm_fixcam", False):
        return
    orig = env_cls.prepare_for_render
    state = {"logged": False}

    def prepare_for_render(self):
        out = orig(self)
        contexts = list(getattr(self.sim, "render_contexts", []))
        for c in contexts:
            for i, v in enumerate(PM_LOOKAT):
                c.cam.lookat[i] = v
        if not state["logged"] and contexts:
            state["logged"] = True
            print(f"[fixcam_hook] lookat after prepare: {[float(x) for x in contexts[0].cam.lookat]}", flush=True)
        return out

    env_cls.prepare_for_render = prepare_for_render
    env_cls._cwm_fixcam = True
    print(f"[fixcam_hook] PointMaze camera target pinned to {PM_LOOKAT} at every prepare()", flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _patch(module)

        loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
