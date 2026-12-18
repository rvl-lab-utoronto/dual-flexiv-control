"""Enable Rizon in a private NVlabs/cuTAMP checkout used only by the DFC planning server."""

from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != "7932e6cf0ee216331e37e06b60f18bb8b3ec1fbd":
    raise SystemExit("unexpected cuTAMP revision")
config = root / "cutamp/config.py"
world = root / "cutamp/tamp_world.py"
s = world.read_text()
if "rizon_config = None" not in s:
    if subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "cutamp/config.py", "cutamp/tamp_world.py"], cwd=root):
        raise SystemExit("expected a clean private checkout")
    config.write_text(config.read_text().replace('"panda", "ur5"', '"panda", "ur5", "rizon"'))
    s = s.replace("class TAMPWorld:", "rizon_config = None\n\nclass TAMPWorld:")
    s = s.replace('if self.robot_name == "panda":', '''if self.robot_name == "rizon":
            from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
            self.ik_solver = IKSolver(IKSolverConfig.load_from_robot_config(
                rizon_config()["robot_cfg"], self.world_cfg, num_seeds=12, use_cuda_graph=False, use_particle_opt=False))
        elif self.robot_name == "panda":''', 1)
    s = s.replace('robot_cfg = ur5_curobo_cfg()', '''robot_cfg = ur5_curobo_cfg()
        elif self.robot_name == "rizon":
            robot_cfg = rizon_config()
            use_cuda_graph = False''')
    world.write_text(s)
