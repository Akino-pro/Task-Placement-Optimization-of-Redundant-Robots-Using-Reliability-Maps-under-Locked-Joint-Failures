"""Regression tests for angle projections without launching the map generators."""
import ast
from pathlib import Path
import unittest

import numpy as np
import helper_functions as helpers


def load_projections(path):
    # These scripts start full simulations at module level. Load just their
    # projection functions and helper imports so the tests never run a study.
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = {"find_intersection_points", "find_ip_7th_joint", "find_ranges",
             "extend_ranges", "union_ranges"}
    tree.body = [node for node in tree.body if
                 (isinstance(node, ast.FunctionDef) and node.name in names)
                 or (isinstance(node, ast.ImportFrom) and node.module == "helper_functions")]
    env = {"np": np}
    exec(compile(tree, str(path), "exec"), env)
    return env


class ProjectionTests(unittest.TestCase):
    def test_all_entry_points(self):
        root = Path(__file__).resolve().parent
        files = [*root.glob("planar3R_reliability_maps*.py"),
                 *root.glob("spatial_4r_reliability_maps*.py"),
                 root / "spatial_7r_FTW_estimation_ssm.py"]
        self.assertEqual(len(files), 7)
        for path in files:
            env = load_projections(path)
            n = 3 if path.name.startswith("planar") else (7 if "7r" in path.name else 4)
            for axis in ([0, 6] if n == 7 else [0]):
                with self.subTest(script=path.name, axis=axis):
                    limits = [(-np.pi, np.pi)] * n
                    limits[1] = (-1., 1.)
                    env["C_dot_A"] = limits
                    bounds = [helpers.periodic_angle_intervals(*pair) for pair in limits]

                    def project(degrees, second=None):
                        q = np.zeros((len(degrees), n, 1))
                        q[:, axis, 0] = np.deg2rad(degrees)
                        if second is not None:
                            q[:, 1, 0] = second
                        fn = env["find_ip_7th_joint" if axis == 6 else "find_intersection_points"]
                        result = fn(list(q)) if n == 3 else fn(list(q), bounds)
                        if n == 7:
                            return result
                        arcs, found = result
                        self.assertEqual(found, bool(arcs))
                        return arcs

                    for sign in (1, -1):
                        arcs = project([sign*179.99, -sign*179.99])
                        np.testing.assert_allclose(np.rad2deg(arcs),
                                                   [[-180, -179.99], [179.99, 180]], atol=1e-10)
                        shifted = helpers.union_ranges([
                            span for a, b in env["extend_ranges"](arcs)
                            for span in helpers.periodic_angle_intervals(-0.1-b, 0.1-a)])
                        self.assertAlmostEqual(sum(b-a for a,b in shifted), 0.2+np.deg2rad(.02))
                    self.assertEqual(project([]), [])
                    self.assertEqual(project([5], [2]), [])
                    np.testing.assert_allclose(np.rad2deg(project([0, 90, 180, -90, 0])), [[-180, 180]])
                    np.testing.assert_allclose(np.rad2deg(project([5, 10, 8])), [[5, 10]])
                    np.testing.assert_allclose(np.rad2deg(project([-20, 0, 20], [0, 2, 0])),
                                               [[-20, -20], [20, 20]])
                    np.testing.assert_allclose(np.rad2deg(project([179.8, -179.9, 179.7])),
                                               [[-180, -179.9], [179.7, 180]])


if __name__ == "__main__":
    unittest.main()
