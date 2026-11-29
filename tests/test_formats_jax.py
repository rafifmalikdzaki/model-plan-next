"""Check native artifact parsing with static fixtures and no model execution."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from model_plan.formats_jax import inspect_flax, inspect_jax_export, inspect_orbax, inspect_stablehlo


STABLEHLO = """module {
  func.func @main(%left: tensor<?x4xf32>, %right: tensor<?x4xf32>)
      -> (tensor<?x4xf32>, tensor<?x4xf32>) {
    %sum = stablehlo.add %left, %right : tensor<?x4xf32>
    %neg = stablehlo.negate %sum : tensor<?x4xf32>
    return %neg, %sum : tensor<?x4xf32>, tensor<?x4xf32>
  }
}"""


class JaxArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def file(self, name, content):
        path = self.directory / name
        path.write_bytes(content)
        return path

    @unittest.skipUnless(find_spec("jax"), "requires the JAX extra")
    def test_stablehlo_ssa_routes_and_dynamic_shape(self):
        result = inspect_stablehlo(self.file("model.mlir", STABLEHLO.encode()))
        nodes = result["nodes"]
        args = [node for node in nodes if node["operation"] == "argument"]
        add = next(node for node in nodes if node["operation"] == "stablehlo.add")
        negate = next(node for node in nodes if node["operation"] == "stablehlo.negate")
        ret = next(node for node in nodes if node["operation"] == "func.return")
        self.assertEqual(result["kind"], "graph")
        self.assertEqual([edge["source"] for edge in add["inputs"]], [arg["id"] for arg in args])
        self.assertEqual([edge["source"] for edge in ret["inputs"]], [negate["id"], add["id"]])
        self.assertEqual(add["outputs"][0]["shape"], [None, 4])
        self.assertEqual(add["outputs"][0]["dtype"], "f32")

    @unittest.skipUnless(find_spec("jax"), "requires the JAX extra")
    def test_stablehlo_routes_multi_result_call_ports(self):
        mlir = b"""module {
          func.func @main(%arg: tensor<4xf32>) -> tensor<4xf32> {
            %pair:2 = func.call @pair(%arg) : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
            return %pair#1 : tensor<4xf32>
          }
          func.func private @pair(%arg: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
            %neg = stablehlo.negate %arg : tensor<4xf32>
            return %arg, %neg : tensor<4xf32>, tensor<4xf32>
          }
        }"""
        result = inspect_stablehlo(self.file("multires.mlir", mlir))
        nodes = result["nodes"]
        caller = next(node for node in nodes if node["operation"] == "func.call")
        ret = next(
            node for node in nodes
            if node["operation"] == "func.return" and node["scope"] == "module/@main"
        )
        self.assertEqual(caller["callee"], "@pair")
        self.assertEqual(len(caller["outputs"]), 2)
        self.assertEqual(ret["inputs"], [{"source": caller["id"], "port": 1}])

    @unittest.skipUnless(find_spec("jax"), "requires the JAX extra")
    def test_portable_stablehlo_bytecode(self):
        from jax._src.interpreters.mlir import make_ir_context
        from jaxlib.mlir import ir
        from jaxlib.mlir.dialects import stablehlo

        with make_ir_context():
            module = ir.Module.parse(STABLEHLO)
            bytecode = stablehlo.serialize_portable_artifact(module, stablehlo.get_current_version())
        result = inspect_stablehlo(self.file("model.mlirbc", bytecode))
        self.assertIn("stablehlo.add", [node["operation"] for node in result["nodes"]])

    @unittest.skipUnless(find_spec("jax"), "requires the JAX extra")
    def test_rejects_invalid_stablehlo(self):
        with self.assertRaisesRegex(ValueError, "Could not inspect StableHLO"):
            inspect_stablehlo(self.file("bad.mlir", b"broken IR"))

    @unittest.skipUnless(find_spec("jax") and find_spec("flatbuffers"), "requires the JAX extra")
    def test_serialized_jax_export_signature(self):
        import flatbuffers
        from jax._src.export import serialization_generated as schema
        from jax._src.interpreters.mlir import make_ir_context
        from jaxlib.mlir import ir
        from jaxlib.mlir.dialects import stablehlo

        with make_ir_context():
            bytecode = stablehlo.serialize_portable_artifact(
                ir.Module.parse(STABLEHLO), stablehlo.get_current_version()
            )

        # Build the native FlatBuffers schema by hand so no model is traced or lowered.
        builder = flatbuffers.Builder(64)
        function = builder.CreateString("main")
        serialized_module = builder.CreateByteVector(bytecode)
        dimensions = [builder.CreateString(dim) for dim in ("batch", "4")]
        schema.AbstractValueStartShapeVector(builder, len(dimensions))
        for dim in reversed(dimensions):
            builder.PrependUOffsetTRelative(dim)
        shape = builder.EndVector()
        schema.AbstractValueStart(builder)
        schema.AbstractValueAddDtype(builder, schema.DType.f32)
        schema.AbstractValueAddShape(builder, shape)
        aval = schema.AbstractValueEnd(builder)
        schema.ExportedStartInAvalsVector(builder, 1)
        builder.PrependUOffsetTRelative(aval)
        inputs = builder.EndVector()
        schema.ExportedStart(builder)
        schema.ExportedAddFunctionName(builder, function)
        schema.ExportedAddMlirModuleSerialized(builder, serialized_module)
        schema.ExportedAddInAvals(builder, inputs)
        builder.Finish(schema.ExportedEnd(builder))

        result = inspect_jax_export(self.file("model.jax", builder.Output()))
        self.assertEqual(result["function"], "main")
        self.assertEqual(result["signature"]["inputs"], [
            {"name": "arg0", "shape": ["batch", 4], "dtype": "f32"},
        ])
        self.assertIn("stablehlo.add", [node["operation"] for node in result["nodes"]])

    @unittest.skipUnless(find_spec("flax"), "requires the Flax extra")
    def test_native_flax_msgpack_has_full_paths_and_dtypes(self):
        import numpy as np
        from flax import serialization
        from ml_dtypes import bfloat16

        params = {
            "params": {
                "Dense_0": {"kernel": np.zeros((4, 3), dtype=bfloat16)},
                "blocks": [{"gate": np.zeros((2,), dtype=np.float16)}],
            },
            "step": 42,
        }
        result = inspect_flax(self.file("flax_model.msgpack", serialization.to_bytes(params)))
        self.assertEqual(result["kind"], "weights")
        self.assertEqual(result["nodes"], [])
        self.assertEqual(result["tensors"], [
            {"name": "params/Dense_0/kernel", "shape": [4, 3], "dtype": "bfloat16"},
            {"name": "params/blocks/0/gate", "shape": [2], "dtype": "float16"},
        ])

    @unittest.skipUnless(find_spec("flax"), "requires the Flax extra")
    def test_rejects_msgpack_without_arrays(self):
        from flax import serialization

        with self.assertRaisesRegex(ValueError, "contains no array leaves"):
            inspect_flax(self.file("empty.msgpack", serialization.to_bytes({"step": 0})))

    @unittest.skipUnless(find_spec("orbax"), "requires the Orbax extra")
    def test_native_orbax_checkpoints_read_array_metadata(self):
        import numpy as np
        from orbax.checkpoint import StandardCheckpointer, v1

        params = {"params": {"dense": np.zeros((2, 3), dtype=np.float32)}}
        modern = self.directory / "modern"
        v1.save(modern, params)
        legacy = self.directory / "legacy"
        with StandardCheckpointer() as checkpointer:
            checkpointer.save(legacy, params)
            checkpointer.wait_until_finished()

        for path in (modern, legacy):
            with self.subTest(path=path.name):
                result = inspect_orbax(path)
                self.assertEqual(result["kind"], "weights")
                self.assertEqual(result["tensors"], [
                    {"name": "params/dense", "shape": [2, 3], "dtype": "float32"},
                ])
