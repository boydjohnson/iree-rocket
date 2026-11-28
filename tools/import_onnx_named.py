#!/usr/bin/env python3
"""`iree-import-onnx`, but the `.mlir` keeps every ONNX node name.

The importer already attaches `Location.name(node.name)` to every op it
emits (`onnx_importer.py`, `NodeImporter.import_node`), and the graph inputs
get their names the same way. Upstream's console tool then prints the module
with `get_asm()`, which leaves debug info off, so all of it is dropped on the
floor and the compiler re-derives a location from the `.mlir` file's own path
and line numbers. That is the opposite of what rocket-compiler wants: a node
name is a fact about the model, while a file path is a fact about where it
happened to be saved (agent-docs/device-placement-design.md, "Import with
names" and "Determinism contract").

So this runs the same steps as `iree.compiler.tools.import_onnx.__main__.main`
(its own argument parser and model loader, so every flag means what it means
there) and prints with `enable_debug_info=True`. The bytes it writes are a
function of the ONNX content and the flags, never of a path.

It also records, as the module attribute `rocket.onnx.node_outputs`, each
node's output tensor names in result order (node name -> array of strings).
That is the one fact about the graph the IR loses, and `rocket-compiler
--place 'cpu between: A -> B'` selects by tensor names. The compiler reads it
right after parsing and takes it off the module.

A node with no name gets `<OpType>_<index>` (its position in the graph), so
every op has a name a rule can select. Exporters name every node; the rule
only matters for hand-built graphs.

Externalized parameters are not supported: nothing in this repository asks
for them, and they would put a parameter-file path into the module.

Needs the Python that has `iree.compiler` (the `iree-base-compiler` wheel);
`tools/import_onnx.py` finds it and runs this script with it.
"""

from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    from iree.compiler.extras import onnx_importer
    from iree.compiler.ir import ArrayAttr, Context, DictAttr, StringAttr
    from iree.compiler.tools.import_onnx.__main__ import (
        load_onnx_model,
        parse_arguments,
    )

    args = parse_arguments(argv)
    if args.externalize_params:
        raise SystemExit("error: --externalize-params is not supported here")
    if not args.output_file or args.output_file == "-":
        raise SystemExit("error: -o FILE is required")

    model_proto = load_onnx_model(args)
    for index, node in enumerate(model_proto.graph.node):
        if not node.name:
            node.name = f"{node.op_type}_{index}"
    context = Context()
    model_info = onnx_importer.ModelInfo(model_proto)
    module = model_info.create_module(context=context).operation
    importer = onnx_importer.NodeImporter.define_function(model_info.main_graph, module)
    importer.import_all()
    with context:
        module.attributes["rocket.onnx.node_outputs"] = DictAttr.get(
            {
                node.name: ArrayAttr.get([StringAttr.get(t) for t in node.output])
                for node in model_info.main_graph.graph_proto.node
            }
        )
    if not args.no_verify:
        module.verify()

    with open(args.output_file, "w") as f:
        module.print(
            file=f,
            enable_debug_info=True,
            assume_verified=not args.no_verify,
        )
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
