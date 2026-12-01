#!/usr/bin/env python3
"""Export a torchvision model to ONNX in the form this stack wants to import.

A registry rather than a one-off script, because the survey in ISSUES.md is a
comparison *between* models and an export difference between two of them is
indistinguishable from a compiler difference. Everything here exports the same
way: `.eval()`, static batch 1, opset 17, no `dynamic_axes`.

Three choices are load-bearing, each of which has cost this repository time:

**fp16 comes from `model.half()`, never from a post-hoc converter.**
`onnxconverter_common.float16.convert_float_to_float16` halves an initializer
without halving the input edge it feeds, and the result is a graph ONNX Runtime
refuses to load -- on CLIP, as `Type parameter (T) of Optype (Conv) bound to
different types (tensor(float) and tensor(float16))`. ResNet50 survived the
same conversion, so a model that converts cleanly proves nothing about the
next one.

**No `dynamic_axes`, which pins batch 1 statically.** The Rocket ABI fixes
batch at one and every matcher in the transform spec requires it, so a model
whose batch is a symbolic `dim_param` compiles cleanly and offloads *nothing*.
Exporting without `dynamic_axes` sidesteps the pinning problem instead of
fixing it afterwards -- `tools/import_onnx.py --dim` is for models published by
someone else.

**Unless a symbolic dim is the point.** `--dynamic-axis input_ids:1=sequence_length`
exports that axis as a `dim_param` (torch `dynamic_axes`), for the
runtime-shapes work (agent-docs/runtime-shapes-design.md): import it with
`tools/import_onnx.py --dim sequence_length=LO:HI` and the compiler admits
against the range. Name the same axis on every input that shares it; the
outputs that follow from it are named by the exporter. The artifact gets a
`.dyn` stem so it never overwrites the static export.

**`graph.value_info` is cleared and re-inferred.** The exporter writes types
that shape inference can reproduce, and stale ones survive graph edits made
later.

An f32 export is worth having next to the fp16 one and both are offered here.
The transform spec demotes convolutions and matmuls to f16 itself and restores
f32 on whatever the match loop leaves behind, so an f32 import chooses
precision per *operation*; the fp16 import chooses it for the whole graph and
is the stronger CPU baseline. They are different measurements, not two spellings
of one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

def torchvision_recipe(attribute: str, weights_name: str, shape: tuple[int, ...]):
    """A single-image classifier: pretrained weights, one float input.

    The spatial extent comes from the model rather than a uniform 224: a
    survey that silently resizes a model is measuring a shape its author
    never shipped.
    """

    def build(dtype):
        import torch
        import torchvision.models as models

        weights = getattr(models, weights_name).DEFAULT
        model = getattr(models, attribute)(weights=weights).eval()
        if dtype is torch.float16:
            model = model.half()
        return (
            model,
            (torch.randn(*shape, dtype=dtype),),
            ["input"],
            ["output"],
        )

    return build


def timm_recipe(name: str, shape: tuple[int, ...]):
    """A single-image classifier from timm, for an architecture torchvision lacks.

    Its eval transform is timm's, not torchvision's: prepare its accuracy-gate
    work dir with `accuracy_gate.py prepare --weights timm:NAME`.
    """

    def build(dtype):
        import timm
        import torch

        model = timm.create_model(name, pretrained=True).eval()
        if dtype is torch.float16:
            model = model.half()
        return (
            model,
            (torch.randn(*shape, dtype=dtype),),
            ["input"],
            ["output"],
        )

    return build


def blip_captioning_recipe(checkpoint: str, resolution: int, tokens: int):
    """BLIP image captioning, wrapped down to one forward pass.

    Two things this wrapper decides, both of which change what gets measured:

    **One forward pass, not `generate()`.** The Rocket ABI has no way to
    express an autoregressive loop and the survey compares one invocation
    against one invocation, so the export is a single teacher-forced step:
    pixels and a fixed-length token prefix in, decoder logits out.

    **Logits, not the loss.** `BlipForConditionalGeneration` returns a scalar
    loss alongside its logits when labels are implied, and a scalar is a
    useless correctness signal -- CLIP's `logits_per_image` taught this
    repository that once already, at 1x1. The `tokens x vocab` logit block is
    wide enough that an argmax over it means something.

    **Interpolated position embeddings when the resolution is symbolic.** The
    vision tower adds a learned table of `1 + (resolution / 16) ** 2`
    positions, and by default slices it to the token count. That runs at a
    smaller image with the wrong positions and fails at a larger one. With
    `interpolate_pos_encoding` the table is resized bicubically to the actual
    patch grid -- transformers always takes that path while tracing, so the
    graph carries the resize at every size, an identity at the trained
    resolution. `export` turns it on when it makes a `pixel_values` axis
    symbolic (agent-docs/runtime-shapes-design.md); a static export is the
    same graph as before.
    """

    def build(dtype):
        import torch
        from transformers import BlipForConditionalGeneration

        model = BlipForConditionalGeneration.from_pretrained(checkpoint).eval()
        if dtype is torch.float16:
            model = model.half()

        class OneStep(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
                # Set by `export` for a symbolic resolution.
                self.interpolate_pos_encoding = False

            def forward(self, pixel_values, input_ids):
                return self.inner(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    interpolate_pos_encoding=self.interpolate_pos_encoding,
                ).logits

        # Token ids are int64 whatever the activations are; only the pixels
        # follow the export precision.
        example = (
            torch.randn(1, 3, resolution, resolution, dtype=dtype),
            torch.randint(0, 30000, (1, tokens), dtype=torch.int64),
        )
        return OneStep(model).eval(), example, ["pixel_values", "input_ids"], ["logits"]

    return build


def bert_encoder_recipe(checkpoint: str, tokens: int):
    """A BERT encoder, wrapped down to ids and a mask in, hidden states out.

    The only model here with **no convolution at all**: every candidate is a
    matmul, so it reads the matmul path without a conv stem's contribution
    mixed in. The sequence length is the matmul `M` directly, which makes it
    the cheapest way to walk a real model along that axis -- `M` moved to 4096
    on 2026-09-09 and 128 is well inside it.

    The mask is emitted as an input rather than baked, because a baked
    all-ones mask lets the exporter constant-fold the whole additive-mask
    subgraph away and the export stops resembling how the model is served.
    `tools/import_onnx.py` samples anything named `mask` as ones, which is the
    no-padding case.

    **Export this one at f32.** transformers runs BERT's attention softmax in
    fp32 for numerical stability and does not cast the residual stream back,
    so a half model exports a *mixed* graph -- an f32 residual reaching a
    LayerNormalization whose scale is f16 -- which ONNX Runtime refuses to
    load outright:

        Type Error: Type parameter (T) of Optype (LayerNormalization) bound to
        different types (tensor(float) and tensor(float16))

    Neither `.half()`, `dtype=torch.float16` at load, nor
    `attn_implementation="sdpa"` avoids it; the upcast is in the modelling
    code. That costs nothing here, because the transform spec demotes matched
    matmuls to f16 itself and restores f32 on what the match loop leaves
    behind -- an f32 import picks precision per operation. It does mean the
    `--no-offload` arm of this model is an f32 CPU arm, which is a weaker
    baseline than an fp16 one (4.3x on Wide ResNet-50-2), so say so next to
    any ratio quoted from it.
    """

    def build(dtype):
        import torch
        from transformers import AutoModel

        model = AutoModel.from_pretrained(checkpoint).eval()
        if dtype is torch.float16:
            model = model.half()

        class Encoder(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids, attention_mask):
                return self.inner(
                    input_ids=input_ids, attention_mask=attention_mask
                ).last_hidden_state

        example = (
            torch.randint(0, 20000, (1, tokens), dtype=torch.int64),
            torch.ones(1, tokens, dtype=torch.int64),
        )
        return (
            Encoder(model).eval(),
            example,
            ["input_ids", "attention_mask"],
            ["last_hidden_state"],
        )

    return build


def bert_classifier_recipe(checkpoint: str, tokens: int):
    """A BERT fine-tuned for sequence classification: ids and a mask in,
    logits out.

    The accuracy model for transformer int8 (agent-docs/int8-matmul-plan.md,
    Phase 2): `bert_base` is a pretrained encoder with no task head, so
    nothing scores it. This is the same encoder plus the pooler and the
    classifier Gemm, fine-tuned on SST-2, scored by `tools/accuracy_gate/
    sst2_gate.py` on SST-2's 872 validation sentences. `token_type_ids` are
    left out (zeros, as for one sentence), so the inputs are the encoder's.
    """

    def build(dtype):
        import torch
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(checkpoint).eval()
        if dtype is torch.float16:
            model = model.half()

        class Classifier(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids, attention_mask):
                return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

        example = (
            torch.randint(0, 20000, (1, tokens), dtype=torch.int64),
            torch.ones(1, tokens, dtype=torch.int64),
        )
        return (
            Classifier(model).eval(),
            example,
            ["input_ids", "attention_mask"],
            ["logits"],
        )

    return build


def whisper_encoder_recipe(checkpoint: str):
    """Whisper's audio encoder: a log-mel spectrogram in, hidden states out.

    **Audio's convolutions, and nothing else the vision models lack.** The
    encoder opens with two `Conv1d`s over 3000 mel frames (the second at stride
    2), then a plain pre-LayerNorm transformer over the 1500 positions that
    leaves. Each Conv1d reaches the stack as a rank-3 `Conv`, so this is the
    survey's first model whose convolutions have no height -- the question it
    asks is whether a 1-D conv lowers to the NPU's 2-D path at all.

    **The encoder, not the model.** The decoder is autoregressive with
    cross-attention over these states; one forward step of it is a separate
    export (and a separate question). **The mel front end stays outside the
    graph**: the STFT is host work in every deployment of this model, and
    `input_features` is what the encoder is specified to take.

    The input is a sample from a normal distribution, which is not what a mel
    spectrogram looks like but is what every other recipe here feeds its
    model. A real clip would change nothing about which dispatches offload.
    """

    def build(dtype):
        import torch
        from transformers import WhisperModel

        encoder = WhisperModel.from_pretrained(checkpoint).encoder.eval()
        if dtype is torch.float16:
            encoder = encoder.half()

        class Encoder(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_features):
                return self.inner(input_features).last_hidden_state

        example = (torch.randn(1, 80, 3000, dtype=dtype),)
        return Encoder(encoder).eval(), example, ["input_features"], ["last_hidden_state"]

    return build


def causal_lm_prefill_recipe(checkpoint: str, tokens: int):
    """A decoder-only language model's prefill step: ids in, logits out.

    One teacher-forced forward over `tokens` positions with no KV cache, which
    is what a serving stack runs once per prompt. The Rocket ABI has no
    autoregressive loop, so decode is a separate pinned export (see
    agent-docs/survey-multimodal.md), as it is for Qwen3.

    **Eager attention**, because the survey wants the explicit
    matmul/softmax/matmul that the transform spec already knows, not
    whichever fused form `sdpa` exports this month. **`use_cache=False`**,
    which also keeps the exporter from emitting `past_key_values` outputs it
    would then have to name.

    The vocabulary projection is the one matmul that never offloads here
    (N > the 4096 Cout cap), and its width differs per family -- SmolLM2's is
    49152, Qwen3's 151936 -- which is part of why more than one decoder is in
    the survey.
    """

    def build(dtype):
        import torch
        from transformers import AutoModelForCausalLM

        from transformers import masking_utils

        # transformers' mask builder looks for packed sequences with
        # `torch.diff`, which the legacy ONNX exporter has no symbolic for
        # (`aten::diff` is unsupported at opset 17). Batch 1 with a single
        # prompt is never packed, so the answer is always "no".
        masking_utils.find_packed_sequence_indices = lambda position_ids: None

        # `dtype` explicitly: checkpoints published in bf16 otherwise load as
        # bf16 whatever the export precision asks for, and the "f32" oracle
        # export comes out as a bf16 graph.
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            attn_implementation="eager",
            use_cache=False,
            dtype=torch.float32,
        ).eval()
        if dtype is torch.float16:
            model = model.half()

        class Prefill(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids):
                return self.inner(input_ids=input_ids, use_cache=False).logits

        example = (torch.randint(0, 30000, (1, tokens), dtype=torch.int64),)
        return Prefill(model).eval(), example, ["input_ids"], ["logits"]

    return build


def segformer_recipe(checkpoint: str, resolution: int):
    """SegFormer semantic segmentation: pixels in, per-class logits at 1/4 scale.

    A hierarchical transformer whose attention is *spatially reduced* by a
    strided convolution on K and V, with a depthwise 3x3 inside every MLP
    (Mix-FFN) and a multi-scale all-MLP decoder that upsamples four feature
    maps to a common size. So it mixes the three op families the survey has
    only seen apart: transformer matmuls, strided and depthwise convolutions,
    and `resize`.

    The logits are at 1/4 resolution, as the model emits them; the bilinear
    upsample to the input size is post-processing in transformers and is left
    out for the same reason the mel front end is left out of Whisper.
    """

    def build(dtype):
        import torch
        from transformers import SegformerForSemanticSegmentation

        model = SegformerForSemanticSegmentation.from_pretrained(checkpoint).eval()
        if dtype is torch.float16:
            model = model.half()

        class Segment(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, pixel_values):
                return self.inner(pixel_values=pixel_values).logits

        example = (torch.randn(1, 3, resolution, resolution, dtype=dtype),)
        return Segment(model).eval(), example, ["pixel_values"], ["logits"]

    return build


# Every model the survey can export, by name. A recipe is a callable taking the
# torch dtype and returning (module, example inputs, input names, output names),
# so a model that needs a wrapper is not a special case in `export` below.
REGISTRY = {
    # The set the repository already measures, here so a re-export is
    # reproducible rather than remembered.
    "mobilenet_v2": torchvision_recipe(
        "mobilenet_v2", "MobileNet_V2_Weights", (1, 3, 224, 224)
    ),
    # Mesa's Teflon publishes RK3588 numbers for MobileNetV1 (docs/teflon.rst),
    # and torchvision has none: timm's, the same 1.0 / 224 architecture.
    "mobilenet_v1": timm_recipe("mobilenetv1_100.ra4_e3600_r224_in1k", (1, 3, 224, 224)),
    "resnet50": torchvision_recipe("resnet50", "ResNet50_Weights", (1, 3, 224, 224)),
    "vgg19": torchvision_recipe("vgg19", "VGG19_Weights", (1, 3, 224, 224)),
    # The two models that carry the 2026-09-09 ceiling raise on a real graph.
    # `wide_resnet50_2` doubles ResNet50's bottleneck widths (to Cout 2048 at
    # 1x1) and `vit_l_16` has the 1024x4096 MLP that LIMITS.md names as the
    # reason `MAX_OUTPUT_CHANNELS` moved from 3584 to 4096.
    "wide_resnet50_2": torchvision_recipe(
        "wide_resnet50_2", "Wide_ResNet50_2_Weights", (1, 3, 224, 224)
    ),
    "vit_l_16": torchvision_recipe("vit_l_16", "ViT_L_16_Weights", (1, 3, 224, 224)),
    "vit_b_16": torchvision_recipe("vit_b_16", "ViT_B_16_Weights", (1, 3, 224, 224)),
    "densenet121": torchvision_recipe(
        "densenet121", "DenseNet121_Weights", (1, 3, 224, 224)
    ),
    "efficientnet_b0": torchvision_recipe(
        "efficientnet_b0", "EfficientNet_B0_Weights", (1, 3, 224, 224)
    ),
    "inception_v3": torchvision_recipe(
        "inception_v3", "Inception_V3_Weights", (1, 3, 299, 299)
    ),
    "resnext50_32x4d": torchvision_recipe(
        "resnext50_32x4d", "ResNeXt50_32X4D_Weights", (1, 3, 224, 224)
    ),
    "convnext_tiny": torchvision_recipe(
        "convnext_tiny", "ConvNeXt_Tiny_Weights", (1, 3, 224, 224)
    ),
    # Vision-language. Two inputs, one of them integer, and a vision tower
    # whose 16x16 patch embedding no matcher claims -- the same shape ViT-L
    # leaves on the CPU.
    "blip": blip_captioning_recipe(
        "Salesforce/blip-image-captioning-base", 384, 16
    ),
    # Matmul only. `bert_base` at 128 tokens is the canonical serving shape;
    # `bert_base_384` is the same weights at a wider `M`, which is the axis
    # that moved to 4096 on 2026-09-09.
    "bert_base": bert_encoder_recipe("google-bert/bert-base-uncased", 128),
    "bert_base_384": bert_encoder_recipe("google-bert/bert-base-uncased", 384),
    "bert_base_sst2": bert_classifier_recipe("textattack/bert-base-uncased-SST-2", 128),
    # The multimodal pilot (agent-docs/survey-multimodal.md): one model per
    # modality the survey did not cover, chosen for ops the ten above lack.
    # A sentence embedder: BERT's op set at hidden size 384, below every cap.
    "bge_small": bert_encoder_recipe("BAAI/bge-small-en-v1.5", 128),
    "whisper_tiny_encoder": whisper_encoder_recipe("openai/whisper-tiny.en"),
    "smollm2_360m": causal_lm_prefill_recipe("HuggingFaceTB/SmolLM2-360M", 128),
    "segformer_b0": segformer_recipe("nvidia/segformer-b0-finetuned-ade-512-512", 512),
}


def ort_constant_fold(path: Path) -> Path:
    """Folds the exporter's runtime shape arithmetic away, via ONNX Runtime.

    `torch.onnx.export` writes `nn.MultiheadAttention`'s reshapes with their
    target shape *computed* -- Shape, Slice, Concat -- rather than as a
    constant, even though every extent is static once the batch is pinned.
    ONNX shape inference cannot see through that, so the Reshape's result type
    is unknown, the importer emits `!torch.vtensor<[],f16>` for it, and
    torch-mlir then fails to legalize the rank-5 Transpose that follows:

        error: failed to legalize operation 'torch.operator' that was
        explicitly marked illegal: "onnx.Transpose" ... perm = [3, 1, 2, 0, 4]
        (!torch.vtensor<[],f16>) -> !torch.vtensor<[],f16>

    ONNX Runtime's BASIC optimization level constant-folds those chains,
    which restores a static shape on every intermediate. BASIC deliberately,
    not EXTENDED: the extended level fuses attention into `com.microsoft`
    contrib ops, which import through an entirely different path with five
    rewrites of its own (see `tools/import_onnx.py`), and this is an export
    we control -- there is no reason to take that path when the plain ops
    import fine.
    """
    import onnxruntime as ort

    folded = path.with_suffix(".folded.onnx")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(folded)
    ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    folded.replace(path)
    print(f"    ONNX Runtime constant folding -> {path.name}")
    return path


def export(
    name: str,
    precision: str,
    out_dir: Path,
    opset: int,
    simplify: bool,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> Path:
    import torch
    import onnx
    from onnx import shape_inference

    dtype = torch.float16 if precision == "fp16" else torch.float32
    model, example, input_names, output_names = REGISTRY[name](dtype)

    # A model whose position embeddings are a fixed table (BLIP's vision
    # tower) has to interpolate them to run at a symbolic resolution.
    if dynamic_axes and "pixel_values" in dynamic_axes and hasattr(model, "interpolate_pos_encoding"):
        model.interpolate_pos_encoding = True
        print("    pixel_values is symbolic: interpolating the position embeddings")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{name}.dyn" if dynamic_axes else name
    path = out_dir / f"{stem}.{precision}.onnx"
    print(f"[1/2] torch.onnx.export -> {path}")
    torch.onnx.export(
        model,
        example,
        str(path),
        opset_version=opset,
        input_names=input_names,
        output_names=output_names,
        do_constant_folding=True,
        dynamo=False,
        dynamic_axes=dynamic_axes or None,
    )

    if simplify:
        path = ort_constant_fold(path)

    print("[2/2] clearing value_info and re-inferring shapes")
    graph = onnx.load(str(path))
    del graph.graph.value_info[:]
    graph = shape_inference.infer_shapes(graph, strict_mode=True)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))

    inputs = ", ".join(
        f"{i.name}{[d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]}"
        for i in graph.graph.input
    )
    print(f"    inputs: {inputs}")
    print(f"    {path.stat().st_size / 1e6:.1f} MB")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(REGISTRY))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--precision", choices=("fp16", "f32"), default="fp16")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--dynamic-axis",
        action="append",
        default=[],
        metavar="INPUT:DIM=NAME",
        help="export INPUT's axis DIM as the dim_param NAME; repeatable",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="skip the ONNX Runtime constant-folding pass",
    )
    args = parser.parse_args()
    dynamic_axes: dict[str, dict[int, str]] = {}
    for entry in args.dynamic_axis:
        target, _, dim_name = entry.partition("=")
        input_name, _, axis = target.partition(":")
        if not (input_name and axis.isdigit() and dim_name):
            raise SystemExit(f"error: --dynamic-axis wants INPUT:DIM=NAME, got {entry!r}")
        dynamic_axes.setdefault(input_name, {})[int(axis)] = dim_name
    export(
        args.model,
        args.precision,
        args.out_dir,
        args.opset,
        not args.no_simplify,
        dynamic_axes,
    )


if __name__ == "__main__":
    main()
