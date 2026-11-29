// RUN: sed -n 's|^// JSON1: ||p' %s > %t.stale.json
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.stale.json})" %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=STALE
// RUN: sed -n 's|^// JSON2: ||p' %s > %t.good.json
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.good.json classifier=true})" %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OPTIONS
// RUN: sed -n 's|^// JSON3: ||p' %s > %t.inexact.json
// RUN: not iree-opt --pass-pipeline="builtin.module(rocket-quantize{ranges=%t.inexact.json})" %s -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=INEXACT

// A ranges file is tied to one import of one model and one set of options
// by the fingerprint of its tap list (op, ordinal, slot, types). One from
// another import, or made with other --quantize-* options, must never
// quietly mis-assign scales: the pass refuses it.

// JSON1: {"version": 1, "fingerprint": "0123456789abcdef", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": 0.0, "max": 1.0}]}
// STALE: rocket-quantize: '{{.*}}' was made for tap list 0123456789abcdef, but this module and these options give 0b69e432d1d4bb61 (2 taps)

// The right file for this module without --quantize-classifier is still the
// wrong one with it.
// JSON2: {"version": 1, "fingerprint": "0b69e432d1d4bb61", "taps": [{"index": 0, "min": -1.0, "max": 1.0}, {"index": 1, "min": 0.0, "max": 1.0}]}
// OPTIONS: was made for tap list 0b69e432d1d4bb61, but this module and these options give

// The ranges are ORT's float32 values; 0.1 is not one.
// JSON3: {"version": 1, "fingerprint": "0b69e432d1d4bb61", "taps": [{"index": 0, "min": -1.0, "max": 0.1}, {"index": 1, "min": 0.0, "max": 1.0}]}
// INEXACT: tap 0: 1.000000e-01 is not a finite float32

module {
  func.func @main_graph(%arg0: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
    %w = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0.5> : tensor<1x1x1x1xf32>} : () -> !torch.vtensor<[1,1,1,1],f32>
    %0 = torch.operator "onnx.Conv"(%arg0, %w) : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,1,1],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    %1 = torch.operator "onnx.Relu"(%0) : (!torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,1,2,2],f32>
    return %1 : !torch.vtensor<[1,1,2,2],f32>
  }
}
