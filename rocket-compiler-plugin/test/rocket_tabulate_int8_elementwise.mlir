// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(rocket-tabulate-int8-elementwise)" %s | FileCheck %s

// QDQ BERT's FFN activation as IREE 3.14 has it after input conversion:
// Q(gelu(DQ(x) + bias)) with a per-channel bias, the erf form of GELU, and
// scalar scales and zero points. The whole chain becomes one lookup into a
// [channels x 256] table, keyed on the bias's loop.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#channel3 = affine_map<(d0, d1, d2) -> (d2)>

// CHECK-DAG:   #[[ID:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG:   #[[KEY:.+]] = affine_map<(d0, d1, d2) -> (d2)>
// CHECK-LABEL: func.func @gelu
// CHECK-SAME:    (%[[X:.+]]: tensor<1x2x4xi8>)
// CHECK-DAG:     %[[TABLE:.+]] = arith.constant dense<[[GELU_TABLE:.+]]> : tensor<1024xi8>
//   Row r of the table starts at r * 256; code -128 is column 0.
// CHECK-DAG:     %[[OFFSETS:.+]] = arith.constant dense<[128, 384, 640, 896]> : tensor<4xi32>
// CHECK:         linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[KEY]], #[[ID]]]
// CHECK-SAME:      ins(%[[X]], %[[OFFSETS]] : tensor<1x2x4xi8>, tensor<4xi32>)
// CHECK:           %[[CODE:.+]] = arith.index_cast %{{.+}} : i8 to index
// CHECK:           %[[BASE:.+]] = arith.index_cast %{{.+}} : i32 to index
// CHECK:           %[[INDEX:.+]] = arith.addi %[[CODE]], %[[BASE]] : index
// CHECK:           tensor.extract %[[TABLE]][%[[INDEX]]] : tensor<1024xi8>
// CHECK-NOT:     erf
// CHECK-NOT:     iree_linalg_ext.quantize_affine
// CHECK-NOT:     iree_linalg_ext.dequantize_affine
func.func @gelu(%x: tensor<1x2x4xi8>) -> tensor<1x2x4xi8> {
  %in_scale = arith.constant 0.101109456 : f32
  %in_zp = arith.constant 43 : i64
  %out_scale = arith.constant 0.0333200656 : f32
  %out_zp = arith.constant -123 : i64
  %bias = arith.constant dense<[0.5, -1.25, 0.0, 2.0]> : tensor<4xf32>
  %sqrt2 = arith.constant dense<1.41421354> : tensor<f32>
  %one = arith.constant dense<1.0> : tensor<f32>
  %half = arith.constant dense<0.5> : tensor<f32>
  %ef = tensor.empty() : tensor<1x2x4xf32>
  %ei = tensor.empty() : tensor<1x2x4xi8>
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #scalar3, #id3], quant_min = -128, quant_max = 127> ins(%x, %in_scale, %in_zp : tensor<1x2x4xi8>, f32, i64) outs(%ef : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %b = linalg.elementwise <add> indexing_maps = [#channel3, #id3, #id3] ins(%bias, %dq : tensor<4xf32>, tensor<1x2x4xf32>) outs(%ef : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %d = linalg.elementwise <div> indexing_maps = [#id3, #scalar3, #id3] ins(%b, %sqrt2 : tensor<1x2x4xf32>, tensor<f32>) outs(%ef : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %e = linalg.elementwise <erf> ins(%d : tensor<1x2x4xf32>) outs(%ef : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %a = linalg.elementwise <add> indexing_maps = [#id3, #scalar3, #id3] ins(%e, %one : tensor<1x2x4xf32>, tensor<f32>) outs(%ef : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %m = linalg.elementwise <mul> ins(%b, %a : tensor<1x2x4xf32>, tensor<1x2x4xf32>) outs(%ef : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %h = linalg.elementwise <mul> indexing_maps = [#id3, #scalar3, #id3] ins(%m, %half : tensor<1x2x4xf32>, tensor<f32>) outs(%ef : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#id3, #scalar3, #scalar3, #id3], quant_min = -128, quant_max = 127> ins(%h, %out_scale, %out_zp : tensor<1x2x4xf32>, f32, i64) outs(%ei : tensor<1x2x4xi8>) -> tensor<1x2x4xi8>
  return %q : tensor<1x2x4xi8>
}

// -----

// The same GELU with a dynamic sequence length, as the symbolic import has
// it: every op's init is sized by a `tensor.dim` of the op before it, the
// root's among them. Those `tensor.dim`s are the only readers of the chain
// outside it; they move to `x`, which has the same shape, and the chain goes.
// The key (the channel) is static, so the table is the static case's.

#idd = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalard = affine_map<(d0, d1, d2) -> ()>
#channeld = affine_map<(d0, d1, d2) -> (d2)>

// CHECK-LABEL: func.func @gelu_dynamic
// CHECK-SAME:    (%[[X:.+]]: tensor<1x?x4xi8>)
// CHECK:         %[[C1:.+]] = arith.constant 1 : index
//   The chain's own inits are dead now; the spec's `apply_dce` drops them.
// CHECK:         tensor.empty({{.+}}) : tensor<1x?x4xf32>
// CHECK:         tensor.empty({{.+}}) : tensor<1x?x4xf32>
// CHECK:         %[[DIM:.+]] = tensor.dim %[[X]], %[[C1]] : tensor<1x?x4xi8>
// CHECK-NEXT:    %[[INIT:.+]] = tensor.empty(%[[DIM]]) : tensor<1x?x4xi8>
// CHECK-DAG:     %[[TABLE:.+]] = arith.constant dense<[[GELU_TABLE]]> : tensor<1024xi8>
// CHECK-DAG:     %[[OFFSETS:.+]] = arith.constant dense<[128, 384, 640, 896]> : tensor<4xi32>
// CHECK:         %[[LOOKUP:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[X]], %[[OFFSETS]] : tensor<1x?x4xi8>, tensor<4xi32>)
// CHECK-SAME:      outs(%[[INIT]] : tensor<1x?x4xi8>)
// CHECK:           tensor.extract %[[TABLE]]
// CHECK:         return %[[LOOKUP]]
// CHECK-NOT:     erf
// CHECK-NOT:     iree_linalg_ext.quantize_affine
// CHECK-NOT:     iree_linalg_ext.dequantize_affine
func.func @gelu_dynamic(%x: tensor<1x?x4xi8>) -> tensor<1x?x4xi8> {
  %c1 = arith.constant 1 : index
  %in_scale = arith.constant 0.101109456 : f32
  %in_zp = arith.constant 43 : i64
  %out_scale = arith.constant 0.0333200656 : f32
  %out_zp = arith.constant -123 : i64
  %bias = arith.constant dense<[0.5, -1.25, 0.0, 2.0]> : tensor<4xf32>
  %sqrt2 = arith.constant dense<1.41421354> : tensor<f32>
  %one = arith.constant dense<1.0> : tensor<f32>
  %half = arith.constant dense<0.5> : tensor<f32>
  %n0 = tensor.dim %x, %c1 : tensor<1x?x4xi8>
  %e0 = tensor.empty(%n0) : tensor<1x?x4xf32>
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#idd, #scalard, #scalard, #idd], quant_min = -128, quant_max = 127> ins(%x, %in_scale, %in_zp : tensor<1x?x4xi8>, f32, i64) outs(%e0 : tensor<1x?x4xf32>) -> tensor<1x?x4xf32>
  %n1 = tensor.dim %dq, %c1 : tensor<1x?x4xf32>
  %ef = tensor.empty(%n1) : tensor<1x?x4xf32>
  %b = linalg.elementwise <add> indexing_maps = [#channeld, #idd, #idd] ins(%bias, %dq : tensor<4xf32>, tensor<1x?x4xf32>) outs(%ef : tensor<1x?x4xf32>) -> tensor<1x?x4xf32>
  %d = linalg.elementwise <div> indexing_maps = [#idd, #scalard, #idd] ins(%b, %sqrt2 : tensor<1x?x4xf32>, tensor<f32>) outs(%ef : tensor<1x?x4xf32>) -> tensor<1x?x4xf32>
  %e = linalg.elementwise <erf> ins(%d : tensor<1x?x4xf32>) outs(%ef : tensor<1x?x4xf32>) -> tensor<1x?x4xf32>
  %a = linalg.elementwise <add> indexing_maps = [#idd, #scalard, #idd] ins(%e, %one : tensor<1x?x4xf32>, tensor<f32>) outs(%ef : tensor<1x?x4xf32>) -> tensor<1x?x4xf32>
  %m = linalg.elementwise <mul> ins(%b, %a : tensor<1x?x4xf32>, tensor<1x?x4xf32>) outs(%ef : tensor<1x?x4xf32>) -> tensor<1x?x4xf32>
  %h = linalg.elementwise <mul> indexing_maps = [#idd, #scalard, #idd] ins(%m, %half : tensor<1x?x4xf32>, tensor<f32>) outs(%ef : tensor<1x?x4xf32>) -> tensor<1x?x4xf32>
  %n2 = tensor.dim %h, %c1 : tensor<1x?x4xf32>
  %ei = tensor.empty(%n2) : tensor<1x?x4xi8>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#idd, #scalard, #scalard, #idd], quant_min = -128, quant_max = 127> ins(%h, %out_scale, %out_zp : tensor<1x?x4xf32>, f32, i64) outs(%ei : tensor<1x?x4xi8>) -> tensor<1x?x4xi8>
  return %q : tensor<1x?x4xi8>
}

// -----

// A requantization with a bias and no transcendental is a few vector ops per
// element; a gather is not obviously cheaper, so it is left alone.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>
#channel2 = affine_map<(d0, d1) -> (d1)>

// CHECK-LABEL: func.func @no_transcendental
// CHECK:         iree_linalg_ext.dequantize_affine
// CHECK:         linalg.elementwise
// CHECK:         iree_linalg_ext.quantize_affine
// CHECK-NOT:     tensor.extract
func.func @no_transcendental(%x: tensor<2x4xi8>) -> tensor<2x4xi8> {
  %s = arith.constant 0.5 : f32
  %bias = arith.constant dense<[0.5, -1.25, 0.0, 2.0]> : tensor<4xf32>
  %ef = tensor.empty() : tensor<2x4xf32>
  %ei = tensor.empty() : tensor<2x4xi8>
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id2, #scalar2, #id2], quant_min = -128, quant_max = 127> ins(%x, %s : tensor<2x4xi8>, f32) outs(%ef : tensor<2x4xf32>) -> tensor<2x4xf32>
  %b = linalg.elementwise <add> indexing_maps = [#channel2, #id2, #id2] ins(%bias, %dq : tensor<4xf32>, tensor<2x4xf32>) outs(%ef : tensor<2x4xf32>) -> tensor<2x4xf32>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#id2, #scalar2, #id2], quant_min = -128, quant_max = 127> ins(%b, %s : tensor<2x4xf32>, f32) outs(%ei : tensor<2x4xi8>) -> tensor<2x4xi8>
  return %q : tensor<2x4xi8>
}

// -----

// An intermediate the rest of the graph also reads stays alive, so the table
// would save nothing: unchanged.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// CHECK-LABEL: func.func @shared_intermediate
// CHECK:         linalg.elementwise <erf>
// CHECK-NOT:     tensor.extract
func.func @shared_intermediate(%x: tensor<2x4xi8>) -> (tensor<2x4xi8>, tensor<2x4xf32>) {
  %s = arith.constant 0.5 : f32
  %ef = tensor.empty() : tensor<2x4xf32>
  %ei = tensor.empty() : tensor<2x4xi8>
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id2, #scalar2, #id2], quant_min = -128, quant_max = 127> ins(%x, %s : tensor<2x4xi8>, f32) outs(%ef : tensor<2x4xf32>) -> tensor<2x4xf32>
  %e = linalg.elementwise <erf> ins(%dq : tensor<2x4xf32>) outs(%ef : tensor<2x4xf32>) -> tensor<2x4xf32>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#id2, #scalar2, #id2], quant_min = -128, quant_max = 127> ins(%e, %s : tensor<2x4xf32>, f32) outs(%ei : tensor<2x4xi8>) -> tensor<2x4xi8>
  return %q, %dq : tensor<2x4xi8>, tensor<2x4xf32>
}

// -----

// Two i8 inputs -- a residual add -- are a function of 65536 code pairs, not
// 256 codes: unchanged.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> ()>

// CHECK-LABEL: func.func @two_inputs
// CHECK:         linalg.elementwise <exp>
// CHECK-NOT:     tensor.extract
func.func @two_inputs(%x: tensor<2x4xi8>, %y: tensor<2x4xi8>) -> tensor<2x4xi8> {
  %s = arith.constant 0.5 : f32
  %ef = tensor.empty() : tensor<2x4xf32>
  %ei = tensor.empty() : tensor<2x4xi8>
  %dx = iree_linalg_ext.dequantize_affine <indexing_maps = [#id2, #scalar2, #id2], quant_min = -128, quant_max = 127> ins(%x, %s : tensor<2x4xi8>, f32) outs(%ef : tensor<2x4xf32>) -> tensor<2x4xf32>
  %dy = iree_linalg_ext.dequantize_affine <indexing_maps = [#id2, #scalar2, #id2], quant_min = -128, quant_max = 127> ins(%y, %s : tensor<2x4xi8>, f32) outs(%ef : tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = linalg.elementwise <add> ins(%dx, %dy : tensor<2x4xf32>, tensor<2x4xf32>) outs(%ef : tensor<2x4xf32>) -> tensor<2x4xf32>
  %e = linalg.elementwise <exp> ins(%sum : tensor<2x4xf32>) outs(%ef : tensor<2x4xf32>) -> tensor<2x4xf32>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#id2, #scalar2, #id2], quant_min = -128, quant_max = 127> ins(%e, %s : tensor<2x4xf32>, f32) outs(%ei : tensor<2x4xi8>) -> tensor<2x4xi8>
  return %q : tensor<2x4xi8>
}
