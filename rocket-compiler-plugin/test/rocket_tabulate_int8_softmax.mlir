// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(rocket-tabulate-int8-softmax)" %s | FileCheck %s

// QDQ BERT's attention softmax as it reaches the end of the transform spec:
// the requantized Q·Kᵀ score dequantized, an additive mask of 0 or -inf
// broadcast over the heads, the importer's max-with-argmax reduction on the
// collapsed tensor, then sub, exp, sum, divide, a NaN guard and the
// quantization. The row max moves onto the int8 codes and the exp becomes a
// gather from a [256 x 256] table; the sum, division, guard and quantization
// are untouched.

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> ()>
#row4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>
#heads4 = affine_map<(d0, d1, d2, d3) -> (d0, 0, d2, d3)>
#one4 = affine_map<(d0, d1, d2, d3) -> (0)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#row3 = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-DAG:   #[[ID:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-DAG:   #[[HEADS:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, 0, d2, d3)>
// CHECK-DAG:   #[[ROW:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
// CHECK-LABEL: func.func @attention_softmax
// CHECK-SAME:    (%[[S:.+]]: tensor<1x2x4x4xi8>, %[[MASK:.+]]: tensor<1x1x4x4xi1>)
//   The mask term the rewrite reads is the f32 select, kept.
// CHECK:         %[[TERM:.+]] = linalg.elementwise <select>
// CHECK:         %[[INIT:.+]] = linalg.fill ins(%{{.+}} : i8) outs(%{{.+}} : tensor<1x2x4xi8>)
// CHECK:         %[[TOP:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[HEADS]], #[[ROW]]]
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "parallel", "reduction"]
// CHECK-SAME:      ins(%[[S]], %[[TERM]] : tensor<1x2x4x4xi8>, tensor<1x1x4x4xf32>)
// CHECK-SAME:      outs(%[[INIT]] : tensor<1x2x4xi8>)
// CHECK:           arith.cmpf oeq
// CHECK:           arith.select
// CHECK:           arith.maxsi
//   Entry 0 is (top -128, code -128): exp(0) = 1.0; entry 1 is a code above
//   the top, never read unmasked: 0.
// CHECK:         %[[TABLE:.+]] = arith.constant dense<"0x0000803F00000000{{.*}}"> : tensor<65536xf32>
// CHECK:         %[[E:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[HEADS]], #[[ROW]], #[[ID]]]
// CHECK-SAME:      ins(%[[S]], %[[TERM]], %[[TOP]] : tensor<1x2x4x4xi8>, tensor<1x1x4x4xf32>, tensor<1x2x4xi8>)
// CHECK:           arith.muli
// CHECK:           tensor.extract %[[TABLE]]
// CHECK:           arith.select
// CHECK-NOT:     <exp>
// CHECK-NOT:     arith.maximumf
// CHECK:         linalg.reduce ins(%{{.+}} : tensor<2x4x4xf32>)
// CHECK:         linalg.elementwise <div>
// CHECK:         iree_linalg_ext.quantize_affine
func.func @attention_softmax(%s: tensor<1x2x4x4xi8>, %mask: tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xi8> {
  %scale = arith.constant 0.0830618143 : f32
  %zp = arith.constant -9 : i64
  %out_scale = arith.constant 0.00377752935 : f32
  %out_zp = arith.constant -128 : i64
  %zero = arith.constant 0.000000e+00 : f32
  %minus_inf = arith.constant 0xFF800000 : f32
  %c0_i64 = arith.constant 0 : i64
  %keep = arith.constant dense<0.000000e+00> : tensor<1xf32>
  %drop = arith.constant dense<0xFF800000> : tensor<1xf32>
  %ef = tensor.empty() : tensor<1x2x4x4xf32>
  %ei = tensor.empty() : tensor<1x2x4x4xi8>
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id4, #scalar4, #scalar4, #id4], quant_min = -128, quant_max = 127> ins(%s, %scale, %zp : tensor<1x2x4x4xi8>, f32, i64) outs(%ef : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %em = tensor.empty() : tensor<1x1x4x4xf32>
  %term = linalg.elementwise <select> indexing_maps = [#id4, #one4, #one4, #id4] ins(%mask, %keep, %drop : tensor<1x1x4x4xi1>, tensor<1xf32>, tensor<1xf32>) outs(%em : tensor<1x1x4x4xf32>) -> tensor<1x1x4x4xf32>
  %x = linalg.elementwise <add> indexing_maps = [#id4, #heads4, #id4] ins(%dq, %term : tensor<1x2x4x4xf32>, tensor<1x1x4x4xf32>) outs(%ef : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %xc = tensor.collapse_shape %x [[0, 1], [2], [3]] : tensor<1x2x4x4xf32> into tensor<2x4x4xf32>
  %mf = tensor.empty() : tensor<2x4xf32>
  %mi = tensor.empty() : tensor<2x4xi64>
  %mfill = linalg.fill ins(%minus_inf : f32) outs(%mf : tensor<2x4xf32>) -> tensor<2x4xf32>
  %ifill = linalg.fill ins(%c0_i64 : i64) outs(%mi : tensor<2x4xi64>) -> tensor<2x4xi64>
  %max:2 = linalg.generic {indexing_maps = [#id3, #row3, #row3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%xc : tensor<2x4x4xf32>) outs(%mfill, %ifill : tensor<2x4xf32>, tensor<2x4xi64>) {
  ^bb0(%in: f32, %out: f32, %out_i: i64):
    %k = linalg.index 2 : index
    %ki = arith.index_cast %k : index to i64
    %m = arith.maximumf %in, %out : f32
    %gt = arith.cmpf ogt, %in, %out : f32
    %arg = arith.select %gt, %ki, %out_i : i64
    linalg.yield %m, %arg : f32, i64
  } -> (tensor<2x4xf32>, tensor<2x4xi64>)
  %maxe = tensor.expand_shape %max#0 [[0, 1], [2, 3]] output_shape [1, 2, 4, 1] : tensor<2x4xf32> into tensor<1x2x4x1xf32>
  %sub = linalg.elementwise <sub> indexing_maps = [#id4, #row4, #id4] ins(%x, %maxe : tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) outs(%ef : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %exp = linalg.elementwise <exp> ins(%sub : tensor<1x2x4x4xf32>) outs(%ef : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %ec = tensor.collapse_shape %exp [[0, 1], [2], [3]] : tensor<1x2x4x4xf32> into tensor<2x4x4xf32>
  %sf = linalg.fill ins(%zero : f32) outs(%mf : tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = linalg.reduce ins(%ec : tensor<2x4x4xf32>) outs(%sf : tensor<2x4xf32>) dimensions = [2]
    (%in: f32, %init: f32) {
      %a = arith.addf %in, %init : f32
      linalg.yield %a : f32
    }
  %sume = tensor.expand_shape %sum [[0, 1], [2, 3]] output_shape [1, 2, 4, 1] : tensor<2x4xf32> into tensor<1x2x4x1xf32>
  %p = linalg.elementwise <div> indexing_maps = [#id4, #row4, #id4] ins(%exp, %sume : tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) outs(%ef : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %q = iree_linalg_ext.quantize_affine <indexing_maps = [#id4, #scalar4, #scalar4, #id4], quant_min = -128, quant_max = 127> ins(%p, %out_scale, %out_zp : tensor<1x2x4x4xf32>, f32, i64) outs(%ei : tensor<1x2x4x4xi8>) -> tensor<1x2x4x4xi8>
  return %q : tensor<1x2x4x4xi8>
}

// -----

// No mask, no reshapes: a rank-3 softmax read straight off the reduction.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#row3 = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-LABEL: func.func @unmasked
// CHECK:         linalg.generic
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "reduction"]
// CHECK:           arith.maxsi
// CHECK:         tensor<65536xf32>
// CHECK:         linalg.generic
// CHECK:           tensor.extract
// CHECK-NOT:     <exp>
func.func @unmasked(%s: tensor<2x4x8xi8>) -> tensor<2x4x8xf32> {
  %scale = arith.constant 0.125 : f32
  %zp = arith.constant 3 : i64
  %minus_inf = arith.constant 0xFF800000 : f32
  %ef = tensor.empty() : tensor<2x4x8xf32>
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #scalar3, #id3], quant_min = -128, quant_max = 127> ins(%s, %scale, %zp : tensor<2x4x8xi8>, f32, i64) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  %mf = tensor.empty() : tensor<2x4xf32>
  %mfill = linalg.fill ins(%minus_inf : f32) outs(%mf : tensor<2x4xf32>) -> tensor<2x4xf32>
  %max = linalg.reduce ins(%dq : tensor<2x4x8xf32>) outs(%mfill : tensor<2x4xf32>) dimensions = [2]
    (%in: f32, %init: f32) {
      %m = arith.maximumf %in, %init : f32
      linalg.yield %m : f32
    }
  %sub = linalg.elementwise <sub> indexing_maps = [#id3, #row3, #id3] ins(%dq, %max : tensor<2x4x8xf32>, tensor<2x4xf32>) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  %exp = linalg.elementwise <exp> ins(%sub : tensor<2x4x8xf32>) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  return %exp : tensor<2x4x8xf32>
}

// -----

// A float score (fp16/f32 attention): the row max is not a function of a
// code, so it is left alone.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#row3 = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-LABEL: func.func @float_score
// CHECK:         linalg.reduce
// CHECK:         <sub>
// CHECK:         <exp>
// CHECK-NOT:     tensor.extract
func.func @float_score(%x: tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
  %minus_inf = arith.constant 0xFF800000 : f32
  %ef = tensor.empty() : tensor<2x4x8xf32>
  %mf = tensor.empty() : tensor<2x4xf32>
  %mfill = linalg.fill ins(%minus_inf : f32) outs(%mf : tensor<2x4xf32>) -> tensor<2x4xf32>
  %max = linalg.reduce ins(%x : tensor<2x4x8xf32>) outs(%mfill : tensor<2x4xf32>) dimensions = [2]
    (%in: f32, %init: f32) {
      %m = arith.maximumf %in, %init : f32
      linalg.yield %m : f32
    }
  %sub = linalg.elementwise <sub> indexing_maps = [#id3, #row3, #id3] ins(%x, %max : tensor<2x4x8xf32>, tensor<2x4xf32>) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  %exp = linalg.elementwise <exp> ins(%sub : tensor<2x4x8xf32>) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  return %exp : tensor<2x4x8xf32>
}

// -----

// A finite mask value (-10000 rather than -inf) is a real addend: the masked
// positions' exp is not 0 and the max may be one of them, so it is left alone.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#scalar3 = affine_map<(d0, d1, d2) -> ()>
#row3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#one3 = affine_map<(d0, d1, d2) -> (0)>

// CHECK-LABEL: func.func @finite_mask
// CHECK:         <exp>
// CHECK-NOT:     tensor.extract
func.func @finite_mask(%s: tensor<2x4x8xi8>, %mask: tensor<2x4x8xi1>) -> tensor<2x4x8xf32> {
  %scale = arith.constant 0.125 : f32
  %zp = arith.constant 3 : i64
  %minus_inf = arith.constant 0xFF800000 : f32
  %keep = arith.constant dense<0.000000e+00> : tensor<1xf32>
  %drop = arith.constant dense<-1.000000e+04> : tensor<1xf32>
  %ef = tensor.empty() : tensor<2x4x8xf32>
  %dq = iree_linalg_ext.dequantize_affine <indexing_maps = [#id3, #scalar3, #scalar3, #id3], quant_min = -128, quant_max = 127> ins(%s, %scale, %zp : tensor<2x4x8xi8>, f32, i64) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  %term = linalg.elementwise <select> indexing_maps = [#id3, #one3, #one3, #id3] ins(%mask, %keep, %drop : tensor<2x4x8xi1>, tensor<1xf32>, tensor<1xf32>) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  %x = linalg.elementwise <add> ins(%dq, %term : tensor<2x4x8xf32>, tensor<2x4x8xf32>) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  %mf = tensor.empty() : tensor<2x4xf32>
  %mfill = linalg.fill ins(%minus_inf : f32) outs(%mf : tensor<2x4xf32>) -> tensor<2x4xf32>
  %max = linalg.reduce ins(%x : tensor<2x4x8xf32>) outs(%mfill : tensor<2x4xf32>) dimensions = [2]
    (%in: f32, %init: f32) {
      %m = arith.maximumf %in, %init : f32
      linalg.yield %m : f32
    }
  %sub = linalg.elementwise <sub> indexing_maps = [#id3, #row3, #id3] ins(%x, %max : tensor<2x4x8xf32>, tensor<2x4xf32>) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  %exp = linalg.elementwise <exp> ins(%sub : tensor<2x4x8xf32>) outs(%ef : tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
  return %exp : tensor<2x4x8xf32>
}
