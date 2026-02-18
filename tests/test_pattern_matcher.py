#!/usr/bin/env python3
"""Unit tests for PatternMatcher."""

import pytest
import numpy as np
import onnx
from onnx import helper, numpy_helper

from npu.onnx import PatternMatcher
from npu.ir import (MatmulOp, ElementwiseOp, Conv2DOp, MaxPoolOp, ConcatOp,
                    SigmoidOp, SiLUOp, RoPEOp, SoftmaxOp, TransposeOp, SliceOp, GatherOp, ScatterNDOp,
                    WhereOp, EqualOp, RMSNormOp, SkipRMSNormOp, GroupQueryAttentionOp, ReduceSumOp, ShapeOp,
                    RotaryEmbeddingOp, LayerNormOp, PowOp, SqrtOp, SplitOp)


def create_simple_matmul_onnx(M=1, K=128, N=256):
    """Create a simple ONNX model with MatMul operation.

    Args:
        M: Batch/sequence dimension
        K: Inner dimension
        N: Output dimension

    Returns:
        ONNX model
    """
    # Create input/output tensors
    A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, [M, K])
    B = helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, [K, N])
    C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT, [M, N])

    # Create MatMul node
    matmul_node = helper.make_node(
        'MatMul',
        inputs=['A', 'B'],
        outputs=['C'],
        name='matmul1',
    )

    # Create graph
    graph = helper.make_graph(
        [matmul_node],
        'simple_matmul',
        [A, B],
        [C],
    )

    # Create model
    model = helper.make_model(graph)
    model.opset_import[0].version = 13

    return model


def create_matmul_with_relu_onnx(M=1, K=64, N=128):
    """Create ONNX model with MatMul + ReLU.

    Args:
        M: Batch dimension
        K: Inner dimension
        N: Output dimension

    Returns:
        ONNX model
    """
    A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, [M, K])
    B = helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, [K, N])
    C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT, [M, N])
    D = helper.make_tensor_value_info('D', onnx.TensorProto.FLOAT, [M, N])

    matmul_node = helper.make_node('MatMul', ['A', 'B'], ['C'], name='matmul1')
    relu_node = helper.make_node('Relu', ['C'], ['D'], name='relu1')

    graph = helper.make_graph(
        [matmul_node, relu_node],
        'matmul_relu',
        [A, B],
        [D],
    )

    model = helper.make_model(graph)
    model.opset_import[0].version = 13

    return model


def create_elementwise_onnx(op_type='Add'):
    """Create ONNX model with elementwise operation.

    Args:
        op_type: Operation type (Add, Mul, Sigmoid, etc.)

    Returns:
        ONNX model
    """
    if op_type in ('Add', 'Mul', 'Sub', 'Div'):
        # Binary operation
        A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, [1, 64])
        B = helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, [1, 64])
        C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT, [1, 64])

        node = helper.make_node(op_type, ['A', 'B'], ['C'], name=f'{op_type.lower()}_1')

        graph = helper.make_graph(
            [node],
            f'{op_type.lower()}_op',
            [A, B],
            [C],
        )
    else:
        # Unary operation
        A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, [1, 64])
        B = helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, [1, 64])

        node = helper.make_node(op_type, ['A'], ['B'], name=f'{op_type.lower()}_1')

        graph = helper.make_graph(
            [node],
            f'{op_type.lower()}_op',
            [A],
            [B],
        )

    model = helper.make_model(graph)
    model.opset_import[0].version = 13

    return model


def create_mlp_onnx():
    """Create simple 2-layer MLP ONNX model.

    Returns:
        ONNX model
    """
    # Input
    input_vi = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 128])

    # Layer 1 weights
    w1_value = np.random.randn(128, 256).astype(np.float32)
    w1 = helper.make_tensor('W1', onnx.TensorProto.FLOAT, [128, 256], w1_value.flatten())

    # Layer 1
    hidden_vi = helper.make_tensor_value_info('hidden', onnx.TensorProto.FLOAT, [1, 256])

    # Layer 2 weights
    w2_value = np.random.randn(256, 64).astype(np.float32)
    w2 = helper.make_tensor('W2', onnx.TensorProto.FLOAT, [256, 64], w2_value.flatten())

    # Output
    output_vi = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 64])

    # Operations
    matmul1 = helper.make_node('MatMul', ['input', 'W1'], ['hidden'], name='layer1_matmul')
    relu1 = helper.make_node('Relu', ['hidden'], ['hidden'], name='layer1_relu')
    matmul2 = helper.make_node('MatMul', ['hidden', 'W2'], ['output'], name='layer2_matmul')

    graph = helper.make_graph(
        [matmul1, relu1, matmul2],
        'mlp',
        [input_vi],
        [output_vi],
        [w1, w2],
    )

    model = helper.make_model(graph)
    model.opset_import[0].version = 13

    return model


class TestPatternMatcher:
    """Tests for PatternMatcher class."""

    def test_match_simple_matmul(self):
        """Test matching simple MatMul model."""
        onnx_model = create_simple_matmul_onnx(M=1, K=128, N=256)

        matcher = PatternMatcher()
        graph = matcher.match(onnx_model)

        # Verify graph structure
        assert len(graph.ops) == 1
        assert len(graph.tensors) == 3

        # Verify op
        op = graph.ops[0]
        assert isinstance(op, MatmulOp)
        assert op.name == 'matmul1'
        assert op.M == 1
        assert op.K == 128
        assert op.N == 256

        # Verify inputs/outputs
        assert 'A' in graph.inputs
        assert 'B' in graph.inputs
        assert 'C' in graph.outputs

    def test_match_matmul_relu(self):
        """Test matching MatMul + ReLU model."""
        onnx_model = create_matmul_with_relu_onnx()

        matcher = PatternMatcher()
        graph = matcher.match(onnx_model)

        # Should have 2 ops: MatMul and Relu
        assert len(graph.ops) == 2

        matmul_op = graph.ops[0]
        relu_op = graph.ops[1]

        assert isinstance(matmul_op, MatmulOp)
        assert isinstance(relu_op, ElementwiseOp)
        assert relu_op.op_type == 'Relu'

    def test_match_elementwise_add(self):
        """Test matching Add operation."""
        onnx_model = create_elementwise_onnx('Add')

        matcher = PatternMatcher()
        graph = matcher.match(onnx_model)

        # Should have 1 op
        assert len(graph.ops) == 1

        op = graph.ops[0]
        assert isinstance(op, ElementwiseOp)
        assert op.op_type == 'Add'
        assert op.n_inputs == 2
        assert op.is_binary

    def test_match_elementwise_unary(self):
        """Test matching Sigmoid operation."""
        onnx_model = create_elementwise_onnx('Sigmoid')

        matcher = PatternMatcher()
        graph = matcher.match(onnx_model)

        op = graph.ops[0]
        assert isinstance(op, SigmoidOp)

    def test_match_silu_custom_op(self):
        """Test matching custom SiLU op to SiLUOp."""
        A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, [1, 64])
        B = helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, [1, 64])
        silu_node = helper.make_node('SiLU', ['A'], ['B'], name='silu1')
        graph = helper.make_graph([silu_node], 'silu_graph', [A], [B])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        matched = matcher.match(model)
        assert len(matched.ops) == 1
        assert isinstance(matched.ops[0], SiLUOp)

    def test_match_rope_custom_op(self):
        """Test matching RotaryEmbedding custom op to RoPEOp."""
        X = helper.make_tensor_value_info('X', onnx.TensorProto.FLOAT, [1, 8])
        C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT, [1, 8])
        S = helper.make_tensor_value_info('S', onnx.TensorProto.FLOAT, [1, 8])
        Y = helper.make_tensor_value_info('Y', onnx.TensorProto.FLOAT, [1, 8])
        rope_node = helper.make_node('RotaryEmbedding', ['X', 'C', 'S'], ['Y'], name='rope1')
        graph = helper.make_graph([rope_node], 'rope_graph', [X, C, S], [Y])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        matched = matcher.match(model)
        assert len(matched.ops) == 1
        assert isinstance(matched.ops[0], RoPEOp)

    def test_match_rotary_embedding_ort_op(self):
        """Test matching ORT RotaryEmbedding signature to RotaryEmbeddingOp."""
        X = helper.make_tensor_value_info('X', onnx.TensorProto.FLOAT, [1, 1, 64])
        P = helper.make_tensor_value_info('P', onnx.TensorProto.INT64, [1, 1])
        C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT, [8192, 32])
        S = helper.make_tensor_value_info('S', onnx.TensorProto.FLOAT, [8192, 32])
        Y = helper.make_tensor_value_info('Y', onnx.TensorProto.FLOAT, [1, 1, 64])
        rope_node = helper.make_node('RotaryEmbedding', ['X', 'P', 'C', 'S'], ['Y'], name='rope_ort1')
        graph = helper.make_graph([rope_node], 'rope_ort_graph', [X, P, C, S], [Y])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matched = PatternMatcher().match(model)
        assert len(matched.ops) == 1
        assert isinstance(matched.ops[0], RotaryEmbeddingOp)

    def test_match_simplified_layernorm(self):
        """Test matching SimplifiedLayerNormalization → RMSNormOp."""
        x = helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1, 16])
        y = helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1, 16])
        w_val = np.ones((16,), dtype=np.float32)
        w = helper.make_tensor('w', onnx.TensorProto.FLOAT, [16], w_val)
        node = helper.make_node(
            'SimplifiedLayerNormalization',
            ['x', 'w'],
            ['y'],
            name='rms1',
            epsilon=1e-5,
            axis=-1,
        )
        graph = helper.make_graph([node], 'rms_graph', [x], [y], [w])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matched = PatternMatcher().match(model)
        assert len(matched.ops) == 1
        op = matched.ops[0]
        assert isinstance(op, RMSNormOp)
        assert op.eps == pytest.approx(1e-5)
        assert op.axis == -1

    def test_match_skip_simplified_layernorm_optional_outputs(self):
        """Test matching SkipSimplifiedLayerNormalization with empty optional outputs."""
        x = helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1, 16])
        skip = helper.make_tensor_value_info('skip', onnx.TensorProto.FLOAT, [1, 16])
        y = helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1, 16])
        y_res = helper.make_tensor_value_info('y_res', onnx.TensorProto.FLOAT, [1, 16])
        w_val = np.ones((16,), dtype=np.float32)
        w = helper.make_tensor('w', onnx.TensorProto.FLOAT, [16], w_val)
        node = helper.make_node(
            'SkipSimplifiedLayerNormalization',
            ['x', 'skip', 'w'],
            ['y', '', '', 'y_res'],
            name='skip_rms1',
            epsilon=1e-5,
        )
        graph = helper.make_graph([node], 'skip_rms_graph', [x, skip], [y, y_res], [w])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matched = PatternMatcher().match(model)
        assert len(matched.ops) == 1
        op = matched.ops[0]
        assert isinstance(op, SkipRMSNormOp)
        assert op.residual_out is not None
        assert op.residual_out.name == 'y_res'
        assert '' not in matched.tensors

    def test_match_group_query_attention(self):
        """Test matching GroupQueryAttention → GroupQueryAttentionOp."""
        q = helper.make_tensor_value_info('q', onnx.TensorProto.FLOAT, [1, 1, 16])
        k = helper.make_tensor_value_info('k', onnx.TensorProto.FLOAT, [1, 1, 8])
        v = helper.make_tensor_value_info('v', onnx.TensorProto.FLOAT, [1, 1, 8])
        pk = helper.make_tensor_value_info('pk', onnx.TensorProto.FLOAT, [1, 2, 1, 4])
        pv = helper.make_tensor_value_info('pv', onnx.TensorProto.FLOAT, [1, 2, 1, 4])
        mask = helper.make_tensor_value_info('mask', onnx.TensorProto.FLOAT, [1, 1, 1, 2])
        seqlen = helper.make_tensor_value_info('seqlen', onnx.TensorProto.INT32, [])
        y = helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1, 1, 16])
        yk = helper.make_tensor_value_info('yk', onnx.TensorProto.FLOAT, [1, 2, 2, 4])
        yv = helper.make_tensor_value_info('yv', onnx.TensorProto.FLOAT, [1, 2, 2, 4])

        node = helper.make_node(
            'GroupQueryAttention',
            ['q', 'k', 'v', 'pk', 'pv', 'mask', 'seqlen', '', ''],
            ['y', 'yk', 'yv'],
            name='gqa1',
            num_heads=4,
            kv_num_heads=2,
            scale=0.5,
        )
        graph = helper.make_graph([node], 'gqa_graph', [q, k, v, pk, pv, mask, seqlen], [y, yk, yv])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matched = PatternMatcher().match(model)
        assert len(matched.ops) == 1
        op = matched.ops[0]
        assert isinstance(op, GroupQueryAttentionOp)
        assert op.num_heads == 4
        assert op.kv_num_heads == 2

    def test_match_shape(self):
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 3, 8, 8])
        out = helper.make_tensor_value_info('shape_out', onnx.TensorProto.INT64, [4])
        node = helper.make_node('Shape', ['input'], ['shape_out'], name='shape1')
        graph = helper.make_graph([node], 'shape_graph', [inp], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matched = PatternMatcher().match(model)
        assert len(matched.ops) == 1
        assert isinstance(matched.ops[0], ShapeOp)

    def test_match_reducesum(self):
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [2, 3, 4])
        out = helper.make_tensor_value_info('sum_out', onnx.TensorProto.FLOAT, [2, 3, 1])
        axes_val = np.array([2], dtype=np.int64)
        axes = helper.make_tensor('axes', onnx.TensorProto.INT64, [1], axes_val)
        node = helper.make_node('ReduceSum', ['input', 'axes'], ['sum_out'], name='rs1', keepdims=1)
        graph = helper.make_graph([node], 'reducesum_graph', [inp], [out], [axes])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matched = PatternMatcher().match(model)
        assert len(matched.ops) == 1
        op = matched.ops[0]
        assert isinstance(op, ReduceSumOp)
        assert op.axes == (2,)

    def test_match_mlp(self):
        """Test matching 2-layer MLP."""
        onnx_model = create_mlp_onnx()

        matcher = PatternMatcher()
        graph = matcher.match(onnx_model)

        # Should have 4 ops: MatMul, Relu, MatMul
        # Note: Relu is in-place so we get 3 ops
        assert len(graph.ops) >= 3

        # Verify first layer
        matmul1 = graph.ops[0]
        assert isinstance(matmul1, MatmulOp)
        assert matmul1.name == 'layer1_matmul'

        relu1 = graph.ops[1]
        assert isinstance(relu1, ElementwiseOp)
        assert relu1.op_type == 'Relu'

        # Verify inputs/outputs
        assert 'input' in graph.inputs
        assert 'output' in graph.outputs

    def test_extract_tensor_info(self):
        """Test tensor info extraction."""
        onnx_model = create_simple_matmul_onnx(M=2, K=64, N=128)

        matcher = PatternMatcher()
        matcher._extract_tensor_info(onnx_model)

        # Check tensor info
        assert 'A' in matcher.tensor_info
        assert 'B' in matcher.tensor_info
        assert 'C' in matcher.tensor_info

        # Check shapes
        assert matcher.tensor_info['A'].shape == (2, 64)
        assert matcher.tensor_info['B'].shape == (64, 128)
        assert matcher.tensor_info['C'].shape == (2, 128)

    def test_tensor_shapes_preserved(self):
        """Test that tensor shapes are preserved in OpGraph."""
        onnx_model = create_simple_matmul_onnx(M=4, K=32, N=64)

        matcher = PatternMatcher()
        graph = matcher.match(onnx_model)

        # Verify shapes in OpGraph
        A = graph.get_tensor('A')
        B = graph.get_tensor('B')
        C = graph.get_tensor('C')

        assert A.shape == (4, 32)
        assert B.shape == (32, 64)
        assert C.shape == (4, 64)

    def test_multiple_ops(self):
        """Test model with multiple different operations."""
        # Create model: MatMul → Add → Sigmoid
        A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, [1, 64])
        B = helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, [64, 128])
        C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT, [1, 128])
        D = helper.make_tensor_value_info('D', onnx.TensorProto.FLOAT, [1, 128])

        matmul = helper.make_node('MatMul', ['A', 'B'], ['C'], name='matmul1')
        add = helper.make_node('Add', ['C', 'C'], ['C'], name='add1')  # In-place
        sigmoid = helper.make_node('Sigmoid', ['C'], ['D'], name='sigmoid1')

        graph = helper.make_graph(
            [matmul, add, sigmoid],
            'multi_op',
            [A, B],
            [D],
        )

        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        # Should have 3 ops
        assert len(op_graph.ops) == 3

        assert isinstance(op_graph.ops[0], MatmulOp)
        assert isinstance(op_graph.ops[1], ElementwiseOp)
        assert op_graph.ops[1].op_type == 'Add'
        assert isinstance(op_graph.ops[2], SigmoidOp)


    def test_match_conv2d(self):
        """Test matching Conv → Conv2DOp with correct HWC shapes."""
        # Input: NCHW (1, 3, 8, 8), Weight: (16, 3, 3, 3), stride=1, pad=1
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 3, 8, 8])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 16, 8, 8])

        weight_val = np.zeros((16, 3, 3, 3), dtype=np.float32)
        weight = helper.make_tensor('W', onnx.TensorProto.FLOAT, [16, 3, 3, 3], weight_val.flatten())

        conv_node = helper.make_node(
            'Conv', ['input', 'W'], ['output'], name='conv1',
            kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1],
        )

        graph = helper.make_graph([conv_node], 'conv_test', [inp], [out], [weight])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, Conv2DOp)
        assert op.kernel_size == (3, 3)
        assert op.strides == (1, 1)
        # ONNX pads [top,left,bottom,right] → IR (top,bottom,left,right)
        assert op.padding == (1, 1, 1, 1)
        assert op.input.shape == (8, 8, 3)   # HWC
        assert op.output.shape == (8, 8, 16)  # HWC
        assert op.groups == 1
        assert op.bias is None

    def test_match_conv2d_with_bias(self):
        """Test matching Conv with bias → Conv2DOp with bias tensor set."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 3, 8, 8])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 16, 8, 8])

        weight_val = np.zeros((16, 3, 3, 3), dtype=np.float32)
        weight = helper.make_tensor('W', onnx.TensorProto.FLOAT, [16, 3, 3, 3], weight_val.flatten())
        bias_val = np.zeros(16, dtype=np.float32)
        bias = helper.make_tensor('B', onnx.TensorProto.FLOAT, [16], bias_val.flatten())

        conv_node = helper.make_node(
            'Conv', ['input', 'W', 'B'], ['output'], name='conv_bias',
            kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1],
        )

        graph = helper.make_graph([conv_node], 'conv_bias_test', [inp], [out], [weight, bias])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        op = op_graph.ops[0]
        assert isinstance(op, Conv2DOp)
        assert op.bias is not None
        assert op.bias.shape == (16,)

    def test_match_maxpool(self):
        """Test matching MaxPool → MaxPoolOp with correct attrs."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 64, 112, 112])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 64, 56, 56])

        pool_node = helper.make_node(
            'MaxPool', ['input'], ['output'], name='pool1',
            kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1],
        )

        graph = helper.make_graph([pool_node], 'pool_test', [inp], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, MaxPoolOp)
        assert op.kernel_size == (3, 3)
        assert op.strides == (2, 2)
        assert op.padding == (1, 1, 1, 1)
        assert op.input.shape == (112, 112, 64)  # HWC
        assert op.output.shape == (56, 56, 64)    # HWC

    def test_match_concat(self):
        """Test matching 2-input Concat → ConcatOp with correct channel sum."""
        a = helper.make_tensor_value_info('a', onnx.TensorProto.FLOAT, [1, 32, 16, 16])
        b = helper.make_tensor_value_info('b', onnx.TensorProto.FLOAT, [1, 64, 16, 16])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 96, 16, 16])

        concat_node = helper.make_node(
            'Concat', ['a', 'b'], ['output'], name='concat1', axis=1,
        )

        graph = helper.make_graph([concat_node], 'concat_test', [a, b], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, ConcatOp)
        assert len(op.concat_inputs) == 2
        assert op.concat_inputs[0].shape == (16, 16, 32)  # HWC
        assert op.concat_inputs[1].shape == (16, 16, 64)  # HWC
        assert op.output.shape == (16, 16, 96)             # HWC
        assert op.axis == -1

    def test_match_reshape(self):
        """Test matching Reshape → no op, output tensor has target shape."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 512])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 512])

        shape_val = np.array([1, -1], dtype=np.int64)
        shape_tensor = helper.make_tensor('shape', onnx.TensorProto.INT64, [2], shape_val)

        reshape_node = helper.make_node(
            'Reshape', ['input', 'shape'], ['output'], name='reshape1',
        )

        graph = helper.make_graph([reshape_node], 'reshape_test', [inp], [out], [shape_tensor])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        # Reshape produces no op
        assert len(op_graph.ops) == 0
        # But the output tensor shape should be correct
        out_tensor = op_graph.get_tensor('output')
        assert out_tensor.shape == (1, 512)

    def test_match_gemm_with_bias(self):
        """Test matching Gemm with 3 inputs → MatmulOp with bias set."""
        A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, [1, 128])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 64])

        w_val = np.zeros((128, 64), dtype=np.float32)
        W = helper.make_tensor('W', onnx.TensorProto.FLOAT, [128, 64], w_val.flatten())
        b_val = np.zeros(64, dtype=np.float32)
        B = helper.make_tensor('B', onnx.TensorProto.FLOAT, [64], b_val.flatten())

        gemm_node = helper.make_node(
            'Gemm', ['A', 'W', 'B'], ['output'], name='gemm1',
        )

        graph = helper.make_graph([gemm_node], 'gemm_bias_test', [A], [out], [W, B])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, MatmulOp)
        assert op.bias is not None
        assert op.bias.shape == (64,)


    def test_match_softmax(self):
        """Test matching Softmax → SoftmaxOp."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 10])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 10])

        softmax_node = helper.make_node(
            'Softmax', ['input'], ['output'], name='softmax1', axis=1,
        )

        graph = helper.make_graph([softmax_node], 'softmax_test', [inp], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, SoftmaxOp)
        assert op.axis == 1
        assert op.input.shape == (1, 10)
        assert op.output.shape == (1, 10)

    def test_match_transpose(self):
        """Test matching Transpose → TransposeOp with NCHW→NHWC conversion."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 3, 8, 8])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 8, 8, 3])

        transpose_node = helper.make_node(
            'Transpose', ['input'], ['output'], name='transpose1',
            perm=[0, 2, 3, 1],
        )

        graph = helper.make_graph([transpose_node], 'transpose_test', [inp], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, TransposeOp)
        assert op.perm == (0, 2, 3, 1)
        # NCHW→NHWC: input converted to HWC (8, 8, 3)
        assert op.input.shape == (8, 8, 3)
        assert op.output.shape == (8, 8, 3)

    def test_match_transpose_generic(self):
        """Test matching Transpose with non-NCHW→NHWC perm."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [2, 3])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [3, 2])

        transpose_node = helper.make_node(
            'Transpose', ['input'], ['output'], name='transpose1',
            perm=[1, 0],
        )

        graph = helper.make_graph([transpose_node], 'transpose_test', [inp], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, TransposeOp)
        assert op.perm == (1, 0)
        assert op.input.shape == (2, 3)
        assert op.output.shape == (3, 2)

    def test_match_slice(self):
        """Test matching Slice on channel axis → SliceOp with HWC conversion."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 64, 16, 16])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, 32, 16, 16])

        starts_val = np.array([0], dtype=np.int64)
        ends_val = np.array([32], dtype=np.int64)
        axes_val = np.array([1], dtype=np.int64)
        steps_val = np.array([1], dtype=np.int64)

        starts = helper.make_tensor('starts', onnx.TensorProto.INT64, [1], starts_val)
        ends = helper.make_tensor('ends', onnx.TensorProto.INT64, [1], ends_val)
        axes = helper.make_tensor('axes', onnx.TensorProto.INT64, [1], axes_val)
        steps = helper.make_tensor('steps', onnx.TensorProto.INT64, [1], steps_val)

        slice_node = helper.make_node(
            'Slice', ['input', 'starts', 'ends', 'axes', 'steps'],
            ['output'], name='slice1',
        )

        graph = helper.make_graph([slice_node], 'slice_test', [inp], [out],
                                  [starts, ends, axes, steps])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, SliceOp)
        assert op.input.shape == (16, 16, 64)   # HWC
        assert op.output.shape == (16, 16, 32)   # HWC
        assert op.starts == (0,)
        assert op.ends == (32,)
        assert op.axes == (2,)  # remapped to HWC channel axis
        assert op.steps == (1,)

    def test_match_gather(self):
        """Test matching Gather → GatherOp."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [10, 64])
        idx_val = np.array([0, 2, 4], dtype=np.int64)
        idx_init = helper.make_tensor('indices', onnx.TensorProto.INT64, [3], idx_val)
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [3, 64])

        gather_node = helper.make_node(
            'Gather', ['input', 'indices'], ['output'], name='gather1', axis=0,
        )

        graph = helper.make_graph([gather_node], 'gather_test', [inp], [out], [idx_init])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, GatherOp)
        assert op.axis == 0
        assert op.input.shape == (10, 64)

    def test_match_scatternd(self):
        """Test matching ScatterND → ScatterNDOp."""
        data = helper.make_tensor_value_info('data', onnx.TensorProto.FLOAT, [8])
        indices_val = np.array([[4], [3], [1], [7]], dtype=np.int64)
        indices_init = helper.make_tensor('indices', onnx.TensorProto.INT64, [4, 1], indices_val.flatten())
        updates = helper.make_tensor_value_info('updates', onnx.TensorProto.FLOAT, [4])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [8])

        scatternd_node = helper.make_node(
            'ScatterND', ['data', 'indices', 'updates'], ['output'], name='scatternd1',
        )

        graph = helper.make_graph([scatternd_node], 'scatternd_test',
                                  [data, updates], [out], [indices_init])
        model = helper.make_model(graph)
        model.opset_import[0].version = 11

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, ScatterNDOp)
        assert op.data.shape == (8,)
        assert op.output.shape == (8,)

    def test_match_where(self):
        """Test matching Where → WhereOp."""
        cond = helper.make_tensor_value_info('condition', onnx.TensorProto.BOOL, [2, 3])
        x = helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [2, 3])
        y = helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [2, 3])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [2, 3])

        where_node = helper.make_node(
            'Where', ['condition', 'x', 'y'], ['output'], name='where1',
        )

        graph = helper.make_graph([where_node], 'where_test', [cond, x, y], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, WhereOp)
        assert op.condition.shape == (2, 3)
        assert op.output.shape == (2, 3)

    def test_match_equal(self):
        """Test matching Equal → EqualOp."""
        a = helper.make_tensor_value_info('a', onnx.TensorProto.FLOAT, [4, 5])
        b = helper.make_tensor_value_info('b', onnx.TensorProto.FLOAT, [4, 5])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.BOOL, [4, 5])

        equal_node = helper.make_node(
            'Equal', ['a', 'b'], ['output'], name='equal1',
        )

        graph = helper.make_graph([equal_node], 'equal_test', [a, b], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, EqualOp)
        assert op.a.shape == (4, 5)
        assert op.b.shape == (4, 5)

    def test_match_layernorm_decomposed(self):
        """Test fusing 9-node decomposed LayerNorm into a single LayerNormOp."""
        hidden = 384
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, hidden])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, hidden])

        eps_val = np.array([1e-5], dtype=np.float32)
        eps_init = helper.make_tensor('eps', onnx.TensorProto.FLOAT, [1], eps_val)
        exp_val = np.array([2.0], dtype=np.float32)
        exp_init = helper.make_tensor('exp', onnx.TensorProto.FLOAT, [1], exp_val)
        gamma_val = np.ones(hidden, dtype=np.float32)
        gamma_init = helper.make_tensor('gamma', onnx.TensorProto.FLOAT, [hidden], gamma_val)
        beta_val = np.zeros(hidden, dtype=np.float32)
        beta_init = helper.make_tensor('beta', onnx.TensorProto.FLOAT, [hidden], beta_val)

        nodes = [
            helper.make_node('ReduceMean', ['input'], ['mean'], name='rm1', axes=[-1], keepdims=1),
            helper.make_node('Sub', ['input', 'mean'], ['centered'], name='sub1'),
            helper.make_node('Pow', ['centered', 'exp'], ['squared'], name='pow1'),
            helper.make_node('ReduceMean', ['squared'], ['var'], name='rm2', axes=[-1], keepdims=1),
            helper.make_node('Add', ['var', 'eps'], ['var_eps'], name='add_eps'),
            helper.make_node('Sqrt', ['var_eps'], ['std'], name='sqrt1'),
            helper.make_node('Div', ['centered', 'std'], ['normed'], name='div1'),
            helper.make_node('Mul', ['normed', 'gamma'], ['scaled'], name='mul_gamma'),
            helper.make_node('Add', ['scaled', 'beta'], ['output'], name='add_beta'),
        ]

        vi = [
            helper.make_tensor_value_info('mean', onnx.TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info('centered', onnx.TensorProto.FLOAT, [1, hidden]),
            helper.make_tensor_value_info('squared', onnx.TensorProto.FLOAT, [1, hidden]),
            helper.make_tensor_value_info('var', onnx.TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info('var_eps', onnx.TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info('std', onnx.TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info('normed', onnx.TensorProto.FLOAT, [1, hidden]),
            helper.make_tensor_value_info('scaled', onnx.TensorProto.FLOAT, [1, hidden]),
        ]

        graph = helper.make_graph(
            nodes, 'layernorm_test', [inp], [out],
            [eps_init, exp_init, gamma_init, beta_init],
        )
        graph.value_info.extend(vi)

        model = helper.make_model(graph)
        model.opset_import[0].version = 12

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1, f"Expected 1 op, got {len(op_graph.ops)}: {op_graph.ops}"
        op = op_graph.ops[0]
        assert isinstance(op, LayerNormOp), f"Expected LayerNormOp, got {type(op)}"
        assert op.input.shape == (1, hidden)
        assert op.output.shape == (1, hidden)
        assert op.weight is not None
        assert op.bias is not None
        assert abs(op.eps - 1e-5) < 1e-10
        assert op.normalized_shape == (hidden,)

        for op in op_graph.ops:
            assert not isinstance(op, PowOp), "Pow should be fused into LayerNorm"
            assert not isinstance(op, SqrtOp), "Sqrt should be fused into LayerNorm"

    def test_match_pow(self):
        """Test matching Pow -> PowOp."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [2, 3])
        exp_val = np.array([2.0], dtype=np.float32)
        exp_init = helper.make_tensor('exp', onnx.TensorProto.FLOAT, [1], exp_val)
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [2, 3])

        pow_node = helper.make_node('Pow', ['input', 'exp'], ['output'], name='pow1')

        graph = helper.make_graph([pow_node], 'pow_test', [inp], [out], [exp_init])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, PowOp)
        assert op.base.shape == (2, 3)
        assert op.output.shape == (2, 3)

    def test_match_sqrt(self):
        """Test matching Sqrt -> SqrtOp."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [4, 5])
        out = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [4, 5])

        sqrt_node = helper.make_node('Sqrt', ['input'], ['output'], name='sqrt1')

        graph = helper.make_graph([sqrt_node], 'sqrt_test', [inp], [out])
        model = helper.make_model(graph)
        model.opset_import[0].version = 13

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, SqrtOp)
        assert op.input.shape == (4, 5)
        assert op.output.shape == (4, 5)

    def test_match_split(self):
        """Test matching Split -> SplitOp."""
        inp = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, 12])
        out1 = helper.make_tensor_value_info('out1', onnx.TensorProto.FLOAT, [1, 4])
        out2 = helper.make_tensor_value_info('out2', onnx.TensorProto.FLOAT, [1, 4])
        out3 = helper.make_tensor_value_info('out3', onnx.TensorProto.FLOAT, [1, 4])

        split_node = helper.make_node(
            'Split', ['input'], ['out1', 'out2', 'out3'],
            name='split1', axis=1, split=[4, 4, 4],
        )

        graph = helper.make_graph([split_node], 'split_test', [inp], [out1, out2, out3])
        model = helper.make_model(graph)
        model.opset_import[0].version = 12

        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        assert len(op_graph.ops) == 1
        op = op_graph.ops[0]
        assert isinstance(op, SplitOp)
        assert op.axis == 1
        assert op.split_sizes == (4, 4, 4)
        assert len(op.outputs) == 3
        for out in op.outputs:
            assert out.shape == (1, 4)


class TestONNXLoader:
    """Tests for ONNX loader utilities."""

    def test_dtype_conversion(self):
        """Test dtype conversion from ONNX to numpy."""
        from npu.onnx import dtype_from_onnx
        import onnx

        assert dtype_from_onnx(onnx.TensorProto.FLOAT) == np.float32
        assert dtype_from_onnx(onnx.TensorProto.FLOAT16) == np.float16
        assert dtype_from_onnx(onnx.TensorProto.INT8) == np.int8

    def test_tensor_info_properties(self):
        """Test ONNXTensorInfo properties."""
        from npu.onnx import ONNXTensorInfo

        info = ONNXTensorInfo(
            name='test',
            dtype=np.dtype('float32'),
            shape=(1, 64, 128),
        )

        assert info.dtype_str == 'float32'
        assert info.size_bytes == 1 * 64 * 128 * 4


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
