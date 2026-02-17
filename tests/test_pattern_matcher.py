#!/usr/bin/env python3
"""Unit tests for PatternMatcher."""

import pytest
import numpy as np
import onnx
from onnx import helper, numpy_helper

from npu.onnx import PatternMatcher
from npu.ir import MatmulOp, ElementwiseOp, Conv2DOp, MaxPoolOp, ConcatOp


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
        assert isinstance(op, ElementwiseOp)
        assert op.op_type == 'Sigmoid'
        assert op.n_inputs == 1
        assert op.is_unary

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
        assert isinstance(op_graph.ops[2], ElementwiseOp)
        assert op_graph.ops[2].op_type == 'Sigmoid'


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
