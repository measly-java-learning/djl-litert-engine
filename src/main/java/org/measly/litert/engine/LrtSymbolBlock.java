package org.measly.litert.engine;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractSymbolBlock;
import ai.djl.nn.ParameterList;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;

import org.measly.litert.ffi.LiteRt;
import org.measly.litert.runtime.CompiledModel;
import org.measly.litert.runtime.TensorInfo;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Runs a compiled LiteRT model. Inputs must match the model's shapes and types exactly. */
public class LrtSymbolBlock extends AbstractSymbolBlock implements AutoCloseable {

    private static final Map<Integer, DataType> DATA_TYPES =
            Map.of(
                    LiteRt.kLiteRtElementTypeFloat32(), DataType.FLOAT32,
                    LiteRt.kLiteRtElementTypeInt32(), DataType.INT32,
                    LiteRt.kLiteRtElementTypeUInt8(), DataType.UINT8,
                    LiteRt.kLiteRtElementTypeInt64(), DataType.INT64,
                    LiteRt.kLiteRtElementTypeBool(), DataType.BOOLEAN,
                    LiteRt.kLiteRtElementTypeInt16(), DataType.INT16,
                    LiteRt.kLiteRtElementTypeInt8(), DataType.INT8,
                    LiteRt.kLiteRtElementTypeFloat16(), DataType.FLOAT16,
                    LiteRt.kLiteRtElementTypeFloat64(), DataType.FLOAT64);

    private final CompiledModel model;
    private final LrtNDManager manager;
    private final Shape[] inputShapes;
    private final DataType[] inputTypes;
    private final Shape[] outputShapes;
    private final DataType[] outputTypes;
    private final int[] outputBytes;

    LrtSymbolBlock(CompiledModel model, LrtNDManager manager) {
        this.model = model;
        this.manager = manager;
        inputShapes = shapes(model.getInputs());
        inputTypes = types(model.getInputs());
        outputShapes = shapes(model.getOutputs());
        outputTypes = types(model.getOutputs());
        outputBytes = new int[outputShapes.length];
        for (int i = 0; i < outputBytes.length; i++) {
            outputBytes[i] = bytes(outputShapes[i], outputTypes[i]);
        }
    }

    /** Returns the model's inputs, including quantization parameters. @return the inputs */
    public List<TensorInfo> getInputInfo() {
        return model.getInputs();
    }

    /** Returns the model's outputs, including quantization parameters. @return the outputs */
    public List<TensorInfo> getOutputInfo() {
        return model.getOutputs();
    }

    @Override
    protected NDList forwardInternal(
            ParameterStore parameterStore, NDList inputs, boolean training, PairList<String, Object> params) {
        if (inputs.size() != inputShapes.length) {
            throw new IllegalArgumentException(
                    "The model takes " + inputShapes.length + " inputs, got " + inputs.size());
        }
        List<ByteBuffer> buffers = new ArrayList<>(inputs.size());
        for (int i = 0; i < inputShapes.length; i++) {
            NDArray array = inputs.get(i);
            // getShape().equals ignores layout, which LiteRT does not track either.
            if (!array.getShape().equals(inputShapes[i]) || array.getDataType() != inputTypes[i]) {
                throw new IllegalArgumentException(
                        "Input " + i + " ('" + model.getInputs().get(i).getName() + "') must be "
                                + inputTypes[i] + " " + inputShapes[i] + ", got " + array.getDataType()
                                + " " + array.getShape());
            }
            buffers.add(array.toByteBuffer());
        }
        List<byte[]> results = model.run(buffers, outputBytes);
        NDArray first = inputs.isEmpty() ? null : inputs.head();
        LrtNDManager target =
                first != null && first.getManager() instanceof LrtNDManager
                        ? (LrtNDManager) first.getManager()
                        : manager;
        NDList outputs = new NDList(results.size());
        for (int i = 0; i < results.size(); i++) {
            LrtNDArray array = target.wrap(ByteBuffer.wrap(results.get(i)), outputShapes[i], outputTypes[i]);
            array.setName(model.getOutputs().get(i).getName());
            outputs.add(array);
        }
        return outputs;
    }

    @Override
    public PairList<String, Shape> describeInput() {
        PairList<String, Shape> list = new PairList<>();
        for (int i = 0; i < inputShapes.length; i++) {
            list.add(model.getInputs().get(i).getName(), inputShapes[i]);
        }
        return list;
    }

    @Override
    public ParameterList getDirectParameters() {
        return new ParameterList(); // weights stay inside the .tflite file
    }

    @Override
    public Shape[] getOutputShapes(Shape[] shapes) {
        return outputShapes.clone();
    }

    @Override
    public void close() {
        model.close();
    }

    private static Shape[] shapes(List<TensorInfo> infos) {
        return infos.stream().map(t -> new Shape(t.getDimensions())).toArray(Shape[]::new);
    }

    private static DataType[] types(List<TensorInfo> infos) {
        return infos.stream().map(LrtSymbolBlock::dataType).toArray(DataType[]::new);
    }

    private static int bytes(Shape shape, DataType type) {
        return Math.toIntExact(Math.multiplyExact(shape.size(), (long) type.getNumOfBytes()));
    }

    private static DataType dataType(TensorInfo info) {
        DataType type = DATA_TYPES.get(info.getElementType());
        if (type == null) {
            throw new UnsupportedOperationException(
                    "Tensor '" + info.getName() + "' has unsupported LiteRT element type "
                            + info.getElementType());
        }
        return type;
    }
}
