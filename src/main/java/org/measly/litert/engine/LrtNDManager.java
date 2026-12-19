package org.measly.litert.engine;

import ai.djl.Device;
import ai.djl.engine.Engine;
import ai.djl.ndarray.BaseNDManager;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Creates {@link LrtNDArray}s. */
public class LrtNDManager extends BaseNDManager {

    private static final LrtNDManager SYSTEM_MANAGER = new SystemManager();

    private LrtNDManager(NDManager parent, Device device) {
        super(parent, device);
    }

    static LrtNDManager getSystemManager() {
        return SYSTEM_MANAGER;
    }

    @Override
    public ByteBuffer allocateDirect(int capacity) {
        return ByteBuffer.allocateDirect(capacity).order(ByteOrder.nativeOrder());
    }

    @Override
    public LrtNDArray from(NDArray array) {
        if (array == null || array instanceof LrtNDArray) {
            return (LrtNDArray) array;
        }
        LrtNDArray result = create(array.toByteBuffer(), array.getShape(), array.getDataType());
        result.setName(array.getName());
        return result;
    }

    LrtNDArray wrap(ByteBuffer data, Shape shape, DataType dataType) {
        return new LrtNDArray(this, alternativeManager, data, shape, dataType);
    }

    @Override
    public LrtNDArray create(Buffer data, Shape shape, DataType dataType) {
        if (dataType == DataType.STRING) {
            throw new IllegalArgumentException("LiteRT engine does not support String NDArray");
        }
        int size = Math.toIntExact(shape.size());
        BaseNDManager.validateBuffer(data, dataType, size);
        ByteBuffer copy = allocateDirect(Math.multiplyExact(size, dataType.getNumOfBytes()));
        BaseNDManager.copyBuffer(data, copy);
        copy.rewind();
        return wrap(copy, shape, dataType);
    }

    @Override
    public NDManager newSubManager(Device device) {
        LrtNDManager manager = new LrtNDManager(this, device);
        attachInternal(manager.uid, manager);
        return manager;
    }

    @Override
    public Engine getEngine() {
        return Engine.getEngine(LrtEngine.ENGINE_NAME);
    }

    private static final class SystemManager extends LrtNDManager implements NDManager.SystemNDManager {
        SystemManager() {
            super(null, null);
        }
    }
}
