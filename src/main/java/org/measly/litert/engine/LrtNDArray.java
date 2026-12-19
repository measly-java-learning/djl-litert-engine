package org.measly.litert.engine;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrayAdapter;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Holds tensor data in Java memory. It is not a math library: operators are unsupported. */
public class LrtNDArray extends NDArrayAdapter {

    private ByteBuffer data;

    LrtNDArray(NDManager manager, NDManager alternative, ByteBuffer data, Shape shape, DataType type) {
        super(manager, alternative, shape, type, NDManager.nextUid());
        this.data = data;
        manager.attachInternal(uid, this);
    }

    @Override
    public ByteBuffer toByteBuffer(boolean tryDirect) {
        if (isClosed) {
            throw new IllegalStateException("The NDArray has been closed");
        }
        ByteBuffer copy = data.duplicate().order(ByteOrder.nativeOrder());
        copy.rewind();
        return copy;
    }

    @Override
    public void intern(NDArray replaced) {
        throw new UnsupportedOperationException("LiteRT NDArray does not support intern");
    }

    @Override
    public void detach() {
        manager.detachInternal(getUid());
        manager = LrtNDManager.getSystemManager();
    }

    @Override
    public void close() {
        data = null;
        super.close();
    }
}
