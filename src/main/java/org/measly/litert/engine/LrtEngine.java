package org.measly.litert.engine;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.engine.Engine;
import ai.djl.ndarray.NDManager;

/** A CPU-only DJL engine for {@code .tflite} models, backed by Google's LiteRT library. */
public final class LrtEngine extends Engine {

    /** The name to pass to {@code Criteria.optEngine}. */
    public static final String ENGINE_NAME = "LiteRT";

    /** {@code Criteria.optOption} key: CPU threads for this model, 1 or more. */
    public static final String NUM_THREADS_OPTION = "numThreads";

    /** {@code Criteria.optOption} key: which signature to run; the default is the first one. */
    public static final String SIGNATURE_OPTION = "signature";

    static final int RANK = 10;

    LrtEngine() {} // loads nothing: the native library is loaded with the first model

    @Override
    public Engine getAlternativeEngine() {
        return null;
    }

    @Override
    public String getEngineName() {
        return ENGINE_NAME;
    }

    @Override
    public int getRank() {
        return RANK;
    }

    @Override
    public String getVersion() {
        return LibUtils.litertVersion();
    }

    @Override
    public boolean hasCapability(String capability) {
        return false;
    }

    @Override
    public Model newModel(String name, Device device) {
        return new LrtModel(name, newBaseManager(device));
    }

    @Override
    public NDManager newBaseManager() {
        return newBaseManager(null);
    }

    @Override
    public NDManager newBaseManager(Device device) {
        return LrtNDManager.getSystemManager().newSubManager(device);
    }

    @Override
    public String toString() {
        return getEngineName() + ':' + getVersion();
    }
}
