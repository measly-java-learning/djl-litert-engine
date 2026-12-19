package org.measly.litert.engine;

import ai.djl.engine.Engine;
import ai.djl.engine.EngineProvider;

/** Registers the LiteRT engine with DJL. */
public class LrtEngineProvider implements EngineProvider {

    @Override
    public String getEngineName() {
        return LrtEngine.ENGINE_NAME;
    }

    @Override
    public int getEngineRank() {
        return LrtEngine.RANK;
    }

    @Override
    public Engine getEngine() {
        return Holder.INSTANCE;
    }

    private static final class Holder {
        static final Engine INSTANCE = new LrtEngine();
    }
}
