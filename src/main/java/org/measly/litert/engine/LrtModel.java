package org.measly.litert.engine;

import ai.djl.BaseModel;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;

import org.measly.litert.runtime.CompiledModel;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

/** Loads a {@code .tflite} file. */
public class LrtModel extends BaseModel {

    private static final Logger logger = LoggerFactory.getLogger(LrtModel.class);
    private static final String SUFFIX = ".tflite";

    LrtModel(String name, NDManager manager) {
        super(name);
        this.manager = manager;
        this.manager.setName("litertModel");
        dataType = DataType.FLOAT32;
    }

    @Override
    public void load(Path modelPath, String prefix, Map<String, ?> options) throws IOException {
        setModelDir(modelPath);
        if (block != null) {
            throw new UnsupportedOperationException("LiteRT does not support dynamic blocks");
        }
        Path file =
                prefix != null
                        ? findModelFile(prefix)
                        : findModelFile(modelName, modelDir.toFile().getName(), "model");
        if (file == null) {
            throw new FileNotFoundException(SUFFIX + " file not found in: " + modelPath);
        }
        int threads = numThreads(options);
        Object signature = options == null ? null : options.get(LrtEngine.SIGNATURE_OPTION);
        LibUtils.ensureLoaded();
        CompiledModel compiled =
                new CompiledModel(
                        file.toAbsolutePath().toString(),
                        signature == null ? null : signature.toString(),
                        threads);
        try {
            block = new LrtSymbolBlock(compiled, (LrtNDManager) manager);
        } catch (RuntimeException e) {
            compiled.close();
            throw e;
        }
        logger.info(
                "Loaded {}: signature '{}' of {}, threads={}, inputs={}, outputs={}",
                file.getFileName(),
                compiled.getSignatureKey(),
                compiled.getSignatureKeys(),
                threads == 0 ? "LiteRT default" : threads,
                compiled.getInputs(),
                compiled.getOutputs());
        wasLoaded = true;
    }

    static int numThreads(Map<String, ?> options) {
        Object value = options == null ? null : options.get(LrtEngine.NUM_THREADS_OPTION);
        if (value == null) {
            return 0;
        }
        try {
            int n = Integer.parseInt(value.toString().trim());
            if (n >= 1) {
                return n;
            }
        } catch (NumberFormatException e) {
            // reported below
        }
        throw new IllegalArgumentException(
                LrtEngine.NUM_THREADS_OPTION + " must be a whole number of at least 1, got: " + value);
    }

    private Path findModelFile(String... prefixes) {
        if (Files.isRegularFile(modelDir)) {
            Path file = modelDir;
            modelDir = modelDir.getParent();
            String name = file.toFile().getName();
            modelName = name.endsWith(SUFFIX) ? name.substring(0, name.length() - SUFFIX.length()) : name;
            return file;
        }
        for (String prefix : prefixes) {
            for (String name : new String[] {prefix, prefix + SUFFIX}) {
                Path candidate = modelDir.resolve(name);
                if (Files.isRegularFile(candidate)) {
                    return candidate;
                }
            }
        }
        return null;
    }

    @Override
    public void close() {
        if (block instanceof LrtSymbolBlock) {
            ((LrtSymbolBlock) block).close();
        }
        super.close();
    }
}
