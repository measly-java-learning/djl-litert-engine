package org.measly.litert;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.repository.zoo.ZooModel;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/** Real float models against reference outputs. Run with {@code -PbigModels=<dir>}. */
@EnabledIfSystemProperty(named = "litert.bigModels", matches = ".+")
class BigModelTest {

    private static float[] read(Path p) throws Exception {
        FloatBuffer b = ByteBuffer.wrap(Files.readAllBytes(p)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] f = new float[b.remaining()];
        b.get(f);
        return f;
    }

    @Test
    void matchesReferenceAndThreadsOptionTakesEffect() throws Exception {
        Path dir = Path.of(System.getProperty("litert.bigModels"));
        List<String> names;
        try (Stream<Path> s = Files.list(dir)) {
            names = s.map(f -> f.getFileName().toString()).filter(n -> n.endsWith(".tflite"))
                    .map(n -> n.substring(0, n.length() - 7)).sorted().collect(Collectors.toList());
        }
        assertTrue(!names.isEmpty(), "no .tflite files in " + dir);
        for (String name : names) {
            double[] ms = new double[2];
            int[] threads = {1, 4};
            for (int t = 0; t < 2; t++) {
                try (ZooModel<NDList, NDList> m =
                                TestModels.load(dir, name, Map.of("numThreads", String.valueOf(threads[t])));
                        Predictor<NDList, NDList> p = m.newPredictor();
                        NDManager mgr = m.getNDManager().newSubManager()) {
                    NDList in = new NDList(mgr.create(read(dir.resolve(name + ".in.bin")), new Shape(1, 3, 224, 224)));
                    assertArrayEquals(read(dir.resolve(name + ".ref.bin")), TestModels.floats(p, in, 0), 1e-3f, name);
                    ms[t] = Double.MAX_VALUE;
                    for (int i = 0; i < 15; i++) {
                        long start = System.nanoTime();
                        TestModels.floats(p, in, 0);
                        ms[t] = Math.min(ms[t], (System.nanoTime() - start) / 1e6);
                    }
                }
            }
            System.out.printf("%s: best %.2f ms with 1 thread, %.2f ms with 4%n", name, ms[0], ms[1]);
            // LiteRT ignores option keys it does not know, so only timing shows the payload was read.
            assertTrue(ms[1] < ms[0] * 0.75, name + ": numThreads had no effect");
        }
    }
}
