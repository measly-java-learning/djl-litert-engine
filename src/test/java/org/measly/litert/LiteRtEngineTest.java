package org.measly.litert;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.engine.Engine;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.repository.zoo.ZooModel;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

class LiteRtEngineTest {

    private static Throwable root(Throwable t) {
        while (t.getCause() != null) {
            t = t.getCause();
        }
        return t;
    }

    @Test
    void engineIsRegistered() {
        assertEquals("2.5.0", Engine.getEngine("LiteRT").getVersion());
    }

    @Test
    void twoInputsAndOutputsKeepTheirOrder() throws Exception {
        try (ZooModel<NDList, NDList> m = TestModels.load("add_sub");
                Predictor<NDList, NDList> p = m.newPredictor();
                NDManager mgr = m.getNDManager().newSubManager()) {
            NDArray a = mgr.create(new float[] {10, 20, 30, 40}, new Shape(1, 4));
            NDArray b = mgr.create(new float[] {1, 2, 3, 4}, new Shape(1, 4));
            try (NDList out = p.predict(new NDList(a, b))) {
                assertEquals(2, out.size());
                assertEquals(new Shape(1, 4), out.get(0).getShape());
                assertArrayEquals(new float[] {11, 22, 33, 44}, out.get(0).toFloatArray());
                assertArrayEquals(new float[] {9, 18, 27, 36}, out.get(1).toFloatArray()); // not b - a
            }
            assertEquals(List.of("args_0", "args_1"), m.getBlock().describeInput().keys());
        }
    }

    @Test
    void int32Model() throws Exception {
        try (ZooModel<NDList, NDList> m = TestModels.load("add_sub_int32");
                Predictor<NDList, NDList> p = m.newPredictor();
                NDManager mgr = m.getNDManager().newSubManager()) {
            NDArray a = mgr.create(new int[] {1, 2, 3, 4, 5, 2_000_000_001}, new Shape(2, 3));
            NDArray b = mgr.create(new int[] {1, 1, 1, 1, 1, 1}, new Shape(2, 3));
            try (NDList out = p.predict(new NDList(a, b))) {
                assertArrayEquals(new int[] {2, 3, 4, 5, 6, 2_000_000_002}, out.get(0).toIntArray());
            }
        }
    }

    @Test
    void convolutionMatchesHandComputedValues() throws Exception {
        try (ZooModel<NDList, NDList> m = TestModels.load("conv");
                Predictor<NDList, NDList> p = m.newPredictor();
                NDManager mgr = m.getNDManager().newSubManager()) {
            float[] in = new float[64];
            Arrays.fill(in, 1f);
            float[] out = TestModels.floats(p, new NDList(mgr.create(in, new Shape(1, 1, 8, 8))), 0);
            // A 3x3 kernel of ones counts the neighbours in bounds: 4 in corners, 6 on edges, 9 inside.
            assertEquals(4f, out[0], 1e-5f);
            assertEquals(6f, out[1], 1e-5f);
            assertEquals(9f, out[9], 1e-5f);
            assertEquals(4f, out[63], 1e-5f);
        }
    }

    @Test
    void signatureOptionSelectsTheGraph() throws Exception {
        for (Map.Entry<String, Float> e : Map.of("double", 2f, "triple", 3f).entrySet()) {
            try (ZooModel<NDList, NDList> m =
                            TestModels.load(TestModels.DIR, "two_signatures", Map.of("signature", e.getKey()));
                    Predictor<NDList, NDList> p = m.newPredictor();
                    NDManager mgr = m.getNDManager().newSubManager()) {
                NDArray x = mgr.create(new float[] {1, 2, 3, 4}, new Shape(1, 4));
                float k = e.getValue();
                assertArrayEquals(new float[] {k, 2 * k, 3 * k, 4 * k}, TestModels.floats(p, new NDList(x), 0));
            }
        }
        Exception e =
                assertThrows(
                        Exception.class,
                        () -> TestModels.load(TestModels.DIR, "two_signatures", Map.of("signature", "nope")));
        assertTrue(root(e).getMessage().contains("double"), root(e).getMessage());
    }

    @Test
    void wrongInputsAreRejectedBeforeReachingNativeCode() throws Exception {
        try (ZooModel<NDList, NDList> m = TestModels.load("add_sub");
                Predictor<NDList, NDList> p = m.newPredictor();
                NDManager mgr = m.getNDManager().newSubManager()) {
            NDArray ok = mgr.create(new float[4], new Shape(1, 4));
            NDArray longer = mgr.create(new float[4000], new Shape(1, 4000));
            NDArray reshaped = mgr.create(new float[4], new Shape(4, 1));
            NDArray ints = mgr.create(new int[4], new Shape(1, 4));
            for (NDList bad :
                    List.of(new NDList(ok), new NDList(ok, longer), new NDList(ok, reshaped), new NDList(ok, ints))) {
                assertTrue(
                        root(assertThrows(Exception.class, () -> p.predict(bad))) instanceof IllegalArgumentException);
            }
            assertEquals(4, TestModels.floats(p, new NDList(ok, ok), 0).length); // still usable
        }
    }

    @Test
    void badFilesAndOptionsFailCleanly(@TempDir Path dir) throws Exception {
        Files.write(dir.resolve("garbage.tflite"), new byte[4096]);
        Files.write(dir.resolve("empty.tflite"), new byte[0]);
        byte[] real = Files.readAllBytes(TestModels.DIR.resolve("conv.tflite"));
        Files.write(dir.resolve("truncated.tflite"), Arrays.copyOf(real, real.length / 2));
        for (String name : List.of("garbage", "empty", "truncated", "missing")) {
            assertThrows(Exception.class, () -> TestModels.load(dir, name, Map.of()), name);
        }
        for (String threads : List.of("0", "-1", "many")) {
            Exception e =
                    assertThrows(
                            Exception.class,
                            () -> TestModels.load(TestModels.DIR, "conv", Map.of("numThreads", threads)));
            assertTrue(root(e).getMessage().contains("numThreads"), root(e).getMessage());
        }
    }

    @Test
    void closedModelThrowsInsteadOfCrashing() throws Exception {
        ZooModel<NDList, NDList> m = TestModels.load("add_sub");
        Predictor<NDList, NDList> p = m.newPredictor();
        try (NDManager mgr = Engine.getEngine("LiteRT").newBaseManager()) {
            NDArray x = mgr.create(new float[4], new Shape(1, 4));
            m.close();
            m.close();
            assertThrows(Exception.class, () -> p.predict(new NDList(x, x)));
        }
    }

    @Test
    void outputsStayValidAfterLaterRunsAndModelClose() throws Exception {
        try (NDManager mgr = Engine.getEngine("LiteRT").newBaseManager()) {
            NDArray one = mgr.create(new float[] {1, 1, 1, 1}, new Shape(1, 4));
            NDArray two = mgr.create(new float[] {2, 2, 2, 2}, new Shape(1, 4));
            NDList first;
            try (ZooModel<NDList, NDList> m = TestModels.load("add_sub");
                    Predictor<NDList, NDList> p = m.newPredictor()) {
                first = p.predict(new NDList(one, one));
                p.predict(new NDList(two, two)).close();
            }
            assertArrayEquals(new float[] {2, 2, 2, 2}, first.get(0).toFloatArray());
        }
    }

    @Test
    void concurrentCallersGetTheirOwnResults() throws Exception {
        ExecutorService pool = Executors.newFixedThreadPool(8);
        try (ZooModel<NDList, NDList> m = TestModels.load("add_sub")) {
            List<Future<?>> futures = new ArrayList<>();
            for (int t = 0; t < 8; t++) {
                float v = t + 1;
                futures.add(
                        pool.submit(
                                () -> {
                                    try (Predictor<NDList, NDList> p = m.newPredictor();
                                            NDManager mgr = Engine.getEngine("LiteRT").newBaseManager()) {
                                        NDArray x = mgr.create(new float[] {v, v, v, v}, new Shape(1, 4));
                                        for (int i = 0; i < 500; i++) {
                                            assertEquals(2 * v, TestModels.floats(p, new NDList(x, x), 0)[3]);
                                        }
                                    }
                                    return null;
                                }));
            }
            for (Future<?> f : futures) {
                f.get();
            }
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    void repeatedLoadAndCloseWithGc() throws Exception {
        for (int i = 0; i < 200; i++) {
            try (ZooModel<NDList, NDList> m =
                            TestModels.load(TestModels.DIR, "conv", Map.of("numThreads", "2"));
                    Predictor<NDList, NDList> p = m.newPredictor();
                    NDManager mgr = m.getNDManager().newSubManager()) {
                if (i % 20 == 0) {
                    System.gc(); // would expose a payload or callback that Java freed too early
                }
                NDArray x = mgr.create(new float[64], new Shape(1, 1, 8, 8));
                assertEquals(0f, TestModels.floats(p, new NDList(x), 0)[0]);
            }
        }
    }
}
