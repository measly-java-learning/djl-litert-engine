package org.measly.litert;

import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.NoopTranslator;

import java.nio.file.Path;
import java.util.Map;

final class TestModels {

    static final Path DIR = Path.of("src/test/resources/models");

    private TestModels() {}

    static ZooModel<NDList, NDList> load(Path dir, String name, Map<String, String> options) throws Exception {
        Criteria.Builder<NDList, NDList> b =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optEngine("LiteRT")
                        .optModelPath(dir)
                        .optModelName(name)
                        .optTranslator(new NoopTranslator(null));
        options.forEach(b::optOption);
        return b.build().loadModel();
    }

    static ZooModel<NDList, NDList> load(String name) throws Exception {
        return load(DIR, name, Map.of());
    }

    static float[] floats(Predictor<NDList, NDList> p, NDList in, int output) throws Exception {
        try (NDList out = p.predict(in)) {
            return out.get(output).toFloatArray();
        }
    }
}
