package org.measly.litert.runtime;

import static org.measly.litert.runtime.LiteRtException.check;

import org.measly.litert.ffi.LiteRt;
import org.measly.litert.ffi.LiteRtCreateOpaqueOptions$payload_destructor;
import org.measly.litert.ffi.LiteRtLayout;
import org.measly.litert.ffi.LiteRtQuantizationPerTensor;
import org.measly.litert.ffi.LiteRtRankedTensorType;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * One signature of a {@code .tflite} model, compiled for the CPU, with its input and output buffers.
 *
 * <p>Runs are serialized: the buffers belong to the model, and LiteRT does not document concurrent
 * runs of one compiled model as safe. Load the model again for parallel inference.
 */
public final class CompiledModel implements AutoCloseable {

    /** A LiteRT tensor buffer and its size in bytes. */
    private record Buffer(MemorySegment handle, long capacity) {}

    // LiteRT requires a destructor. Java owns the payload, so there is nothing to free.
    private static final MemorySegment NO_OP =
            LiteRtCreateOpaqueOptions$payload_destructor.allocate(data -> {}, Arena.global());

    private static MemorySegment environment;

    // Everything allocated here lives until close(). It is shared because any thread may call run().
    private final Arena arena = Arena.ofShared();
    private final MemorySegment pointerOut = arena.allocate(LiteRt.C_POINTER);
    private final MemorySegment sizeOut = arena.allocate(LiteRt.C_LONG_LONG);
    private final MemorySegment intOut = arena.allocate(LiteRt.C_INT);

    private MemorySegment model;
    private MemorySegment options;
    private MemorySegment compiled;
    private final long signatureIndex;
    private final String signatureKey;
    private final List<String> signatureKeys;
    private final List<TensorInfo> inputs = new ArrayList<>();
    private final List<TensorInfo> outputs = new ArrayList<>();
    private final List<Buffer> inputBuffers = new ArrayList<>();
    private final List<Buffer> outputBuffers = new ArrayList<>();
    private MemorySegment inputArray;
    private MemorySegment outputArray;
    private boolean closed;

    /**
     * Loads and compiles a model. {@link LiteRtLibrary#load} must have been called.
     *
     * @param file path of the {@code .tflite} file
     * @param signature signature to run, or null for the first one
     * @param numThreads CPU threads, or 0 for LiteRT's default
     */
    public CompiledModel(String file, String signature, int numThreads) {
        try {
            MemorySegment env = environment();
            check(
                    LiteRt.LiteRtCreateModelFromFile(env, arena.allocateFrom(file), pointerOut),
                    "LiteRtCreateModelFromFile");
            model = pointer();

            List<MemorySegment> signatures = new ArrayList<>();
            List<String> keys = new ArrayList<>();
            check(LiteRt.LiteRtGetNumModelSignatures(model, sizeOut), "LiteRtGetNumModelSignatures");
            long count = size();
            for (long i = 0; i < count; i++) {
                check(LiteRt.LiteRtGetModelSignature(model, i, pointerOut), "LiteRtGetModelSignature");
                MemorySegment s = pointer();
                signatures.add(s);
                check(LiteRt.LiteRtGetSignatureKey(s, pointerOut), "LiteRtGetSignatureKey");
                keys.add(pointer().getString(0));
            }
            int index = signature == null ? 0 : keys.indexOf(signature);
            if (index < 0 || index >= keys.size()) {
                throw new IllegalArgumentException(
                        "No signature '" + signature + "' in " + file + "; available: " + keys);
            }
            signatureIndex = index;
            signatureKey = keys.get(index);
            signatureKeys = Collections.unmodifiableList(keys);

            compile(env, numThreads);
            describe(signatures.get(index));
        } catch (RuntimeException | Error e) {
            close();
            throw e;
        }
    }

    private static synchronized MemorySegment environment() {
        if (environment == null) {
            try (Arena temporary = Arena.ofConfined()) {
                MemorySegment out = temporary.allocate(LiteRt.C_POINTER);
                check(
                        LiteRt.LiteRtCreateEnvironment(0, MemorySegment.NULL, out),
                        "LiteRtCreateEnvironment");
                // Shared by every model and kept for the life of the process.
                environment = out.get(LiteRt.C_POINTER, 0);
            }
        }
        return environment;
    }

    private void compile(MemorySegment env, int numThreads) {
        check(LiteRt.LiteRtCreateOptions(pointerOut), "LiteRtCreateOptions");
        options = pointer();
        check(
                LiteRt.LiteRtSetOptionsHardwareAccelerators(options, LiteRt.kLiteRtHwAcceleratorCpu()),
                "LiteRtSetOptionsHardwareAccelerators");
        if (numThreads > 0) {
            // The headers declare LrtSetCpuOptionsNumThread, but the shipped library does not export
            // it. That function only builds this text payload, which LiteRT parses during compilation.
            check(
                    LiteRt.LiteRtCreateOpaqueOptions(
                            arena.allocateFrom("xnnpack"),
                            arena.allocateFrom("num_threads = " + numThreads + "\n"),
                            NO_OP,
                            pointerOut),
                    "LiteRtCreateOpaqueOptions");
            MemorySegment opaque = pointer();
            int status = LiteRt.LiteRtAddOpaqueOptions(options, opaque); // takes ownership on success
            if (status != LiteRt.kLiteRtStatusOk()) {
                LiteRt.LiteRtDestroyOpaqueOptions(opaque);
            }
            check(status, "LiteRtAddOpaqueOptions");
        }
        check(
                LiteRt.LiteRtCreateCompiledModel(env, model, options, pointerOut),
                "LiteRtCreateCompiledModel");
        compiled = pointer();
    }

    private void describe(MemorySegment signature) {
        check(LiteRt.LiteRtGetNumSignatureInputs(signature, sizeOut), "LiteRtGetNumSignatureInputs");
        long count = size();
        for (long i = 0; i < count; i++) {
            check(
                    LiteRt.LiteRtGetSignatureInputName(signature, i, pointerOut),
                    "LiteRtGetSignatureInputName");
            String name = pointer().getString(0);
            check(
                    LiteRt.LiteRtGetSignatureInputTensorByIndex(signature, i, pointerOut),
                    "LiteRtGetSignatureInputTensorByIndex");
            MemorySegment tensor = pointer();
            check(
                    LiteRt.LiteRtGetCompiledModelInputBufferRequirements(
                            compiled, signatureIndex, i, pointerOut),
                    "LiteRtGetCompiledModelInputBufferRequirements");
            addTensor(name, tensor, pointer(), inputs, inputBuffers);
        }
        check(LiteRt.LiteRtGetNumSignatureOutputs(signature, sizeOut), "LiteRtGetNumSignatureOutputs");
        count = size();
        for (long i = 0; i < count; i++) {
            check(
                    LiteRt.LiteRtGetSignatureOutputName(signature, i, pointerOut),
                    "LiteRtGetSignatureOutputName");
            String name = pointer().getString(0);
            check(
                    LiteRt.LiteRtGetSignatureOutputTensorByIndex(signature, i, pointerOut),
                    "LiteRtGetSignatureOutputTensorByIndex");
            MemorySegment tensor = pointer();
            check(
                    LiteRt.LiteRtGetCompiledModelOutputBufferRequirements(
                            compiled, signatureIndex, i, pointerOut),
                    "LiteRtGetCompiledModelOutputBufferRequirements");
            addTensor(name, tensor, pointer(), outputs, outputBuffers);
        }
        inputArray = handles(inputBuffers);
        outputArray = handles(outputBuffers);
    }

    private void addTensor(
            String name,
            MemorySegment tensor,
            MemorySegment requirements,
            List<TensorInfo> infos,
            List<Buffer> buffers) {
        check(LiteRt.LiteRtGetTensorTypeId(tensor, intOut), "LiteRtGetTensorTypeId");
        if (intOut.get(LiteRt.C_INT, 0) != LiteRt.kLiteRtRankedTensorType()) {
            throw new UnsupportedOperationException("Tensor '" + name + "' has no fixed rank");
        }
        MemorySegment type = arena.allocate(LiteRtRankedTensorType.layout());
        check(LiteRt.LiteRtGetRankedTensorType(tensor, type), "LiteRtGetRankedTensorType");
        MemorySegment layout = LiteRtRankedTensorType.layout(type);
        // jextract cannot generate bitfields. LiteRtLayout starts with `unsigned rank : 7, has_strides : 1`.
        int rank = layout.get(LiteRt.C_INT, 0) & 0x7F;
        if (rank > LiteRt.LITERT_TENSOR_MAX_RANK()) {
            throw new IllegalStateException("Tensor '" + name + "' reports rank " + rank);
        }
        long[] dims = new long[rank];
        for (int d = 0; d < rank; d++) {
            dims[d] = LiteRtLayout.dimensions(layout, d);
            if (dims[d] < 0) {
                throw new UnsupportedOperationException(
                        "Tensor '" + name + "' has a dynamic dimension, which is not supported yet");
            }
        }
        check(LiteRt.LiteRtGetQuantizationTypeId(tensor, intOut), "LiteRtGetQuantizationTypeId");
        boolean quantized = intOut.get(LiteRt.C_INT, 0) == LiteRt.kLiteRtQuantizationPerTensor();
        float scale = 0;
        long zeroPoint = 0;
        if (quantized) {
            MemorySegment q = arena.allocate(LiteRtQuantizationPerTensor.layout());
            check(LiteRt.LiteRtGetPerTensorQuantization(tensor, q), "LiteRtGetPerTensorQuantization");
            scale = LiteRtQuantizationPerTensor.scale(q);
            zeroPoint = LiteRtQuantizationPerTensor.zero_point(q);
        }
        infos.add(
                new TensorInfo(
                        name, LiteRtRankedTensorType.element_type(type), dims, quantized, scale, zeroPoint));

        check(
                LiteRt.LiteRtCreateManagedTensorBufferFromRequirements(
                        environment(), type, requirements, pointerOut),
                "LiteRtCreateManagedTensorBufferFromRequirements");
        MemorySegment handle = pointer();
        int status = LiteRt.LiteRtGetTensorBufferSize(handle, sizeOut);
        buffers.add(new Buffer(handle, status == LiteRt.kLiteRtStatusOk() ? size() : 0));
        check(status, "LiteRtGetTensorBufferSize");
    }

    /**
     * Runs the model once.
     *
     * @param in one buffer per input, each holding exactly that input's bytes in native order
     * @param outputSizes expected size in bytes of each output
     * @return one array per output
     */
    public synchronized List<byte[]> run(List<ByteBuffer> in, int[] outputSizes) {
        if (closed) {
            throw new IllegalStateException("The LiteRT model has been closed");
        }
        if (in.size() != inputBuffers.size() || outputSizes.length != outputBuffers.size()) {
            throw new IllegalArgumentException(
                    "Expected " + inputBuffers.size() + " inputs and " + outputBuffers.size()
                            + " outputs, got " + in.size() + " and " + outputSizes.length);
        }
        for (int i = 0; i < in.size(); i++) {
            MemorySegment source = MemorySegment.ofBuffer(in.get(i));
            Buffer buffer = inputBuffers.get(i);
            MemorySegment target = lock(buffer, LiteRt.kLiteRtTensorBufferLockModeWrite());
            try {
                target.copyFrom(source); // throws if the source is larger than the buffer
            } finally {
                unlock(buffer);
            }
        }
        check(
                LiteRt.LiteRtRunCompiledModel(
                        compiled,
                        signatureIndex,
                        inputBuffers.size(),
                        inputArray,
                        outputBuffers.size(),
                        outputArray),
                "LiteRtRunCompiledModel");
        List<byte[]> result = new ArrayList<>(outputSizes.length);
        for (int i = 0; i < outputSizes.length; i++) {
            byte[] bytes = new byte[outputSizes[i]];
            Buffer buffer = outputBuffers.get(i);
            MemorySegment source = lock(buffer, LiteRt.kLiteRtTensorBufferLockModeRead());
            try {
                MemorySegment.ofArray(bytes).copyFrom(source.asSlice(0, bytes.length));
            } finally {
                unlock(buffer);
            }
            result.add(bytes);
        }
        return result;
    }

    /** Locks a buffer and returns its memory, limited to the buffer's size so Java checks every copy. */
    private MemorySegment lock(Buffer buffer, int mode) {
        check(LiteRt.LiteRtLockTensorBuffer(buffer.handle(), pointerOut, mode), "LiteRtLockTensorBuffer");
        return pointer().asSlice(0, buffer.capacity());
    }

    private static void unlock(Buffer buffer) {
        check(LiteRt.LiteRtUnlockTensorBuffer(buffer.handle()), "LiteRtUnlockTensorBuffer");
    }

    private MemorySegment pointer() {
        return pointerOut.get(LiteRt.C_POINTER, 0);
    }

    private long size() {
        return sizeOut.get(LiteRt.C_LONG_LONG, 0);
    }

    private MemorySegment handles(List<Buffer> buffers) {
        MemorySegment array = arena.allocate(LiteRt.C_POINTER, Math.max(1, buffers.size()));
        for (int i = 0; i < buffers.size(); i++) {
            array.setAtIndex(LiteRt.C_POINTER, i, buffers.get(i).handle());
        }
        return array;
    }

    /** Returns the inputs in call order. @return the inputs */
    public List<TensorInfo> getInputs() {
        return Collections.unmodifiableList(inputs);
    }

    /** Returns the outputs in result order. @return the outputs */
    public List<TensorInfo> getOutputs() {
        return Collections.unmodifiableList(outputs);
    }

    /** Returns the signature this instance runs. @return the signature key */
    public String getSignatureKey() {
        return signatureKey;
    }

    /** Returns every signature in the model file. @return the signature keys */
    public List<String> getSignatureKeys() {
        return signatureKeys;
    }

    /** Frees everything in reverse order of creation. Safe to call more than once. */
    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        inputBuffers.forEach(b -> LiteRt.LiteRtDestroyTensorBuffer(b.handle()));
        outputBuffers.forEach(b -> LiteRt.LiteRtDestroyTensorBuffer(b.handle()));
        if (compiled != null) {
            LiteRt.LiteRtDestroyCompiledModel(compiled);
        }
        if (options != null) {
            LiteRt.LiteRtDestroyOptions(options);
        }
        if (model != null) {
            LiteRt.LiteRtDestroyModel(model);
        }
        arena.close(); // last: the options refer to memory in it
    }
}
