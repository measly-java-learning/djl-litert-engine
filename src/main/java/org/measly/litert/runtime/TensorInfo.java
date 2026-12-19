package org.measly.litert.runtime;

import java.util.Arrays;

/** Name, element type, shape and quantization of one model input or output. */
public final class TensorInfo {

    private final String name;
    private final int elementType;
    private final long[] dimensions;
    private final boolean quantized;
    private final float scale;
    private final long zeroPoint;

    TensorInfo(
            String name, int elementType, long[] dimensions, boolean quantized, float scale, long zeroPoint) {
        this.name = name;
        this.elementType = elementType;
        this.dimensions = dimensions;
        this.quantized = quantized;
        this.scale = scale;
        this.zeroPoint = zeroPoint;
    }

    /** Returns the tensor's name in its signature. @return the name */
    public String getName() {
        return name;
    }

    /** Returns the raw {@code LiteRtElementType} value. @return the element type */
    public int getElementType() {
        return elementType;
    }

    /** Returns the dimensions; a negative value is dynamic. @return a copy of the dimensions */
    public long[] getDimensions() {
        return dimensions.clone();
    }

    /** Returns whether the tensor has per-tensor quantization. @return true if quantized */
    public boolean isQuantized() {
        return quantized;
    }

    /** Returns the scale: {@code real = (quantized - zeroPoint) * scale}. @return the scale */
    public float getScale() {
        return scale;
    }

    /** Returns the quantized value that represents zero. @return the zero point */
    public long getZeroPoint() {
        return zeroPoint;
    }

    @Override
    public String toString() {
        return name + " type=" + elementType + " shape=" + Arrays.toString(dimensions)
                + (quantized ? " scale=" + scale + " zeroPoint=" + zeroPoint : "");
    }
}
