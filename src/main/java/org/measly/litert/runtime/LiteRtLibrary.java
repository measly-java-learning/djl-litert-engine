package org.measly.litert.runtime;

import org.measly.litert.ffi.LiteRt;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;

/** Loads the LiteRT library. */
public final class LiteRtLibrary {

    private LiteRtLibrary() {}

    /**
     * Loads the library and looks up every function the engine uses.
     *
     * <p>The generated bindings look functions up on first use. Doing it here instead means an
     * incompatible library is rejected at startup rather than partway through loading a model.
     *
     * @param path absolute path of the LiteRT library
     */
    public static void load(String path) {
        System.load(path); // the generated code searches libraries loaded by this class loader
        for (Method method : LiteRt.class.getMethods()) {
            if (!method.getName().endsWith("$address")) {
                continue;
            }
            try {
                method.invoke(null);
            } catch (InvocationTargetException e) {
                String function = method.getName().replace("$address", "");
                UnsatisfiedLinkError error = new UnsatisfiedLinkError(function + " not found in " + path);
                error.initCause(e.getCause());
                throw error;
            } catch (IllegalAccessException e) {
                throw new IllegalStateException(e);
            }
        }
    }
}
