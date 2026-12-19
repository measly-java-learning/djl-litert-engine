package org.measly.litert;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import org.measly.litert.runtime.LiteRtLibrary;

import java.nio.file.Files;
import java.nio.file.Path;

class WrongLibraryTest {

    /** A real library without LiteRT's functions must be rejected while loading, by name. */
    @Test
    void libraryWithoutTheFunctionsIsRejectedAtLoad() throws Exception {
        Path other = Path.of(System.getProperty("java.home"), "lib", System.mapLibraryName("prefs"));
        if (!Files.exists(other)) {
            other = Path.of(System.getProperty("java.home"), "bin", System.mapLibraryName("prefs"));
        }
        String path = other.toString();
        Class<?> isolated =
                new ClassLoader(null) {
                    @Override
                    protected Class<?> findClass(String name) throws ClassNotFoundException {
                        try (var in = WrongLibraryTest.class.getResourceAsStream("/" + name.replace('.', '/') + ".class")) {
                            byte[] b = in.readAllBytes();
                            return defineClass(name, b, 0, b.length);
                        } catch (java.io.IOException | NullPointerException e) {
                            throw new ClassNotFoundException(name, e);
                        }
                    }
                }.loadClass(LiteRtLibrary.class.getName());
        assertFalse(isolated == LiteRtLibrary.class);
        Throwable t =
                assertThrows(
                        java.lang.reflect.InvocationTargetException.class,
                        () -> isolated.getMethod("load", String.class).invoke(null, path));
        assertTrue(t.getCause() instanceof UnsatisfiedLinkError, String.valueOf(t.getCause()));
        assertTrue(t.getCause().getMessage().startsWith("LiteRt"), t.getCause().getMessage());
    }
}
