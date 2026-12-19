package org.measly.litert.engine;

import org.measly.litert.runtime.LiteRtLibrary;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Locale;
import java.util.Properties;

/** Finds the LiteRT library, extracts it to a content-addressed cache if needed, and loads it. */
final class LibUtils {

    private static final String OVERRIDE = "LITERT_LIBRARY_PATH";
    private static String loadedPath;

    private LibUtils() {}

    /** Loads the library once per process. */
    static synchronized void ensureLoaded() {
        if (loadedPath != null) {
            return;
        }
        String override = System.getenv(OVERRIDE);
        String path = override != null && !override.isEmpty() ? override : extract();
        LiteRtLibrary.load(path);
        loadedPath = path;
    }

    static String litertVersion() {
        Properties p = new Properties();
        try (InputStream is = LibUtils.class.getResourceAsStream("/litert-engine.properties")) {
            p.load(is);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot read litert-engine.properties", e);
        }
        return p.getProperty("litert_version");
    }

    private static String extract() {
        String platform = platform(System.getProperty("os.name"), System.getProperty("os.arch"));
        String lib = libName(platform);
        String resource = "/native/" + platform + "/" + lib;
        try (InputStream is = LibUtils.class.getResourceAsStream(resource)) {
            if (is == null) {
                throw new IllegalStateException(
                        "No LiteRT library on the classpath for " + platform + ". Add the '" + platform
                                + "' jar, or set " + OVERRIDE + ".");
            }
            byte[] bytes = is.readAllBytes();
            Path target = cacheRoot().resolve(sha256(bytes)).resolve(lib);
            if (!Files.isRegularFile(target)) {
                publish(bytes, target);
            }
            return target.toAbsolutePath().toString();
        } catch (IOException e) {
            throw new IllegalStateException("Failed to extract " + resource, e);
        }
    }

    private static void publish(byte[] bytes, Path target) throws IOException {
        Files.createDirectories(target.getParent());
        Path tmp = Files.createTempFile(target.getParent(), "litert", ".tmp");
        try {
            Files.write(tmp, bytes);
            try {
                Files.move(tmp, target, StandardCopyOption.ATOMIC_MOVE);
            } catch (IOException e) {
                // Another JVM may have published the same content first, which is just as good.
                if (!Files.isRegularFile(target)) {
                    throw e;
                }
            }
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    static String platform(String osName, String osArch) {
        String os = osName.toLowerCase(Locale.ROOT);
        String arch = osArch.toLowerCase(Locale.ROOT);
        boolean x64 = arch.equals("amd64") || arch.equals("x86_64");
        boolean arm64 = arch.equals("aarch64") || arch.equals("arm64");
        if (os.contains("linux") && x64) {
            return "linux-x86_64";
        }
        if (os.contains("linux") && arm64) {
            return "linux-aarch64";
        }
        if (os.contains("windows") && x64) {
            return "windows-x86_64";
        }
        if (os.startsWith("mac") && arm64) {
            return "macos-arm64";
        }
        throw new UnsupportedOperationException("LiteRT engine does not support " + os + "/" + arch);
    }

    static String libName(String platform) {
        if (platform.startsWith("windows-")) {
            return "libLiteRt.dll";
        }
        return platform.startsWith("macos-") ? "libLiteRt.dylib" : "libLiteRt.so";
    }

    private static Path cacheRoot() {
        String os = System.getProperty("os.name").toLowerCase(Locale.ROOT);
        String home = System.getProperty("user.home");
        if (os.contains("windows")) {
            String local = System.getenv("LOCALAPPDATA");
            return local != null && !local.isEmpty()
                    ? Paths.get(local, "litert-djl")
                    : Paths.get(home, "AppData", "Local", "litert-djl");
        }
        String xdg = System.getenv("XDG_CACHE_HOME");
        if (xdg != null && !xdg.isEmpty()) {
            return Paths.get(xdg, "litert-djl");
        }
        return os.startsWith("mac")
                ? Paths.get(home, "Library", "Caches", "litert-djl")
                : Paths.get(home, ".cache", "litert-djl");
    }

    private static String sha256(byte[] bytes) {
        try {
            StringBuilder sb = new StringBuilder(64);
            for (byte b : MessageDigest.getInstance("SHA-256").digest(bytes)) {
                sb.append(Character.forDigit((b >> 4) & 0xF, 16)).append(Character.forDigit(b & 0xF, 16));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
