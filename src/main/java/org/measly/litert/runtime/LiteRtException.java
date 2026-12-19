package org.measly.litert.runtime;

/** A LiteRT C API call returned a non-OK status. */
public class LiteRtException extends RuntimeException {

    private final int status;

    LiteRtException(String call, int status) {
        super(call + " failed: " + name(status) + " (" + status + ")");
        this.status = status;
    }

    /**
     * Returns the raw {@code LiteRtStatus} value.
     *
     * @return the status
     */
    public int getStatus() {
        return status;
    }

    static void check(int status, String call) {
        if (status != 0) {
            throw new LiteRtException(call, status);
        }
    }

    // LiteRtGetStatusString is declared in the headers but not exported from the shipped library.
    private static String name(int status) {
        switch (status) {
            case 1: return "invalid argument";
            case 2: return "memory allocation failure";
            case 3: return "runtime failure";
            case 4: return "missing input tensor";
            case 5: return "unsupported";
            case 6: return "not found";
            case 8: return "wrong version";
            case 11: return "failed precondition";
            case 500: return "file I/O error";
            case 501: return "invalid model file";
            case 502: return "dynamic loading error";
            case 504: return "compilation error";
            default: return "unknown error";
        }
    }
}
