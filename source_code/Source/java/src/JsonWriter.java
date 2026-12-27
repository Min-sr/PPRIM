import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collection;
import java.util.Iterator;
import java.util.Map;

/**
 * Zero-dependency JSON serializer writing standard Java maps, collections, numbers,
 * booleans, strings, and {@code null} values with clean indentation.
 */
public final class JsonWriter {

    /** Number of spaces used per indentation level. */
    private static final String INDENT_UNIT = "  ";

    /**
     * Private constructor preventing instantiation; use static serialization methods.
     */
    private JsonWriter() {
    }

    /**
     * Serializes an arbitrary supported value to a pretty-printed UTF-8 JSON file.
     *
     * @param value    root object (typically a {@link Map} or {@link Collection})
     * @param filePath destination JSON file path
     * @throws IOException if the parent directory cannot be created or writing fails
     */
    public static void writeJsonFile(Object value, Path filePath) throws IOException {
        // Step 1: Ensure destination directory exists.
        if (filePath.getParent() != null) {
            Files.createDirectories(filePath.getParent());
        }
        // Step 2: Format JSON string and write with UTF-8 encoding.
        String json = toJson(value);
        Files.writeString(filePath, json, StandardCharsets.UTF_8);
    }

    /**
     * Converts a supported Java value into a formatted JSON string.
     *
     * @param value object to serialize
     * @return formatted JSON representation
     */
    public static String toJson(Object value) {
        StringBuilder sb = new StringBuilder();
        writeValue(value, sb, 0);
        return sb.toString();
    }

    /**
     * Recursively serializes a value at the given indentation depth.
     *
     * @param value value to write
     * @param sb    output string builder
     * @param depth current nesting level
     */
    @SuppressWarnings("unchecked")
    private static void writeValue(Object value, StringBuilder sb, int depth) {
        if (value == null) {
            sb.append("null");
        } else if (value instanceof Boolean || value instanceof Integer || value instanceof Long) {
            sb.append(value);
        } else if (value instanceof Double d) {
            if (Double.isNaN(d) || Double.isInfinite(d)) {
                sb.append("null");
            } else {
                sb.append(d);
            }
        } else if (value instanceof Float f) {
            if (Float.isNaN(f) || Float.isInfinite(f)) {
                sb.append("null");
            } else {
                sb.append(f);
            }
        } else if (value instanceof String s) {
            writeEscapedString(s, sb);
        } else if (value instanceof Map<?, ?> map) {
            writeMap((Map<Object, Object>) map, sb, depth);
        } else if (value instanceof Collection<?> col) {
            writeCollection(col, sb, depth);
        } else if (value instanceof Object[] arr) {
            writeArray(arr, sb, depth);
        } else {
            writeEscapedString(value.toString(), sb);
        }
    }

    /**
     * Writes a JSON object from a Java map.
     *
     * @param map   key-value pairs to emit
     * @param sb    output builder
     * @param depth indentation level
     */
    private static void writeMap(Map<Object, Object> map, StringBuilder sb, int depth) {
        if (map.isEmpty()) {
            sb.append("{}");
            return;
        }
        sb.append("{\n");
        Iterator<Map.Entry<Object, Object>> it = map.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<Object, Object> entry = it.next();
            appendIndent(sb, depth + 1);
            writeEscapedString(String.valueOf(entry.getKey()), sb);
            sb.append(": ");
            writeValue(entry.getValue(), sb, depth + 1);
            if (it.hasNext()) {
                sb.append(',');
            }
            sb.append('\n');
        }
        appendIndent(sb, depth);
        sb.append('}');
    }

    /**
     * Writes a JSON array from a Java collection.
     *
     * @param col   collection elements to emit
     * @param sb    output builder
     * @param depth indentation level
     */
    private static void writeCollection(Collection<?> col, StringBuilder sb, int depth) {
        if (col.isEmpty()) {
            sb.append("[]");
            return;
        }
        sb.append("[\n");
        Iterator<?> it = col.iterator();
        while (it.hasNext()) {
            appendIndent(sb, depth + 1);
            writeValue(it.next(), sb, depth + 1);
            if (it.hasNext()) {
                sb.append(',');
            }
            sb.append('\n');
        }
        appendIndent(sb, depth);
        sb.append(']');
    }

    /**
     * Writes a JSON array from a Java object array.
     *
     * @param arr   array elements to emit
     * @param sb    output builder
     * @param depth indentation level
     */
    private static void writeArray(Object[] arr, StringBuilder sb, int depth) {
        if (arr.length == 0) {
            sb.append("[]");
            return;
        }
        sb.append("[\n");
        for (int i = 0; i < arr.length; i++) {
            appendIndent(sb, depth + 1);
            writeValue(arr[i], sb, depth + 1);
            if (i + 1 < arr.length) {
                sb.append(',');
            }
            sb.append('\n');
        }
        appendIndent(sb, depth);
        sb.append(']');
    }

    /**
     * Appends JSON-escaped text surrounded by double quotes.
     *
     * @param text raw string
     * @param sb   output builder
     */
    private static void writeEscapedString(String text, StringBuilder sb) {
        sb.append('"');
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
    }

    /**
     * Appends indentation spaces corresponding to {@code depth}.
     *
     * @param sb    output builder
     * @param depth nesting depth
     */
    private static void appendIndent(StringBuilder sb, int depth) {
        for (int i = 0; i < depth; i++) {
            sb.append(INDENT_UNIT);
        }
    }
}
