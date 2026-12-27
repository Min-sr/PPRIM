import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/**
 * Data configuration class defining standard directory paths and benchmark dataset descriptors
 * inside the standalone {@code PPRIM_JavaSE25} project directory.
 */
public final class DatasetConfig {

    /**
     * Descriptor of a single benchmark dataset stored under {@code data/input/}.
     *
     * @param name      short human-readable dataset name
     * @param subFolder relative folder path inside {@code data/input/}
     * @param dbFile    transaction database filename
     * @param riFile    rare itemsets filename
     * @param sriFile   sensitive rare itemsets filename
     * @param minFreq   lower relative frequency bound {@code m}
     * @param maxFreq   upper relative frequency bound {@code n}
     */
    public record DatasetSpec(
            String name,
            String subFolder,
            String dbFile,
            String riFile,
            String sriFile,
            double minFreq,
            double maxFreq
    ) {
        /**
         * Resolves the path to the transaction database file.
         *
         * @return path to {@link #dbFile}
         */
        public Path dbPath() {
            return INPUT_DIR.resolve(subFolder).resolve(dbFile);
        }

        /**
         * Resolves the path to the rare itemsets file.
         *
         * @return path to {@link #riFile}
         */
        public Path riPath() {
            return INPUT_DIR.resolve(subFolder).resolve(riFile);
        }

        /**
         * Resolves the path to the sensitive rare itemsets file.
         *
         * @return path to {@link #sriFile}
         */
        public Path sriPath() {
            return INPUT_DIR.resolve(subFolder).resolve(sriFile);
        }
    }

    /** Relative root directory containing frozen input datasets. */
    public static final Path INPUT_DIR = Paths.get("..", "..", "data", "reconstructed_datasets");

    /** Relative directory where experiment clients write output JSON and sanitized database files. */
    public static final Path OUTPUT_DIR = Paths.get("..", "..", "results", "java");

    /** Tuned default weight vector (alpha, beta, gamma, lambda) for DM-MRC v2 near_delta mode. */
    public static final double[] DEFAULT_TUNED_WEIGHTS = {0.5, 0.5, 0.5, 1.0};

    /** Standard six benchmark datasets matching Table 6 of Chen et al. (2025). */
    public static final List<DatasetSpec> MAIN_DATASETS = List.of(
            new DatasetSpec("Foodmart", "Foodmart_m0.003_n0.006_sri10",
                    "Foodmart_d.txt", "Foodmart_r.txt", "Foodmart_sr_seed0.txt", 0.003, 0.006),
            new DatasetSpec("Mushrooms", "Mushrooms_m0.45_n0.65_sri10",
                    "Mushrooms_d.txt", "Mushrooms_r.txt", "Mushrooms_sr_seed0.txt", 0.45, 0.65),
            new DatasetSpec("Retail", "Retail_m0.005_n0.01_sri25",
                    "Retail_d.txt", "Retail_r.txt", "Retail_sr_seed0.txt", 0.005, 0.01),
            new DatasetSpec("T10I4D100K", "T10I4D100K_m0.01_n0.02_sri10",
                    "T10I4D100K_d.txt", "T10I4D100K_r.txt", "T10I4D100K_sr_seed0.txt", 0.01, 0.02),
            new DatasetSpec("RecordLink", "RecordLink_m0.014_n0.015_sri10",
                    "RecordLink_d.txt", "RecordLink_r.txt", "RecordLink_sr_seed0.txt", 0.014, 0.015),
            new DatasetSpec("Chainstore", "Chainstore_m0.009_n0.012_sri10",
                    "Chainstore_d.txt", "Chainstore_r.txt", "Chainstore_sr_seed0.txt", 0.009, 0.012)
    );

    /** Multi-item SRI variant datasets ({@code |sri| >= 2}) used to evaluate DM-MRC tie-free selection. */
    public static final List<DatasetSpec> SRI_GE2_DATASETS = List.of(
            new DatasetSpec("Foodmart_ge2", "sri_variants/Foodmart_ge2",
                    "Foodmart_ge2_d.txt", "Foodmart_ge2_r.txt", "Foodmart_ge2_lenge2_k10_seed0.txt", 0.0005, 0.0015),
            new DatasetSpec("Chainstore_ge2", "sri_variants/Chainstore_ge2",
                    "Chainstore_ge2_d.txt", "Chainstore_ge2_r.txt", "Chainstore_ge2_lenge2_k10_seed0.txt", 0.001, 0.003)
    );

    /**
     * Private constructor preventing instantiation of this configuration class.
     */
    private DatasetConfig() {
    }
}
