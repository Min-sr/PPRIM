import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Scanner;
import java.util.Set;

/**
 * Interactive command-line application (and flag-based dispatcher) for running all
 * PPRIM algorithm server classes through their dedicated experiment client classes.
 */
public class CliApplication {

    /** Interactive scanner reading commands from standard input. */
    private final Scanner scanner;

    /**
     * Constructs a {@code CliApplication} attached to {@link System#in}.
     */
    public CliApplication() {
        this.scanner = new Scanner(System.in);
    }

    /**
     * Main command-line entry point supporting both direct subcommands and interactive menu mode.
     *
     * @param args optional subcommand ({@code table14}, {@code benchmark}, {@code grid}, {@code sri-ge2},
     *             {@code incremental}, {@code custom}) followed by subcommand arguments
     * @throws IOException if an experiment fails to read input files or write output JSON
     */
    public static void main(String[] args) throws IOException {
        CliApplication app = new CliApplication();
        if (args.length > 0) {
            app.dispatchCommand(args);
        } else {
            app.runInteractiveMenu();
        }
    }

    /**
     * Dispatches a single non-interactive CLI subcommand.
     *
     * @param args command-line arguments starting with subcommand name
     * @throws IOException if file I/O fails
     */
    private void dispatchCommand(String[] args) throws IOException {
        String cmd = args[0].toLowerCase();
        String[] rest = Arrays.copyOfRange(args, 1, args.length);
        switch (cmd) {
            case "table14" -> new Table14VerificationClient().run();
            case "benchmark" -> BenchmarkExperimentClient.main(rest);
            case "grid" -> GridSearchExperimentClient.main(rest);
            case "sri-ge2" -> new SriVariantExperimentClient().run();
            case "incremental" -> IncrementalExperimentClient.main(rest);
            case "custom" -> runCustomInteractive();
            default -> {
                System.out.println("Unknown command: " + cmd);
                printUsage();
            }
        }
    }

    /**
     * Displays an interactive command-line menu loop letting users trigger any experiment client
     * or run a custom algorithm on user-supplied files.
     *
     * @throws IOException if file I/O fails
     */
    private void runInteractiveMenu() throws IOException {
        while (true) {
            System.out.println();
            System.out.println("================================================================================");
            System.out.println("PPRIM (Java SE 25) - PRIVACY-PRESERVING RARE ITEMSET MINING CLI");
            System.out.println("================================================================================");
            System.out.println("  1. Experiment 1: Verify Table 1-4 (Chen et al., 2025) & Edge Cases");
            System.out.println("  2. Experiment 2: Benchmark MRC-MIN / MRC-MAX / DM-MRC v2 (6 datasets)");
            System.out.println("  3. Experiment 3: Grid Search 108 weights for DM-MRC v2");
            System.out.println("  4. Experiment 4: Multi-item SRI (|sri| >= 2) comparison");
            System.out.println("  5. Experiment 5: Causal Incremental MRC v2 & DM-Incremental MRC v2");
            System.out.println("  6. Run custom algorithm on specified input files");
            System.out.println("  0. Exit");
            System.out.print("Choose option: ");

            if (!scanner.hasNextLine()) {
                return;
            }
            String choice = scanner.nextLine().trim();
            switch (choice) {
                case "1" -> new Table14VerificationClient().run();
                case "2" -> {
                    System.out.print("Datasets (comma-separated, blank for all 6): ");
                    Set<String> filter = parseFilter(scanner.nextLine());
                    new BenchmarkExperimentClient().run(filter);
                }
                case "3" -> {
                    System.out.print("Dataset [RecordLink]: ");
                    String ds = readOrDefault(scanner.nextLine(), "RecordLink");
                    System.out.print("f_border mode [near_delta | rare_active | rare_active_all]: ");
                    String fb = readOrDefault(scanner.nextLine(), DmMrcAlgorithm.FB_NEAR_DELTA);
                    new GridSearchExperimentClient().run(ds, fb);
                }
                case "4" -> new SriVariantExperimentClient().run();
                case "5" -> {
                    System.out.print("Datasets (comma-separated, blank for all 6): ");
                    Set<String> filter = parseFilter(scanner.nextLine());
                    new IncrementalExperimentClient().run(filter);
                }
                case "6" -> runCustomInteractive();
                case "0" -> {
                    System.out.println("Goodbye.");
                    return;
                }
                default -> System.out.println("Invalid option. Please enter 0-6.");
            }
        }
    }

    /**
     * Prompts the user for custom dataset paths, algorithm choice, and thresholds, runs the selected
     * server class, evaluates metrics, and writes the sanitized database to {@code data/output/}.
     *
     * @throws IOException if input files cannot be read or output file cannot be written
     */
    private void runCustomInteractive() throws IOException {
        System.out.print("Database file path: ");
        Path dbPath = Paths.get(scanner.nextLine().trim());
        System.out.print("Rare itemsets (RI) file path: ");
        Path riPath = Paths.get(scanner.nextLine().trim());
        System.out.print("Sensitive rare itemsets (SRI) file path: ");
        Path sriPath = Paths.get(scanner.nextLine().trim());
        System.out.print("min_freq (m): ");
        double m = Double.parseDouble(scanner.nextLine().trim());
        System.out.print("max_freq (n): ");
        double n = Double.parseDouble(scanner.nextLine().trim());
        System.out.print("Algorithm [mrc-min | mrc-max | dm-score | dm-pareto]: ");
        String algo = scanner.nextLine().trim().toLowerCase();

        // Step 1: Load user-supplied input files.
        List<List<String>> db = ItemsetUtils.readItemsets(dbPath);
        List<List<String>> ris = ItemsetUtils.readItemsets(riPath);
        List<List<String>> sris = ItemsetUtils.readItemsets(sriPath);
        double delta = db.size() * m;
        Map<ItemsetKey, Integer> origRi = RareItemsetMiner.mineRareItemsets(db, m, n);

        // Step 2: Dispatch to selected algorithm server class.
        long t0 = System.nanoTime();
        List<List<String>> sanitized;
        switch (algo) {
            case "mrc-min" -> sanitized = new MrcMinAlgorithm(true, true).sanitize(db, ris, sris, delta);
            case "mrc-max" -> sanitized = new MrcMaxAlgorithm(true, true).sanitize(db, ris, sris, delta);
            case "dm-score" -> {
                double[] w = DatasetConfig.DEFAULT_TUNED_WEIGHTS;
                sanitized = new DmMrcAlgorithm(DmMrcAlgorithm.FB_NEAR_DELTA, 0.05, true)
                        .sanitizeScore(db, ris, sris, delta, w[0], w[1], w[2], w[3]);
            }
            case "dm-pareto" -> sanitized = new DmMrcAlgorithm(DmMrcAlgorithm.FB_RARE_ACTIVE, 0.05, true)
                    .sanitizePareto(db, ris, sris, delta);
            default -> throw new IllegalArgumentException("Unsupported algorithm: " + algo);
        }
        double elapsedSec = (System.nanoTime() - t0) / 1e9;

        // Step 3: Evaluate metrics and save sanitized database.
        MetricsEvaluator.Metrics met = MetricsEvaluator.evaluateFull(db, sanitized, origRi, sris, m, n, delta);
        Path outDb = DatasetConfig.OUTPUT_DIR.resolve("custom_sanitized_" + algo + ".txt");
        ItemsetUtils.saveDatabase(sanitized, outDb);
        System.out.printf("Done in %.4fs | %s%n", elapsedSec, met.formatCompact());
        System.out.println("Saved sanitized database -> " + outDb);
    }

    /**
     * Parses a comma-separated dataset filter string into a set, returning {@code null} if blank.
     *
     * @param input raw user input string
     * @return set of trimmed dataset names or {@code null}
     */
    private Set<String> parseFilter(String input) {
        String trimmed = input.trim();
        if (trimmed.isEmpty()) {
            return null;
        }
        Set<String> set = new HashSet<>();
        for (String part : trimmed.split(",")) {
            String name = part.trim();
            if (!name.isEmpty()) {
                set.add(name);
            }
        }
        return set.isEmpty() ? null : set;
    }

    /**
     * Returns trimmed input string or the supplied fallback if blank.
     *
     * @param input    raw string
     * @param fallback default value
     * @return effective value
     */
    private String readOrDefault(String input, String fallback) {
        String trimmed = input.trim();
        return trimmed.isEmpty() ? fallback : trimmed;
    }

    /**
     * Prints CLI usage help listing all direct subcommands.
     */
    private void printUsage() {
        System.out.println("Usage:");
        System.out.println("  java -cp bin CliApplication                              (interactive menu)");
        System.out.println("  java -cp bin CliApplication table14                      (Experiment 1)");
        System.out.println("  java -cp bin CliApplication benchmark [Dataset ...]      (Experiment 2)");
        System.out.println("  java -cp bin CliApplication grid [Dataset] [fBorderMode] (Experiment 3)");
        System.out.println("  java -cp bin CliApplication sri-ge2                      (Experiment 4)");
        System.out.println("  java -cp bin CliApplication incremental [Dataset ...]    (Experiment 5)");
        System.out.println("  java -cp bin CliApplication custom                       (Custom file run)");
    }
}
