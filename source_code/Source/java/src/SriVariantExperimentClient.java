import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Client class executing Experiment 4: evaluating MRC-MIN vs DM-MRC v2 variants on multi-item
 * sensitive rare itemsets ({@code |sri| >= 2}) using {@code Foodmart_ge2} and {@code Chainstore_ge2}.
 */
public class SriVariantExperimentClient {

    /**
     * Constructs a new {@code SriVariantExperimentClient} instance.
     */
    public SriVariantExperimentClient() {
    }

    /**
     * Command-line entry point invoking {@link #run()}.
     *
     * @param args unused command-line arguments
     * @throws IOException if input datasets cannot be read or output JSON cannot be written
     */
    public static void main(String[] args) throws IOException {
        new SriVariantExperimentClient().run();
    }

    /**
     * Executes multi-item SRI comparison and writes results to {@code data/output/sri_ge2_results.json}.
     *
     * @throws IOException if file I/O fails
     */
    public void run() throws IOException {
        double[] w = DatasetConfig.DEFAULT_TUNED_WEIGHTS;
        System.out.println("================================================================================");
        System.out.println("EXPERIMENT 4: MULTI-ITEM SRI (|sri| >= 2) ON FOODMART_GE2 & CHAINSTORE_GE2");
        System.out.println("================================================================================");

        MrcMinAlgorithm mrcMin = new MrcMinAlgorithm(true, true);
        DmMrcAlgorithm dmRare = new DmMrcAlgorithm(DmMrcAlgorithm.FB_RARE_ACTIVE, 0.05, true);
        DmMrcAlgorithm dmNear = new DmMrcAlgorithm(DmMrcAlgorithm.FB_NEAR_DELTA, 0.05, true);
        List<Map<String, Object>> rows = new ArrayList<>();

        for (DatasetConfig.DatasetSpec spec : DatasetConfig.SRI_GE2_DATASETS) {
            if (!Files.exists(spec.sriPath())) {
                System.out.println("[SKIP] Missing variant file: " + spec.sriPath());
                continue;
            }
            // Step 1: Load database, RI, and multi-item SRI lists.
            List<List<String>> db = ItemsetUtils.readItemsets(spec.dbPath());
            List<List<String>> ris = ItemsetUtils.readItemsets(spec.riPath());
            List<List<String>> sris = ItemsetUtils.readItemsets(spec.sriPath());
            double delta = db.size() * spec.minFreq();
            int minSriLen = sris.stream().mapToInt(List::size).min().orElse(0);
            Map<ItemsetKey, Integer> origRi = RareItemsetMiner.mineRareItemsets(db, spec.minFreq(), spec.maxFreq());

            System.out.printf("%n[%s] |D|=%d, |RI|=%d, |SRI|=%d (minLen=%d), delta=%.2f%n",
                    spec.name(), db.size(), ris.size(), sris.size(), minSriLen, delta);

            // Step 2: Execute baseline and three DM-MRC v2 configurations.
            runVariant(rows, spec, origRi, db, sris, delta, "MRC-MIN_lazy_heap",
                    () -> mrcMin.sanitize(db, ris, sris, delta));
            runVariant(rows, spec, origRi, db, sris, delta, "v2_Score_rare_active",
                    () -> dmRare.sanitizeScore(db, ris, sris, delta, 1.0, 1.0, 1.0, 1.0));
            runVariant(rows, spec, origRi, db, sris, delta, "v2_Score_tuned",
                    () -> dmNear.sanitizeScore(db, ris, sris, delta, w[0], w[1], w[2], w[3]));
            runVariant(rows, spec, origRi, db, sris, delta, "v2_Pareto_rare_active",
                    () -> dmRare.sanitizePareto(db, ris, sris, delta));
        }

        // Step 3: Write structured JSON output.
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("experiment", "sri_len_ge2");
        payload.put("results", rows);
        Path outPath = DatasetConfig.OUTPUT_DIR.resolve("sri_ge2_results.json");
        JsonWriter.writeJsonFile(payload, outPath);
        System.out.println("\nSaved SRI>=2 output -> " + outPath);
    }

    /**
     * Functional interface representing one timed sanitization run.
     */
    @FunctionalInterface
    private interface RunAction {
        /**
         * Executes the algorithm and returns the sanitized database.
         *
         * @return sanitized transaction database
         */
        List<List<String>> execute();
    }

    /**
     * Times one variant, validates {@code HF == 0}, prints summary, and appends record to {@code rows}.
     *
     * @param rows    output list accumulating result records
     * @param spec    dataset specification
     * @param origRi  original rare itemset supports
     * @param origDb  original database
     * @param sris    sensitive rare itemsets
     * @param delta   hiding threshold
     * @param tag     variant name
     * @param action  executable algorithm lambda
     */
    private void runVariant(
            List<Map<String, Object>> rows,
            DatasetConfig.DatasetSpec spec,
            Map<ItemsetKey, Integer> origRi,
            List<List<String>> origDb,
            List<List<String>> sris,
            double delta,
            String tag,
            RunAction action
    ) {
        long t0 = System.nanoTime();
        List<List<String>> san = action.execute();
        double dt = (System.nanoTime() - t0) / 1e9;

        MetricsEvaluator.Metrics met = MetricsEvaluator.evaluateFull(
                origDb, san, origRi, sris, spec.minFreq(), spec.maxFreq(), delta
        );
        if ((met.hf() != null && met.hf() != 0.0) || !met.allBelowDelta()) {
            throw new AssertionError(spec.name() + " / " + tag + " failed HF=0 check!");
        }
        System.out.printf("  %-22s | t=%6.3fs | %s%n", tag, dt, met.formatCompact());

        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("dataset", spec.name());
        rec.put("variant", tag);
        rec.put("runtime", dt);
        rec.putAll(MetricsEvaluator.toMap(met));
        rows.add(rec);
    }
}
