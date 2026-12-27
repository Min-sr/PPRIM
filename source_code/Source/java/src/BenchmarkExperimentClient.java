import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Client class executing Experiment 2: comparative benchmark of MRC-MIN (linear scan vs Lazy Min-Heap),
 * MRC-MAX, and DM-MRC v2 variants ({@code rare_active}, {@code near_delta}, {@code tuned}, {@code pareto})
 * across the six frozen datasets from {@link DatasetConfig#MAIN_DATASETS}.
 */
public class BenchmarkExperimentClient {

    /**
     * Constructs a new {@code BenchmarkExperimentClient} instance.
     */
    public BenchmarkExperimentClient() {
    }

    /**
     * Command-line entry point accepting optional dataset names to filter the benchmark run.
     *
     * @param args optional dataset names (e.g., {@code Foodmart Mushrooms RecordLink})
     * @throws IOException if input datasets cannot be read or output JSON cannot be written
     */
    public static void main(String[] args) throws IOException {
        Set<String> filter = args.length > 0 ? new HashSet<>(Arrays.asList(args)) : null;
        new BenchmarkExperimentClient().run(filter);
    }

    /**
     * Executes the comparative benchmark and writes results to {@code data/output/benchmark_results.json}.
     *
     * @param datasetFilter optional set of dataset names to run; {@code null} runs all six datasets
     * @throws IOException if file reading or writing fails
     */
    public void run(Set<String> datasetFilter) throws IOException {
        double[] w = DatasetConfig.DEFAULT_TUNED_WEIGHTS;
        System.out.println("================================================================================");
        System.out.printf("EXPERIMENT 2: BENCHMARK MRC-MIN / MRC-MAX / DM-MRC v2 (tuned=%.1f,%.1f,%.1f,%.1f)%n",
                w[0], w[1], w[2], w[3]);
        System.out.println("================================================================================");

        List<Map<String, Object>> rows = new ArrayList<>();
        MrcMinAlgorithm mrcMinLinear = new MrcMinAlgorithm(true, false);
        MrcMinAlgorithm mrcMinHeap = new MrcMinAlgorithm(true, true);
        MrcMaxAlgorithm mrcMax = new MrcMaxAlgorithm(true, true);
        DmMrcAlgorithm dmRare = new DmMrcAlgorithm(DmMrcAlgorithm.FB_RARE_ACTIVE, 0.05, true);
        DmMrcAlgorithm dmNear = new DmMrcAlgorithm(DmMrcAlgorithm.FB_NEAR_DELTA, 0.05, true);

        for (DatasetConfig.DatasetSpec spec : DatasetConfig.MAIN_DATASETS) {
            if (datasetFilter != null && !datasetFilter.contains(spec.name())) {
                continue;
            }
            if (!Files.exists(spec.dbPath())) {
                System.out.println("[SKIP] Missing input file: " + spec.dbPath());
                continue;
            }

            // Step 1: Load frozen database, RI, and SRI files and compute original RI supports.
            List<List<String>> db = ItemsetUtils.readItemsets(spec.dbPath());
            List<List<String>> ris = ItemsetUtils.readItemsets(spec.riPath());
            List<List<String>> sris = ItemsetUtils.readItemsets(spec.sriPath());
            double delta = db.size() * spec.minFreq();
            Map<ItemsetKey, Integer> origRi = RareItemsetMiner.mineRareItemsets(db, spec.minFreq(), spec.maxFreq());

            System.out.printf("%n[%s] |D|=%d, |RI|=%d, |SRI|=%d, delta=%.2f%n",
                    spec.name(), db.size(), ris.size(), sris.size(), delta);

            // Step 2: Benchmark MRC-MIN linear scan vs Lazy Min-Heap and verify identical output.
            long t0 = System.nanoTime();
            List<List<String>> sanMinLin = mrcMinLinear.sanitize(db, ris, sris, delta);
            double dtMinLin = (System.nanoTime() - t0) / 1e9;
            int tieSteps = mrcMinLinear.getLastTieSteps();
            int delSteps = mrcMinLinear.getLastDeletionSteps();

            t0 = System.nanoTime();
            List<List<String>> sanMinHeap = mrcMinHeap.sanitize(db, ris, sris, delta);
            double dtMinHeap = (System.nanoTime() - t0) / 1e9;
            boolean heapMatches = databasesEqual(sanMinLin, sanMinHeap);
            double heapSpeedup = dtMinHeap > 0 ? dtMinLin / dtMinHeap : 0.0;

            addRow(rows, spec, origRi, db, sanMinLin, sris, delta, "MRC-MIN_linear", dtMinLin, tieSteps, delSteps, heapMatches, 1.0);
            addRow(rows, spec, origRi, db, sanMinHeap, sris, delta, "MRC-MIN_lazy_heap", dtMinHeap, tieSteps, delSteps, heapMatches, heapSpeedup);

            // Step 3: Benchmark MRC-MAX with Lazy Min-Heap.
            t0 = System.nanoTime();
            List<List<String>> sanMax = mrcMax.sanitize(db, ris, sris, delta);
            double dtMax = (System.nanoTime() - t0) / 1e9;
            addRow(rows, spec, origRi, db, sanMax, sris, delta, "MRC-MAX_lazy_heap", dtMax, -1, mrcMax.getLastDeletionSteps(), true, 0.0);

            // Step 4: Benchmark DM-MRC v2 variants.
            t0 = System.nanoTime();
            List<List<String>> sanDmRare = dmRare.sanitizeScore(db, ris, sris, delta, 1.0, 1.0, 1.0, 1.0);
            double dtDmRare = (System.nanoTime() - t0) / 1e9;
            addRow(rows, spec, origRi, db, sanDmRare, sris, delta, "v2_Score_rare_active", dtDmRare, -1, -1, true, 0.0);

            t0 = System.nanoTime();
            List<List<String>> sanDmNear = dmNear.sanitizeScore(db, ris, sris, delta, 1.0, 1.0, 1.0, 1.0);
            double dtDmNear = (System.nanoTime() - t0) / 1e9;
            addRow(rows, spec, origRi, db, sanDmNear, sris, delta, "v2_Score_near_delta", dtDmNear, -1, -1, true, 0.0);

            t0 = System.nanoTime();
            List<List<String>> sanDmTuned = dmNear.sanitizeScore(db, ris, sris, delta, w[0], w[1], w[2], w[3]);
            double dtDmTuned = (System.nanoTime() - t0) / 1e9;
            addRow(rows, spec, origRi, db, sanDmTuned, sris, delta, "v2_Score_tuned", dtDmTuned, -1, -1, true, 0.0);

            t0 = System.nanoTime();
            List<List<String>> sanDmPareto = dmRare.sanitizePareto(db, ris, sris, delta);
            double dtDmPareto = (System.nanoTime() - t0) / 1e9;
            addRow(rows, spec, origRi, db, sanDmPareto, sris, delta, "v2_Pareto_rare_active", dtDmPareto, -1, -1, true, 0.0);
        }

        // Step 5: Persist JSON output for Python analysis & plotting.
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("experiment", "benchmark_6datasets");
        payload.put("language", "Java SE 25");
        payload.put("tuned_weights", List.of(w[0], w[1], w[2], w[3]));
        payload.put("results", rows);

        Path outPath = DatasetConfig.OUTPUT_DIR.resolve("benchmark_results.json");
        JsonWriter.writeJsonFile(payload, outPath);
        System.out.println("\nSaved benchmark output -> " + outPath);
    }

    /**
     * Evaluates metrics, validates {@code HF == 0}, prints one formatted line, and appends a JSON record.
     *
     * @param rows            output list accumulating JSON rows
     * @param spec            dataset specification
     * @param origRi          pre-mined rare itemsets of original DB
     * @param origDb          original database
     * @param sanDb           sanitized database produced by the variant
     * @param sris            sensitive rare itemsets
     * @param delta           hiding threshold
     * @param variant         algorithm variant tag
     * @param runtimeSec      measured runtime in seconds
     * @param tieSteps        number of tied minimum {@code Rcount} steps (or -1 if not tracked)
     * @param deletionSteps   number of deletion steps (or -1 if not tracked)
     * @param heapMatches     whether Lazy Min-Heap output matched linear scan
     * @param speedupVsLinear speedup ratio relative to linear scan
     */
    private void addRow(
            List<Map<String, Object>> rows,
            DatasetConfig.DatasetSpec spec,
            Map<ItemsetKey, Integer> origRi,
            List<List<String>> origDb,
            List<List<String>> sanDb,
            List<List<String>> sris,
            double delta,
            String variant,
            double runtimeSec,
            int tieSteps,
            int deletionSteps,
            boolean heapMatches,
            double speedupVsLinear
    ) {
        MetricsEvaluator.Metrics met = MetricsEvaluator.evaluateFull(
                origDb, sanDb, origRi, sris, spec.minFreq(), spec.maxFreq(), delta
        );
        if (met.hf() != null && met.hf() != 0.0 || !met.allBelowDelta()) {
            throw new AssertionError(spec.name() + " / " + variant + " violated HF=0! " + met.formatCompact());
        }
        System.out.printf("  %-22s | t=%6.3fs | %s%n", variant, runtimeSec, met.formatCompact());

        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("dataset", spec.name());
        rec.put("variant", variant);
        rec.put("runtime", runtimeSec);
        rec.put("tie_steps", tieSteps >= 0 ? tieSteps : null);
        rec.put("deletion_steps", deletionSteps >= 0 ? deletionSteps : null);
        rec.put("heap_matches_linear", heapMatches);
        rec.put("speedup_vs_linear", speedupVsLinear > 0 ? speedupVsLinear : null);
        rec.putAll(MetricsEvaluator.toMap(met));
        rows.add(rec);
    }

    /**
     * Checks row-by-row set equality between two sanitized databases.
     *
     * @param a first database
     * @param b second database
     * @return {@code true} if every transaction contains identical items
     */
    private boolean databasesEqual(List<List<String>> a, List<List<String>> b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (int i = 0; i < a.size(); i++) {
            if (!new HashSet<>(a.get(i)).equals(new HashSet<>(b.get(i)))) {
                return false;
            }
        }
        return true;
    }
}
