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
 * Client class executing Experiment 5: causal incremental benchmark comparing full reruns against
 * {@link IncrementalMrcAlgorithm} and {@link DmIncrementalMrcAlgorithm} ({@code static} and {@code hybrid})
 * across batch ratios {@code ΔD ∈ {1%, 5%, 10%}}.
 *
 * <p>Strictly causal protocol: initial state mines {@code RI_base} only from {@code D_base}
 * with zero look-ahead into {@code ΔD}.</p>
 */
public class IncrementalExperimentClient {

    /** Batch growth ratios evaluated relative to the full dataset length. */
    private static final double[] DELTA_RATIOS = {0.01, 0.05, 0.10};

    /** Change-ratio threshold triggering Eclat re-mining in {@code hybrid} mode. */
    private static final double REMINING_THRESHOLD = 0.05;

    /**
     * Constructs a new {@code IncrementalExperimentClient} instance.
     */
    public IncrementalExperimentClient() {
    }

    /**
     * Command-line entry point accepting optional dataset names to filter the run.
     *
     * @param args optional dataset names (e.g., {@code Foodmart Mushrooms})
     * @throws IOException if input datasets cannot be read or output JSON cannot be written
     */
    public static void main(String[] args) throws IOException {
        Set<String> filter = args.length > 0 ? new HashSet<>(Arrays.asList(args)) : null;
        new IncrementalExperimentClient().run(filter);
    }

    /**
     * Runs the causal incremental experiment across selected datasets and writes
     * {@code data/output/incremental_causal_results.json}.
     *
     * @param datasetFilter optional set of dataset names; {@code null} executes all six datasets
     * @throws IOException if file reading or writing fails
     */
    public void run(Set<String> datasetFilter) throws IOException {
        double[] w = DatasetConfig.DEFAULT_TUNED_WEIGHTS;
        System.out.println("================================================================================");
        System.out.println("EXPERIMENT 5: CAUSAL INCREMENTAL MRC v2 & DM-INCREMENTAL MRC v2 (RIs_base only)");
        System.out.println("================================================================================");

        MrcMinAlgorithm fullMrcServer = new MrcMinAlgorithm(true, true);
        DmMrcAlgorithm fullDmServer = new DmMrcAlgorithm(DmMrcAlgorithm.FB_NEAR_DELTA, 0.05, true);
        IncrementalMrcAlgorithm incServer = new IncrementalMrcAlgorithm("min", true);
        DmIncrementalMrcAlgorithm dmIncServer = new DmIncrementalMrcAlgorithm(
                w[0], w[1], w[2], w[3], DmMrcAlgorithm.FB_NEAR_DELTA, 0.05, true
        );

        List<Map<String, Object>> rows = new ArrayList<>();

        for (DatasetConfig.DatasetSpec spec : DatasetConfig.MAIN_DATASETS) {
            if (datasetFilter != null && !datasetFilter.contains(spec.name())) {
                continue;
            }
            if (!Files.exists(spec.dbPath())) {
                System.out.println("[SKIP] Missing input file: " + spec.dbPath());
                continue;
            }

            // Step 1: Load full dataset and run full rerun baselines (MRC-MIN and DM-MRC v2 tuned).
            List<List<String>> dFull = ItemsetUtils.readItemsets(spec.dbPath());
            List<List<String>> risFull = ItemsetUtils.readItemsets(spec.riPath());
            List<List<String>> sris = ItemsetUtils.readItemsets(spec.sriPath());
            double deltaFull = dFull.size() * spec.minFreq();
            Map<ItemsetKey, Integer> origRiFull = RareItemsetMiner.mineRareItemsets(dFull, spec.minFreq(), spec.maxFreq());

            long t0 = System.nanoTime();
            List<List<String>> sanFullMrc = fullMrcServer.sanitize(dFull, risFull, sris, deltaFull);
            double tFullMrc = (System.nanoTime() - t0) / 1e9;
            MetricsEvaluator.Metrics metFullMrc = MetricsEvaluator.evaluateFull(
                    dFull, sanFullMrc, origRiFull, sris, spec.minFreq(), spec.maxFreq(), deltaFull
            );

            t0 = System.nanoTime();
            List<List<String>> sanFullDm = fullDmServer.sanitizeScore(dFull, risFull, sris, deltaFull, w[0], w[1], w[2], w[3]);
            double tFullDm = (System.nanoTime() - t0) / 1e9;
            MetricsEvaluator.Metrics metFullDm = MetricsEvaluator.evaluateFull(
                    dFull, sanFullDm, origRiFull, sris, spec.minFreq(), spec.maxFreq(), deltaFull
            );

            System.out.printf("%n[%s] |D_full|=%d, fullMRC=%.3fs, fullDM=%.3fs%n",
                    spec.name(), dFull.size(), tFullMrc, tFullDm);

            // Step 2: Evaluate each ΔD split ratio under strict causal RI_base initialization.
            for (double ratio : DELTA_RATIOS) {
                int nDelta = Math.max(1, (int) Math.round(dFull.size() * ratio));
                int nBase = dFull.size() - nDelta;
                List<List<String>> dBase = new ArrayList<>(dFull.subList(0, nBase));
                List<List<String>> dDelta = new ArrayList<>(dFull.subList(nBase, dFull.size()));
                double deltaBase = dBase.size() * spec.minFreq();

                // Mine RI_base exclusively on D_base (no future look-ahead).
                Map<ItemsetKey, Integer> riBaseMap = RareItemsetMiner.mineRareItemsets(dBase, spec.minFreq(), spec.maxFreq());
                List<List<String>> riBase = ItemsetUtils.sortedItemsetList(riBaseMap.keySet());
                int missingSriInBase = 0;
                List<List<String>> riBaseCausal = new ArrayList<>(riBase);
                for (List<String> s : sris) {
                    if (!riBaseMap.containsKey(ItemsetKey.of(s))) {
                        missingSriInBase++;
                        riBaseCausal.add(s);
                    }
                }

                // 2a: Incremental MRC v2 (static)
                IncrementalMrcAlgorithm.State stIncStatic = incServer.initState(
                        dBase, riBaseCausal, sris, deltaBase, spec.minFreq(), spec.maxFreq()
                );
                t0 = System.nanoTime();
                IncrementalMrcAlgorithm.UpdateResult resIncStatic = incServer.applyDelta(
                        stIncStatic, dDelta, List.of(), deltaFull, IncrementalMrcAlgorithm.STRATEGY_STATIC, REMINING_THRESHOLD
                );
                double tIncStatic = (System.nanoTime() - t0) / 1e9;
                MetricsEvaluator.Metrics metIncStatic = MetricsEvaluator.evaluateFull(
                        dFull, resIncStatic.sanitizedDb(), origRiFull, sris, spec.minFreq(), spec.maxFreq(), deltaFull
                );

                // 2b: Incremental MRC v2 (hybrid)
                IncrementalMrcAlgorithm.State stIncHybrid = incServer.initState(
                        dBase, riBaseCausal, sris, deltaBase, spec.minFreq(), spec.maxFreq()
                );
                t0 = System.nanoTime();
                IncrementalMrcAlgorithm.UpdateResult resIncHybrid = incServer.applyDelta(
                        stIncHybrid, dDelta, List.of(), deltaFull, IncrementalMrcAlgorithm.STRATEGY_HYBRID, REMINING_THRESHOLD
                );
                double tIncHybrid = (System.nanoTime() - t0) / 1e9;
                MetricsEvaluator.Metrics metIncHybrid = MetricsEvaluator.evaluateFull(
                        dFull, resIncHybrid.sanitizedDb(), origRiFull, sris, spec.minFreq(), spec.maxFreq(), deltaFull
                );

                // 2c: DM-Incremental MRC v2 (static)
                DmIncrementalMrcAlgorithm.State stDmStatic = dmIncServer.initState(
                        dBase, riBaseCausal, sris, deltaBase, spec.minFreq(), spec.maxFreq()
                );
                t0 = System.nanoTime();
                DmIncrementalMrcAlgorithm.UpdateResult resDmStatic = dmIncServer.applyDelta(
                        stDmStatic, dDelta, List.of(), deltaFull, IncrementalMrcAlgorithm.STRATEGY_STATIC, REMINING_THRESHOLD
                );
                double tDmStatic = (System.nanoTime() - t0) / 1e9;
                MetricsEvaluator.Metrics metDmStatic = MetricsEvaluator.evaluateFull(
                        dFull, resDmStatic.sanitizedDb(), origRiFull, sris, spec.minFreq(), spec.maxFreq(), deltaFull
                );

                // 2d: DM-Incremental MRC v2 (hybrid)
                DmIncrementalMrcAlgorithm.State stDmHybrid = dmIncServer.initState(
                        dBase, riBaseCausal, sris, deltaBase, spec.minFreq(), spec.maxFreq()
                );
                t0 = System.nanoTime();
                DmIncrementalMrcAlgorithm.UpdateResult resDmHybrid = dmIncServer.applyDelta(
                        stDmHybrid, dDelta, List.of(), deltaFull, IncrementalMrcAlgorithm.STRATEGY_HYBRID, REMINING_THRESHOLD
                );
                double tDmHybrid = (System.nanoTime() - t0) / 1e9;
                MetricsEvaluator.Metrics metDmHybrid = MetricsEvaluator.evaluateFull(
                        dFull, resDmHybrid.sanitizedDb(), origRiFull, sris, spec.minFreq(), spec.maxFreq(), deltaFull
                );

                Map<String, Object> rec = new LinkedHashMap<>();
                rec.put("dataset", spec.name());
                rec.put("delta_ratio", ratio);
                rec.put("n_base", nBase);
                rec.put("n_delta", nDelta);
                rec.put("n_ri_base", riBase.size());
                rec.put("n_ri_full", risFull.size());
                rec.put("missing_sri_in_base", missingSriInBase);
                rec.put("t_full_mrc", tFullMrc);
                rec.put("t_full_dm", tFullDm);
                rec.put("met_full_mrc", MetricsEvaluator.toMap(metFullMrc));
                rec.put("met_full_dm", MetricsEvaluator.toMap(metFullDm));
                rec.put("inc_static", buildBranchMap(tIncStatic, tFullMrc, resIncStatic.stats().remined(),
                        resIncStatic.stats().edits(), metIncStatic));
                rec.put("inc_hybrid", buildBranchMap(tIncHybrid, tFullMrc, resIncHybrid.stats().remined(),
                        resIncHybrid.stats().edits(), metIncHybrid));
                rec.put("dm_inc_static", buildBranchMap(tDmStatic, tFullMrc, resDmStatic.stats().remined(),
                        resDmStatic.stats().edits(), metDmStatic));
                rec.put("dm_inc_hybrid", buildBranchMap(tDmHybrid, tFullMrc, resDmHybrid.stats().remined(),
                        resDmHybrid.stats().edits(), metDmHybrid));
                rows.add(rec);

                System.out.printf("  d=%2d%% | inc_s=%.4fs (%.1fx) | inc_h=%.4fs (%.1fx, rem=%s) | dm_s=%.4fs (%.1fx) | dm_h=%.4fs (%.1fx, rem=%s)%n",
                        (int) (ratio * 100),
                        tIncStatic, safeRatio(tFullMrc, tIncStatic),
                        tIncHybrid, safeRatio(tFullMrc, tIncHybrid), resIncHybrid.stats().remined(),
                        tDmStatic, safeRatio(tFullMrc, tDmStatic),
                        tDmHybrid, safeRatio(tFullMrc, tDmHybrid), resDmHybrid.stats().remined());
            }
        }

        // Step 3: Persist causal incremental results JSON.
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("experiment", "incremental_causal_all6");
        payload.put("causal_note", "All runs initialize from RI_base mined strictly on D_base without looking at delta batch.");
        payload.put("tuned_weights", List.of(w[0], w[1], w[2], w[3]));
        payload.put("rows", rows);

        Path outPath = DatasetConfig.OUTPUT_DIR.resolve("incremental_causal_results.json");
        JsonWriter.writeJsonFile(payload, outPath);
        System.out.println("\nSaved causal incremental output -> " + outPath);
    }

    /**
     * Packages runtime, speedup, remining flag, edits, and metrics for one incremental strategy branch.
     *
     * @param runtimeSec branch update time in seconds
     * @param fullRefSec full rerun reference time in seconds
     * @param remined    whether Eclat re-mining occurred
     * @param edits      number of item deletions performed during update
     * @param metrics    evaluated sanitization metrics on {@code D_full}
     * @return structured map for JSON output
     */
    private Map<String, Object> buildBranchMap(
            double runtimeSec,
            double fullRefSec,
            boolean remined,
            int edits,
            MetricsEvaluator.Metrics metrics
    ) {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("t", runtimeSec);
        map.put("speedup_vs_full_mrc", safeRatio(fullRefSec, runtimeSec));
        map.put("remined", remined);
        map.put("update_edits", edits);
        map.put("metrics", MetricsEvaluator.toMap(metrics));
        return map;
    }

    /**
     * Computes {@code numerator / denominator}, returning {@code 0.0} when denominator is non-positive.
     *
     * @param numerator   reference duration
     * @param denominator candidate duration
     * @return speedup ratio
     */
    private double safeRatio(double numerator, double denominator) {
        return denominator > 0.0 ? numerator / denominator : 0.0;
    }
}
