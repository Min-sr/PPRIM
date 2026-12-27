import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Client class executing Experiment 3: 108-combination weight grid search
 * {@code (alpha, beta, gamma, lambda)} for {@link DmMrcAlgorithm}, using Copy-on-Write
 * prepared bundles and extracting the Pareto frontier between {@code MC} and {@code edit_count}.
 */
public class GridSearchExperimentClient {

    /** Candidate values for NSRI penalty weight {@code alpha}. */
    private static final double[] ALPHA_GRID = {0.5, 1.0, 2.0, 4.0};

    /** Candidate values for {@code F_border} penalty weight {@code beta}. */
    private static final double[] BETA_GRID = {0.0, 0.5, 1.0};

    /** Candidate values for 1-item support penalty weight {@code gamma}. */
    private static final double[] GAMMA_GRID = {0.0, 0.5, 1.0};

    /** Candidate values for SRI reward weight {@code lambda}. */
    private static final double[] LAM_GRID = {0.5, 1.0, 2.0};

    /**
     * Constructs a new {@code GridSearchExperimentClient} instance.
     */
    public GridSearchExperimentClient() {
    }

    /**
     * Command-line entry point accepting optional dataset name and {@code F_border} mode.
     *
     * @param args {@code [datasetName] [fBorderMode]} (defaults to {@code RecordLink near_delta})
     * @throws IOException if input datasets cannot be read or output JSON cannot be written
     */
    public static void main(String[] args) throws IOException {
        String dataset = args.length >= 1 ? args[0] : "RecordLink";
        String fbMode = args.length >= 2 ? args[1] : DmMrcAlgorithm.FB_NEAR_DELTA;
        new GridSearchExperimentClient().run(dataset, fbMode);
    }

    /**
     * Runs the 4 x 3 x 3 x 3 = 108 weight combinations on the chosen dataset and saves results JSON.
     *
     * @param datasetName target dataset name from {@link DatasetConfig#MAIN_DATASETS}
     * @param fBorderMode border criterion mode ({@code rare_active}, {@code rare_active_all}, or {@code near_delta})
     * @throws IOException if file reading or writing fails
     */
    public void run(String datasetName, String fBorderMode) throws IOException {
        // Step 1: Locate target dataset configuration.
        DatasetConfig.DatasetSpec spec = DatasetConfig.MAIN_DATASETS.stream()
                .filter(s -> s.name().equalsIgnoreCase(datasetName))
                .findFirst()
                .orElseThrow(() -> new IllegalArgumentException("Unknown dataset: " + datasetName));

        System.out.println("================================================================================");
        System.out.printf("EXPERIMENT 3: GRID SEARCH 108 WEIGHTS (%s, f_border=%s)%n", spec.name(), fBorderMode);
        System.out.println("================================================================================");

        // Step 2: Load dataset and perform one-time preprocessing for MRC-MIN baseline and DM-MRC.
        List<List<String>> db = ItemsetUtils.readItemsets(spec.dbPath());
        List<List<String>> ris = ItemsetUtils.readItemsets(spec.riPath());
        List<List<String>> sris = ItemsetUtils.readItemsets(spec.sriPath());
        double delta = db.size() * spec.minFreq();

        Map<ItemsetKey, Integer> origRi = RareItemsetMiner.mineRareItemsets(db, spec.minFreq(), spec.maxFreq());
        Map<String, int[]> origTids = RareItemsetMiner.buildOriginalTidArrays(db);
        Map<String, Integer> origItemSup = ItemsetUtils.count1ItemSupport(db);
        Set<ItemsetKey> sriSet = new HashSet<>(ItemsetUtils.toKeys(sris));
        Set<ItemsetKey> nsriSet = new HashSet<>(origRi.keySet());
        nsriSet.removeAll(sriSet);
        long origSupSum = 0L;
        for (int v : origRi.values()) {
            origSupSum += v;
        }

        MrcMinAlgorithm baselineServer = new MrcMinAlgorithm(true, true);
        List<List<String>> sanV0 = baselineServer.sanitize(db, ris, sris, delta);
        MetricsEvaluator.Metrics metV0 = MetricsEvaluator.evaluateFast(
                db, origTids, sanV0, origRi, sris, spec.minFreq(), spec.maxFreq(), delta
        );
        System.out.printf("  Baseline MRC-MIN: %s%n", metV0.formatCompact());

        DmMrcAlgorithm.PreparedBundle baseBundle = DmMrcAlgorithm.prepare(
                db, ris, sris, delta, fBorderMode, 0.05, true
        );

        // Step 3: Evaluate all 108 combinations using Copy-on-Write clones, edit-signature cache,
        // and incremental metric evaluation.
        int totalCombos = ALPHA_GRID.length * BETA_GRID.length * GAMMA_GRID.length * LAM_GRID.length;
        List<Map<String, Object>> allRows = new ArrayList<>(totalCombos);
        Map<String, MetricsEvaluator.Metrics> metricsCache = new HashMap<>();
        int count = 0;
        long startAll = System.nanoTime();
        for (double a : ALPHA_GRID) {
            for (double b : BETA_GRID) {
                for (double g : GAMMA_GRID) {
                    for (double l : LAM_GRID) {
                        count++;
                        DmMrcAlgorithm.PreparedBundle cloned = DmMrcAlgorithm.clonePrepared(baseBundle);
                        long t0 = System.nanoTime();
                        List<List<String>> san = DmMrcAlgorithm.runFromPrepared(
                                cloned, delta, DmMrcAlgorithm.MODE_SCORE, a, b, g, l, true
                        );
                        double dt = (System.nanoTime() - t0) / 1e9;
                        String editSig = buildEditSignature(baseBundle.db, san);
                        MetricsEvaluator.Metrics met = metricsCache.get(editSig);
                        if (met == null) {
                            met = evaluateGridMetrics(
                                    baseBundle.db, origTids, origItemSup, origSupSum,
                                    sriSet, nsriSet, san, cloned.state.sriSupports,
                                    spec.minFreq(), spec.maxFreq(), delta
                            );
                            metricsCache.put(editSig, met);
                        }

                        Map<String, Object> row = new LinkedHashMap<>();
                        row.put("alpha", a);
                        row.put("beta", b);
                        row.put("gamma", g);
                        row.put("lam", l);
                        row.put("runtime", dt);
                        row.putAll(MetricsEvaluator.toMap(met));
                        allRows.add(row);

                        if (count == 1 || count % 18 == 0 || count == totalCombos) {
                            double elapsed = (System.nanoTime() - startAll) / 1e9;
                            double eta = (elapsed / count) * (totalCombos - count);
                            System.out.printf("  [%3d/%d] (%.1f,%.1f,%.1f,%.1f) MC=%s edits=%d | uniq=%d | elapsed=%.1fs ETA=%.1fs%n",
                                    count, totalCombos, a, b, g, l,
                                    met.mc() == null ? "null" : String.format("%.4f", met.mc()),
                                    met.editCount(), metricsCache.size(), elapsed, eta);
                            System.out.flush();
                        }
                    }
                }
            }
        }
        double totalSec = (System.nanoTime() - startAll) / 1e9;

        // Step 4: Rank combinations by (MC ascending, edit_count ascending, AC ascending).
        List<Map<String, Object>> ranked = new ArrayList<>(allRows);
        ranked.sort(Comparator
                .comparingDouble((Map<String, Object> r) -> r.get("MC") == null ? Double.POSITIVE_INFINITY : (double) r.get("MC"))
                .thenComparingInt(r -> (int) r.get("edit_count"))
                .thenComparingDouble(r -> r.get("AC") == null ? Double.POSITIVE_INFINITY : (double) r.get("AC")));
        List<Map<String, Object>> top5 = ranked.subList(0, Math.min(5, ranked.size()));

        // Step 5: Extract Pareto frontier on (MC, edit_count).
        List<Map<String, Object>> pareto = extractParetoMcEdits(allRows);

        System.out.printf("  Completed %d combinations in %.2fs | Pareto points: %d%n", count, totalSec, pareto.size());
        System.out.println("  Top 5 configurations:");
        for (Map<String, Object> r : top5) {
            System.out.printf("    (%.1f, %.1f, %.1f, %.1f) -> MC=%.4f AC=%.4f ISS=%.4f DSS=%.4f edits=%d%n",
                    r.get("alpha"), r.get("beta"), r.get("gamma"), r.get("lam"),
                    r.get("MC"), r.get("AC"), r.get("ISS"), r.get("DSS"), r.get("edit_count"));
        }

        // Step 6: Save JSON report for Python analysis and plotting.
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("experiment", "grid_search_weights");
        payload.put("dataset", spec.name());
        payload.put("f_border_mode", fBorderMode);
        payload.put("total_time_sec", totalSec);
        payload.put("baseline_v0", MetricsEvaluator.toMap(metV0));
        payload.put("top5", top5);
        payload.put("pareto_frontier", pareto);
        payload.put("all_rows", allRows);

        Path outPath = DatasetConfig.OUTPUT_DIR.resolve(
                "grid_search_" + spec.name() + "_" + fBorderMode + ".json"
        );
        JsonWriter.writeJsonFile(payload, outPath);
        System.out.println("Saved grid search output -> " + outPath);
    }

    /**
     * Builds a canonical string signature of all item deletions produced by a Copy-on-Write run,
     * allowing identical sanitized databases to reuse exact metrics without re-mining.
     *
     * @param origDb original database aligned by index with {@code sanDb}
     * @param sanDb  sanitized database produced using Copy-on-Write
     * @return deterministic signature capturing every modified transaction index and deleted item
     */
    private String buildEditSignature(List<List<String>> origDb, List<List<String>> sanDb) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < origDb.size(); i++) {
            List<String> origTx = origDb.get(i);
            List<String> sanTx = sanDb.get(i);
            if (origTx != sanTx && origTx.size() != sanTx.size()) {
                sb.append(i).append(':');
                Set<String> sanSet = new HashSet<>(sanTx);
                List<String> removed = new ArrayList<>();
                for (String item : origTx) {
                    if (!sanSet.contains(item)) {
                        removed.add(item);
                    }
                }
                removed.sort(String::compareTo);
                sb.append(String.join(",", removed)).append(';');
            }
        }
        return sb.toString();
    }

    /**
     * Evaluates sanitization metrics efficiently for Copy-on-Write grid search iterations
     * by inspecting only transactions modified relative to {@code origDb}.
     *
     * @param origDb      base original database aligned by index with {@code sanDb}
     * @param origTids    prebuilt sorted 1-item TID arrays of {@code origDb}
     * @param origItemSup precomputed 1-item support counts of {@code origDb}
     * @param origSupSum  sum of supports of all rare itemsets in {@code origDb}
     * @param sriSet      canonical set of sensitive rare itemsets
     * @param nsriSet     canonical set of non-sensitive rare itemsets
     * @param sanDb       sanitized database produced using Copy-on-Write
     * @param sriSupports updated SRI support counts maintained by DM-MRC v2
     * @param minFreq     lower rare frequency bound {@code m}
     * @param maxFreq     upper rare frequency bound {@code n}
     * @param delta       absolute hiding threshold
     * @return exact {@link MetricsEvaluator.Metrics} matching full evaluation
     */
    private MetricsEvaluator.Metrics evaluateGridMetrics(
            List<List<String>> origDb,
            Map<String, int[]> origTids,
            Map<String, Integer> origItemSup,
            long origSupSum,
            Set<ItemsetKey> sriSet,
            Set<ItemsetKey> nsriSet,
            List<List<String>> sanDb,
            Map<ItemsetKey, Integer> sriSupports,
            double minFreq,
            double maxFreq,
            double delta
    ) {
        // Step 1: Re-mine exact rare itemsets from updated TID arrays.
        Map<ItemsetKey, Integer> sanRiSups = RareItemsetMiner.mineRareItemsetsFromUpdatedTids(
                origDb, origTids, sanDb, minFreq, maxFreq
        );
        Set<ItemsetKey> sanRi = sanRiSups.keySet();

        // Step 2: Compute HF, MC, AC, and auxiliary rare-itemset counts.
        int unhiddenSri = 0;
        for (ItemsetKey sk : sriSet) {
            if (sanRi.contains(sk)) {
                unhiddenSri++;
            }
        }
        int lostNsri = 0;
        for (ItemsetKey nk : nsriSet) {
            if (!sanRi.contains(nk)) {
                lostNsri++;
            }
        }
        int artificialRi = 0;
        long sanSupSum = 0L;
        for (Map.Entry<ItemsetKey, Integer> e : sanRiSups.entrySet()) {
            sanSupSum += e.getValue();
            ItemsetKey k = e.getKey();
            if (!sriSet.contains(k) && !nsriSet.contains(k)) {
                artificialRi++;
            }
        }
        int nsriPrimeSize = sanRi.size() - unhiddenSri;
        Double hf = sriSet.isEmpty() ? null : (double) unhiddenSri / sriSet.size();
        Double mc = nsriSet.isEmpty() ? null : (double) lostNsri / nsriSet.size();
        Double ac = nsriPrimeSize == 0 ? null : (double) artificialRi / nsriPrimeSize;
        Double iss = origSupSum > 0 ? (double) sanSupSum / origSupSum : null;

        // Step 3: Compute edit count, modified transactions, and updated 1-item supports using CoW identity.
        int editCount = 0;
        int modifiedTx = 0;
        Map<String, Integer> sanItemSup = new HashMap<>(origItemSup);
        for (int i = 0; i < origDb.size(); i++) {
            List<String> origTx = origDb.get(i);
            List<String> sanTx = sanDb.get(i);
            if (origTx != sanTx && origTx.size() != sanTx.size()) {
                editCount += origTx.size() - sanTx.size();
                modifiedTx++;
                Set<String> sanSet = new HashSet<>(sanTx);
                for (String item : origTx) {
                    if (!sanSet.contains(item)) {
                        sanItemSup.put(item, Math.max(0, sanItemSup.getOrDefault(item, 0) - 1));
                    }
                }
            }
        }
        double modifiedTxPct = origDb.isEmpty() ? 0.0 : (modifiedTx * 100.0) / origDb.size();

        // Step 4: Compute DSS cosine similarity directly from precomputed and updated 1-item supports.
        double dot = 0.0;
        double normOrigSq = 0.0;
        double normSanSq = 0.0;
        for (Map.Entry<String, Integer> e : origItemSup.entrySet()) {
            int o = e.getValue();
            int s = sanItemSup.getOrDefault(e.getKey(), 0);
            dot += (double) o * s;
            normOrigSq += (double) o * o;
            normSanSq += (double) s * s;
        }
        double denom = Math.sqrt(normOrigSq) * Math.sqrt(normSanSq);
        Double dss = denom > 0.0 ? dot / denom : null;

        // Step 5: Read exact post-sanitization SRI supports from DM-MRC state.
        int maxSriSupAfter = 0;
        boolean allBelowDelta = true;
        for (int sup : sriSupports.values()) {
            if (sup > maxSriSupAfter) {
                maxSriSupAfter = sup;
            }
            if (sup >= delta) {
                allBelowDelta = false;
            }
        }

        return new MetricsEvaluator.Metrics(
                hf, mc, ac, iss, dss,
                editCount, modifiedTx, modifiedTxPct,
                lostNsri, artificialRi, unhiddenSri,
                maxSriSupAfter, allBelowDelta
        );
    }

    /**
     * Extracts non-dominated configurations minimizing both {@code MC} and {@code edit_count}.
     *
     * @param rows all evaluated grid search rows
     * @return list of Pareto-optimal rows
     */
    private List<Map<String, Object>> extractParetoMcEdits(List<Map<String, Object>> rows) {
        List<Map<String, Object>> frontier = new ArrayList<>();
        for (Map<String, Object> r : rows) {
            double mcI = r.get("MC") == null ? Double.POSITIVE_INFINITY : (double) r.get("MC");
            int edI = (int) r.get("edit_count");
            boolean dominated = false;
            for (Map<String, Object> other : rows) {
                if (other == r) {
                    continue;
                }
                double mcJ = other.get("MC") == null ? Double.POSITIVE_INFINITY : (double) other.get("MC");
                int edJ = (int) other.get("edit_count");
                if (mcJ <= mcI && edJ <= edI && (mcJ < mcI || edJ < edI)) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                frontier.add(r);
            }
        }
        return frontier;
    }
}
