import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Server class computing privacy-preserving rare itemset sanitization metrics defined in
 * Chen et al. (2025): {@code HF}, {@code MC}, {@code AC}, {@code ISS}, {@code DSS},
 * plus edit statistics and post-sanitization threshold verification.
 */
public final class MetricsEvaluator {

    /**
     * Immutable container holding all evaluation metrics for a single sanitization output.
     *
     * @param hf             hiding failure ratio ({@code |SRI ∩ RI'| / |SRI|}); {@code null} if denominator is 0
     * @param mc             missing cost ratio ({@code |NSRI \ NSRI'| / |NSRI|}); {@code null} if denominator is 0
     * @param ac             artificial cost ratio ({@code |NSRI' \ NSRI| / |NSRI'|}); {@code null} if denominator is 0
     * @param iss            itemset support similarity ({@code sum sup(RI') / sum sup(RI)}); {@code null} if 0
     * @param dss            database structure similarity (cosine of 1-item support vectors); {@code null} if 0
     * @param editCount      total number of deleted item occurrences
     * @param modifiedTx     number of transactions altered during sanitization
     * @param modifiedTxPct  percentage of transactions modified ({@code modifiedTx / |D| * 100})
     * @param lostNsri       count of lost non-sensitive rare itemsets
     * @param artificialRi   count of newly generated artificial rare itemsets
     * @param unhiddenSri    count of sensitive rare itemsets remaining in {@code RI'}
     * @param maxSriSupAfter maximum support among all SRIs after sanitization
     * @param allBelowDelta  {@code true} if every SRI strictly satisfies {@code sup(D') < delta}
     */
    public record Metrics(
            Double hf,
            Double mc,
            Double ac,
            Double iss,
            Double dss,
            int editCount,
            int modifiedTx,
            double modifiedTxPct,
            int lostNsri,
            int artificialRi,
            int unhiddenSri,
            int maxSriSupAfter,
            boolean allBelowDelta
    ) {
        /**
         * Formats the core metrics into a compact single-line summary string.
         *
         * @return formatted human-readable metrics summary
         */
        public String formatCompact() {
            return String.format(
                    "HF=%s MC=%s AC=%s ISS=%s DSS=%s | edits=%d modTx=%d (%.2f%%) lost=%d art=%d unhidden=%d",
                    fmt(hf), fmt(mc), fmt(ac), fmt(iss), fmt(dss),
                    editCount, modifiedTx, modifiedTxPct, lostNsri, artificialRi, unhiddenSri
            );
        }

        /**
         * Helper formatting nullable metric values to 4 decimals or {@code "null"}.
         *
         * @param value metric value possibly {@code null}
         * @return formatted string
         */
        private static String fmt(Double value) {
            return value == null ? "null" : String.format("%.4f", value);
        }
    }

    /**
     * Private constructor preventing instantiation; all methods are static server utilities.
     */
    private MetricsEvaluator() {
    }

    /**
     * Evaluates sanitization quality by re-mining {@code RI(D')} from scratch with {@link RareItemsetMiner}.
     *
     * @param origDb     original database {@code D}
     * @param sanDb      sanitized database {@code D'}
     * @param origRiSups rare itemsets and supports mined from {@code D}
     * @param sriList    list of sensitive rare itemsets {@code SRI}
     * @param minFreq    lower rare frequency threshold {@code m}
     * @param maxFreq    upper rare frequency threshold {@code n}
     * @param delta      optional absolute threshold {@code delta}; if {@code null}, threshold check defaults to {@code true}
     * @return computed {@link Metrics} object
     */
    public static Metrics evaluateFull(
            List<List<String>> origDb,
            List<List<String>> sanDb,
            Map<ItemsetKey, Integer> origRiSups,
            List<List<String>> sriList,
            double minFreq,
            double maxFreq,
            Double delta
    ) {
        // Step 1: Mine exact rare itemsets from the sanitized database.
        Map<ItemsetKey, Integer> sanRiSups = RareItemsetMiner.mineRareItemsets(sanDb, minFreq, maxFreq);
        // Step 2: Delegate metric calculation to shared core evaluator.
        return computeFromMined(origDb, sanDb, origRiSups, sanRiSups, sriList, delta);
    }

    /**
     * Evaluates sanitization quality quickly using prebuilt original TID arrays (ideal for grid search).
     *
     * @param origDb     original database {@code D}
     * @param origTids   prebuilt 1-item TID arrays of {@code D}
     * @param sanDb      sanitized database {@code D'}
     * @param origRiSups rare itemsets and supports mined from {@code D}
     * @param sriList    list of sensitive rare itemsets {@code SRI}
     * @param minFreq    lower rare frequency threshold {@code m}
     * @param maxFreq    upper rare frequency threshold {@code n}
     * @param delta      optional absolute threshold {@code delta}
     * @return computed {@link Metrics} object
     */
    public static Metrics evaluateFast(
            List<List<String>> origDb,
            Map<String, int[]> origTids,
            List<List<String>> sanDb,
            Map<ItemsetKey, Integer> origRiSups,
            List<List<String>> sriList,
            double minFreq,
            double maxFreq,
            Double delta
    ) {
        // Step 1: Re-mine RI(D') via updated TID arrays.
        Map<ItemsetKey, Integer> sanRiSups = RareItemsetMiner.mineRareItemsetsFromUpdatedTids(
                origDb, origTids, sanDb, minFreq, maxFreq
        );
        // Step 2: Delegate metric calculation to shared core evaluator.
        return computeFromMined(origDb, sanDb, origRiSups, sanRiSups, sriList, delta);
    }

    /**
     * Computes all 5 core ratios and auxiliary edit metrics given pre-mined {@code RI(D)} and {@code RI(D')}.
     *
     * @param origDb     original database {@code D}
     * @param sanDb      sanitized database {@code D'}
     * @param origRiSups rare itemset supports of {@code D}
     * @param sanRiSups  rare itemset supports of {@code D'}
     * @param sriList    list of sensitive rare itemsets {@code SRI}
     * @param delta      optional absolute hiding threshold {@code delta}
     * @return populated {@link Metrics} record
     */
    public static Metrics computeFromMined(
            List<List<String>> origDb,
            List<List<String>> sanDb,
            Map<ItemsetKey, Integer> origRiSups,
            Map<ItemsetKey, Integer> sanRiSups,
            List<List<String>> sriList,
            Double delta
    ) {
        // Step 1: Partition RI and RI' into sensitive and non-sensitive sets.
        Set<ItemsetKey> sriSet = new HashSet<>(ItemsetUtils.toKeys(sriList));
        Set<ItemsetKey> origRi = origRiSups.keySet();
        Set<ItemsetKey> sanRi = sanRiSups.keySet();

        Set<ItemsetKey> nsri = new HashSet<>(origRi);
        nsri.removeAll(sriSet);

        Set<ItemsetKey> sriPrime = new HashSet<>(sriSet);
        sriPrime.retainAll(sanRi);

        Set<ItemsetKey> nsriPrime = new HashSet<>(sanRi);
        nsriPrime.removeAll(sriSet);

        int lostNsri = countDifference(nsri, nsriPrime);
        int artificialRi = countDifference(nsriPrime, nsri);
        int unhiddenSri = sriPrime.size();

        // Step 2: Compute HF, MC, AC (null if denominator equals zero).
        Double hf = sriSet.isEmpty() ? null : (double) unhiddenSri / sriSet.size();
        Double mc = nsri.isEmpty() ? null : (double) lostNsri / nsri.size();
        Double ac = nsriPrime.isEmpty() ? null : (double) artificialRi / nsriPrime.size();

        // Step 3: Compute ISS = sum(sup(RI')) / sum(sup(RI)).
        long origSupSum = 0;
        for (int v : origRiSups.values()) {
            origSupSum += v;
        }
        long sanSupSum = 0;
        for (int v : sanRiSups.values()) {
            sanSupSum += v;
        }
        Double iss = origSupSum > 0 ? (double) sanSupSum / origSupSum : null;

        // Step 4: Compute DSS (cosine similarity of 1-item support vectors).
        Map<String, Integer> origItemSup = ItemsetUtils.count1ItemSupport(origDb);
        Map<String, Integer> sanItemSup = ItemsetUtils.count1ItemSupport(sanDb);
        Set<String> allItems = new HashSet<>(origItemSup.keySet());
        allItems.addAll(sanItemSup.keySet());

        double dot = 0.0;
        double normOrigSq = 0.0;
        double normSanSq = 0.0;
        for (String item : allItems) {
            int o = origItemSup.getOrDefault(item, 0);
            int s = sanItemSup.getOrDefault(item, 0);
            dot += (double) o * s;
            normOrigSq += (double) o * o;
            normSanSq += (double) s * s;
        }
        double denom = Math.sqrt(normOrigSq) * Math.sqrt(normSanSq);
        Double dss = denom > 0.0 ? dot / denom : null;

        // Step 5: Compute edit count and modified transaction statistics.
        int editCount = 0;
        int modifiedTx = 0;
        int limit = Math.min(origDb.size(), sanDb.size());
        for (int i = 0; i < limit; i++) {
            List<String> origTx = origDb.get(i);
            List<String> sanTx = sanDb.get(i);
            editCount += origTx.size() - sanTx.size();
            if (origTx.size() != sanTx.size() || !new HashSet<>(origTx).equals(new HashSet<>(sanTx))) {
                modifiedTx++;
            }
        }
        double modifiedTxPct = origDb.isEmpty() ? 0.0 : (modifiedTx * 100.0) / origDb.size();

        // Step 6: Check direct post-sanitization SRI supports against delta if provided.
        int maxSriSupAfter = 0;
        boolean allBelowDelta = true;
        if (delta != null) {
            Map<ItemsetKey, Integer> postSups = ItemsetUtils.computeSupports(sriList, sanDb);
            for (int sup : postSups.values()) {
                if (sup > maxSriSupAfter) {
                    maxSriSupAfter = sup;
                }
                if (sup >= delta) {
                    allBelowDelta = false;
                }
            }
        }

        return new Metrics(
                hf, mc, ac, iss, dss,
                editCount, modifiedTx, modifiedTxPct,
                lostNsri, artificialRi, unhiddenSri,
                maxSriSupAfter, allBelowDelta
        );
    }

    /**
     * Converts a {@link Metrics} instance into a JSON-friendly linked map matching the Python schema.
     *
     * @param m metrics instance
     * @return ordered map of metric names to values
     */
    public static Map<String, Object> toMap(Metrics m) {
        Map<String, Object> map = new HashMap<>();
        map.put("HF", m.hf());
        map.put("MC", m.mc());
        map.put("AC", m.ac());
        map.put("ISS", m.iss());
        map.put("DSS", m.dss());
        map.put("edit_count", m.editCount());
        map.put("modified_tx", m.modifiedTx());
        map.put("modified_tx_pct", m.modifiedTxPct());
        map.put("lost_nsri", m.lostNsri());
        map.put("artificial_ri", m.artificialRi());
        map.put("unhidden_sri", m.unhiddenSri());
        map.put("max_sri_sup_after", m.maxSriSupAfter());
        map.put("all_below_delta", m.allBelowDelta());
        return map;
    }

    /**
     * Counts elements present in {@code left} that are absent from {@code right}.
     *
     * @param left  source set
     * @param right excluded set
     * @return cardinality of {@code left \ right}
     */
    private static int countDifference(Set<ItemsetKey> left, Set<ItemsetKey> right) {
        int count = 0;
        for (ItemsetKey k : left) {
            if (!right.contains(k)) {
                count++;
            }
        }
        return count;
    }
}
