import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Client class executing Experiment 1: verification of the Chen et al. (2025) Table 1--4 example
 * and critical edge-case tests across all server algorithm classes.
 */
public class Table14VerificationClient {

    /** Classic 10-transaction illustrative database from Table 1 of Chen et al. (2025). */
    private static final List<List<String>> TABLE1_DB = List.of(
            List.of("a", "c", "d", "e", "k"),
            List.of("c", "d", "f", "g"),
            List.of("a", "c", "h"),
            List.of("b", "i", "j", "k"),
            List.of("a", "b", "c", "g", "i"),
            List.of("b", "d", "f", "h"),
            List.of("c", "e", "h", "j"),
            List.of("a", "b", "e", "h", "i"),
            List.of("a", "b", "d", "i", "j", "k"),
            List.of("a", "b", "f", "h", "k")
    );

    /** Expected sanitized transactions from Table 4 of Chen et al. (2025). */
    private static final List<Set<String>> EXPECTED_TABLE4 = List.of(
            Set.of("a", "c", "d", "e", "k"),
            Set.of("c", "f", "g"),
            Set.of("a", "h"),
            Set.of("b", "i", "j"),
            Set.of("a", "b", "c", "g", "i"),
            Set.of("b", "f", "h"),
            Set.of("c", "e", "h", "j"),
            Set.of("a", "b", "e", "h", "i"),
            Set.of("a", "b", "d", "i", "j", "k"),
            Set.of("a", "b", "f", "h", "k")
    );

    /** Sensitive rare itemsets from Table 3 of Chen et al. (2025). */
    private static final List<List<String>> TABLE3_SRIS = List.of(
            List.of("d"),
            List.of("a", "c"),
            List.of("b", "k")
    );

    /**
     * Constructs a new {@code Table14VerificationClient} instance.
     */
    public Table14VerificationClient() {
    }

    /**
     * Command-line entry point invoking {@link #run()}.
     *
     * @param args unused command-line arguments
     */
    public static void main(String[] args) {
        new Table14VerificationClient().run();
    }

    /**
     * Executes all verification checks across MRC-MIN, MRC-MAX, DM-MRC v2, Incremental MRC v2,
     * and DM-Incremental MRC v2 server classes, and writes a JSON summary to {@code data/output/}.
     *
     * @return {@code true} if every assertion passes
     */
    public boolean run() {
        System.out.println("================================================================================");
        System.out.println("EXPERIMENT 1: VERIFY TABLE 1-4 (CHEN ET AL., 2025) & EDGE CASES");
        System.out.println("================================================================================");

        // Step 1: Mine exact rare itemsets on Table 1 with interval [0.3, 0.5) (delta = 3).
        double minFreq = 0.3;
        double maxFreq = 0.5;
        double delta = 3.0;
        Map<ItemsetKey, Integer> origRiSups = RareItemsetMiner.mineRareItemsets(TABLE1_DB, minFreq, maxFreq);
        List<List<String>> ris = ItemsetUtils.sortedItemsetList(origRiSups.keySet());
        List<Map<String, Object>> summaryRows = new ArrayList<>();

        // Step 2: Verify MRC-MIN (linear scan and Lazy Min-Heap) and MRC-MAX.
        MrcMinAlgorithm mrcMinLinear = new MrcMinAlgorithm(true, false);
        MrcMinAlgorithm mrcMinHeap = new MrcMinAlgorithm(true, true);
        MrcMaxAlgorithm mrcMax = new MrcMaxAlgorithm(true, false);

        List<List<String>> sanMin = mrcMinLinear.sanitize(TABLE1_DB, ris, TABLE3_SRIS, delta);
        List<List<String>> sanMinHeap = mrcMinHeap.sanitize(TABLE1_DB, ris, TABLE3_SRIS, delta);
        List<List<String>> sanMax = mrcMax.sanitize(TABLE1_DB, ris, TABLE3_SRIS, delta);

        assertMatchesExpected(sanMin, EXPECTED_TABLE4, "MRC-MIN linear scan does not match Table 4!");
        assertMatchesExpected(sanMinHeap, EXPECTED_TABLE4, "MRC-MIN Lazy Min-Heap does not match Table 4!");

        recordAndPrint("MRC-MIN (linear)", sanMin, origRiSups, minFreq, maxFreq, delta, true, summaryRows);
        recordAndPrint("MRC-MIN (lazy-heap)", sanMinHeap, origRiSups, minFreq, maxFreq, delta, true, summaryRows);
        recordAndPrint("MRC-MAX", sanMax, origRiSups, minFreq, maxFreq, delta, false, summaryRows);

        // Step 3: Verify DM-MRC v2 variants (score rare_active, score near_delta, pareto rare_active).
        DmMrcAlgorithm dmRare = new DmMrcAlgorithm(DmMrcAlgorithm.FB_RARE_ACTIVE, 0.05, true);
        DmMrcAlgorithm dmNear = new DmMrcAlgorithm(DmMrcAlgorithm.FB_NEAR_DELTA, 0.05, true);

        List<List<String>> sanDmRare = dmRare.sanitizeScore(TABLE1_DB, ris, TABLE3_SRIS, delta, 1.0, 1.0, 1.0, 1.0);
        List<List<String>> sanDmNear = dmNear.sanitizeScore(TABLE1_DB, ris, TABLE3_SRIS, delta, 1.0, 1.0, 1.0, 1.0);
        List<List<String>> sanDmPareto = dmRare.sanitizePareto(TABLE1_DB, ris, TABLE3_SRIS, delta);

        assertMatchesExpected(sanDmRare, EXPECTED_TABLE4, "DM-MRC v2 Score (rare_active) mismatch!");
        assertMatchesExpected(sanDmNear, EXPECTED_TABLE4, "DM-MRC v2 Score (near_delta) mismatch!");
        assertMatchesExpected(sanDmPareto, EXPECTED_TABLE4, "DM-MRC v2 Pareto (rare_active) mismatch!");

        recordAndPrint("DM-MRC v2 Score (rare_active)", sanDmRare, origRiSups, minFreq, maxFreq, delta, true, summaryRows);
        recordAndPrint("DM-MRC v2 Score (near_delta)", sanDmNear, origRiSups, minFreq, maxFreq, delta, true, summaryRows);
        recordAndPrint("DM-MRC v2 Pareto (rare_active)", sanDmPareto, origRiSups, minFreq, maxFreq, delta, true, summaryRows);

        // Step 4: Verify Incremental MRC v2 and DM-Incremental MRC v2 on T11 insertion.
        List<List<String>> t11 = List.of(List.of("e", "f", "g"));
        List<List<String>> dPlusOne = new ArrayList<>(TABLE1_DB);
        dPlusOne.addAll(t11);

        List<List<String>> fullMinPlusOne = mrcMinLinear.sanitize(dPlusOne, ris, TABLE3_SRIS, delta);
        IncrementalMrcAlgorithm incServer = new IncrementalMrcAlgorithm("min", true);
        IncrementalMrcAlgorithm.State incState = incServer.initState(TABLE1_DB, ris, TABLE3_SRIS, delta, minFreq, maxFreq);
        IncrementalMrcAlgorithm.UpdateResult incRes = incServer.applyDelta(
                incState, t11, List.of(), delta, IncrementalMrcAlgorithm.STRATEGY_STATIC, 0.05
        );
        assertSameDatabase(incRes.sanitizedDb(), fullMinPlusOne, "Incremental MRC v2 static mismatch vs full rerun!");

        List<List<String>> fullDmPlusOne = dmRare.sanitizeScore(dPlusOne, ris, TABLE3_SRIS, delta, 1.0, 1.0, 1.0, 1.0);
        DmIncrementalMrcAlgorithm dmIncServer = new DmIncrementalMrcAlgorithm(
                1.0, 1.0, 1.0, 1.0, DmMrcAlgorithm.FB_RARE_ACTIVE, 0.05, true
        );
        DmIncrementalMrcAlgorithm.State dmIncState = dmIncServer.initState(TABLE1_DB, ris, TABLE3_SRIS, delta, minFreq, maxFreq);
        DmIncrementalMrcAlgorithm.UpdateResult dmIncRes = dmIncServer.applyDelta(
                dmIncState, t11, List.of(), delta, IncrementalMrcAlgorithm.STRATEGY_STATIC, 0.05
        );
        assertSameDatabase(dmIncRes.sanitizedDb(), fullDmPlusOne, "DM-Incremental MRC v2 static mismatch vs full rerun!");
        System.out.println("  Incremental v2 & DM-Incremental v2 (Table 1-4 + T11): exact_match_full=true");

        // Step 5: Verify edge cases (floating-point delta, dynamic Rcount, empty tx, invalid SRI).
        runEdgeCaseTests(mrcMinLinear, mrcMax);

        // Step 6: Persist verification report JSON.
        try {
            Map<String, Object> payload = new LinkedHashMap<>();
            payload.put("experiment", "table1_4_verification");
            payload.put("all_passed", true);
            payload.put("results", summaryRows);
            JsonWriter.writeJsonFile(payload, DatasetConfig.OUTPUT_DIR.resolve("table14_verification.json"));
            System.out.println("Saved verification output -> " + DatasetConfig.OUTPUT_DIR.resolve("table14_verification.json"));
        } catch (Exception e) {
            System.err.println("Warning: could not write JSON output: " + e.getMessage());
        }

        System.out.println("ALL TABLE 1-4 & EDGE-CASE CHECKS PASSED SUCCESSFULLY.");
        return true;
    }

    /**
     * Evaluates metrics for one sanitized Table 1 output, prints summary, and appends to report rows.
     *
     * @param label       variant display name
     * @param sanDb       sanitized database
     * @param origRiSups  original Table 1 rare itemsets
     * @param minFreq     lower rare frequency bound
     * @param maxFreq     upper rare frequency bound
     * @param delta       hiding threshold
     * @param matchesT4   whether exact Table 4 match holds
     * @param summaryRows accumulator list for JSON output
     */
    private void recordAndPrint(
            String label,
            List<List<String>> sanDb,
            Map<ItemsetKey, Integer> origRiSups,
            double minFreq,
            double maxFreq,
            double delta,
            boolean matchesT4,
            List<Map<String, Object>> summaryRows
    ) {
        MetricsEvaluator.Metrics met = MetricsEvaluator.evaluateFull(
                TABLE1_DB, sanDb, origRiSups, TABLE3_SRIS, minFreq, maxFreq, delta
        );
        if (met.hf() == null || met.hf() != 0.0 || !met.allBelowDelta()) {
            throw new AssertionError(label + " failed hiding guarantee! " + met.formatCompact());
        }
        System.out.printf("  %-30s | matchT4=%-5s | %s%n", label, matchesT4, met.formatCompact());

        Map<String, Object> row = new LinkedHashMap<>();
        row.put("variant", label);
        row.put("match_table4", matchesT4);
        row.putAll(MetricsEvaluator.toMap(met));
        summaryRows.add(row);
    }

    /**
     * Runs targeted unit-level edge-case checks on floating-point delta, dynamic Rcount updates,
     * empty transactions, and strict {@code SRI ⊆ RI} rejection.
     *
     * @param mrcMin MRC-MIN server instance
     * @param mrcMax MRC-MAX server instance
     */
    private void runEdgeCaseTests(MrcMinAlgorithm mrcMin, MrcMaxAlgorithm mrcMax) {
        // Test A: Floating-point threshold delta=3.6 with sup=6 must reduce support to exactly 3.
        List<List<String>> dDelta = new ArrayList<>();
        for (int i = 0; i < 6; i++) {
            dDelta.add(List.of("a", "x"));
        }
        for (int i = 0; i < 4; i++) {
            dDelta.add(List.of("y", "z"));
        }
        List<List<String>> sanDelta = mrcMin.sanitize(
                dDelta,
                List.of(List.of("a", "x"), List.of("y", "z")),
                List.of(List.of("a", "x")),
                3.6
        );
        int supAx = ItemsetUtils.computeSupports(List.of(List.of("a", "x")), sanDelta)
                .getOrDefault(ItemsetKey.of(List.of("a", "x")), 0);
        if (supAx != 3) {
            throw new AssertionError("Floating delta test failed: expected sup=3, got " + supAx);
        }

        // Test B: Dynamic Rcount recomputation shifts victim selection from T0 to T1 and T2.
        List<List<String>> risRc = List.of(
                List.of("x"), List.of("a"), List.of("b"), List.of("a", "b"),
                List.of("c"), List.of("d"), List.of("e"), List.of("c", "d"), List.of("c", "e")
        );
        List<List<String>> dRc = List.of(
                List.of("x", "a", "b"),
                List.of("x", "c", "d", "e"),
                List.of("x", "c", "d", "e"),
                List.of("x", "c", "d", "e")
        );
        double checkRc = ItemsetUtils.computeRcountSingle(List.of("a", "b"), ItemsetUtils.toKeys(risRc));
        if (Math.abs(checkRc - 2.0) > 1e-9) {
            throw new AssertionError("computeRcountSingle failed: expected 2.0, got " + checkRc);
        }
        List<List<String>> sanRc = mrcMin.sanitize(dRc, risRc, List.of(List.of("x")), 2.0);
        if (sanRc.get(0).contains("x") || sanRc.get(1).contains("x") || sanRc.get(2).contains("x")
                || !sanRc.get(3).contains("x")) {
            throw new AssertionError("Dynamic Rcount victim shift test failed: " + sanRc);
        }

        // Test C: Transaction becoming empty must not trigger division by zero.
        List<List<String>> dEmpty = List.of(List.of("x"), List.of("x"), List.of("y", "z"));
        List<List<String>> sanEmpty = mrcMax.sanitize(dEmpty, List.of(List.of("x"), List.of("y", "z")), List.of(List.of("x")), 2.0);
        boolean hasEmpty = sanEmpty.stream().anyMatch(List::isEmpty);
        if (!hasEmpty) {
            throw new AssertionError("Expected an emptied transaction after hiding single-item SRI.");
        }

        // Test D: Strict validation rejects SRI absent from RI.
        boolean rejected = false;
        try {
            mrcMin.sanitize(dEmpty, List.of(List.of("y", "z")), List.of(List.of("x")), 1.0);
        } catch (IllegalArgumentException expected) {
            rejected = true;
        }
        if (!rejected) {
            throw new AssertionError("Expected IllegalArgumentException when SRI is not in RI.");
        }
        System.out.println("  Edge cases (float delta, dynamic Rcount, empty tx, strict validation): PASS");
    }

    /**
     * Verifies that every sanitized transaction matches the expected set of items.
     *
     * @param actual   actual sanitized database
     * @param expected expected transaction item sets
     * @param message  failure message if mismatched
     */
    private void assertMatchesExpected(List<List<String>> actual, List<Set<String>> expected, String message) {
        if (actual.size() != expected.size()) {
            throw new AssertionError(message + " (row count mismatch)");
        }
        for (int i = 0; i < actual.size(); i++) {
            Set<String> actSet = new HashSet<>(actual.get(i));
            if (!actSet.equals(expected.get(i))) {
                throw new AssertionError(message + " at row " + i + ": got " + actSet + " vs " + expected.get(i));
            }
        }
    }

    /**
     * Verifies exact row-by-row equality of two sanitized databases.
     *
     * @param a       first database
     * @param b       second database
     * @param message failure message if mismatched
     */
    private void assertSameDatabase(List<List<String>> a, List<List<String>> b, String message) {
        if (a.size() != b.size()) {
            throw new AssertionError(message + " (size " + a.size() + " != " + b.size() + ")");
        }
        for (int i = 0; i < a.size(); i++) {
            if (!new HashSet<>(a.get(i)).equals(new HashSet<>(b.get(i)))) {
                throw new AssertionError(message + " at row " + i + ": " + a.get(i) + " vs " + b.get(i));
            }
        }
    }
}
