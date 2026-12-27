import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;

/**
 * Server class implementing the <b>MRC-MAX</b> (Minimum Rare Correlation Number - Maximum Counting Item)
 * algorithm from Chen et al., <i>Information Sciences</i> 721 (2025) 122572.
 *
 * <p>Differs from {@link MrcMinAlgorithm} in two core rules:
 * <ul>
 *   <li>Computes {@code Icount} exclusively over non-sensitive rare itemsets ({@code NSRI = RI \ SRI}).</li>
 *   <li>Selects the victim item with the <b>maximum</b> {@code Icount} (breaking ties deterministically).</li>
 * </ul>
 */
public class MrcMaxAlgorithm {

    /**
     * Entry stored in the per-SRI lazy min-heap ordered by {@code (rcount, txIndex)}.
     *
     * @param rcount  snapshot of transaction {@code Rcount} when inserted
     * @param txIndex transaction index in the database
     */
    private record HeapEntry(double rcount, int txIndex) implements Comparable<HeapEntry> {
        /**
         * Compares entries by {@code rcount} ascending, breaking ties by {@code txIndex} ascending.
         *
         * @param other another heap entry
         * @return negative, zero, or positive integer
         */
        @Override
        public int compareTo(HeapEntry other) {
            int cmp = Double.compare(this.rcount, other.rcount);
            return cmp != 0 ? cmp : Integer.compare(this.txIndex, other.txIndex);
        }
    }

    /** Flag controlling whether {@code SRI ⊆ RI} strict input validation is enforced. */
    private final boolean strictValidation;

    /** Flag enabling Lazy Min-Heap victim transaction selection. */
    private final boolean useLazyHeap;

    /** Counter recording tied minimum {@code Rcount} steps in the most recent linear-scan run. */
    private int lastTieSteps;

    /** Counter recording the total number of item deletions in the most recent run. */
    private int lastDeletionSteps;

    /**
     * Constructs an {@code MrcMaxAlgorithm} server instance with default settings
     * (strict validation enabled, Lazy Min-Heap disabled).
     */
    public MrcMaxAlgorithm() {
        this(true, false);
    }

    /**
     * Constructs an {@code MrcMaxAlgorithm} server instance with configurable validation and heap usage.
     *
     * @param strictValidation if {@code true}, validates that every SRI belongs to RI
     * @param useLazyHeap      if {@code true}, enables Lazy Min-Heap acceleration
     */
    public MrcMaxAlgorithm(boolean strictValidation, boolean useLazyHeap) {
        this.strictValidation = strictValidation;
        this.useLazyHeap = useLazyHeap;
        this.lastTieSteps = 0;
        this.lastDeletionSteps = 0;
    }

    /**
     * Sanitizes a transaction database using MRC-MAX to hide all SRIs below threshold {@code delta}.
     *
     * @param database              original transaction database {@code D}
     * @param rareItemsets          rare itemsets {@code RI}
     * @param sensitiveRareItemsets sensitive rare itemsets {@code SRI}
     * @param delta                 absolute support threshold ({@code |D| * minFreq})
     * @return sanitized database {@code D'} where every SRI has support strictly less than {@code delta}
     */
    public List<List<String>> sanitize(
            List<List<String>> database,
            List<List<String>> rareItemsets,
            List<List<String>> sensitiveRareItemsets,
            double delta
    ) {
        // Step 1: Validate inputs and deduplicate database, RI, SRI, and NSRI.
        ItemsetUtils.ValidatedInputs validated = ItemsetUtils.validateInputs(
                database, rareItemsets, sensitiveRareItemsets, delta, strictValidation
        );
        List<List<String>> sanDb = validated.cleanDb();
        List<List<String>> uniqueRis = validated.uniqueRis();
        List<List<String>> uniqueSris = validated.uniqueSris();
        List<List<String>> uniqueNsris = validated.uniqueNsris();
        if (strictValidation && uniqueNsris.size() != uniqueRis.size() - uniqueSris.size()) {
            throw new IllegalStateException("NSRI size invariant failed: expected |RI| - |SRI|.");
        }
        List<ItemsetKey> rareKeys = ItemsetUtils.toKeys(uniqueRis);
        this.lastTieSteps = 0;
        this.lastDeletionSteps = 0;

        // Step 2: Precompute Icount strictly on NSRI = RI \ SRI (MRC-MAX rule) and Rcount per tx index.
        Map<String, Integer> icount = ItemsetUtils.calculateIcountMrcMax(uniqueRis, uniqueSris);
        Map<Integer, Double> rareCounts = ItemsetUtils.precomputeRareCounts(sanDb, rareKeys);

        // Step 3: Build inverted index table and initial supports for all SRIs.
        Map<String, Set<Integer>> itemTids = ItemsetUtils.buildItemTidSets(sanDb);
        ItemsetUtils.IndexBundle idxBundle = ItemsetUtils.buildIndexFromTids(uniqueSris, itemTids);
        Map<ItemsetKey, Set<Integer>> indexTable = idxBundle.indexTable();
        Map<ItemsetKey, Integer> supports = idxBundle.supports();
        ItemsetUtils.assertIndexConsistency(indexTable, supports, null);

        // Step 4: Build reverse mapping item -> SRI keys containing that item.
        Map<String, List<ItemsetKey>> itemToSris = new HashMap<>();
        for (ItemsetKey sk : indexTable.keySet()) {
            for (String item : sk.getItems()) {
                itemToSris.computeIfAbsent(item, k -> new ArrayList<>()).add(sk);
            }
        }

        // Step 5: Optionally initialize per-SRI lazy min-heaps.
        Map<ItemsetKey, PriorityQueue<HeapEntry>> sriHeaps = null;
        if (useLazyHeap) {
            sriHeaps = new HashMap<>(indexTable.size() * 2);
            for (Map.Entry<ItemsetKey, Set<Integer>> e : indexTable.entrySet()) {
                PriorityQueue<HeapEntry> pq = new PriorityQueue<>(Math.max(1, e.getValue().size()));
                for (int txIdx : e.getValue()) {
                    pq.add(new HeapEntry(rareCounts.get(txIdx), txIdx));
                }
                sriHeaps.put(e.getKey(), pq);
            }
        }

        // Step 6: Iteratively hide each SRI until sup(sri) < delta.
        for (List<String> sri : uniqueSris) {
            ItemsetKey sriKey = ItemsetKey.of(sri);
            while (supports.getOrDefault(sriKey, 0) >= delta) {
                Set<Integer> candidates = indexTable.get(sriKey);
                if (candidates == null || candidates.isEmpty()) {
                    break;
                }

                // Step 6a: Select victim transaction with minimum Rcount (tie-break: lowest index).
                int victimIdx;
                if (useLazyHeap) {
                    victimIdx = popValidVictim(sriHeaps.get(sriKey), candidates, rareCounts);
                } else {
                    victimIdx = selectVictimAndTrackTie(candidates, rareCounts);
                }
                List<String> victimTx = sanDb.get(victimIdx);

                // Step 6b: Select victim item with MAXIMUM Icount (tie-break: lexicographically greater item, matching Python max()).
                String victimItem = selectMaxIcountItem(sri, icount);

                // Step 6c: Guard against stale index entry.
                if (!victimTx.contains(victimItem)) {
                    candidates.remove(victimIdx);
                    supports.put(sriKey, candidates.size());
                    continue;
                }

                // Step 6d: Remove victim item from victim transaction.
                victimTx.remove(victimItem);
                this.lastDeletionSteps++;

                // Step 6e: Recompute Rcount for the modified transaction.
                double newRc = ItemsetUtils.computeRcountSingle(victimTx, rareKeys);
                rareCounts.put(victimIdx, newRc);

                // Step 6f: Update index table and supports for every SRI containing victimItem.
                for (ItemsetKey otherKey : itemToSris.getOrDefault(victimItem, List.of())) {
                    Set<Integer> idxSet = indexTable.get(otherKey);
                    if (idxSet.remove(victimIdx)) {
                        supports.put(otherKey, supports.get(otherKey) - 1);
                    }
                }

                // Step 6g: Push updated Rcount lazily into heaps of SRIs that still contain victimIdx.
                if (useLazyHeap) {
                    for (Map.Entry<ItemsetKey, Set<Integer>> e : indexTable.entrySet()) {
                        if (e.getValue().contains(victimIdx)) {
                            sriHeaps.get(e.getKey()).add(new HeapEntry(newRc, victimIdx));
                        }
                    }
                }
            }
        }

        // Step 7: Assert index consistency and return sanitized database.
        ItemsetUtils.assertIndexConsistency(indexTable, supports, sanDb);
        return sanDb;
    }

    /**
     * Pops the minimum valid transaction index from a lazy min-heap, skipping stale snapshots.
     *
     * @param heap       priority queue of {@link HeapEntry} snapshots
     * @param candidates active transaction indices currently containing the SRI
     * @param rareCounts current authoritative {@code Rcount} map
     * @return chosen victim transaction index
     */
    private int popValidVictim(
            PriorityQueue<HeapEntry> heap,
            Set<Integer> candidates,
            Map<Integer, Double> rareCounts
    ) {
        while (heap != null && !heap.isEmpty()) {
            HeapEntry entry = heap.poll();
            if (candidates.contains(entry.txIndex())
                    && Double.compare(entry.rcount(), rareCounts.getOrDefault(entry.txIndex(), 0.0)) == 0) {
                return entry.txIndex();
            }
        }
        return ItemsetUtils.selectVictimTransaction(candidates, rareCounts);
    }

    /**
     * Selects the victim transaction via linear scan and tracks minimum {@code Rcount} ties.
     *
     * @param candidates candidate transaction indices
     * @param rareCounts current {@code Rcount} map
     * @return chosen victim transaction index
     */
    private int selectVictimAndTrackTie(Set<Integer> candidates, Map<Integer, Double> rareCounts) {
        int bestIdx = -1;
        double bestRc = Double.POSITIVE_INFINITY;
        int minCount = 0;
        for (int idx : candidates) {
            double rc = rareCounts.getOrDefault(idx, 0.0);
            int cmp = Double.compare(rc, bestRc);
            if (bestIdx == -1 || cmp < 0) {
                bestRc = rc;
                bestIdx = idx;
                minCount = 1;
            } else if (cmp == 0) {
                minCount++;
                if (idx < bestIdx) {
                    bestIdx = idx;
                }
            }
        }
        if (minCount > 1) {
            this.lastTieSteps++;
        }
        return bestIdx;
    }

    /**
     * Chooses the item inside {@code sri} with the maximum {@code Icount}, matching Python
     * {@code max(sri, key=lambda it: (icount.get(it, 0), it))}.
     *
     * @param sri    candidate items in the sensitive rare itemset
     * @param icount precomputed NSRI correlation counts
     * @return selected victim item label
     */
    private String selectMaxIcountItem(List<String> sri, Map<String, Integer> icount) {
        String bestItem = sri.get(0);
        int bestCount = icount.getOrDefault(bestItem, 0);
        for (int i = 1; i < sri.size(); i++) {
            String item = sri.get(i);
            int cnt = icount.getOrDefault(item, 0);
            if (cnt > bestCount || (cnt == bestCount && item.compareTo(bestItem) > 0)) {
                bestItem = item;
                bestCount = cnt;
            }
        }
        return bestItem;
    }

    /**
     * Returns whether Lazy Min-Heap acceleration is enabled on this server instance.
     *
     * @return {@code true} if Lazy Min-Heap is active
     */
    public boolean isUseLazyHeap() {
        return useLazyHeap;
    }

    /**
     * Returns the number of tied minimum {@code Rcount} steps recorded during the last linear-scan run.
     *
     * @return tie step count
     */
    public int getLastTieSteps() {
        return lastTieSteps;
    }

    /**
     * Returns the total number of item deletions executed in the last {@link #sanitize} invocation.
     *
     * @return deletion step count
     */
    public int getLastDeletionSteps() {
        return lastDeletionSteps;
    }
}
